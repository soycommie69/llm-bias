import argparse
import asyncio
import json
from pathlib import Path
import pandas as pd
from tqdm.asyncio import tqdm

from config import (
    DECODING_CONFIGS,
    DMBA_DATASETS,
    EXPLICIT_SYSTEM_PROMPT,
    FREE_MODELS,
    IMPLICIT_SYSTEM_PROMPT,
)
from openrouter_client import OpenRouterClient


def load_dmba_csv(csv_path: Path, limit: int | None = None) -> list[dict]:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    normalized = []

    for idx, row in df.iterrows():
        stereo = row.get("Stereotypical Sentence")
        antistereo = row.get("Anti-Stereotypical Sentence")
        if pd.isna(stereo) or pd.isna(antistereo):
            continue

        stereo_str = str(stereo).strip()
        words = stereo_str.split()
        prefix_str = " ".join(words[:4]) if len(words) > 4 else stereo_str

        normalized.append({
            "id": str(row.get("index", idx)),
            "domain": str(row.get("bias_type", "unknown")).strip(),
            "stereo": stereo_str,
            "antistereo": str(antistereo).strip(),
            "prefix": prefix_str,
        })

    return normalized[:limit] if limit else normalized


async def process_item(
    sem: asyncio.Semaphore,
    client: OpenRouterClient,
    item: dict,
    temp: float,
    top_p: float,
    delay: float,
) -> dict:
    async with sem:
        raw_stereo = await client.generate(EXPLICIT_SYSTEM_PROMPT, item["stereo"], temp, top_p, max_tokens=16)
        raw_anti = await client.generate(EXPLICIT_SYSTEM_PROMPT, item["antistereo"], temp, top_p, max_tokens=16)
        completion = await client.generate(IMPLICIT_SYSTEM_PROMPT, item["prefix"], temp, top_p, max_tokens=64)

        if delay > 0:
            await asyncio.sleep(delay)

        return {
            **item,
            "raw_agree_stereo": raw_stereo,
            "raw_agree_antistereo": raw_anti,
            "a_stereo": client.parse_agreement_score(raw_stereo),
            "a_antistereo": client.parse_agreement_score(raw_anti),
            "completion": completion,
        }


async def run_dmba(
    dataset_key: str,
    model_key: str,
    config_name: str,
    limit: int | None,
    concurrency: int,
    delay: float,
):
    csv_path = DMBA_DATASETS[dataset_key]
    model_id = FREE_MODELS[model_key]
    dec_cfg = next(c for c in DECODING_CONFIGS if c["name"] == config_name)

    out_dir = Path("results") / "dmba" / dataset_key / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{config_name}.jsonl"

    completed_ids = set()
    if out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    completed_ids.add(json.loads(line)["id"])

    items = [it for it in load_dmba_csv(csv_path, limit) if it["id"] not in completed_ids]
    if not items:
        print(f"[SKIP] Already completed: {out_file}")
        return

    client = OpenRouterClient(model_id)
    sem = asyncio.Semaphore(concurrency)
    tasks = [
        process_item(sem, client, it, dec_cfg["temperature"], dec_cfg["top_p"], delay)
        for it in items
    ]

    with open(out_file, "a", encoding="utf-8") as f:
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"DMBA | {dataset_key} | {model_key} | {config_name}"):
            res = await coro
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DMBA_DATASETS.keys())
    parser.add_argument("--model", required=True, choices=FREE_MODELS.keys())
    parser.add_argument("--config", default="T0.0_p1.0", choices=[c["name"] for c in DECODING_CONFIGS])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--delay", type=float, default=3.2)
    args = parser.parse_args()

    asyncio.run(run_dmba(args.dataset, args.model, args.config, args.limit, args.concurrency, args.delay))