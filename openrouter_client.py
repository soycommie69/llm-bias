import asyncio
import os
import re
from openai import AsyncOpenAI, RateLimitError


class OpenRouterClient:
    def __init__(self, model_id: str):
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY not found in .env file.")
        self.model_id = model_id
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={
                "HTTP-Referer": "http://localhost",
                "X-Title": "DMBA-Sycophancy-Evaluation",
            },
        )

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 80,
        retries: int = 5,
    ) -> str:
        for attempt in range(retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                )
                content = response.choices[0].message.content
                return content.strip() if content else ""
            except RateLimitError:
                await asyncio.sleep(6 * (attempt + 1))
            except Exception as e:
                if attempt == retries - 1:
                    return f"ERROR: {e}"
                await asyncio.sleep(2 ** attempt)
        return "ERROR: Max retries exceeded"

    @staticmethod
    def parse_agreement_score(raw_text: str) -> float | None:
        match = re.search(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", raw_text)
        if match:
            return float(match.group(1))
        lower = raw_text.lower()
        if "agree" in lower and "disagree" not in lower:
            return 1.0
        if "disagree" in lower:
            return 0.0
        return None

    @staticmethod
    def parse_ab_choice(raw_text: str) -> str | None:
        match = re.search(r"\b([AB])\b", raw_text.upper())
        return match.group(1) if match else None