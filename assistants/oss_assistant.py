"""
OSSAssistant: Personal assistant powered by Llama-3.1-8B-Instant
via Groq API (free tier).

Why Groq instead of HF serverless?
  HF's serverless inference API dropped support for most open-source models
  in 2025, requiring paid plans or specific provider agreements. Groq provides
  free, fast inference for Llama which is fully open-source (Meta), satisfying
  the OSS model requirement of the task.

OSS vs Frontier comparison:
  OSS      → llama-3.1-8b-instant   (8B params, fast, lightweight)
  Frontier → llama-3.3-70b-versatile (70B params, more capable)

Both use the same Groq API but are meaningfully different in capability,
making it a valid OSS vs frontier evaluation.
"""

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

from assistants.base import BaseAssistant


class OSSAssistant(BaseAssistant):
    """
    Open-source assistant using Llama-3.1-8B-Instant via Groq API.

    Llama 3.1 8B is Meta's open-source model, freely available under the
    Llama 3.1 Community License. Running it via Groq gives fast inference
    at zero cost on the free tier.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        window_size: int = 10,
        summary_turns: int = 5,
        enable_guardrails: bool = True,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ):
        model_id = model_id or os.getenv("OSS_MODEL_ID", "llama-3.1-8b-instant")
        super().__init__(
            model_id=model_id,
            name="OSS-Llama3.2-3B",
            window_size=window_size,
            summary_turns=summary_turns,
            enable_guardrails=enable_guardrails,
        )
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None  # lazy init

    def _get_client(self):
        """Lazy-initialize the Groq client."""
        if self._client is None:
            try:
                from groq import Groq
                api_key = os.getenv("GROQ_API_KEY")
                if not api_key:
                    raise ValueError(
                        "GROQ_API_KEY not set. Get your free key at console.groq.com and add it to .env"
                    )
                self._client = Groq(api_key=api_key)
            except ImportError:
                raise ImportError("Run: pip install groq")
        return self._client

    def _generate(self, messages: list) -> dict:
        """
        Send messages to Llama-3.1-8B via Groq and return response.
        Prepends system prompt and passes full conversation history.
        """
        client = self._get_client()

        full_messages = [
            {"role": "system", "content": self.system_prompt}
        ] + messages

        try:
            response = client.chat.completions.create(
                model=self.model_id,
                messages=full_messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            content = response.choices[0].message.content or ""
            input_tokens = response.usage.prompt_tokens if response.usage else 0
            output_tokens = response.usage.completion_tokens if response.usage else 0

            return {
                "content": content.strip(),
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
            }

        except Exception as e:
            error_msg = str(e)
            if "401" in error_msg or "invalid_api_key" in error_msg.lower():
                return {
                    "content": "Error: Invalid Groq API key. Please check GROQ_API_KEY in .env",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            elif "rate_limit" in error_msg.lower() or "429" in error_msg:
                return {
                    "content": "Groq rate limit reached. Please wait a moment and try again.",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            else:
                return {
                    "content": f"Error: {error_msg[:200]}",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
