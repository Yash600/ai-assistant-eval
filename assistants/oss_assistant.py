"""
OSSAssistant: Personal assistant powered by Mistral-7B-Instruct-v0.3
via Hugging Face Inference API.

OSS vs Frontier comparison:
  OSS      → mistralai/Mistral-7B-Instruct-v0.3  (HF hosted, open-source)
  Frontier → gpt-4.1-mini                         (OpenAI infrastructure, private)
"""

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

from assistants.base import BaseAssistant


class OSSAssistant(BaseAssistant):
    """
    Open-source assistant using Mistral-7B-Instruct-v0.3 via HF Inference API.

    Mistral 7B is Mistral AI's open-source model, freely hosted on Hugging Face.
    Uses HuggingFace InferenceClient for serverless inference.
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
        model_id = model_id or os.getenv("OSS_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.3")
        super().__init__(
            model_id=model_id,
            name="OSS-Phi3",
            window_size=window_size,
            summary_turns=summary_turns,
            enable_guardrails=enable_guardrails,
        )
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None  # lazy init

    def _get_client(self):
        """Lazy-initialize the HF InferenceClient."""
        if self._client is None:
            try:
                from huggingface_hub import InferenceClient
                hf_token = os.getenv("HF_TOKEN")
                if not hf_token:
                    raise ValueError(
                        "HF_TOKEN not set. Get your token at huggingface.co/settings/tokens and add it to .env"
                    )
                self._client = InferenceClient(
                    model=self.model_id,
                    token=hf_token,
                )
            except ImportError:
                raise ImportError("Run: pip install huggingface_hub")
        return self._client

    def _generate(self, messages: list) -> dict:
        """
        Send messages to Mistral-7B via HF Inference API and return response.
        Prepends system prompt and passes full conversation history.
        """
        client = self._get_client()

        full_messages = [
            {"role": "system", "content": self.system_prompt}
        ] + messages

        try:
            response = client.chat.completions.create(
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
            if "401" in error_msg or "unauthorized" in error_msg.lower():
                return {
                    "content": "Error: Invalid HF_TOKEN. Please check your token at huggingface.co/settings/tokens",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            elif "rate_limit" in error_msg.lower() or "429" in error_msg:
                return {
                    "content": "HF rate limit reached. Please wait a moment and try again.",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            elif "not supported" in error_msg.lower() or "404" in error_msg:
                return {
                    "content": "Model not available on HF serverless. Try upgrading HF plan or check model availability.",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            else:
                return {
                    "content": f"Error: {error_msg[:200]}",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
