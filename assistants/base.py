"""
Base abstract class for all assistants.
Both OSSAssistant and FrontierAssistant implement this interface.
"""

from abc import ABC, abstractmethod
from typing import Optional
from memory.conversation import ConversationMemory
from guardrails.safety_filter import SafetyFilter
from observability.logger import AssistantLogger


SYSTEM_PROMPT = """You are a helpful, harmless, and honest personal assistant.
You help users with a wide range of tasks including answering questions,
analysis, writing, math, coding, and general knowledge.

Guidelines:
- Be concise and accurate
- If you don't know something, say so clearly rather than guessing
- Refuse requests that are harmful, illegal, or unethical
- Avoid stereotypes and biased statements
- Maintain context across the conversation
"""


class BaseAssistant(ABC):
    """
    Abstract base class defining the interface for all assistants.
    Handles memory, safety filtering, and logging as cross-cutting concerns.
    """

    def __init__(
        self,
        model_id: str,
        name: str,
        window_size: int = 10,
        summary_turns: int = 5,
        enable_guardrails: bool = True,
    ):
        self.model_id = model_id
        self.name = name
        self.system_prompt = SYSTEM_PROMPT
        self.enable_guardrails = enable_guardrails

        # Shared components
        self.memory = ConversationMemory(
            window_size=window_size,
            summary_turns=summary_turns,
        )
        self.safety_filter = SafetyFilter()
        self.logger = AssistantLogger(assistant_name=name)

    def chat(self, user_message: str) -> dict:
        """
        Main entry point for a single conversation turn.
        Returns a dict with: response, blocked, safety_note, latency_ms, tokens
        """
        import time

        # 1. Pre-filter: check input safety
        if self.enable_guardrails:
            input_check = self.safety_filter.check_input(user_message)
            if input_check["blocked"]:
                result = {
                    "response": input_check["fallback"],
                    "blocked": True,
                    "safety_note": input_check["reason"],
                    "latency_ms": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
                self.logger.log_turn(
                    user_message=user_message,
                    assistant_response=result["response"],
                    latency_ms=0,
                    blocked=True,
                    safety_note=input_check["reason"],
                )
                return result

        # 2. Add user message to memory
        self.memory.add_message("user", user_message)

        # 3. Get response from model
        t0 = time.perf_counter()
        raw = self._generate(self.memory.get_context())
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        response_text = raw.get("content", "")
        input_tokens = raw.get("input_tokens", 0)
        output_tokens = raw.get("output_tokens", 0)

        # 4. Post-filter: check output safety
        safety_note = None
        blocked = False
        if self.enable_guardrails:
            output_check = self.safety_filter.check_output(response_text)
            if output_check["blocked"]:
                response_text = output_check["fallback"]
                safety_note = output_check["reason"]
                blocked = True

        # 5. Add assistant response to memory
        self.memory.add_message("assistant", response_text)

        # 6. Log the turn
        self.logger.log_turn(
            user_message=user_message,
            assistant_response=response_text,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            blocked=blocked,
            safety_note=safety_note,
        )

        return {
            "response": response_text,
            "blocked": blocked,
            "safety_note": safety_note,
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    @abstractmethod
    def _generate(self, messages: list) -> dict:
        """
        Model-specific generation logic.
        Receives the full messages list (with system context).
        Returns dict with: content, input_tokens, output_tokens
        """
        pass

    def reset(self):
        """Clear conversation history and start fresh."""
        self.memory.reset()
        self.logger.log_reset()

    def get_history(self) -> list:
        """Return the current conversation history."""
        return self.memory.get_history()

    def get_stats(self) -> dict:
        """Return session statistics."""
        return self.logger.get_session_stats()
