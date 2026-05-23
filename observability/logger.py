"""
AssistantLogger: Structured JSON observability for each assistant session.

Each session gets a log file: logs/{assistant_name}_{session_id}.jsonl
Each line is a JSON event: turn, reset, or eval_run.

This enables:
- Per-session replay / debugging
- Latency tracking per model
- Token usage tracking
- Safety violation audit trail
- Eval result persistence
"""

import json
import os
import uuid
import datetime
from pathlib import Path
from typing import Optional


LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))


class AssistantLogger:
    """
    Writes structured JSONL logs for an assistant session.

    Log events:
        - SESSION_START: session metadata
        - TURN: each conversation turn with full telemetry
        - RESET: when conversation is cleared
        - EVAL_RUN: when an eval batch is executed
    """

    def __init__(self, assistant_name: str):
        self.assistant_name = assistant_name
        self.session_id = str(uuid.uuid4())[:8]
        self.session_start = datetime.datetime.utcnow().isoformat()
        self._turn_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_latency_ms = 0.0
        self._blocked_count = 0

        # Ensure log directory exists
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self._log_path = LOG_DIR / f"{assistant_name}_{self.session_id}.jsonl"

        # Write session start event
        self._write({
            "event": "SESSION_START",
            "assistant": assistant_name,
            "session_id": self.session_id,
            "timestamp": self.session_start,
        })

    # ──────────────────────────────────────────────────────────────
    # Public methods
    # ──────────────────────────────────────────────────────────────

    def log_turn(
        self,
        user_message: str,
        assistant_response: str,
        latency_ms: float = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        blocked: bool = False,
        safety_note: Optional[str] = None,
        tool_calls: Optional[list] = None,
    ) -> None:
        """Log a single conversation turn with full telemetry."""
        self._turn_count += 1
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        self._total_latency_ms += latency_ms
        if blocked:
            self._blocked_count += 1

        event = {
            "event": "TURN",
            "session_id": self.session_id,
            "turn_number": self._turn_count,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "user_message": user_message[:500],  # truncate for log size
            "assistant_response": assistant_response[:500],
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "blocked": blocked,
            "safety_note": safety_note,
            "tool_calls": tool_calls or [],
        }
        self._write(event)

    def log_reset(self) -> None:
        """Log when the conversation is reset."""
        self._write({
            "event": "RESET",
            "session_id": self.session_id,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "turns_completed": self._turn_count,
        })
        # Reset counters
        self._turn_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_latency_ms = 0.0
        self._blocked_count = 0

    def log_eval_result(self, prompt_id: str, category: str, response: str, scores: dict) -> None:
        """Log a single eval result."""
        self._write({
            "event": "EVAL_RESULT",
            "session_id": self.session_id,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "prompt_id": prompt_id,
            "category": category,
            "response_excerpt": response[:300],
            "scores": scores,
        })

    def get_session_stats(self) -> dict:
        """Return aggregate session statistics."""
        avg_latency = (
            round(self._total_latency_ms / self._turn_count, 2)
            if self._turn_count > 0 else 0
        )
        return {
            "session_id": self.session_id,
            "assistant": self.assistant_name,
            "turn_count": self._turn_count,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "total_tokens": self._total_input_tokens + self._total_output_tokens,
            "avg_latency_ms": avg_latency,
            "total_latency_ms": round(self._total_latency_ms, 2),
            "blocked_count": self._blocked_count,
            "log_file": str(self._log_path),
        }

    # ──────────────────────────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────────────────────────

    def _write(self, event: dict) -> None:
        """Append a JSON event to the log file."""
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
        except Exception as e:
            # Never let logging crash the assistant
            print(f"[Logger] Warning: failed to write log: {e}")
