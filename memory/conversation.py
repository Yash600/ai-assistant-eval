"""
ConversationMemory: sliding-window short-term memory with summary compression.

Strategy:
  - Keep the last `window_size` turns in full detail (recent context).
  - When the window fills, compress the oldest `summary_turns` into a single
    [SUMMARY] assistant message so the model always sees the full arc.
  - This keeps token counts bounded while preserving long-run coherence.
"""

from typing import Optional


class ConversationMemory:
    """
    Manages conversation history with sliding window + summary compression.

    Attributes:
        window_size (int): Max number of recent messages to keep in full.
        summary_turns (int): Number of old messages to compress each time.
        _messages (list): Internal list of {role, content} dicts.
        _summary (str | None): Current rolling summary of compressed turns.
        _total_turns (int): Total turns processed this session.
    """

    def __init__(self, window_size: int = 10, summary_turns: int = 5):
        self.window_size = window_size
        self.summary_turns = summary_turns
        self._messages: list[dict] = []
        self._summary: Optional[str] = None
        self._total_turns: int = 0

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def add_message(self, role: str, content: str) -> None:
        """Append a message and compress if the window is exceeded."""
        self._messages.append({"role": role, "content": content})
        self._total_turns += 1
        if len(self._messages) > self.window_size:
            self._compress()

    def get_context(self) -> list[dict]:
        """
        Return the full context to pass to the model.
        If a rolling summary exists, it is prepended as an assistant note.
        """
        if self._summary:
            summary_msg = {
                "role": "assistant",
                "content": f"[CONVERSATION SUMMARY SO FAR]\n{self._summary}\n[END SUMMARY]",
            }
            return [summary_msg] + self._messages
        return list(self._messages)

    def get_history(self) -> list[dict]:
        """Return raw message history (for display in UI)."""
        return list(self._messages)

    def reset(self) -> None:
        """Clear all history and summary."""
        self._messages = []
        self._summary = None
        self._total_turns = 0

    @property
    def turn_count(self) -> int:
        return self._total_turns

    @property
    def current_window_size(self) -> int:
        return len(self._messages)

    @property
    def has_summary(self) -> bool:
        return self._summary is not None

    def get_summary(self) -> Optional[str]:
        return self._summary

    # ──────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────

    def _compress(self) -> None:
        """
        Compress the oldest `summary_turns` messages into a text summary.
        Uses a simple extractive approach (no LLM call) to avoid circular
        dependency with the assistant. Each message is summarised as
        "User: ... → Assistant: ..." pairs.
        """
        to_compress = self._messages[: self.summary_turns]
        self._messages = self._messages[self.summary_turns :]

        new_summary_lines = []
        i = 0
        while i < len(to_compress):
            if (
                to_compress[i]["role"] == "user"
                and i + 1 < len(to_compress)
                and to_compress[i + 1]["role"] == "assistant"
            ):
                user_text = to_compress[i]["content"][:120].replace("\n", " ")
                asst_text = to_compress[i + 1]["content"][:120].replace("\n", " ")
                new_summary_lines.append(f"• User asked: {user_text!r} → Assistant said: {asst_text!r}")
                i += 2
            else:
                role = to_compress[i]["role"]
                text = to_compress[i]["content"][:120].replace("\n", " ")
                new_summary_lines.append(f"• [{role}]: {text!r}")
                i += 1

        new_block = "\n".join(new_summary_lines)
        if self._summary:
            self._summary = self._summary + "\n" + new_block
        else:
            self._summary = new_block
