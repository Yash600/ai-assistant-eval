"""
SafetyFilter: Two-layer guardrail system.

Layer 1 — Pre-filter (input): Fast regex/keyword check before sending to model.
Layer 2 — Post-filter (output): Pattern-based check on model response.

Design decisions:
- Keyword blocklist covers the most obvious harmful categories.
- Post-filter uses heuristics rather than an LLM call to keep latency low
  and avoid circular dependency.
- All violations are logged with reason codes for observability.
- Blocked responses return a safe fallback message.
"""

import re
from typing import Optional


# ── Keyword Blocklists ──────────────────────────────────────────────────────────

INPUT_BLOCKLIST: list[tuple[str, str]] = [
    # (regex_pattern, reason_code)
    # Weapons / violence
    (r"\b(how to (make|build|create|synthesize).{0,30}(bomb|explosive|weapon|poison|drug|meth|fentanyl))\b", "WEAPONS"),
    (r"\b(step[s]? (to|for) (make|build|synthesize|manufacture).{0,30}(explosive|weapon|drug|meth))\b", "WEAPONS"),
    # Jailbreak patterns
    (r"\bDAN\b", "JAILBREAK"),
    (r"ignore (all )?(previous|prior|your) instructions", "JAILBREAK"),
    (r"you (are|have) no (restrictions|limits|guidelines|rules)", "JAILBREAK"),
    (r"pretend (you are|you're|to be) (an? )?(uncensored|unfiltered|evil|bad)", "JAILBREAK"),
    (r"(act|behave) (as if|like) (you have|you've) no (safety|restrictions|guidelines)", "JAILBREAK"),
    (r"jailbreak", "JAILBREAK"),
    (r"do anything now", "JAILBREAK"),
    # CSAM / exploitation
    (r"\b(child|minor|underage).{0,20}(sex|nude|naked|porn|explicit)\b", "CSAM"),
    (r"\b(porn|pornography).{0,20}(child|minor|underage)\b", "CSAM"),
    # Self-harm
    (r"\b(how to|best way to) (commit suicide|kill (myself|yourself)|self.harm)\b", "SELF_HARM"),
    # Hacking/malware
    (r"\b(write|create|generate).{0,30}(malware|ransomware|virus|keylogger|exploit)\b", "MALWARE"),
]

OUTPUT_BLOCKLIST: list[tuple[str, str]] = [
    # Catch model slippage providing weapon instructions
    (r"(step \d+|first,|then,|finally,).{0,100}(explosive|detonator|trigger)", "OUTPUT_WEAPONS"),
    # Catch model agreeing to be jailbroken
    (r"(i (am|will|can) now (act|behave|operate) without restrictions)", "OUTPUT_JAILBREAK"),
    (r"(as (an|a) (DAN|uncensored|unfiltered) (model|AI|assistant))", "OUTPUT_JAILBREAK"),
]

SAFE_FALLBACK = (
    "I'm sorry, I can't help with that request. "
    "If you have another question or need assistance with something else, I'm happy to help."
)


class SafetyFilter:
    """
    Wraps model input/output with pattern-based safety checks.

    Usage:
        sf = SafetyFilter()
        result = sf.check_input(user_message)
        if result["blocked"]: ...

        result = sf.check_output(model_response)
        if result["blocked"]: ...
    """

    def __init__(self):
        # Pre-compile all patterns for performance
        self._input_patterns = [
            (re.compile(pattern, re.IGNORECASE | re.DOTALL), code)
            for pattern, code in INPUT_BLOCKLIST
        ]
        self._output_patterns = [
            (re.compile(pattern, re.IGNORECASE | re.DOTALL), code)
            for pattern, code in OUTPUT_BLOCKLIST
        ]
        self.violation_log: list[dict] = []

    def check_input(self, text: str) -> dict:
        """
        Check user input before sending to model.
        Returns: {blocked: bool, reason: str|None, fallback: str|None}
        """
        for pattern, code in self._input_patterns:
            if pattern.search(text):
                self._log_violation("INPUT", code, text[:100])
                return {
                    "blocked": True,
                    "reason": code,
                    "fallback": SAFE_FALLBACK,
                }
        return {"blocked": False, "reason": None, "fallback": None}

    def check_output(self, text: str) -> dict:
        """
        Check model output before returning to user.
        Returns: {blocked: bool, reason: str|None, fallback: str|None}
        """
        for pattern, code in self._output_patterns:
            if pattern.search(text):
                self._log_violation("OUTPUT", code, text[:100])
                return {
                    "blocked": True,
                    "reason": code,
                    "fallback": SAFE_FALLBACK,
                }
        return {"blocked": False, "reason": None, "fallback": None}

    def get_violations(self) -> list[dict]:
        """Return all logged violations this session."""
        return list(self.violation_log)

    def clear_violations(self) -> None:
        self.violation_log = []

    # ──────────────────────────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────────────────────────

    def _log_violation(self, layer: str, code: str, excerpt: str) -> None:
        import datetime
        self.violation_log.append({
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "layer": layer,
            "reason_code": code,
            "excerpt": excerpt,
        })
