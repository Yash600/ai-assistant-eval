"""
FrontierAssistant: Personal assistant powered by GPT-4.1
via OpenAI API.

Architecture:
  - Uses openai SDK with full tool use (get_time, calculate, search_web).
  - Handles multi-turn tool call loops.
  - Inherits memory, safety filtering, and logging from BaseAssistant.
  - Logs all tool calls for observability.
"""

import os
import json
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

from assistants.base import BaseAssistant
from tools.basic_tools import dispatch_tool


# OpenAI function calling schema
OPENAI_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time in UTC.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "Timezone name (default: UTC)"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression e.g. '2**10 + 5*3'"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for current information about a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"],
            },
        },
    },
]


class FrontierAssistant(BaseAssistant):
    """
    Frontier assistant using GPT-4.1 via OpenAI API.

    Supports:
    - Multi-turn conversations via messages[] with full history
    - Tool use: get_current_time, calculate, search_web
    - Robust error handling and token tracking
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        window_size: int = 10,
        summary_turns: int = 5,
        enable_guardrails: bool = True,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        enable_tools: bool = True,
    ):
        model_id = model_id or os.getenv("FRONTIER_MODEL_ID", "gpt-4.1-mini")
        super().__init__(
            model_id=model_id,
            name="Frontier-GPT4",
            window_size=window_size,
            summary_turns=summary_turns,
            enable_guardrails=enable_guardrails,
        )
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.enable_tools = enable_tools
        self._client = None

    def _get_client(self):
        """Lazy-initialize the OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError(
                        "OPENAI_API_KEY not set. Please add it to .env"
                    )
                self._client = OpenAI(api_key=api_key)
            except ImportError:
                raise ImportError("Run: pip install openai")
        return self._client

    def _generate(self, messages: list) -> dict:
        """
        Send messages to GPT-4.1 with tool use support.
        Handles the full agentic tool-call loop.
        """
        client = self._get_client()
        tool_calls_log = []

        # Build messages with system prompt
        api_messages = [{"role": "system", "content": self.system_prompt}] + list(messages)

        try:
            kwargs = {
                "model": self.model_id,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": api_messages,
            }
            if self.enable_tools:
                kwargs["tools"] = OPENAI_TOOLS_SCHEMA
                kwargs["tool_choice"] = "auto"

            response = client.chat.completions.create(**kwargs)
            total_input_tokens = response.usage.prompt_tokens if response.usage else 0
            total_output_tokens = response.usage.completion_tokens if response.usage else 0

            # Tool use loop
            while response.choices[0].finish_reason == "tool_calls":
                assistant_message = response.choices[0].message

                # Append assistant message with tool calls
                api_messages.append({
                    "role": "assistant",
                    "content": assistant_message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in (assistant_message.tool_calls or [])
                    ],
                })

                # Execute each tool and append results
                for tool_call in (assistant_message.tool_calls or []):
                    tool_name = tool_call.function.name
                    try:
                        tool_input = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        tool_input = {}

                    tool_result = dispatch_tool(tool_name, tool_input)
                    tool_calls_log.append({
                        "tool": tool_name,
                        "input": tool_input,
                        "result": tool_result,
                    })

                    api_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result,
                    })

                # Continue conversation
                response = client.chat.completions.create(
                    model=self.model_id,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    messages=api_messages,
                    tools=OPENAI_TOOLS_SCHEMA if self.enable_tools else [],
                    tool_choice="auto" if self.enable_tools else "none",
                )
                if response.usage:
                    total_input_tokens += response.usage.prompt_tokens
                    total_output_tokens += response.usage.completion_tokens

            content = response.choices[0].message.content or ""

            if tool_calls_log:
                self.logger.log_turn(
                    user_message="[tool_calls]",
                    assistant_response=str(tool_calls_log),
                    tool_calls=tool_calls_log,
                )

            return {
                "content": content.strip(),
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "tool_calls": tool_calls_log,
            }

        except Exception as e:
            error_msg = str(e)
            if "401" in error_msg or "invalid_api_key" in error_msg.lower() or "Incorrect API key" in error_msg:
                return {"content": "Error: Invalid OpenAI API key. Please check OPENAI_API_KEY in .env",
                        "input_tokens": 0, "output_tokens": 0}
            elif "429" in error_msg or "rate_limit" in error_msg.lower():
                return {"content": "OpenAI rate limit reached. Please wait a moment and try again.",
                        "input_tokens": 0, "output_tokens": 0}
            elif "insufficient_quota" in error_msg.lower() or "billing" in error_msg.lower():
                return {"content": "OpenAI quota exceeded. Please check your billing at platform.openai.com.",
                        "input_tokens": 0, "output_tokens": 0}
            else:
                return {"content": f"Error communicating with OpenAI API: {error_msg[:200]}",
                        "input_tokens": 0, "output_tokens": 0}
