from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable

from openai import OpenAI

from .memory import ConversationMemory
from .tools import Tool, ToolRegistry


@dataclass
class AgentConfig:
    name: str
    instructions: str
    model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    max_steps: int = 8
    temperature: float = 0.2
    memory_limit: int = 20


class Agent:
    """Minimal reusable tool-using agent loop built directly on the OpenAI SDK."""

    def __init__(
        self,
        config: AgentConfig,
        tools: list[Tool] | None = None,
        client: OpenAI | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.client = client or OpenAI()
        self.registry = ToolRegistry()
        for t in tools or []:
            self.registry.register(t)
        self.memory = ConversationMemory(max_messages=config.memory_limit)
        self.memory.add({"role": "system", "content": config.instructions})
        self.on_event = on_event or (lambda event: None)

    def run(self, user_input: str) -> str:
        self.memory.add({"role": "user", "content": user_input})

        for step in range(1, self.config.max_steps + 1):
            self.memory.compact()
            self.on_event({"type": "llm_start", "step": step})

            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=self.memory.messages,
                tools=self.registry.openai_schemas() or None,
                tool_choice="auto" if len(self.registry) else None,
                temperature=self.config.temperature,
            )
            msg = response.choices[0].message

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content,
            }
            if msg.tool_calls:
                assistant_message["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
            self.memory.add(assistant_message)

            if not msg.tool_calls:
                answer = msg.content or ""
                self.on_event({"type": "final", "step": step, "content": answer})
                return answer

            for call in msg.tool_calls:
                tool_ = self.registry.get(call.function.name)
                try:
                    args = json.loads(call.function.arguments or "{}")
                    result = tool_.run(args)
                    payload = {"ok": True, "result": result}
                except Exception as exc:
                    payload = {"ok": False, "error": str(exc)}

                self.on_event(
                    {
                        "type": "tool_result",
                        "step": step,
                        "tool": call.function.name,
                        "payload": payload,
                    }
                )
                self.memory.add(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(payload, default=str),
                    }
                )

        raise RuntimeError(
            f"Agent exceeded max_steps={self.config.max_steps}. "
            "Loop terminated to avoid runaway execution."
        )
