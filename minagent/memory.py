from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConversationMemory:
    """Small in-process message store with compaction support."""

    max_messages: int = 20
    messages: list[dict[str, Any]] = field(default_factory=list)

    def add(self, message: dict[str, Any]) -> None:
        self.messages.append(message)

    def compact(self) -> None:
        if len(self.messages) <= self.max_messages:
            return
        # Keep the initial system instruction plus the most recent context.
        system = [m for m in self.messages if m.get("role") == "system"][:1]
        tail = [m for m in self.messages if m.get("role") != "system"][-(self.max_messages - len(system)) :]
        self.messages = system + tail
