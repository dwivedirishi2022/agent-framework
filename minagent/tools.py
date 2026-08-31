from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, get_args, get_origin


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    schema: dict[str, Any]

    def run(self, arguments: dict[str, Any]) -> Any:
        return self.func(**arguments)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool_: Tool) -> None:
        if tool_.name in self._tools:
            raise ValueError(f"Tool already registered: {tool_.name}")
        self._tools[tool_.name] = tool_

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.schema,
                },
            }
            for t in self._tools.values()
        ]

    def __len__(self) -> int:
        return len(self._tools)


def _json_type(annotation: Any) -> str:
    origin = get_origin(annotation)
    if origin in (list, tuple):
        return "array"
    if origin is dict:
        return "object"
    if annotation in (int, float):
        return "number"
    if annotation is bool:
        return "boolean"
    return "string"


def tool(description: str | None = None):
    """Decorator that turns a typed Python function into an agent tool."""

    def decorator(func: Callable[..., Any]) -> Tool:
        sig = inspect.signature(func)
        properties: dict[str, Any] = {}
        required: list[str] = []

        for name, param in sig.parameters.items():
            properties[name] = {"type": _json_type(param.annotation)}
            if param.default is inspect.Parameter.empty:
                required.append(name)

        schema = {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }
        return Tool(
            name=func.__name__,
            description=description or (inspect.getdoc(func) or func.__name__),
            func=func,
            schema=schema,
        )

    return decorator
