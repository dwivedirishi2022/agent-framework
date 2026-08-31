from __future__ import annotations

from datetime import datetime, timezone

from dotenv import load_dotenv

from minagent import Agent, AgentConfig, tool

load_dotenv()


@tool("Return the current UTC timestamp.")
def current_time() -> str:
    return datetime.now(timezone.utc).isoformat()


@tool("Calculate an arithmetic expression containing only basic numeric operators.")
def calculate(expression: str) -> str:
    allowed = set("0123456789.+-*/() %")
    if any(ch not in allowed for ch in expression):
        raise ValueError("Expression contains unsupported characters")
    return str(eval(expression, {"__builtins__": {}}, {}))


def log_event(event: dict) -> None:
    if event["type"] == "tool_result":
        print(f"[tool] {event['tool']} -> {event['payload']}")


def main() -> None:
    agent = Agent(
        AgentConfig(
            name="research-assistant",
            instructions=(
                "You are a concise research assistant. Use tools when useful. "
                "Never invent tool results. If a tool fails, explain the failure."
            ),
        ),
        tools=[current_time, calculate],
        on_event=log_event,
    )

    print("Minimal Agent Framework. Type 'exit' to quit.")
    while True:
        user_input = input("you> ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        print("agent>", agent.run(user_input))


if __name__ == "__main__":
    main()
