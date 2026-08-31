# Minimal Agent Framework

A deliberately small agent framework built from scratch on top of the OpenAI SDK. It does **not** use LangChain, LangGraph, AutoGen, CrewAI, or another agent/orchestration framework.

## Why this design

The goal is to show the smallest set of primitives I believe a modern agent needs while keeping the control loop visible and understandable.

### Five capabilities

1. **Reusable agent abstraction** — another developer can instantiate `Agent` with instructions and tools.
2. **Typed tool calling** — Python functions are converted into JSON tool schemas with a decorator.
3. **Bounded agent loop** — the LLM can call tools repeatedly, but `max_steps` prevents runaway loops.
4. **Conversation memory + compaction** — recent state is retained while the context window is bounded.
5. **Event hooks / observability** — callers can inspect LLM/tool activity without coupling logging to the core.

These capabilities intentionally emphasize current agent-engineering concerns: explicit control loops, constrained tool execution, context management, and observability.

## Architecture

```text
User
  |
  v
Agent.run()
  |
  +--> ConversationMemory
  |
  +--> OpenAI Chat Completions
          |
          +--> final answer ----------------------+
          |                                      |
          +--> tool call -> ToolRegistry -> tool |
                                |                |
                                +-> result -------+
                                   back to LLM
```

The framework owns the loop. The LLM decides whether to answer or request a tool; the framework validates the tool name, executes the function, feeds the result back to the model, and stops when a final answer is produced or `max_steps` is reached.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`.

## Run the example

```bash
python examples/research_assistant.py
```

Example prompts:

```text
What time is it in UTC?
Calculate (1234 * 17) / 2.
What is the current UTC time and what is 15% of 820?
```

## Define another agent

```python
from minagent import Agent, AgentConfig, tool

@tool("Look up an order by id")
def get_order(order_id: str) -> dict:
    return {"order_id": order_id, "status": "shipped"}

agent = Agent(
    AgentConfig(
        name="support-agent",
        instructions="Help customers with order questions. Use tools for factual order data.",
    ),
    tools=[get_order],
)

print(agent.run("Where is order A-123?"))
```

## Design choices

### Why direct SDK usage?
The assignment asks for a framework from scratch. Using the OpenAI SDK gives access to the model and native tool-calling while leaving orchestration, memory, retries, tool dispatch, and loop control in this repository.

### Why bounded loops?
Modern agents often fail operationally because they can repeat the same reasoning/tool pattern. A hard step budget is a simple but effective first safety primitive.

### Why simple memory compaction?
Long-lived agents eventually hit context-window and cost limits. This PoC keeps one system message and a recent-message tail. A production version could replace this with semantic memory or LLM-generated summaries.

### Why event hooks?
Agent systems need visibility into tool calls and loop behavior. The event callback gives tracing systems a stable integration point without requiring an observability framework.

### Why return tool failures to the LLM?
Tool failures are part of normal agent execution. Returning structured `{ok, error}` data lets the model recover or explain the problem instead of crashing the whole run.

## Development approach

I built the solution from the execution loop outward:

1. Defined the smallest reusable `Agent` interface.
2. Added typed tool registration and native function-calling schemas.
3. Added iterative tool execution with a bounded step budget.
4. Added memory compaction to keep context growth controlled.
5. Added event callbacks so behavior can be inspected during validation.
6. Added a CLI example and exercised direct-answer, single-tool, multi-tool, and tool-failure paths.
