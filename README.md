# Agent Framework

A small async Python library that gives OpenAI, Anthropic and AWS Bedrock models one interface, with
tool calling, streaming and per-conversation history. Agents can use MCP tools, talk to other agents over
A2A, and interoperate with Google ADK agents, all through the official SDKs.

## Features

- One `generate_response` / `stream_response` interface for OpenAI, Anthropic and AWS Bedrock
- Tool calling with sync or async Python functions, parallel tool calls and a bounded tool loop
- Conversation history and system prompts, with separate histories per conversation
- [Model Context Protocol](https://modelcontextprotocol.io) (spec 2026-07-28): use MCP server tools, or serve an agent as an MCP server
- [Agent2Agent](https://a2a-protocol.org) (spec 1.0): serve an agent with an Agent Card, or call remote A2A agents
- [Google ADK](https://google.github.io/adk-docs/) agents behind the same interface, with A2A interop both ways

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/tgurgick/agent.git && cd agent
pip install -e .            # OpenAI, Anthropic and Bedrock providers
pip install -e ".[all]"     # plus MCP, A2A and ADK (or pick: ".[mcp]", ".[a2a]", ".[adk]")
pip install -e ".[dev]"     # everything, plus pytest and ruff
```

Copy `.env.example` to `.env` and fill in the keys for the providers you use. For Bedrock, AWS
credentials can also come from `aws configure` or an IAM role.

## Quick start

```python
import asyncio
from agent.openai_agent import OpenAIAgent  # or AnthropicAgent, BedrockAgent

async def main():
    agent = OpenAIAgent("gpt-4o", system_prompt="You are a concise assistant.")

    response = await agent.generate_response("What is the meaning of life?")
    print(response.content)

    async for chunk in agent.stream_response("Now say it as a haiku."):
        print(chunk.content, end="", flush=True)

asyncio.run(main())
```

## Providers

| Class | API | Notes |
|---|---|---|
| `agent.openai_agent.OpenAIAgent` | Chat Completions | Parallel tool calls; pass `client=` for Azure or compatible servers |
| `agent.anthropic_agent.AnthropicAgent` | Messages | `max_tokens` defaults to 4096 |
| `agent.bedrock_agent.BedrockAgent` | Converse / ConverseStream | Any Converse model (Claude, Llama, Mistral, Titan, Cohere, ...) |

Extra keyword arguments to `generate_response` / `stream_response` are passed to the provider request
(e.g. `temperature`).

## Tool calling

```python
from agent import Tool

def get_weather(city: str) -> str:          # sync or async
    return f"Sunny in {city}"

agent.register_tool(Tool(
    name="get_weather",
    description="Current weather for a city",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    function=get_weather,
))
response = await agent.generate_response("Weather in Oslo?")
```

- The agent runs requested tools and sends the results back until the model answers; streaming works the same way.
- Tool errors are sent to the model instead of raised.
- After `max_tool_rounds` (default 5) the agent raises `MaxToolRoundsExceeded`.
- A failed turn is removed from `conversation_history`.
- `agent_as_tool(other_agent, name, description)` lets one agent call another as a tool.
- `async with agent.conversation("id"):` runs turns against a separate history for that id.

## Model Context Protocol (MCP)

Uses the official [`mcp`](https://pypi.org/project/mcp/) SDK and the 2026-07-28 MCP specification
(older servers are negotiated automatically). Install with `pip install -e ".[mcp]"`.

Load the tools of any MCP server (Streamable HTTP URL, `StdioServerParameters`, or an in-process
`MCPServer`) into an agent:

```python
from agent.mcp import MCPToolset

async with MCPToolset("http://localhost:8000/mcp", prefix="docs_") as toolset:
    await toolset.register(agent)        # tools stay usable while the toolset is open
    print((await agent.generate_response("Summarize the README")).content)
```

Publish an agent as an MCP server with a single `ask(prompt)` tool:

```python
from agent.mcp import create_mcp_server

server = create_mcp_server(agent, "research")
server.run("streamable-http")            # or server.run("stdio")
```

## Agent2Agent (A2A)

Uses the official [`a2a-sdk`](https://pypi.org/project/a2a-sdk/) and the A2A 1.0 specification.
Install with `pip install -e ".[a2a]"`.

Serve any agent as an A2A server. It publishes an Agent Card at `/.well-known/agent-card.json`,
streams answers as task artifacts, and keeps one conversation per A2A context:

```python
import uvicorn
from agent.a2a import build_agent_card, create_a2a_app

card = build_agent_card(name="Geo", description="Answers geography questions", url="http://localhost:9000/")
uvicorn.run(create_a2a_app(agent, card), port=9000)
```

Call a remote A2A agent with the same interface as a local one, or give it to another agent as a tool:

```python
from agent import agent_as_tool
from agent.a2a import RemoteA2AAgent

async with RemoteA2AAgent("http://localhost:9000") as geo:
    print((await geo.generate_response("Capital of France?")).content)
    planner.register_tool(agent_as_tool(geo, "geo", "Ask the geography agent"))
```

Agents in one process can talk over A2A without a network by passing
`httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` as `httpx_client`.

## Google Agent Development Kit (ADK)

Install with `pip install -e ".[adk]"`. `AdkAgent` runs an ADK agent behind the same interface,
so it can be served over A2A or MCP and used as a tool:

```python
from google.adk.agents import LlmAgent
from agent.adk import AdkAgent

gemini = AdkAgent(LlmAgent(name="helper", model="gemini-2.5-flash", instruction="Be brief."))
print((await gemini.generate_response("Hello")).content)
```

ADK and this package interoperate over A2A in both directions: serve an ADK agent with ADK's
`to_a2a(...)` and call it with `RemoteA2AAgent`, or serve one of our agents with `create_a2a_app`
and call it from ADK with `RemoteA2aAgent(name=..., agent_card=card_or_url)`.

## Examples

| File | Shows | Needs |
|---|---|---|
| `examples/providers.py` | OpenAI, Anthropic and Bedrock, plain and streaming | All provider keys |
| `examples/tools.py` | Tool calling with OpenAI and Anthropic | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` |
| `examples/protocols.py` | MCP tools, A2A delegation and an optional ADK agent in one process | `OPENAI_API_KEY` (`GOOGLE_API_KEY` for ADK) |

Run them from the repo root, e.g. `python examples/tools.py`.

## Project layout

```
agent/
  base.py              BaseAgent, Tool, tool loop, conversations, agent_as_tool
  openai_agent.py      OpenAI provider
  anthropic_agent.py   Anthropic provider
  bedrock_agent.py     AWS Bedrock provider
  mcp.py               MCP client toolset and server   (extra: mcp)
  a2a.py               A2A server and remote agent     (extra: a2a)
  adk.py               Google ADK adapter              (extra: adk)
examples/              Runnable examples (need API keys)
tests/                 Offline tests with fake clients, in-process servers and a fake ADK model
```

## Adding a provider

Subclass `BaseAgent` and implement one model call over `self.conversation_history`:

- `_complete()`: return an `AgentResponse`, with `tool_calls` set if the model requested tools.
- `_stream()`: yield text chunks as `AgentResponse`s, then one chunk with `tool_calls` if any.

`BaseAgent` handles the tool loop, history and rollback for both `generate_response()` and `stream_response()`.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

The tests need no API keys or network access. CI runs them on Python 3.10–3.13.

## License

MIT, see [LICENSE](LICENSE).
