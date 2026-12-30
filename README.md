# Agent Framework

A flexible and extensible framework for working with various language models. Currently supports OpenAI, Anthropic, and AWS Bedrock models.

## Features

- Unified interface for different language models
- Support for conversation history
- Streaming responses
- Async/await support
- Easy to extend for new models
- Model Context Protocol (MCP) tools and servers via the official `mcp` SDK
- Agent2Agent (A2A) servers and clients via the official `a2a-sdk`
- Google Agent Development Kit (ADK) agents and A2A interop

## Installation

1. Clone the repository
2. Install the package (Python 3.10+):
```bash
pip install -e .            # core providers only
pip install -e ".[all]"     # plus MCP, A2A and ADK (or pick: ".[mcp]", ".[a2a]", ".[adk]")
pip install -e ".[dev]"     # everything plus tests and linting
```

3. Create a `.env` file with your API keys:
```
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
GOOGLE_API_KEY=your_gemini_api_key  # for ADK agents on Gemini
AWS_REGION=your_aws_region  # e.g., us-east-1
```

Note: For AWS Bedrock, you'll need to configure your AWS credentials using one of these methods:
- AWS CLI: `aws configure`
- Environment variables: `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`
- IAM role (if running on AWS)

## Usage

Here's a basic example of how to use the framework:

```python
import asyncio
from agent.bedrock_agent import BedrockAgent

async def main():
    # Initialize the agent
    agent = BedrockAgent(
        model_name="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name="us-east-1"
    )
    
    # Generate a response
    response = await agent.generate_response(
        "What is the meaning of life?"
    )
    print(response.content)
    
    # Stream a response
    async for chunk in agent.stream_response(
        "Write a story about a robot."
    ):
        print(chunk.content, end="", flush=True)

if __name__ == "__main__":
    asyncio.run(main())
```

## Supported Providers

### OpenAI
Supports OpenAI chat completion models, with tool calling (including parallel tool calls) and streaming.

### Anthropic
Supports Claude models via the Messages API, with tool calling and streaming. `max_tokens` defaults to 4096.

### AWS Bedrock
Uses the Bedrock Converse API, so tool calling and streaming work the same way for every Converse-capable model, including:
- Anthropic Claude models
- Amazon Titan models
- Mistral models
- Cohere models
- Llama models

## Advanced Features

### Model Context Protocol (MCP)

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

### Agent2Agent (A2A)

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

### Google Agent Development Kit (ADK)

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

### Tool Calling

The framework supports function calling capabilities:

1. **Tool Definition**:
   ```python
   tool = Tool(
       name="my_tool",
       description="Tool description",
       parameters={
           "type": "object",
           "properties": {
               "param1": {
                   "type": "string",
                   "description": "Parameter description"
               }
           },
           "required": ["param1"]
       },
       function=my_function  # sync or async
   )
   ```

2. **Tool Registration**:
   ```python
   agent.register_tool(tool)
   ```

3. **Automatic Tool Calling**:
   - Models can automatically use registered tools
   - Results are incorporated into responses
   - Supports both synchronous and streaming responses
   - Tool errors are returned to the model instead of raised
   - The loop stops after `max_tool_rounds` (default 5) and raises `MaxToolRoundsExceeded`
   - If a call fails, the turn is removed from `conversation_history`

## Extending the Framework

To add support for a new model:

1. Create a new class that inherits from `BaseAgent`
2. Implement one model call over `self.conversation_history`:
   - `_complete()`: return an `AgentResponse`, with `tool_calls` set if the model requested tools
   - `_stream()`: yield text chunks as `AgentResponse`s, then a chunk with `tool_calls` if any
3. `BaseAgent` runs the tool loop and manages history for both `generate_response()` and `stream_response()`

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT 