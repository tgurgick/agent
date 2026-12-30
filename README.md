# Agent Framework

A flexible and extensible framework for working with various language models. Currently supports OpenAI, Anthropic, and AWS Bedrock models.

## Features

- Unified interface for different language models
- Support for conversation history
- Streaming responses
- Async/await support
- Easy to extend for new models
- Model Control Protocol (MCP) for standardized model communication
- Agent-to-Agent (A2A) communication capabilities

## Installation

1. Clone the repository
2. Install the package (Python 3.10+):
```bash
pip install -e .            # or: pip install -e ".[dev]" for tests and linting
```

3. Create a `.env` file with your API keys:
```
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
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

### Model Control Protocol (MCP)

Note: this is the framework's own message format and is unrelated to Anthropic's Model Context Protocol.

MCP provides a standardized way for models to communicate with each other and with external systems. It defines several message types:

1. **Request Messages** (`MCPRequest`):
   - Used to send prompts or tasks to models
   - Includes request ID for tracking
   - Supports session management
   ```python
   request = MCPRequest(
       content={"prompt": "Your prompt here"},
       model_id="target_model",
       session_id="optional_session_id"
   )
   ```

2. **Response Messages** (`MCPResponse`):
   - Contains model responses
   - Links back to original request
   - Includes metadata about the response
   ```python
   response = MCPResponse(
       content={"response": "Model's answer"},
       request_id="original_request_id",
       model_id="responding_model"
   )
   ```

3. **Control Messages** (`MCPControl`):
   - Manages model behavior
   - Supports operations: START, STOP, PAUSE, RESUME, RESET
   ```python
   control = MCPControl(
       control_type=MCPControlType.PAUSE,
       content={"reason": "System maintenance"}
   )
   ```

4. **Error Messages** (`MCPError`):
   - Handles error reporting
   - Includes error codes and messages
   - Links to original request if applicable

### Agent-to-Agent (A2A) Communication

A2A enables direct communication between agents through a channel-based system:

1. **Communication Channel** (`A2AChannel`):
   - Manages agent registration
   - Handles message routing
   - Supports broadcast messaging
   ```python
   channel = A2AChannel("main_channel")
   ```

2. **A2A-Enabled Agents** (`A2AAgent`):
   - Extends base agents with communication capabilities
   - Handles incoming messages
   - Supports direct and broadcast messaging
   ```python
   agent = A2AAgent(
       agent_id="agent1",
       agent=OpenAIAgent("gpt-4o"),  # any BaseAgent
       channel=channel
   )
   ```

3. **Message Types** (`A2AMessage`):
   - Structured message format
   - Supports MCP message embedding
   - Includes metadata and routing information

4. **Communication Patterns**:
   - Direct messaging between agents
   - Broadcast to all agents
   - MCP message handling
   ```python
   # Direct message
   await agent1.send_to_agent(
       "agent2",
       {"message": "Hello!"}
   )
   
   # Broadcast (not delivered back to the sender)
   await agent1.broadcast(
       {"announcement": "Important update!"}
   )

   # Ask another agent and wait for its answer
   response = await agent1.request("agent2", "What is the capital of France?", timeout=60)
   ```
   Plain messages land in the receiver's `inbox`. `MCPControl` messages pause/resume/stop/start
   an agent (requests are answered with an `MCPError` while paused or stopped) or reset its history.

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