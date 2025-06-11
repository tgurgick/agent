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
2. Install dependencies:
```bash
pip install -r requirements.txt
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
Supports all OpenAI chat completion models, including GPT-4 and GPT-3.5 series.

### Anthropic
Supports all Claude models, including the latest Claude 3+ series.

### AWS Bedrock
Supports all available Bedrock models, including:
- Anthropic Claude models
- Amazon Titan models
- Mistral models
- Cohere models
- Llama models

## Advanced Features

### Model Control Protocol (MCP)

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
       model_name="your_model",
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
   
   # Broadcast
   await agent1.broadcast(
       {"announcement": "Important update!"}
   )
   ```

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
       function=my_async_function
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

## Extending the Framework

To add support for a new model:

1. Create a new class that inherits from `BaseAgent`
2. Implement the required methods:
   - `generate_response()`
   - `stream_response()`
3. Add any model-specific configuration and handling

## License

MIT 