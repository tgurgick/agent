import asyncio
import os
import json
from dotenv import load_dotenv
from agent.openai_agent import OpenAIAgent
from agent.anthropic_agent import AnthropicAgent
from agent.bedrock_agent import BedrockAgent

# Load environment variables
load_dotenv()

async def main():
    # Initialize OpenAI agent
    openai_agent = OpenAIAgent(
        model_name="gpt-4-turbo-preview",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Initialize Anthropic agent
    anthropic_agent = AnthropicAgent(
        model_name="claude-3-opus-20240229",
        api_key=os.getenv("ANTHROPIC_API_KEY")
    )
    
    # Initialize Bedrock agent
    bedrock_agent = BedrockAgent(
        model_name="anthropic.claude-3-sonnet-20240229-v1:0",
        region_name=os.getenv("AWS_REGION", "us-east-1")
    )
    
    # Example conversation with OpenAI
    print("Testing OpenAI agent:")
    response = await openai_agent.generate_response(
        "What are the three laws of robotics?"
    )
    print(f"Response: {response.content}\n")
    
    # Example conversation with Anthropic
    print("Testing Anthropic agent:")
    response = await anthropic_agent.generate_response(
        "Explain quantum computing in simple terms."
    )
    print(f"Response: {response.content}\n")
    
    # Example conversation with Bedrock
    print("Testing Bedrock agent:")
    response = await bedrock_agent.generate_response(
        "Write a haiku about artificial intelligence."
    )
    print(f"Response: {response.content}\n")
    
    # Example of streaming responses
    print("Testing streaming with Bedrock:")
    async for chunk in bedrock_agent.stream_response(
        "Write a short story about a robot learning to paint."
    ):
        print(chunk.content, end="", flush=True)
    print("\n")

if __name__ == "__main__":
    asyncio.run(main()) 