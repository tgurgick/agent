"""Plain and streaming responses from OpenAI, Anthropic and Bedrock. Needs all provider keys in .env."""
import asyncio
import os

from dotenv import load_dotenv

from agent.anthropic_agent import AnthropicAgent
from agent.bedrock_agent import BedrockAgent
from agent.openai_agent import OpenAIAgent

load_dotenv()


async def main():
    openai_agent = OpenAIAgent(
        model_name=os.getenv("OPENAI_MODEL", "gpt-4o"),
        api_key=os.getenv("OPENAI_API_KEY"),
        system_prompt="You are a concise assistant.",
    )
    anthropic_agent = AnthropicAgent(
        model_name=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
        api_key=os.getenv("ANTHROPIC_API_KEY"),
    )
    bedrock_agent = BedrockAgent(
        model_name=os.getenv("BEDROCK_MODEL", "anthropic.claude-3-5-sonnet-20240620-v1:0"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
    )

    print("Testing OpenAI agent:")
    response = await openai_agent.generate_response("What are the three laws of robotics?")
    print(f"Response: {response.content}\n")

    print("Testing Anthropic agent:")
    response = await anthropic_agent.generate_response("Explain quantum computing in simple terms.")
    print(f"Response: {response.content}\n")

    print("Testing Bedrock agent:")
    response = await bedrock_agent.generate_response("Write a haiku about artificial intelligence.")
    print(f"Response: {response.content}\n")

    print("Testing streaming with Bedrock:")
    async for chunk in bedrock_agent.stream_response("Write a short story about a robot learning to paint."):
        print(chunk.content, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    asyncio.run(main())
