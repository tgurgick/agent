import asyncio
import os

from dotenv import load_dotenv

from agent.a2a import A2AAgent, A2AChannel
from agent.mcp import MCPControl, MCPControlType
from agent.openai_agent import OpenAIAgent

load_dotenv()


def openai_agent() -> OpenAIAgent:
    return OpenAIAgent(os.getenv("OPENAI_MODEL", "gpt-4o"), api_key=os.getenv("OPENAI_API_KEY"))


async def main():
    channel = A2AChannel("main_channel")
    agent1 = A2AAgent("agent1", openai_agent(), channel)
    agent2 = A2AAgent("agent2", openai_agent(), channel)

    print("Example 1: Plain message (lands in agent2.inbox)")
    await agent1.send_to_agent("agent2", {"message": "Hello from agent1!"})
    print(agent2.inbox[-1].content)

    print("\nExample 2: Request/response between agents")
    response = await agent1.request("agent2", "What is the capital of France?", timeout=60)
    print(response.content)

    print("\nExample 3: Broadcast (delivered to everyone except the sender)")
    await agent1.broadcast({"announcement": "Important update for all agents!"})
    print(agent2.inbox[-1].content)

    print("\nExample 4: Pause agent2; requests are rejected until it is resumed")
    await agent1.send_to_agent("agent2", {}, MCPControl(control_type=MCPControlType.PAUSE))
    try:
        await agent1.request("agent2", "Are you there?", timeout=60)
    except RuntimeError as e:
        print(f"Rejected: {e}")
    await agent1.send_to_agent("agent2", {}, MCPControl(control_type=MCPControlType.RESUME))


if __name__ == "__main__":
    asyncio.run(main())
