import asyncio
import os
import uuid
from dotenv import load_dotenv
from agent.openai_agent import OpenAIAgent
from agent.a2a import A2AAgent, A2AChannel
from agent.mcp import MCPRequest, MCPControl, MCPControlType

# Load environment variables
load_dotenv()

async def main():
    # Create a communication channel
    channel = A2AChannel("main_channel")
    
    # Create agents with A2A capabilities
    agent1 = A2AAgent(
        agent_id="agent1",
        model_name="gpt-4-turbo-preview",
        channel=channel,
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    agent2 = A2AAgent(
        agent_id="agent2",
        model_name="gpt-4-turbo-preview",
        channel=channel,
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Example 1: Direct agent-to-agent communication
    print("Example 1: Direct A2A Communication")
    await agent1.send_to_agent(
        "agent2",
        {"message": "Hello from agent1!"}
    )
    
    # Example 2: MCP request between agents
    print("\nExample 2: MCP Request")
    request = MCPRequest(
        content={
            "prompt": "What is the capital of France?",
            "request_id": str(uuid.uuid4())
        },
        model_id="agent2"
    )
    
    await agent1.send_to_agent(
        "agent2",
        {"task": "answer_question"},
        mcp_message=request
    )
    
    # Example 3: Broadcast message
    print("\nExample 3: Broadcast")
    await agent1.broadcast(
        {"announcement": "Important update for all agents!"}
    )
    
    # Example 4: Control message
    print("\nExample 4: Control Message")
    control = MCPControl(
        control_type=MCPControlType.PAUSE,
        content={"reason": "System maintenance"},
        target_model="agent2"
    )
    
    await agent1.send_to_agent(
        "agent2",
        {"control": "pause"},
        mcp_message=control
    )
    
    # Wait for messages to be processed
    await asyncio.sleep(2)

if __name__ == "__main__":
    asyncio.run(main()) 