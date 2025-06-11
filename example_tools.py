import asyncio
import os
from datetime import datetime
from dotenv import load_dotenv
from agent.openai_agent import OpenAIAgent
from agent.base import Tool

# Load environment variables
load_dotenv()

async def get_current_time() -> str:
    """Get the current time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

async def calculate(expression: str) -> str:
    """Calculate the result of a mathematical expression."""
    try:
        # Using eval is not safe in production, this is just for demonstration
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error calculating expression: {str(e)}"

async def main():
    # Initialize OpenAI agent
    agent = OpenAIAgent(
        model_name="gpt-4-turbo-preview",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Register tools
    agent.register_tool(Tool(
        name="get_current_time",
        description="Get the current time in YYYY-MM-DD HH:MM:SS format",
        parameters={
            "type": "object",
            "properties": {},
            "required": []
        },
        function=get_current_time
    ))
    
    agent.register_tool(Tool(
        name="calculate",
        description="Calculate the result of a mathematical expression",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to calculate"
                }
            },
            "required": ["expression"]
        },
        function=calculate
    ))
    
    # Example conversation with tool calling
    print("Testing agent with tools:")
    response = await agent.generate_response(
        "What time is it now and what is 123 * 456?"
    )
    print(f"Response: {response.content}\n")
    
    # Example of streaming with tool calling
    print("Testing streaming with tools:")
    async for chunk in agent.stream_response(
        "What is the current time and calculate 987 + 654?"
    ):
        print(chunk.content, end="", flush=True)
    print("\n")

if __name__ == "__main__":
    asyncio.run(main()) 