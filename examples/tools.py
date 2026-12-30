"""Tool calling with OpenAI and Anthropic. Needs OPENAI_API_KEY and ANTHROPIC_API_KEY in .env."""
import ast
import asyncio
import operator
import os
from datetime import datetime

from dotenv import load_dotenv

from agent.anthropic_agent import AnthropicAgent
from agent.base import Tool
from agent.openai_agent import OpenAIAgent

load_dotenv()

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _evaluate(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("Only arithmetic expressions are supported")


def calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression."""
    return str(_evaluate(ast.parse(expression, mode="eval").body))


async def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


TOOLS = [
    Tool(
        name="get_current_time",
        description="Get the current time in YYYY-MM-DD HH:MM:SS format",
        parameters={"type": "object", "properties": {}, "required": []},
        function=get_current_time,
    ),
    Tool(
        name="calculate",
        description="Calculate the result of an arithmetic expression",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "The arithmetic expression to calculate"}
            },
            "required": ["expression"],
        },
        function=calculate,
    ),
]


async def main():
    agents = {
        "OpenAI": OpenAIAgent(os.getenv("OPENAI_MODEL", "gpt-4o"), api_key=os.getenv("OPENAI_API_KEY")),
        "Anthropic": AnthropicAgent(
            os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"), api_key=os.getenv("ANTHROPIC_API_KEY")
        ),
    }
    for name, agent in agents.items():
        for tool in TOOLS:
            agent.register_tool(tool)

        print(f"{name} with tools:")
        response = await agent.generate_response("What time is it now and what is 123 * 456?")
        print(f"Response: {response.content}\n")

        print(f"{name} streaming with tools:")
        async for chunk in agent.stream_response("What is the current time and calculate 987 + 654?"):
            print(chunk.content, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    asyncio.run(main())
