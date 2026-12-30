"""MCP tools, A2A between agents, and an ADK agent working together, all in one process.

Needs OPENAI_API_KEY; the ADK part also needs GOOGLE_API_KEY and is skipped without it.
"""
import asyncio
import os

import httpx
from dotenv import load_dotenv
from mcp.server import MCPServer

from agent import agent_as_tool
from agent.a2a import RemoteA2AAgent, build_agent_card, create_a2a_app
from agent.mcp import MCPToolset
from agent.openai_agent import OpenAIAgent

load_dotenv()


def openai_agent(system_prompt: str) -> OpenAIAgent:
    return OpenAIAgent(os.getenv("OPENAI_MODEL", "gpt-4o"), api_key=os.getenv("OPENAI_API_KEY"),
                       system_prompt=system_prompt)


def weather_server() -> MCPServer:
    server = MCPServer("weather")

    @server.tool()
    def forecast(city: str) -> str:
        """Today's forecast for a city."""
        return f"Sunny and 21°C in {city}"

    return server


async def main():
    # 1. A weather agent whose tools come from an MCP server.
    weather = openai_agent("You answer weather questions using your tools.")
    async with MCPToolset(weather_server()) as toolset:
        await toolset.register(weather)

        # 2. Serve it over A2A and reach it through an A2A client (in-process transport).
        card = build_agent_card(name="Weather", description="Answers weather questions", url="http://weather/")
        transport = httpx.ASGITransport(app=create_a2a_app(weather, card))
        async with httpx.AsyncClient(transport=transport, base_url="http://weather") as http:
            remote_weather = RemoteA2AAgent("http://weather", httpx_client=http)

            # 3. A planner that delegates to the A2A agent (and to an ADK agent, if configured).
            planner = openai_agent("You plan trips. Delegate to your tools.")
            planner.register_tool(agent_as_tool(remote_weather, "weather", "Ask the weather agent"))
            if os.getenv("GOOGLE_API_KEY"):
                from google.adk.agents import LlmAgent

                from agent.adk import AdkAgent

                guide = AdkAgent(LlmAgent(name="guide", model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                                          instruction="Suggest one sight to visit, in one sentence."))
                planner.register_tool(agent_as_tool(guide, "guide", "Ask the Gemini travel guide"))

            response = await planner.generate_response("I'm in Lisbon today. What should I do?")
            print(response.content)


if __name__ == "__main__":
    asyncio.run(main())
