from mcp import Client
from mcp.server import MCPServer

from agent.base import AgentResponse, ToolCall
from agent.mcp import MCPToolset, create_mcp_server
from tests.conftest import ScriptedAgent


def weather_server() -> MCPServer:
    server = MCPServer("weather")

    @server.tool()
    def forecast(city: str) -> str:
        """Forecast for a city"""
        return f"sunny in {city}"

    @server.tool(name="files.read")
    def read_file(path: str) -> str:
        """Read a file"""
        return f"contents of {path}"

    @server.tool()
    def broken() -> str:
        """Always fails"""
        raise ValueError("station offline")

    return server


async def test_toolset_registers_server_tools_and_agent_calls_them():
    agent = ScriptedAgent([
        AgentResponse(content="", tool_calls=[
            ToolCall(id="1", name="wx_forecast", arguments={"city": "Oslo"}),
        ]),
        AgentResponse(content="It is sunny."),
    ])
    async with MCPToolset(weather_server(), prefix="wx_") as toolset:
        tools = await toolset.register(agent)
        assert toolset.client.protocol_version == "2026-07-28"
        response = await agent.generate_response("Weather in Oslo?")

    assert sorted(t.name for t in tools) == ["wx_broken", "wx_files_read", "wx_forecast"]
    assert agent.tools["wx_forecast"].parameters["required"] == ["city"]
    assert response.content == "It is sunny."
    assert agent.conversation_history[2].tool_results[0].content == "sunny in Oslo"


async def test_dotted_tool_name_is_made_provider_safe_and_still_calls_server():
    async with MCPToolset(weather_server(), tool_filter=lambda name: name == "files.read") as toolset:
        [tool] = await toolset.list_tools()
        assert tool.name == "files_read"
        assert await tool.function(path="a.txt") == "contents of a.txt"


async def test_tool_error_is_reported_to_model():
    agent = ScriptedAgent([
        AgentResponse(content="", tool_calls=[ToolCall(id="1", name="broken", arguments={})]),
        AgentResponse(content="Sorry."),
    ])
    async with MCPToolset(weather_server(), tool_filter=lambda name: name == "broken") as toolset:
        await toolset.register(agent)
        await agent.generate_response("?")

    assert list(agent.tools) == ["broken"]
    result = agent.conversation_history[2].tool_results[0]
    assert result.is_error and "broken" in result.content


async def test_agent_served_as_mcp_server():
    agent = ScriptedAgent([AgentResponse(content="Paris")])
    agent.add_message("user", "unrelated")
    server = create_mcp_server(agent, "geo")

    async with Client(server) as client:
        listed = await client.list_tools()
        result = await client.call_tool("ask", {"prompt": "Capital of France?"})

    assert [t.name for t in listed.tools] == ["ask"]
    assert not result.is_error and result.content[0].text == "Paris"
    assert agent.seen_histories[0][0].content == "Capital of France?"
    assert [m.content for m in agent.conversation_history] == ["unrelated"]
