"""Model Context Protocol support (spec 2026-07-28) through the official `mcp` SDK.

`MCPToolset` loads the tools of any MCP server into an agent, and `create_mcp_server`
publishes an agent as an MCP server. Requires the `mcp` extra: `pip install "agent[mcp]"`.
"""
import json
import re
from contextlib import AsyncExitStack
from typing import Any, Callable, List, Optional

from mcp import Client
from mcp.server import MCPServer

from .base import BaseAgent, ChatAgent, Tool


class MCPToolError(RuntimeError):
    """The MCP server returned an error result for a tool call."""


def _result_text(result: Any) -> str:
    parts = [
        block.text if getattr(block, "type", None) == "text"
        else block.model_dump_json(by_alias=True, exclude_none=True)
        for block in result.content
    ]
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content))
    return "\n".join(parts)


class MCPToolset:
    """A connection to one MCP server whose tools can be registered on agents.

    `server` is anything `mcp.Client` accepts: a Streamable HTTP URL, `StdioServerParameters`,
    a transport, or an in-process `MCPServer`. Extra keyword arguments go to `mcp.Client`.

        async with MCPToolset("http://localhost:8000/mcp") as toolset:
            await toolset.register(agent)
            response = await agent.generate_response("...")
    """

    def __init__(self, server: Any, *, prefix: str = "",
                 tool_filter: Optional[Callable[[str], bool]] = None, **client_kwargs: Any):
        self.server = server
        self.prefix = prefix
        self.tool_filter = tool_filter
        self._client_kwargs = client_kwargs
        self._client: Optional[Client] = None
        self._stack: Optional[AsyncExitStack] = None

    async def __aenter__(self) -> "MCPToolset":
        await self.connect()
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        if self._client is not None:
            return
        stack = AsyncExitStack()
        try:
            self._client = await stack.enter_async_context(Client(self.server, **self._client_kwargs))
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack

    async def close(self) -> None:
        stack, self._stack, self._client = self._stack, None, None
        if stack is not None:
            await stack.aclose()

    @property
    def client(self) -> Client:
        if self._client is None:
            raise RuntimeError("MCPToolset is not connected; use 'async with' or connect()")
        return self._client

    async def list_tools(self) -> List[Tool]:
        """The server's tools (all pages), as agent tools that call the server."""
        tools: List[Tool] = []
        cursor: Optional[str] = None
        while True:
            page = await self.client.list_tools(cursor=cursor)
            tools.extend(self._wrap(t) for t in page.tools
                         if self.tool_filter is None or self.tool_filter(t.name))
            cursor = page.next_cursor
            if not cursor:
                return tools

    async def register(self, agent: BaseAgent) -> List[Tool]:
        """Register the server's tools on `agent`; they stay usable while connected."""
        tools = await self.list_tools()
        for tool in tools:
            agent.register_tool(tool)
        return tools

    def _wrap(self, mcp_tool: Any) -> Tool:
        name = mcp_tool.name

        async def call(**arguments: Any) -> str:
            result = await self.client.call_tool(name, arguments)
            text = _result_text(result)
            if result.is_error:
                raise MCPToolError(text)
            return text

        return Tool(
            # Providers accept tool names matching ^[A-Za-z0-9_-]{1,64}$; MCP also allows dots.
            name=re.sub(r"[^A-Za-z0-9_-]", "_", self.prefix + name)[:64],
            description=mcp_tool.description or mcp_tool.title or name,
            parameters=mcp_tool.input_schema,
            function=call,
        )


def create_mcp_server(agent: ChatAgent, name: str, *, tool_name: str = "ask",
                      description: Optional[str] = None, **server_kwargs: Any) -> MCPServer:
    """An MCP server with one tool, `tool_name(prompt)`, answered by `agent`.

    Each call is a fresh conversation. Serve it with `server.run("stdio")` or
    `server.run("streamable-http")`, or mount `server.streamable_http_app()`.
    """
    server = MCPServer(name, **server_kwargs)

    async def ask(prompt: str) -> str:
        async with agent.conversation():
            return (await agent.generate_response(prompt)).content

    server.tool(name=tool_name, description=description or f"Send a request to the {name} agent.")(ask)
    return server
