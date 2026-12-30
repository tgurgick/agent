import asyncio
import inspect
import json
from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Protocol, runtime_checkable

from pydantic import BaseModel


class Tool(BaseModel):
    """Represents a tool that can be called by the agent. `function` may be sync or async."""
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable[..., Any]


class ToolCall(BaseModel):
    """Represents a tool call request from the model."""
    id: str
    name: str
    arguments: Dict[str, Any]


class ToolResult(BaseModel):
    """Represents the result of a tool call."""
    tool_call_id: str
    content: str
    metadata: Optional[Dict[str, Any]] = None

    @property
    def is_error(self) -> bool:
        return bool(self.metadata) and self.metadata.get("success") is False


class Message(BaseModel):
    """Represents a message in a conversation."""
    role: str
    content: str
    metadata: Optional[Dict[str, Any]] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_results: Optional[List[ToolResult]] = None


class AgentResponse(BaseModel):
    """Represents a response (or a streamed chunk of one) from the agent."""
    content: str
    metadata: Optional[Dict[str, Any]] = None
    tool_calls: Optional[List[ToolCall]] = None


def parse_tool_arguments(raw: Optional[str]) -> Dict[str, Any]:
    """Parse a JSON tool-argument string as sent by the model; empty means no arguments."""
    return json.loads(raw) if raw else {}


async def close_stream(stream: Any) -> None:
    """Close a provider stream, so stopping early does not leave its connection open."""
    close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if close is not None:
        result = close()
        if inspect.isawaitable(result):
            await result


class MaxToolRoundsExceeded(RuntimeError):
    """Raised when the model keeps requesting tools beyond `max_tool_rounds`."""


@runtime_checkable
class ChatAgent(Protocol):
    """What the MCP, A2A and ADK integrations need from an agent. Implemented by `BaseAgent`,
    `agent.adk.AdkAgent` and `agent.a2a.RemoteA2AAgent`."""

    async def generate_response(self, prompt: str, **kwargs) -> AgentResponse: ...

    def stream_response(self, prompt: str, **kwargs) -> AsyncIterator[AgentResponse]: ...

    def conversation(self, context_id: Optional[str] = None) -> AbstractAsyncContextManager[Any]: ...


def agent_as_tool(agent: ChatAgent, name: str, description: str) -> Tool:
    """Wrap an agent as a tool another agent can call; each call is a fresh conversation."""
    async def ask(prompt: str) -> str:
        async with agent.conversation():
            return (await agent.generate_response(prompt)).content

    return Tool(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {"prompt": {"type": "string", "description": "The request for the agent"}},
            "required": ["prompt"],
        },
        function=ask,
    )


class BaseAgent(ABC):
    """Base class for all agents.

    Subclasses implement `_complete` and `_stream` for a single model call over the
    current conversation history; this class runs the tool-calling loop and keeps the
    history consistent (a failed turn is rolled back).
    """

    def __init__(self, model_name: str, system_prompt: Optional[str] = None,
                 max_tool_rounds: int = 5, **kwargs):
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.max_tool_rounds = max_tool_rounds
        self.conversation_history: List[Message] = []
        self.tools: Dict[str, Tool] = {}
        self.config = kwargs
        self._conversations: Dict[str, List[Message]] = {}
        self._conversation_lock = asyncio.Lock()

    def add_message(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None,
                    tool_calls: Optional[List[ToolCall]] = None,
                    tool_results: Optional[List[ToolResult]] = None) -> None:
        """Add a message to the conversation history."""
        self.conversation_history.append(Message(
            role=role,
            content=content,
            metadata=metadata,
            tool_calls=tool_calls,
            tool_results=tool_results,
        ))

    def register_tool(self, tool: Tool) -> None:
        """Register a tool that can be called by the agent."""
        self.tools[tool.name] = tool

    def clear_history(self) -> None:
        """Clear the conversation history."""
        self.conversation_history = []

    @asynccontextmanager
    async def conversation(self, context_id: Optional[str] = None) -> AsyncIterator["BaseAgent"]:
        """Run turns against the history kept for `context_id` (a fresh one when None) instead
        of `conversation_history`. Turns inside are serialized, so concurrent callers such as
        A2A or MCP servers do not interleave their conversations."""
        async with self._conversation_lock:
            saved = self.conversation_history
            if context_id is None:
                self.conversation_history = []
            else:
                self.conversation_history = self._conversations.setdefault(context_id, [])
            try:
                yield self
            finally:
                self.conversation_history = saved

    def forget_conversation(self, context_id: str) -> None:
        """Drop the history kept for `context_id`."""
        self._conversations.pop(context_id, None)

    async def _execute_tool_call(self, tool_call: ToolCall) -> ToolResult:
        """Execute a tool call and return the result. Errors are returned to the model, not raised."""
        tool = self.tools.get(tool_call.name)
        if tool is None:
            error = f"Tool {tool_call.name} not found"
            return ToolResult(tool_call_id=tool_call.id, content=error,
                              metadata={"success": False, "error": error})
        try:
            result = tool.function(**tool_call.arguments)
            if inspect.isawaitable(result):
                result = await result
            return ToolResult(tool_call_id=tool_call.id, content=str(result),
                              metadata={"success": True})
        except Exception as e:
            return ToolResult(tool_call_id=tool_call.id, content=str(e),
                              metadata={"success": False, "error": str(e)})

    async def _run_tool_calls(self, content: str, tool_calls: List[ToolCall]) -> None:
        self.add_message("assistant", content, tool_calls=tool_calls)
        results = [await self._execute_tool_call(tc) for tc in tool_calls]
        self.add_message("tool", "", tool_results=results)

    def _check_tool_round(self, round_: int) -> None:
        if round_ >= self.max_tool_rounds:
            raise MaxToolRoundsExceeded(f"Exceeded max_tool_rounds={self.max_tool_rounds}")

    async def generate_response(self, prompt: str, **kwargs) -> AgentResponse:
        """Generate a response, executing any requested tools until the model answers."""
        checkpoint = len(self.conversation_history)
        self.add_message("user", prompt)
        executed: List[ToolCall] = []
        try:
            for round_ in range(self.max_tool_rounds + 1):
                response = await self._complete(**kwargs)
                if not response.tool_calls:
                    self.add_message("assistant", response.content)
                    response.tool_calls = executed or None
                    return response
                self._check_tool_round(round_)
                executed.extend(response.tool_calls)
                await self._run_tool_calls(response.content, response.tool_calls)
        except BaseException:
            del self.conversation_history[checkpoint:]
            raise

    async def stream_response(self, prompt: str, **kwargs) -> AsyncIterator[AgentResponse]:
        """Stream a response, executing any requested tools between model calls."""
        checkpoint = len(self.conversation_history)
        self.add_message("user", prompt)
        try:
            for round_ in range(self.max_tool_rounds + 1):
                parts: List[str] = []
                tool_calls: List[ToolCall] = []
                async with aclosing(self._stream(**kwargs)) as chunks:
                    async for chunk in chunks:
                        if chunk.tool_calls:
                            tool_calls.extend(chunk.tool_calls)
                        if chunk.content:
                            parts.append(chunk.content)
                            yield chunk
                content = "".join(parts)
                if not tool_calls:
                    self.add_message("assistant", content)
                    return
                self._check_tool_round(round_)
                await self._run_tool_calls(content, tool_calls)
        except BaseException:
            del self.conversation_history[checkpoint:]
            raise

    @abstractmethod
    async def _complete(self, **kwargs) -> AgentResponse:
        """Make one model call over the current history. Must not modify the history."""

    @abstractmethod
    def _stream(self, **kwargs) -> AsyncIterator[AgentResponse]:
        """Stream one model call over the current history as text chunks; requested tool
        calls are yielded as chunks with `tool_calls` set. Must not modify the history."""
