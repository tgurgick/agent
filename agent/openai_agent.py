import json
from typing import Any, AsyncIterator, Dict, List, Optional

from openai import AsyncOpenAI

from .base import AgentResponse, BaseAgent, ToolCall, close_stream, parse_tool_arguments


class OpenAIAgent(BaseAgent):
    """Agent implementation for OpenAI chat completion models."""

    def __init__(self, model_name: str, api_key: Optional[str] = None,
                 client: Optional[AsyncOpenAI] = None, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = client or AsyncOpenAI(api_key=api_key)

    def _format_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.tools.values()
        ]

    def _format_messages(self) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        for msg in self.conversation_history:
            if msg.tool_results:
                messages.extend(
                    {"role": "tool", "tool_call_id": r.tool_call_id, "content": r.content}
                    for r in msg.tool_results
                )
                continue
            message: Dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(message)
        return messages

    def _request(self, **kwargs) -> Dict[str, Any]:
        request = {"model": self.model_name, "messages": self._format_messages(), **kwargs}
        if self.tools:
            request["tools"] = self._format_tools()
        return request

    async def _complete(self, **kwargs) -> AgentResponse:
        response = await self.client.chat.completions.create(**self._request(**kwargs))
        message = response.choices[0].message
        tool_calls = [
            ToolCall(id=tc.id, name=tc.function.name,
                     arguments=parse_tool_arguments(tc.function.arguments))
            for tc in message.tool_calls or []
        ]
        return AgentResponse(
            content=message.content or "",
            metadata={
                "model": self.model_name,
                "usage": response.usage.model_dump() if response.usage else None,
            },
            tool_calls=tool_calls or None,
        )

    async def _stream(self, **kwargs) -> AsyncIterator[AgentResponse]:
        stream = await self.client.chat.completions.create(**self._request(**kwargs), stream=True)
        pending: Dict[int, Dict[str, str]] = {}
        try:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    yield AgentResponse(content=delta.content, metadata={"model": self.model_name})
                for tc in delta.tool_calls or []:
                    entry = pending.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function and tc.function.name:
                        entry["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        entry["arguments"] += tc.function.arguments
        finally:
            await close_stream(stream)
        if pending:
            yield AgentResponse(
                content="",
                metadata={"model": self.model_name},
                tool_calls=[
                    ToolCall(id=e["id"], name=e["name"], arguments=parse_tool_arguments(e["arguments"]))
                    for _, e in sorted(pending.items())
                ],
            )
