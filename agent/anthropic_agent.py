from typing import Any, AsyncIterator, Dict, List, Optional

import anthropic

from .base import AgentResponse, BaseAgent, ToolCall, close_stream, parse_tool_arguments


class AnthropicAgent(BaseAgent):
    """Agent implementation for Anthropic's Claude models."""

    def __init__(self, model_name: str, api_key: Optional[str] = None, max_tokens: int = 4096,
                 client: Optional[anthropic.AsyncAnthropic] = None, **kwargs):
        super().__init__(model_name, **kwargs)
        self.max_tokens = max_tokens
        self.client = client or anthropic.AsyncAnthropic(api_key=api_key)

    def _format_tools(self) -> List[Dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in self.tools.values()
        ]

    def _format_messages(self) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        for msg in self.conversation_history:
            if msg.tool_results:
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": r.tool_call_id,
                         "content": r.content, "is_error": r.is_error}
                        for r in msg.tool_results
                    ],
                })
            elif msg.tool_calls:
                content: List[Dict[str, Any]] = []
                if msg.content:
                    content.append({"type": "text", "text": msg.content})
                content.extend(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                    for tc in msg.tool_calls
                )
                messages.append({"role": "assistant", "content": content})
            elif msg.role in ("user", "assistant"):
                messages.append({"role": msg.role, "content": msg.content})
        return messages

    def _request(self, **kwargs) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "messages": self._format_messages(),
        }
        if self.system_prompt:
            request["system"] = self.system_prompt
        if self.tools:
            request["tools"] = self._format_tools()
        request.update(kwargs)
        return request

    async def _complete(self, **kwargs) -> AgentResponse:
        response = await self.client.messages.create(**self._request(**kwargs))
        text: List[str] = []
        tool_calls: List[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        return AgentResponse(
            content="".join(text),
            metadata={
                "model": self.model_name,
                "stop_reason": response.stop_reason,
                "usage": {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
            },
            tool_calls=tool_calls or None,
        )

    async def _stream(self, **kwargs) -> AsyncIterator[AgentResponse]:
        stream = await self.client.messages.create(**self._request(**kwargs), stream=True)
        pending: Dict[int, Dict[str, str]] = {}
        try:
            async for event in stream:
                if event.type == "content_block_start" and event.content_block.type == "tool_use":
                    pending[event.index] = {"id": event.content_block.id,
                                            "name": event.content_block.name, "arguments": ""}
                elif event.type == "content_block_delta":
                    if event.delta.type == "text_delta":
                        yield AgentResponse(content=event.delta.text, metadata={"model": self.model_name})
                    elif event.delta.type == "input_json_delta":
                        pending[event.index]["arguments"] += event.delta.partial_json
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
