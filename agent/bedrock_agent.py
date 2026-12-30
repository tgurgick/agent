import asyncio
from typing import Any, AsyncIterator, Dict, List

import boto3
from botocore.config import Config

from .base import AgentResponse, BaseAgent, ToolCall, parse_tool_arguments

_END = object()


class BedrockAgent(BaseAgent):
    """Agent implementation for AWS Bedrock models, using the model-agnostic Converse API."""

    def __init__(self, model_name: str, region_name: str = "us-east-1", max_tokens: int = 4096,
                 client: Any = None, **kwargs):
        super().__init__(model_name, **kwargs)
        self.region_name = region_name
        self.max_tokens = max_tokens
        self.client = client or boto3.client(
            "bedrock-runtime",
            region_name=region_name,
            config=Config(retries={"max_attempts": 3}),
        )

    def _format_messages(self) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []
        for msg in self.conversation_history:
            if msg.tool_results:
                messages.append({
                    "role": "user",
                    "content": [
                        {"toolResult": {
                            "toolUseId": r.tool_call_id,
                            "content": [{"text": r.content}],
                            "status": "error" if r.is_error else "success",
                        }}
                        for r in msg.tool_results
                    ],
                })
                continue
            content: List[Dict[str, Any]] = []
            if msg.content:
                content.append({"text": msg.content})
            for tc in msg.tool_calls or []:
                content.append({"toolUse": {"toolUseId": tc.id, "name": tc.name, "input": tc.arguments}})
            messages.append({"role": msg.role, "content": content})
        return messages

    def _request(self, **kwargs) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "modelId": self.model_name,
            "messages": self._format_messages(),
            "inferenceConfig": {"maxTokens": self.max_tokens},
        }
        if self.system_prompt:
            request["system"] = [{"text": self.system_prompt}]
        if self.tools:
            request["toolConfig"] = {"tools": [
                {"toolSpec": {"name": t.name, "description": t.description,
                              "inputSchema": {"json": t.parameters}}}
                for t in self.tools.values()
            ]}
        request.update(kwargs)
        return request

    async def _complete(self, **kwargs) -> AgentResponse:
        response = await asyncio.to_thread(self.client.converse, **self._request(**kwargs))
        text: List[str] = []
        tool_calls: List[ToolCall] = []
        for block in response["output"]["message"]["content"]:
            if "text" in block:
                text.append(block["text"])
            elif "toolUse" in block:
                tu = block["toolUse"]
                tool_calls.append(ToolCall(id=tu["toolUseId"], name=tu["name"], arguments=tu["input"]))
        return AgentResponse(
            content="".join(text),
            metadata={
                "model": self.model_name,
                "stop_reason": response.get("stopReason"),
                "usage": response.get("usage"),
            },
            tool_calls=tool_calls or None,
        )

    async def _stream(self, **kwargs) -> AsyncIterator[AgentResponse]:
        response = await asyncio.to_thread(self.client.converse_stream, **self._request(**kwargs))
        events = iter(response["stream"])
        pending: Dict[int, Dict[str, str]] = {}
        try:
            while (event := await asyncio.to_thread(next, events, _END)) is not _END:
                if "contentBlockStart" in event:
                    start = event["contentBlockStart"]
                    tool_use = start.get("start", {}).get("toolUse")
                    if tool_use:
                        pending[start["contentBlockIndex"]] = {
                            "id": tool_use["toolUseId"], "name": tool_use["name"], "arguments": ""}
                elif "contentBlockDelta" in event:
                    block = event["contentBlockDelta"]
                    delta = block["delta"]
                    if delta.get("text"):
                        yield AgentResponse(content=delta["text"], metadata={"model": self.model_name})
                    elif "toolUse" in delta:
                        pending[block["contentBlockIndex"]]["arguments"] += delta["toolUse"].get("input", "")
        finally:
            # The blocking close runs in a thread, like the reads, so it cannot stall the event loop.
            close = getattr(response["stream"], "close", None)
            if close is not None:
                await asyncio.to_thread(close)
        if pending:
            yield AgentResponse(
                content="",
                metadata={"model": self.model_name},
                tool_calls=[
                    ToolCall(id=e["id"], name=e["name"], arguments=parse_tool_arguments(e["arguments"]))
                    for _, e in sorted(pending.items())
                ],
            )

