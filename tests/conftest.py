from types import SimpleNamespace
from typing import Any, AsyncIterator, List

from agent.base import AgentResponse, BaseAgent, Tool


def ns(**kwargs) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


async def aiter_of(items: List[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


class ScriptedAgent(BaseAgent):
    """BaseAgent whose model calls return pre-scripted responses."""

    def __init__(self, responses: List[AgentResponse], **kwargs):
        super().__init__("scripted", **kwargs)
        self.responses = list(responses)
        self.seen_histories = []

    async def _complete(self, **kwargs) -> AgentResponse:
        self.seen_histories.append([m.model_copy() for m in self.conversation_history])
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def _stream(self, **kwargs):
        response = await self._complete(**kwargs)
        for word in response.content.split(" ") if response.content else []:
            yield AgentResponse(content=word + " ")
        if response.tool_calls:
            yield AgentResponse(content="", tool_calls=response.tool_calls)


def add_tool(name="add") -> Tool:
    return Tool(
        name=name,
        description="Add two numbers",
        parameters={"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}},
        function=lambda a, b: a + b,
    )

