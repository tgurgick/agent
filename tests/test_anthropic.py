from contextlib import aclosing

from agent.anthropic_agent import AnthropicAgent
from tests.conftest import ClosableStream, add_tool, aiter_of, ns


class FakeMessages:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.results.pop(0)


def message(*blocks, stop_reason="end_turn"):
    return ns(content=list(blocks), stop_reason=stop_reason, usage=ns(input_tokens=1, output_tokens=2))


def text(t):
    return ns(type="text", text=t)


def tool_use(id, name, input):
    return ns(type="tool_use", id=id, name=name, input=input)


def make_agent(results, **kwargs):
    messages = FakeMessages(results)
    return AnthropicAgent("claude-test", client=ns(messages=messages), **kwargs), messages


async def test_sends_max_tokens_and_system():
    agent, messages = make_agent([message(text("hi"))], system_prompt="sys", max_tokens=100)
    response = await agent.generate_response("hello")

    assert response.content == "hi"
    call = messages.calls[0]
    assert call["max_tokens"] == 100
    assert call["system"] == "sys"
    assert "tools" not in call


async def test_tool_use_round_trip():
    agent, messages = make_agent([
        message(text("checking"), tool_use("t1", "add", {"a": 1, "b": 1}), stop_reason="tool_use"),
        message(text("2")),
    ])
    agent.register_tool(add_tool())

    response = await agent.generate_response("1+1")

    assert response.content == "2"
    assert messages.calls[0]["tools"][0]["input_schema"]["type"] == "object"
    sent = messages.calls[1]["messages"]
    assert sent[1] == {"role": "assistant", "content": [
        {"type": "text", "text": "checking"},
        {"type": "tool_use", "id": "t1", "name": "add", "input": {"a": 1, "b": 1}},
    ]}
    assert sent[2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "2", "is_error": False},
    ]}


async def test_stream_text_and_tool_use():
    first = aiter_of([
        ns(type="message_start"),
        ns(type="content_block_start", index=0, content_block=ns(type="tool_use", id="t1", name="add")),
        ns(type="content_block_delta", index=0, delta=ns(type="input_json_delta", partial_json='{"a": 2,')),
        ns(type="content_block_delta", index=0, delta=ns(type="input_json_delta", partial_json=' "b": 2}')),
        ns(type="message_stop"),
    ])
    second = aiter_of([
        ns(type="content_block_start", index=0, content_block=ns(type="text")),
        ns(type="content_block_delta", index=0, delta=ns(type="text_delta", text="four")),
    ])
    agent, _ = make_agent([first, second])
    agent.register_tool(add_tool())

    chunks = [c.content async for c in agent.stream_response("2+2")]

    assert chunks == ["four"]
    assert agent.conversation_history[2].tool_results[0].content == "4"


async def test_stopping_stream_early_closes_provider_stream():
    stream = ClosableStream([
        ns(type="content_block_delta", index=0, delta=ns(type="text_delta", text="a")),
        ns(type="content_block_delta", index=0, delta=ns(type="text_delta", text="b")),
    ])
    agent, _ = make_agent([stream])

    async with aclosing(agent.stream_response("go")) as chunks:
        async for _ in chunks:
            break

    assert stream.closed
