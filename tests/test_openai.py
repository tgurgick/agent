from contextlib import aclosing

from agent.base import Tool
from agent.openai_agent import OpenAIAgent
from tests.conftest import ClosableStream, add_tool, aiter_of, ns


class FakeCompletions:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.results.pop(0)


def completion(content=None, tool_calls=None):
    return ns(choices=[ns(message=ns(content=content, tool_calls=tool_calls))], usage=None)


def fn_call(id, name, arguments):
    return ns(id=id, function=ns(name=name, arguments=arguments))


def make_agent(results, **kwargs):
    completions = FakeCompletions(results)
    agent = OpenAIAgent("gpt-test", client=ns(chat=ns(completions=completions)), **kwargs)
    return agent, completions


async def test_no_tools_kwarg_when_no_tools_and_system_prompt_first():
    agent, completions = make_agent([completion("hi")], system_prompt="be brief")
    response = await agent.generate_response("hello")

    assert response.content == "hi"
    assert "tools" not in completions.calls[0]
    assert completions.calls[0]["messages"][0] == {"role": "system", "content": "be brief"}


async def test_parallel_tool_calls_send_one_tool_message_each():
    agent, completions = make_agent([
        completion(tool_calls=[
            fn_call("a", "add", '{"a": 1, "b": 2}'),
            fn_call("b", "add", '{"a": 3, "b": 4}'),
        ]),
        completion("3 and 7"),
    ])
    agent.register_tool(add_tool())

    response = await agent.generate_response("add")

    assert response.content == "3 and 7"
    second = completions.calls[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "tool", "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in second[2:]] == [("a", "3"), ("b", "7")]
    assert second[1]["tool_calls"][1]["function"]["arguments"] == '{"a": 3, "b": 4}'


def delta_chunk(content=None, tool_calls=None):
    return ns(choices=[ns(delta=ns(content=content, tool_calls=tool_calls))])


def tc_delta(index, id=None, name=None, arguments=None):
    return ns(index=index, id=id, function=ns(name=name, arguments=arguments))


async def test_stream_accumulates_fragmented_tool_arguments():
    first = aiter_of([
        delta_chunk(tool_calls=[tc_delta(0, id="a", name="add", arguments='{"a": ')]),
        delta_chunk(tool_calls=[tc_delta(1, id="b", name="echo", arguments="")]),
        delta_chunk(tool_calls=[tc_delta(0, arguments='4, "b": 5}')]),
        delta_chunk(tool_calls=[tc_delta(1, arguments='{"text": "x"}')]),
        ns(choices=[]),
    ])
    second = aiter_of([delta_chunk("done"), delta_chunk("!")])
    agent, _ = make_agent([first, second])
    agent.register_tool(add_tool())
    agent.register_tool(Tool(name="echo", description="", parameters={}, function=lambda text: text))

    chunks = [c.content async for c in agent.stream_response("go")]

    assert chunks == ["done", "!"]
    results = agent.conversation_history[2].tool_results
    assert [(r.tool_call_id, r.content) for r in results] == [("a", "9"), ("b", "x")]


async def test_stopping_stream_early_closes_provider_stream():
    stream = ClosableStream([delta_chunk("a"), delta_chunk("b")])
    agent, _ = make_agent([stream])

    async with aclosing(agent.stream_response("go")) as chunks:
        async for _ in chunks:
            break

    assert stream.closed
