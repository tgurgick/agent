import pytest

from agent.base import AgentResponse, MaxToolRoundsExceeded, Tool, ToolCall
from tests.conftest import ScriptedAgent, add_tool


def call(id="c1", name="add", **arguments):
    return ToolCall(id=id, name=name, arguments=arguments or {"a": 2, "b": 3})


async def test_tool_loop_executes_tools_and_returns_final_answer():
    agent = ScriptedAgent([
        AgentResponse(content="", tool_calls=[call("c1"), call("c2", a=10, b=1)]),
        AgentResponse(content="5 and 11"),
    ])
    agent.register_tool(add_tool())

    response = await agent.generate_response("add things")

    assert response.content == "5 and 11"
    assert [tc.id for tc in response.tool_calls] == ["c1", "c2"]
    roles = [m.role for m in agent.conversation_history]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert [r.content for r in agent.conversation_history[2].tool_results] == ["5", "11"]
    # No synthetic user prompt is injected between tool results and the final answer.
    assert [m.role for m in agent.seen_histories[1]] == ["user", "assistant", "tool"]


async def test_async_and_sync_tools_and_errors_are_reported_to_model():
    async def async_echo(text):
        return text.upper()

    def boom():
        raise ValueError("bad input")

    agent = ScriptedAgent([])
    agent.register_tool(Tool(name="echo", description="", parameters={}, function=async_echo))
    agent.register_tool(Tool(name="boom", description="", parameters={}, function=boom))

    ok = await agent._execute_tool_call(ToolCall(id="1", name="echo", arguments={"text": "hi"}))
    failed = await agent._execute_tool_call(ToolCall(id="2", name="boom", arguments={}))
    missing = await agent._execute_tool_call(ToolCall(id="3", name="nope", arguments={}))

    assert (ok.content, ok.is_error) == ("HI", False)
    assert (failed.content, failed.is_error) == ("bad input", True)
    assert missing.is_error and "not found" in missing.content


async def test_failed_call_rolls_back_history():
    agent = ScriptedAgent([AgentResponse(content="first"), RuntimeError("api down")])
    await agent.generate_response("one")

    with pytest.raises(RuntimeError):
        await agent.generate_response("two")

    assert [m.content for m in agent.conversation_history] == ["one", "first"]


@pytest.mark.parametrize("streaming", [False, True])
async def test_max_tool_rounds_limits_tool_executions(streaming):
    executions = []
    agent = ScriptedAgent([AgentResponse(content="", tool_calls=[call()])] * 3, max_tool_rounds=2)
    agent.register_tool(Tool(name="add", description="", parameters={},
                             function=lambda a, b: executions.append((a, b))))

    with pytest.raises(MaxToolRoundsExceeded):
        if streaming:
            [c async for c in agent.stream_response("loop forever")]
        else:
            await agent.generate_response("loop forever")
    assert len(executions) == 2
    assert agent.conversation_history == []


async def test_stream_response_runs_tools_and_records_history():
    agent = ScriptedAgent([
        AgentResponse(content="Let me check.", tool_calls=[call()]),
        AgentResponse(content="It is 5"),
    ])
    agent.register_tool(add_tool())

    chunks = [c.content async for c in agent.stream_response("2+3?")]

    assert "".join(chunks) == "Let me check. It is 5 "
    assert [m.role for m in agent.conversation_history] == ["user", "assistant", "tool", "assistant"]
    assert agent.conversation_history[1].content == "Let me check. "


async def test_closing_stream_early_closes_provider_stream():
    closed = []

    class Agent(ScriptedAgent):
        async def _stream(self, **kwargs):
            try:
                yield AgentResponse(content="a")
                yield AgentResponse(content="b")
            finally:
                closed.append(True)

    agent = Agent([])
    stream = agent.stream_response("hi")
    assert (await stream.__anext__()).content == "a"
    await stream.aclose()

    assert closed == [True]
    assert agent.conversation_history == []
