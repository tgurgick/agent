import asyncio

import pytest

from agent.a2a import A2AAgent, A2AChannel, A2AMessage
from agent.base import AgentResponse
from agent.mcp import MCPControl, MCPControlType, MCPRequest
from tests.conftest import ScriptedAgent


def pair(*answers):
    channel = A2AChannel("c")
    asker = A2AAgent("asker", ScriptedAgent([]), channel)
    answerer = A2AAgent("answerer", ScriptedAgent([AgentResponse(content=a) for a in answers]), channel)
    return channel, asker, answerer


async def test_request_returns_reply():
    _, asker, answerer = pair("Paris")

    response = await asker.request("answerer", "Capital of France?", timeout=1)

    assert response.content == "Paris"
    assert answerer.agent.conversation_history[0].content == "Capital of France?"


async def test_pause_resume_and_reset():
    _, asker, answerer = pair("one")
    answerer.agent.add_message("user", "old")

    await asker.send_to_agent("answerer", {}, MCPControl(control_type=MCPControlType.PAUSE))
    with pytest.raises(RuntimeError, match="paused"):
        await asker.request("answerer", "hi", timeout=1)

    await asker.send_to_agent("answerer", {}, MCPControl(control_type=MCPControlType.RESET))
    await asker.send_to_agent("answerer", {}, MCPControl(control_type=MCPControlType.RESUME))
    assert (await asker.request("answerer", "hi", timeout=1)).content == "one"
    assert [m.content for m in answerer.agent.conversation_history] == ["hi", "one"]


async def test_broadcast_skips_sender_and_plain_messages_go_to_inbox():
    channel, asker, answerer = pair()
    third = A2AAgent("third", ScriptedAgent([]), channel)

    await asker.broadcast({"note": "hello"})

    assert asker.inbox == []
    assert [m.content for m in answerer.inbox] == [{"note": "hello"}]
    assert [m.receiver_id for m in third.inbox] == ["third"]


def test_mcp_message_round_trips_through_json():
    message = A2AMessage(sender_id="a", receiver_id="b", content={},
                         mcp_message=MCPRequest(content={"prompt": "x"}, model_id="b"))

    restored = A2AMessage.model_validate_json(message.model_dump_json())

    assert isinstance(restored.mcp_message, MCPRequest)
    assert restored.mcp_message.id == message.mcp_message.id


async def test_request_timeout_covers_receiver_generation():
    class SlowAgent(ScriptedAgent):
        async def _complete(self, **kwargs):
            await asyncio.sleep(5)
            return AgentResponse(content="late")

    channel = A2AChannel("c")
    asker = A2AAgent("asker", ScriptedAgent([]), channel)
    A2AAgent("slow", SlowAgent([]), channel)

    with pytest.raises(asyncio.TimeoutError):
        await asker.request("slow", "hi", timeout=0.05)
    assert asker._pending == {}
