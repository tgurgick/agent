import httpx
import pytest

from agent.a2a import A2AError, RemoteA2AAgent, build_agent_card, create_a2a_app
from agent.base import AgentResponse, ToolCall, agent_as_tool
from tests.conftest import ScriptedAgent

URL = "http://remote"


def served(agent, streaming=True):
    card = build_agent_card(name="Geo Agent", description="Answers geography questions", url=URL + "/")
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_a2a_app(agent, card)), base_url=URL)
    return http, RemoteA2AAgent(URL, httpx_client=http, streaming=streaming)


async def test_agent_card_is_published():
    http, _ = served(ScriptedAgent([]))
    async with http:
        card = (await http.get("/.well-known/agent-card.json")).json()

    assert card["name"] == "Geo Agent"
    assert card["supportedInterfaces"][0]["protocolVersion"] == "1.0"
    assert card["skills"][0]["id"] == "geo-agent"


@pytest.mark.parametrize("streaming", [True, False])
async def test_remote_call_returns_answer(streaming):
    http, remote = served(ScriptedAgent([AgentResponse(content="Paris is the capital")]), streaming)
    async with http:
        chunks = [c.content async for c in remote.stream_response("Capital of France?")]

    assert "".join(chunks) == "Paris is the capital "
    assert len(chunks) == (4 if streaming else 1)


async def test_context_keeps_history_and_conversation_switches_it():
    agent = ScriptedAgent([AgentResponse(content=a) for a in ["one", "two", "three"]])
    http, remote = served(agent)
    async with http:
        await remote.generate_response("first")
        await remote.generate_response("second")
        async with remote.conversation():
            await remote.generate_response("other")

    assert [m.content for m in agent.seen_histories[1]] == ["first", "one ", "second"]
    assert [m.content for m in agent.seen_histories[2]] == ["other"]
    assert agent.conversation_history == []


async def test_agent_error_fails_task():
    http, remote = served(ScriptedAgent([RuntimeError("model down")]))
    async with http:
        with pytest.raises(A2AError, match="model down"):
            await remote.generate_response("hi")


async def test_remote_agent_as_tool():
    http, remote = served(ScriptedAgent([AgentResponse(content="Paris")]))
    local = ScriptedAgent([
        AgentResponse(content="", tool_calls=[ToolCall(id="1", name="geo", arguments={"prompt": "Capital"})]),
        AgentResponse(content="Done"),
    ])
    local.register_tool(agent_as_tool(remote, "geo", "Ask the geography agent"))
    async with http:
        await local.generate_response("Ask geo")

    assert local.conversation_history[2].tool_results[0].content == "Paris "
