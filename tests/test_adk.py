import httpx
import pytest
from a2a.client import ClientConfig, ClientFactory
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents import LlmAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agent.a2a import RemoteA2AAgent, build_agent_card, create_a2a_app
from agent.adk import AdkAgent, AdkError
from agent.base import AgentResponse
from tests.conftest import ScriptedAgent


class EchoLlm(BaseLlm):
    """Fake Gemini: answers 'echo <last user text> (<n> user turns)', streamed in two chunks."""
    model: str = "echo"

    async def generate_content_async(self, llm_request, stream=False):
        users = [c for c in llm_request.contents if c.role == "user"]
        text = f"echo {users[-1].parts[0].text} ({len(users)} user turns)"
        if stream:
            half = len(text) // 2
            for piece in (text[:half], text[half:]):
                yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=piece)]),
                                  partial=True)
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def adk_agent() -> LlmAgent:
    return LlmAgent(name="echo_agent", model=EchoLlm(), instruction="Echo the user.")


async def test_adk_agent_streams_without_duplicating_final_event():
    agent = AdkAgent(adk_agent())

    chunks = [c.content async for c in agent.stream_response("hi")]
    second = await agent.generate_response("again")
    async with agent.conversation():
        fresh = await agent.generate_response("new")

    assert len(chunks) == 2 and "".join(chunks) == "echo hi (1 user turns)"
    assert second.content == "echo again (2 user turns)"
    assert fresh.content == "echo new (1 user turns)"
    sessions = await agent.runner.session_service.list_sessions(app_name="echo_agent", user_id="user")
    assert [s.id for s in sessions.sessions] == [agent.session_id]


class BlockedLlm(BaseLlm):
    model: str = "blocked"

    async def generate_content_async(self, llm_request, stream=False):
        yield LlmResponse(error_code="SAFETY", error_message="Response blocked")


async def test_adk_error_is_raised():
    agent = AdkAgent(LlmAgent(name="blocked_agent", model=BlockedLlm()))

    with pytest.raises(AdkError, match="SAFETY: Response blocked"):
        await agent.generate_response("hi")


async def test_our_client_calls_adk_agent_served_with_to_a2a():
    app = to_a2a(adk_agent(), host="adk", port=80)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://adk:80") as http:
            remote = RemoteA2AAgent("http://adk:80", httpx_client=http)
            response = await remote.generate_response("ping")

    assert response.content == "echo ping (1 user turns)"


async def test_adk_calls_our_agent_with_remote_a2a_agent():
    ours = ScriptedAgent([AgentResponse(content="Paris")])
    card = build_agent_card(name="geo", description="Geography", url="http://ours/")
    app = create_a2a_app(ours, card)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ours") as http:
        remote = RemoteA2aAgent(name="geo", agent_card=card,
                                a2a_client_factory=ClientFactory(ClientConfig(httpx_client=http)))
        response = await AdkAgent(remote).generate_response("Capital of France?")

    assert ours.seen_histories[0][-1].content == "Capital of France?"
    assert response.content.strip() == "Paris"
