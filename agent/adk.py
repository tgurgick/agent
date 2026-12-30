"""Google Agent Development Kit (ADK) support.

`AdkAgent` runs an ADK agent (e.g. an `LlmAgent` on Gemini) behind this package's agent
interface, so it can be served over A2A or MCP and used as a tool. ADK agents and this
package's agents also talk to each other over A2A: serve ours with `agent.a2a.create_a2a_app`
and call it from ADK with `RemoteA2aAgent`, or serve an ADK agent with ADK's `to_a2a` and call
it with `agent.a2a.RemoteA2AAgent`. Requires the `adk` extra: `pip install "agent[adk]"`.
"""
import asyncio
from contextlib import aclosing, asynccontextmanager
from typing import Any, AsyncIterator, Optional

from google.adk.agents import BaseAgent as AdkBaseAgent
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import InMemoryRunner, Runner
from google.genai import types

from .base import AgentResponse


class AdkError(RuntimeError):
    """ADK reported that the model produced no answer, e.g. it was blocked or cut off."""


class AdkAgent:
    """An ADK agent with the same interface as this package's agents.

    ADK runs its own tool loop and keeps history in ADK sessions, one per conversation.
    Pass a `runner` to use persistent session, memory or artifact services.
    """

    def __init__(self, agent: AdkBaseAgent, *, runner: Optional[Runner] = None, user_id: str = "user"):
        self.agent = agent
        self.runner = runner or InMemoryRunner(agent=agent, app_name=agent.name)
        self.user_id = user_id
        self.session_id: Optional[str] = None
        self._lock = asyncio.Lock()

    def _session_key(self) -> dict:
        return {"app_name": self.runner.app_name, "user_id": self.user_id}

    async def _ensure_session(self) -> str:
        sessions, key = self.runner.session_service, self._session_key()
        if self.session_id is None:
            self.session_id = (await sessions.create_session(**key)).id
        elif await sessions.get_session(**key, session_id=self.session_id) is None:
            await sessions.create_session(**key, session_id=self.session_id)
        return self.session_id

    @asynccontextmanager
    async def conversation(self, context_id: Optional[str] = None) -> AsyncIterator["AdkAgent"]:
        """Use the ADK session `context_id` for turns inside. When None, a new session is used
        and deleted afterwards."""
        async with self._lock:
            saved = self.session_id
            self.session_id = context_id
            try:
                yield self
            finally:
                if context_id is None and self.session_id is not None:
                    await self.runner.session_service.delete_session(
                        **self._session_key(), session_id=self.session_id)
                self.session_id = saved

    async def stream_response(self, prompt: str, **kwargs: Any) -> AsyncIterator[AgentResponse]:
        """Stream the text ADK produces for `prompt`; extra kwargs go to `RunConfig`."""
        session_id = await self._ensure_session()
        events = self.runner.run_async(
            user_id=self.user_id,
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
            run_config=RunConfig(streaming_mode=StreamingMode.SSE, **kwargs),
        )
        streamed = False
        async with aclosing(events) as events:
            async for event in events:
                if event.error_code:
                    raise AdkError(f"{event.error_code}: {event.error_message or 'no answer'}")
                parts = event.content.parts if event.content and event.content.parts else []
                text = "".join(p.text for p in parts if p.text and not p.thought)
                if event.partial:
                    streamed = streamed or bool(text)
                elif streamed:
                    # The final event of a streamed model turn repeats the partial chunks.
                    streamed, text = False, ""
                if text:
                    yield AgentResponse(content=text, metadata={"author": event.author})

    async def generate_response(self, prompt: str, **kwargs: Any) -> AgentResponse:
        parts = [chunk.content async for chunk in self.stream_response(prompt, **kwargs)]
        return AgentResponse(content="".join(parts), metadata={"session_id": self.session_id})
