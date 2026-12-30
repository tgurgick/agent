"""Agent2Agent protocol support (A2A spec 1.0) through the official `a2a-sdk`.

`create_a2a_app` serves any agent as an A2A server, and `RemoteA2AAgent` calls any A2A
agent (including Google ADK agents) with the same interface as a local agent.
Requires the `a2a` extra: `pip install "agent[a2a]"`.
"""
import asyncio
import re
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional, Tuple, Union

import httpx
from a2a.client import Client, ClientConfig, create_client
from a2a.helpers import (
    get_artifact_text,
    get_message_text,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Role,
    SendMessageRequest,
    TaskState,
    TaskStatus,
)
from starlette.applications import Starlette

from .base import AgentResponse, ChatAgent

PROTOCOL_VERSION = "1.0"
ANSWER_ARTIFACT = "answer"
_STATUS_KEY = "status"

_FAILED_STATES = {TaskState.TASK_STATE_FAILED, TaskState.TASK_STATE_REJECTED, TaskState.TASK_STATE_CANCELED}
_INTERRUPTED_STATES = {TaskState.TASK_STATE_INPUT_REQUIRED, TaskState.TASK_STATE_AUTH_REQUIRED}


class A2AError(RuntimeError):
    """The remote agent failed, rejected or canceled the task."""


def build_agent_card(*, name: str, description: str, url: str, version: str = "1.0.0",
                     skills: Optional[Iterable[AgentSkill]] = None, streaming: bool = True) -> AgentCard:
    """An Agent Card for a text-in, text-out agent served over JSON-RPC at `url`."""
    return AgentCard(
        name=name,
        description=description,
        version=version,
        supported_interfaces=[
            AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version=PROTOCOL_VERSION)
        ],
        capabilities=AgentCapabilities(streaming=streaming),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=list(skills) if skills else [AgentSkill(
            id=re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "chat",
            name=name,
            description=description,
            tags=["chat"],
        )],
    )


class ChatAgentExecutor(AgentExecutor):
    """Answers A2A tasks with a `ChatAgent`.

    Each A2A context id gets its own conversation, and the answer is streamed as chunks of
    one text artifact. Agent errors fail the task with the error message.
    """

    def __init__(self, agent: ChatAgent):
        self.agent = agent

    async def execute(self, context: RequestContext, event_queue: Any) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        artifact_id = uuid.uuid4().hex
        sent_any = False
        pending: Optional[str] = None

        async def send(text: str, last: bool) -> None:
            nonlocal sent_any
            await updater.add_artifact([new_text_part(text)], artifact_id=artifact_id, name=ANSWER_ARTIFACT,
                                       append=sent_any, last_chunk=last)
            sent_any = True

        try:
            async with self.agent.conversation(task.context_id):
                async for chunk in self.agent.stream_response(context.get_user_input()):
                    if pending is not None:
                        await send(pending, last=False)
                    pending = chunk.content
        except Exception as e:
            await updater.failed(updater.new_agent_message([new_text_part(str(e) or type(e).__name__)]))
            return
        await send(pending or "", last=True)
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: Any) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def create_a2a_app(agent: ChatAgent, agent_card: AgentCard, *, task_store: Optional[TaskStore] = None,
                   rpc_path: str = "/") -> Starlette:
    """A Starlette app serving `agent` over A2A JSON-RPC, with its Agent Card at
    `/.well-known/agent-card.json`. Run it with any ASGI server, e.g. uvicorn."""
    handler = DefaultRequestHandler(
        agent_executor=ChatAgentExecutor(agent),
        task_store=task_store or InMemoryTaskStore(),
        agent_card=agent_card,
    )
    return Starlette(routes=create_agent_card_routes(agent_card) + create_jsonrpc_routes(handler, rpc_path))


def _status_text(status: TaskStatus) -> str:
    return get_message_text(status.message, "") if status.HasField("message") else ""


class RemoteA2AAgent:
    """A remote A2A agent with the same interface as local agents.

    `agent` is the agent's base URL (its card is fetched from the well-known path) or its
    `AgentCard`. Turns continue the same A2A context until `conversation()` switches it.
    Pass `httpx_client` to control timeouts and auth, or to reach an in-process app through
    `httpx.ASGITransport`.
    """

    def __init__(self, agent: Union[str, AgentCard], *, httpx_client: Optional[httpx.AsyncClient] = None,
                 streaming: bool = True, timeout: float = 120.0):
        self.agent = agent
        self.streaming = streaming
        self.context_id: Optional[str] = None
        self._task_id: Optional[str] = None
        self._owns_http = httpx_client is None
        self._http = httpx_client or httpx.AsyncClient(timeout=timeout)
        self._client: Optional[Client] = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> "RemoteA2AAgent":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()
        self._client = None

    async def _get_client(self) -> Client:
        if self._client is None:
            config = ClientConfig(httpx_client=self._http, streaming=self.streaming)
            self._client = await create_client(self.agent, client_config=config)
        return self._client

    @asynccontextmanager
    async def conversation(self, context_id: Optional[str] = None) -> AsyncIterator["RemoteA2AAgent"]:
        """Use the A2A context `context_id` (a new one when None) for turns inside."""
        async with self._lock:
            saved = self.context_id, self._task_id
            self.context_id, self._task_id = context_id, None
            try:
                yield self
            finally:
                self.context_id, self._task_id = saved

    def _track(self, status: TaskStatus, task_id: str) -> str:
        text = _status_text(status)
        if status.state in _FAILED_STATES:
            self._task_id = None
            raise A2AError(text or TaskState.Name(status.state))
        self._task_id = task_id if status.state in _INTERRUPTED_STATES else None
        return text

    async def _chunks(self, prompt: str) -> AsyncIterator[Tuple[str, str, bool]]:
        """(key, text, append) for each piece of the answer. Pieces with the same key are parts
        of one artifact; a piece with append=False replaces earlier pieces with its key."""
        client = await self._get_client()
        message = new_text_message(prompt, role=Role.ROLE_USER, context_id=self.context_id,
                                   task_id=self._task_id)
        streamed = False
        async for event in client.send_message(SendMessageRequest(message=message)):
            kind = event.WhichOneof("payload")
            chunks: List[Tuple[str, str, bool]] = []
            if kind == "message":
                self.context_id = event.message.context_id or self.context_id
                chunks.append((event.message.message_id, get_message_text(event.message, ""), False))
            elif kind == "artifact_update":
                artifact, append = event.artifact_update.artifact, event.artifact_update.append
                chunks.append((artifact.artifact_id, get_artifact_text(artifact, ""), append))
            elif kind == "status_update":
                status = event.status_update.status
                status_text = self._track(status, event.status_update.task_id)
                if status.state in _INTERRUPTED_STATES:
                    chunks.append((_STATUS_KEY, status_text, False))
            elif kind == "task":
                task = event.task
                self.context_id = task.context_id or self.context_id
                status_text = self._track(task.status, task.id)
                if not streamed:
                    chunks.extend((a.artifact_id, get_artifact_text(a, ""), False) for a in task.artifacts)
                    if task.status.state in _INTERRUPTED_STATES or (
                            not task.artifacts and task.status.state != TaskState.TASK_STATE_WORKING):
                        chunks.append((_STATUS_KEY, status_text, False))
            for chunk in chunks:
                if chunk[1]:
                    streamed = True
                    yield chunk

    async def stream_response(self, prompt: str, **kwargs: Any) -> AsyncIterator[AgentResponse]:
        """Stream the answer. A peer replacing an artifact it already sent shows up as new
        chunks; `generate_response` returns only the final version."""
        async for key, text, append in self._chunks(prompt):
            yield AgentResponse(content=text, metadata={"context_id": self.context_id, "artifact_id": key,
                                                        "append": append})

    async def generate_response(self, prompt: str, **kwargs: Any) -> AgentResponse:
        pieces: Dict[str, str] = {}
        async for key, text, append in self._chunks(prompt):
            pieces[key] = pieces.get(key, "") + text if append else text
        return AgentResponse(content="\n".join(pieces.values()), metadata={"context_id": self.context_id})
