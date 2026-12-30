import asyncio
from typing import Annotated, Any, Awaitable, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from .base import AgentResponse, BaseAgent
from .mcp import AnyMCPMessage, MCPControl, MCPControlType, MCPError, MCPRequest, MCPResponse


class A2AMessage(BaseModel):
    """Base A2A message structure."""
    sender_id: str
    receiver_id: str
    content: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None
    mcp_message: Optional[Annotated[AnyMCPMessage, Field(discriminator="type")]] = None


MessageHandler = Callable[[A2AMessage], Awaitable[None]]


class A2AChannel:
    """In-process channel that routes A2A messages between registered agents."""

    def __init__(self, channel_id: str):
        self.channel_id = channel_id
        self.agents: Dict[str, Any] = {}
        self.message_handlers: Dict[str, List[MessageHandler]] = {}

    def register_agent(self, agent_id: str, agent: Any) -> None:
        """Register an agent in the channel."""
        if agent_id in self.agents:
            raise ValueError(f"Agent {agent_id} is already registered in channel {self.channel_id}")
        self.agents[agent_id] = agent

    def unregister_agent(self, agent_id: str) -> None:
        """Unregister an agent and its handlers from the channel."""
        self.agents.pop(agent_id, None)
        self.message_handlers.pop(agent_id, None)

    def add_message_handler(self, agent_id: str, handler: MessageHandler) -> None:
        """Add a message handler for an agent."""
        self.message_handlers.setdefault(agent_id, []).append(handler)

    async def send_message(self, message: A2AMessage) -> None:
        """Deliver a message to its receiver's handlers."""
        if message.receiver_id not in self.agents:
            raise ValueError(f"Agent {message.receiver_id} not found in channel")
        for handler in self.message_handlers.get(message.receiver_id, []):
            await handler(message)

    async def broadcast_message(self, message: A2AMessage) -> None:
        """Deliver a message to every agent in the channel except the sender."""
        for agent_id in list(self.agents):
            if agent_id != message.sender_id:
                await self.send_message(message.model_copy(update={"receiver_id": agent_id}))


class A2AAgent:
    """Gives any `BaseAgent` an identity on an `A2AChannel`.

    Incoming `MCPRequest`s are answered with the wrapped agent; `request()` sends one and
    awaits the reply. Other messages are kept in `inbox`.
    """

    def __init__(self, agent_id: str, agent: BaseAgent, channel: A2AChannel):
        self.agent_id = agent_id
        self.agent = agent
        self.channel = channel
        self.paused = False
        self.stopped = False
        self.inbox: List[A2AMessage] = []
        self._pending: Dict[str, asyncio.Future] = {}
        channel.register_agent(agent_id, self)
        channel.add_message_handler(agent_id, self._handle_message)

    async def generate_response(self, prompt: str, **kwargs) -> AgentResponse:
        return await self.agent.generate_response(prompt, **kwargs)

    def stream_response(self, prompt: str, **kwargs):
        return self.agent.stream_response(prompt, **kwargs)

    async def _handle_message(self, message: A2AMessage) -> None:
        mcp = message.mcp_message
        if isinstance(mcp, MCPRequest):
            await self._handle_request(message.sender_id, mcp)
        elif isinstance(mcp, (MCPResponse, MCPError)) and mcp.request_id in self._pending:
            future = self._pending.pop(mcp.request_id)
            if not future.done():
                future.set_result(mcp)
        elif isinstance(mcp, MCPControl):
            self._handle_control(mcp)
        else:
            self.inbox.append(message)

    async def _handle_request(self, sender_id: str, request: MCPRequest) -> None:
        reply: AnyMCPMessage
        if self.stopped or self.paused:
            state = "stopped" if self.stopped else "paused"
            reply = MCPError(error_code=state, error_message=f"Agent {self.agent_id} is {state}",
                             request_id=request.id)
        else:
            try:
                response = await self.agent.generate_response(
                    request.content.get("prompt", ""), **request.content.get("params", {}))
                reply = MCPResponse(content={"response": response.content},
                                    request_id=request.id, model_id=self.agent_id)
            except Exception as e:
                reply = MCPError(error_code="generation_failed", error_message=str(e),
                                 request_id=request.id)
        await self.channel.send_message(A2AMessage(
            sender_id=self.agent_id,
            receiver_id=sender_id,
            content=reply.content,
            mcp_message=reply,
        ))

    def _handle_control(self, control: MCPControl) -> None:
        if control.control_type == MCPControlType.PAUSE:
            self.paused = True
        elif control.control_type == MCPControlType.RESUME:
            self.paused = False
        elif control.control_type == MCPControlType.STOP:
            self.stopped = True
        elif control.control_type == MCPControlType.START:
            self.stopped = False
            self.paused = False
        elif control.control_type == MCPControlType.RESET:
            self.agent.clear_history()

    async def request(self, receiver_id: str, prompt: str, timeout: Optional[float] = None,
                      **params) -> AgentResponse:
        """Ask another agent to answer `prompt` and wait for its reply."""
        request = MCPRequest(content={"prompt": prompt, "params": params}, model_id=receiver_id)
        future = asyncio.get_running_loop().create_future()
        self._pending[request.id] = future

        async def send_and_wait() -> AnyMCPMessage:
            await self.send_to_agent(receiver_id, {"prompt": prompt}, mcp_message=request)
            return await future

        try:
            reply = await asyncio.wait_for(send_and_wait(), timeout)
        finally:
            self._pending.pop(request.id, None)
        if isinstance(reply, MCPError):
            raise RuntimeError(f"{reply.error_code}: {reply.error_message}")
        return AgentResponse(content=reply.content["response"], metadata={"from": receiver_id})

    async def send_to_agent(self, receiver_id: str, content: Dict[str, Any],
                            mcp_message: Optional[AnyMCPMessage] = None) -> None:
        """Send a message to a specific agent."""
        await self.channel.send_message(A2AMessage(
            sender_id=self.agent_id, receiver_id=receiver_id,
            content=content, mcp_message=mcp_message,
        ))

    async def broadcast(self, content: Dict[str, Any],
                        mcp_message: Optional[AnyMCPMessage] = None) -> None:
        """Broadcast a message to all other agents in the channel."""
        await self.channel.broadcast_message(A2AMessage(
            sender_id=self.agent_id, receiver_id="*",
            content=content, mcp_message=mcp_message,
        ))
