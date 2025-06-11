from typing import Dict, Any, Optional, List, Union, Callable, Awaitable
from pydantic import BaseModel, Field
from .base import BaseAgent, Message, AgentResponse
from .mcp import MCPMessage, MCPRequest, MCPResponse, MCPControl, MCPError

class A2AMessage(BaseModel):
    """Base A2A message structure."""
    sender_id: str
    receiver_id: str
    content: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None
    mcp_message: Optional[MCPMessage] = None

class A2AChannel:
    """Channel for A2A communication."""
    
    def __init__(self, channel_id: str):
        self.channel_id = channel_id
        self.agents: Dict[str, BaseAgent] = {}
        self.message_handlers: Dict[str, List[Callable[[A2AMessage], Awaitable[None]]]] = {}
        
    def register_agent(self, agent_id: str, agent: BaseAgent) -> None:
        """Register an agent in the channel."""
        self.agents[agent_id] = agent
        
    def unregister_agent(self, agent_id: str) -> None:
        """Unregister an agent from the channel."""
        if agent_id in self.agents:
            del self.agents[agent_id]
            
    def add_message_handler(self, agent_id: str, handler: Callable[[A2AMessage], Awaitable[None]]) -> None:
        """Add a message handler for an agent."""
        if agent_id not in self.message_handlers:
            self.message_handlers[agent_id] = []
        self.message_handlers[agent_id].append(handler)
        
    async def send_message(self, message: A2AMessage) -> None:
        """Send a message to an agent."""
        if message.receiver_id not in self.agents:
            raise ValueError(f"Agent {message.receiver_id} not found in channel")
            
        if message.receiver_id in self.message_handlers:
            for handler in self.message_handlers[message.receiver_id]:
                await handler(message)
                
    async def broadcast_message(self, message: A2AMessage) -> None:
        """Broadcast a message to all agents in the channel."""
        for agent_id in self.agents:
            broadcast_message = A2AMessage(
                sender_id=message.sender_id,
                receiver_id=agent_id,
                content=message.content,
                metadata=message.metadata,
                mcp_message=message.mcp_message
            )
            await self.send_message(broadcast_message)

class A2AAgent(BaseAgent):
    """Agent with A2A communication capabilities."""
    
    def __init__(self, agent_id: str, model_name: str, channel: A2AChannel, **kwargs):
        super().__init__(model_name, **kwargs)
        self.agent_id = agent_id
        self.channel = channel
        self.channel.register_agent(agent_id, self)
        self.channel.add_message_handler(agent_id, self._handle_message)
        
    async def _handle_message(self, message: A2AMessage) -> None:
        """Handle incoming A2A messages."""
        if message.mcp_message:
            if isinstance(message.mcp_message, MCPRequest):
                response = await self.generate_response(
                    message.mcp_message.content.get("prompt", ""),
                    **message.mcp_message.content
                )
                
                mcp_response = MCPResponse(
                    content={"response": response.content},
                    request_id=message.mcp_message.content.get("request_id", ""),
                    model_id=self.agent_id
                )
                
                reply = A2AMessage(
                    sender_id=self.agent_id,
                    receiver_id=message.sender_id,
                    content={"response": response.content},
                    mcp_message=mcp_response
                )
                
                await self.channel.send_message(reply)
                
    async def send_to_agent(self, receiver_id: str, content: Dict[str, Any], 
                          mcp_message: Optional[MCPMessage] = None) -> None:
        """Send a message to a specific agent."""
        message = A2AMessage(
            sender_id=self.agent_id,
            receiver_id=receiver_id,
            content=content,
            mcp_message=mcp_message
        )
        await self.channel.send_message(message)
        
    async def broadcast(self, content: Dict[str, Any], 
                       mcp_message: Optional[MCPMessage] = None) -> None:
        """Broadcast a message to all agents in the channel."""
        message = A2AMessage(
            sender_id=self.agent_id,
            receiver_id="*",  # Broadcast to all
            content=content,
            mcp_message=mcp_message
        )
        await self.channel.broadcast_message(message) 