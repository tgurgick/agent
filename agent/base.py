from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Callable, Union
from pydantic import BaseModel, Field

class Tool(BaseModel):
    """Represents a tool that can be called by the agent."""
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable

class ToolCall(BaseModel):
    """Represents a tool call request from the model."""
    id: str
    name: str
    arguments: Dict[str, Any]

class ToolResult(BaseModel):
    """Represents the result of a tool call."""
    tool_call_id: str
    content: str
    metadata: Optional[Dict[str, Any]] = None

class Message(BaseModel):
    """Represents a message in a conversation."""
    role: str
    content: str
    metadata: Optional[Dict[str, Any]] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_results: Optional[List[ToolResult]] = None

class AgentResponse(BaseModel):
    """Represents a response from the agent."""
    content: str
    metadata: Optional[Dict[str, Any]] = None
    tool_calls: Optional[List[ToolCall]] = None

class BaseAgent(ABC):
    """Base class for all agents."""
    
    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name
        self.conversation_history: List[Message] = []
        self.tools: Dict[str, Tool] = {}
        self.config = kwargs

    def add_message(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None,
                   tool_calls: Optional[List[ToolCall]] = None,
                   tool_results: Optional[List[ToolResult]] = None) -> None:
        """Add a message to the conversation history."""
        message = Message(
            role=role,
            content=content,
            metadata=metadata,
            tool_calls=tool_calls,
            tool_results=tool_results
        )
        self.conversation_history.append(message)

    def register_tool(self, tool: Tool) -> None:
        """Register a tool that can be called by the agent."""
        self.tools[tool.name] = tool

    def clear_history(self) -> None:
        """Clear the conversation history."""
        self.conversation_history = []

    async def _execute_tool_call(self, tool_call: ToolCall) -> ToolResult:
        """Execute a tool call and return the result."""
        if tool_call.name not in self.tools:
            raise ValueError(f"Tool {tool_call.name} not found")
        
        tool = self.tools[tool_call.name]
        try:
            result = await tool.function(**tool_call.arguments)
            return ToolResult(
                tool_call_id=tool_call.id,
                content=str(result),
                metadata={"success": True}
            )
        except Exception as e:
            return ToolResult(
                tool_call_id=tool_call.id,
                content=str(e),
                metadata={"success": False, "error": str(e)}
            )

    @abstractmethod
    async def generate_response(self, prompt: str, **kwargs) -> AgentResponse:
        """Generate a response based on the prompt and conversation history."""
        pass

    @abstractmethod
    async def stream_response(self, prompt: str, **kwargs) -> AgentResponse:
        """Stream a response based on the prompt and conversation history."""
        pass 