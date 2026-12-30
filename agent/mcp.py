"""Model Control Protocol: message types agents exchange over an A2A channel.

Not related to Anthropic's Model Context Protocol.
"""
import uuid
from enum import Enum
from typing import Any, Dict, Literal, Optional, Union

from pydantic import BaseModel, Field


class MCPMessageType(str, Enum):
    """Types of MCP messages."""
    REQUEST = "request"
    RESPONSE = "response"
    ERROR = "error"
    CONTROL = "control"


class MCPControlType(str, Enum):
    """Types of MCP control messages."""
    START = "start"
    STOP = "stop"
    PAUSE = "pause"
    RESUME = "resume"
    RESET = "reset"


class MCPMessage(BaseModel):
    """Base MCP message structure."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: MCPMessageType
    content: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None


class MCPRequest(MCPMessage):
    """MCP request message. `content["prompt"]` is the prompt; optional `content["params"]`
    are passed to the model call."""
    type: Literal[MCPMessageType.REQUEST] = MCPMessageType.REQUEST
    content: Dict[str, Any] = Field(..., description="Request content")
    model_id: str = Field(..., description="Target model ID")
    session_id: Optional[str] = Field(None, description="Session ID for tracking")


class MCPResponse(MCPMessage):
    """MCP response message."""
    type: Literal[MCPMessageType.RESPONSE] = MCPMessageType.RESPONSE
    content: Dict[str, Any] = Field(..., description="Response content")
    request_id: str = Field(..., description="ID of the request being responded to")
    model_id: str = Field(..., description="ID of the responding model")


class MCPControl(MCPMessage):
    """MCP control message."""
    type: Literal[MCPMessageType.CONTROL] = MCPMessageType.CONTROL
    control_type: MCPControlType
    content: Dict[str, Any] = Field(default_factory=dict)
    target_model: Optional[str] = None


class MCPError(MCPMessage):
    """MCP error message."""
    type: Literal[MCPMessageType.ERROR] = MCPMessageType.ERROR
    error_code: str
    error_message: str
    content: Dict[str, Any] = Field(default_factory=dict)
    request_id: Optional[str] = None


AnyMCPMessage = Union[MCPRequest, MCPResponse, MCPControl, MCPError]
