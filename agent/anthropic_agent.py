from typing import Dict, Any, Optional
import anthropic
from .base import BaseAgent, AgentResponse, Message

class AnthropicAgent(BaseAgent):
    """Agent implementation for Anthropic's Claude models."""
    
    def __init__(self, model_name: str, api_key: Optional[str] = None, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        
    async def generate_response(self, prompt: str, **kwargs) -> AgentResponse:
        """Generate a response using Anthropic's API."""
        self.add_message("user", prompt)
        
        # Convert conversation history to Anthropic's format
        messages = []
        for msg in self.conversation_history:
            if msg.role == "user":
                messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                messages.append({"role": "assistant", "content": msg.content})
        
        response = await self.client.messages.create(
            model=self.model_name,
            messages=messages,
            **kwargs
        )
        
        content = response.content[0].text
        self.add_message("assistant", content)
        
        return AgentResponse(
            content=content,
            metadata={
                "model": self.model_name,
                "usage": {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens
                }
            }
        )
    
    async def stream_response(self, prompt: str, **kwargs) -> AgentResponse:
        """Stream a response using Anthropic's API."""
        self.add_message("user", prompt)
        
        messages = []
        for msg in self.conversation_history:
            if msg.role == "user":
                messages.append({"role": "user", "content": msg.content})
            elif msg.role == "assistant":
                messages.append({"role": "assistant", "content": msg.content})
        
        stream = await self.client.messages.create(
            model=self.model_name,
            messages=messages,
            stream=True,
            **kwargs
        )
        
        collected_content = []
        async for chunk in stream:
            if chunk.type == "content_block_delta":
                content = chunk.delta.text
                collected_content.append(content)
                yield AgentResponse(
                    content=content,
                    metadata={"model": self.model_name}
                )
        
        full_content = "".join(collected_content)
        self.add_message("assistant", full_content) 