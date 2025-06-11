from typing import Dict, Any, Optional, List
import json
from openai import AsyncOpenAI
from .base import BaseAgent, AgentResponse, Message, Tool, ToolCall, ToolResult

class OpenAIAgent(BaseAgent):
    """Agent implementation for OpenAI models."""
    
    def __init__(self, model_name: str, api_key: Optional[str] = None, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = AsyncOpenAI(api_key=api_key)
        
    def _format_tools(self) -> List[Dict[str, Any]]:
        """Format tools for OpenAI API."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters
                }
            }
            for tool in self.tools.values()
        ]
        
    async def generate_response(self, prompt: str, **kwargs) -> AgentResponse:
        """Generate a response using OpenAI's API."""
        self.add_message("user", prompt)
        
        messages = []
        for msg in self.conversation_history:
            message = {"role": msg.role, "content": msg.content}
            
            if msg.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments)
                        }
                    }
                    for tc in msg.tool_calls
                ]
            
            if msg.tool_results:
                message["tool_call_id"] = msg.tool_results[0].tool_call_id
                message["content"] = msg.tool_results[0].content
            
            messages.append(message)
        
        tools = self._format_tools() if self.tools else None
        
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tools,
            **kwargs
        )
        
        message = response.choices[0].message
        tool_calls = None
        
        if message.tool_calls:
            tool_calls = [
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments)
                )
                for tc in message.tool_calls
            ]
            
            # Execute tool calls
            tool_results = []
            for tool_call in tool_calls:
                result = await self._execute_tool_call(tool_call)
                tool_results.append(result)
            
            # Add assistant message with tool calls
            self.add_message(
                "assistant",
                message.content or "",
                tool_calls=tool_calls
            )
            
            # Add tool results
            self.add_message(
                "tool",
                "",
                tool_results=tool_results
            )
            
            # Generate final response
            final_response = await self.generate_response(
                "Please provide a final response based on the tool results."
            )
            return final_response
        
        self.add_message("assistant", message.content or "")
        
        return AgentResponse(
            content=message.content or "",
            metadata={
                "model": self.model_name,
                "usage": response.usage.dict() if response.usage else None
            },
            tool_calls=tool_calls
        )
    
    async def stream_response(self, prompt: str, **kwargs) -> AgentResponse:
        """Stream a response using OpenAI's API."""
        self.add_message("user", prompt)
        
        messages = []
        for msg in self.conversation_history:
            message = {"role": msg.role, "content": msg.content}
            
            if msg.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments)
                        }
                    }
                    for tc in msg.tool_calls
                ]
            
            if msg.tool_results:
                message["tool_call_id"] = msg.tool_results[0].tool_call_id
                message["content"] = msg.tool_results[0].content
            
            messages.append(message)
        
        tools = self._format_tools() if self.tools else None
        
        stream = await self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tools,
            stream=True,
            **kwargs
        )
        
        collected_content = []
        tool_calls = []
        
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                collected_content.append(content)
                yield AgentResponse(
                    content=content,
                    metadata={"model": self.model_name}
                )
            
            if chunk.choices[0].delta.tool_calls:
                tool_call = chunk.choices[0].delta.tool_calls[0]
                if tool_call.id:
                    tool_calls.append(ToolCall(
                        id=tool_call.id,
                        name=tool_call.function.name,
                        arguments=json.loads(tool_call.function.arguments)
                    ))
        
        if tool_calls:
            # Execute tool calls
            tool_results = []
            for tool_call in tool_calls:
                result = await self._execute_tool_call(tool_call)
                tool_results.append(result)
            
            # Add assistant message with tool calls
            self.add_message(
                "assistant",
                "".join(collected_content),
                tool_calls=tool_calls
            )
            
            # Add tool results
            self.add_message(
                "tool",
                "",
                tool_results=tool_results
            )
            
            # Generate final response
            async for chunk in self.stream_response(
                "Please provide a final response based on the tool results."
            ):
                yield chunk
        else:
            full_content = "".join(collected_content)
            self.add_message("assistant", full_content) 