from typing import Dict, Any, Optional, AsyncGenerator
import boto3
from botocore.config import Config
from .base import BaseAgent, AgentResponse, Message

class BedrockAgent(BaseAgent):
    """Agent implementation for AWS Bedrock models."""
    
    def __init__(self, model_name: str, region_name: str = "us-east-1", **kwargs):
        super().__init__(model_name, **kwargs)
        self.region_name = region_name
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=region_name,
            config=Config(retries={"max_attempts": 3})
        )
        
    def _get_model_config(self) -> Dict[str, Any]:
        """Get the model-specific configuration."""
        if "claude" in self.model_name.lower():
            return {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 4096,
                "temperature": 0.7,
            }
        elif "titan" in self.model_name.lower():
            return {
                "maxTokenCount": 4096,
                "temperature": 0.7,
            }
        elif "llama" in self.model_name.lower():
            return {
                "max_gen_len": 4096,
                "temperature": 0.7,
            }
        else:
            return {}
        
    def _format_messages(self) -> Dict[str, Any]:
        """Format messages according to the model's requirements."""
        if "claude" in self.model_name.lower():
            return {
                "messages": [
                    {"role": msg.role, "content": msg.content}
                    for msg in self.conversation_history
                ]
            }
        elif "titan" in self.model_name.lower():
            return {
                "inputText": self.conversation_history[-1].content,
                "textGenerationConfig": self._get_model_config()
            }
        elif "llama" in self.model_name.lower():
            return {
                "prompt": self.conversation_history[-1].content,
                "generation_config": self._get_model_config()
            }
        else:
            return {}
        
    async def generate_response(self, prompt: str, **kwargs) -> AgentResponse:
        """Generate a response using AWS Bedrock."""
        self.add_message("user", prompt)
        
        request_body = self._format_messages()
        request_body.update(kwargs)
        
        response = self.client.invoke_model(
            modelId=self.model_name,
            body=json.dumps(request_body)
        )
        
        response_body = json.loads(response["body"].read())
        
        if "claude" in self.model_name.lower():
            content = response_body["content"][0]["text"]
        elif "titan" in self.model_name.lower():
            content = response_body["results"][0]["outputText"]
        elif "llama" in self.model_name.lower():
            content = response_body["generation"]
        else:
            content = str(response_body)
            
        self.add_message("assistant", content)
        
        return AgentResponse(
            content=content,
            metadata={
                "model": self.model_name,
                "usage": response_body.get("usage", None)
            }
        )
    
    async def stream_response(self, prompt: str, **kwargs) -> AsyncGenerator[AgentResponse, None]:
        """Stream a response using AWS Bedrock."""
        self.add_message("user", prompt)
        
        request_body = self._format_messages()
        request_body.update(kwargs)
        
        response = self.client.invoke_model_with_response_stream(
            modelId=self.model_name,
            body=json.dumps(request_body)
        )
        
        collected_content = []
        for event in response["body"]:
            chunk = json.loads(event["chunk"]["bytes"])
            
            if "claude" in self.model_name.lower():
                if "content" in chunk:
                    content = chunk["content"][0]["text"]
                    collected_content.append(content)
                    yield AgentResponse(
                        content=content,
                        metadata={"model": self.model_name}
                    )
            elif "titan" in self.model_name.lower():
                if "outputText" in chunk:
                    content = chunk["outputText"]
                    collected_content.append(content)
                    yield AgentResponse(
                        content=content,
                        metadata={"model": self.model_name}
                    )
            elif "llama" in self.model_name.lower():
                if "generation" in chunk:
                    content = chunk["generation"]
                    collected_content.append(content)
                    yield AgentResponse(
                        content=content,
                        metadata={"model": self.model_name}
                    )
        
        full_content = "".join(collected_content)
        self.add_message("assistant", full_content) 