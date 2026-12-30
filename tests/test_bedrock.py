from contextlib import aclosing
from unittest.mock import MagicMock

from agent.bedrock_agent import BedrockAgent
from tests.conftest import add_tool


def converse_output(*content, stop="end_turn"):
    return {"output": {"message": {"role": "assistant", "content": list(content)}},
            "stopReason": stop, "usage": {"inputTokens": 1, "outputTokens": 1}}


async def test_converse_with_tools():
    client = MagicMock()
    client.converse.side_effect = [
        converse_output({"toolUse": {"toolUseId": "u1", "name": "add", "input": {"a": 5, "b": 5}}},
                        stop="tool_use"),
        converse_output({"text": "ten"}),
    ]
    agent = BedrockAgent("anthropic.claude-test", client=client, system_prompt="sys", max_tokens=50)
    agent.register_tool(add_tool())

    response = await agent.generate_response("5+5")

    assert response.content == "ten"
    first = client.converse.call_args_list[0].kwargs
    assert first["system"] == [{"text": "sys"}]
    assert first["inferenceConfig"] == {"maxTokens": 50}
    assert first["toolConfig"]["tools"][0]["toolSpec"]["name"] == "add"
    sent = client.converse.call_args_list[1].kwargs["messages"]
    assert sent[1] == {"role": "assistant", "content": [
        {"toolUse": {"toolUseId": "u1", "name": "add", "input": {"a": 5, "b": 5}}}]}
    assert sent[2]["content"][0]["toolResult"] == {
        "toolUseId": "u1", "content": [{"text": "10"}], "status": "success"}


async def test_converse_stream():
    client = MagicMock()
    client.converse_stream.return_value = {"stream": iter([
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Hel"}}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "lo"}}},
        {"messageStop": {"stopReason": "end_turn"}},
    ])}
    agent = BedrockAgent("meta.llama-test", client=client)

    chunks = [c.content async for c in agent.stream_response("hi")]

    assert chunks == ["Hel", "lo"]
    assert agent.conversation_history[-1].content == "Hello"
    assert "toolConfig" not in client.converse_stream.call_args.kwargs


async def test_stopping_stream_early_closes_event_stream():
    events = MagicMock()
    events.__iter__.return_value = iter([
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "a"}}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "b"}}},
    ])
    del events.aclose
    client = MagicMock()
    client.converse_stream.return_value = {"stream": events}
    agent = BedrockAgent("meta.llama-test", client=client)

    async with aclosing(agent.stream_response("hi")) as chunks:
        async for _ in chunks:
            break

    events.close.assert_called_once()
