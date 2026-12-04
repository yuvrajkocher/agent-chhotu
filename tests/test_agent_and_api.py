"""Mocked integration tests for BaseAgent and FastAPI backend endpoints."""
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.base_agent import AgentExecutionError, BaseAgent
from schema.agent_type import AgentType
from schema.model_provider import ModelProvider


class DummyAgent(BaseAgent):
    def __init__(self, executor: MagicMock) -> None:
        super().__init__(
            model_name="gpt-4",
            model_provider=ModelProvider.OPENAI,
            system_prompt="You are a test agent.",
            agent_type=AgentType.MASTER,
        )
        self.agent_executor = executor


class TestBaseAgentGuardrails(unittest.IsolatedAsyncioTestCase):
    async def test_generate_response_passes_recursion_limit(self) -> None:
        captured_config = {}

        async def fake_astream(_input, config=None):
            captured_config.update(config or {})
            from langchain.messages import AIMessage

            yield {"model": {"messages": [AIMessage(content="Hello!")]}}

        executor = MagicMock()
        executor.astream = fake_astream
        agent = DummyAgent(executor)

        reply = await agent.generate_response("Hi", thread_id="t-123", recursion_limit=12)
        self.assertEqual(reply, "Hello!")
        self.assertEqual(captured_config["recursion_limit"], 12)
        self.assertEqual(captured_config["configurable"]["thread_id"], "t-123")

    async def test_generate_response_raises_on_empty_stream(self) -> None:
        async def empty_astream(_input, config=None):
            if False:
                yield {}

        executor = MagicMock()
        executor.astream = empty_astream
        agent = DummyAgent(executor)

        with self.assertRaises(AgentExecutionError):
            await agent.generate_response("Hi")

    async def test_generate_response_skips_tool_call_preamble(self) -> None:
        async def tool_preamble_astream(_input, config=None):
            from langchain.messages import AIMessage, ToolMessage

            yield {
                "model": {
                    "messages": [
                        AIMessage(
                            content="Let me check that",
                            tool_calls=[{"name": "manage_swiggy_order", "args": {}, "id": "call_1"}],
                        )
                    ]
                }
            }
            yield {
                "tools": {
                    "messages": [ToolMessage(content="Paradise Biryani", tool_call_id="call_1")]
                }
            }
            yield {"model": {"messages": [AIMessage(content="Here is Paradise Biryani!")]}}

        executor = MagicMock()
        executor.astream = tool_preamble_astream
        agent = DummyAgent(executor)

        reply = await agent.generate_response("Order biryani")
        self.assertEqual(reply, "Here is Paradise Biryani!")


class TestFastAPIEndpoints(unittest.TestCase):
    def test_build_agent_input_text_and_image(self) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": "postgresql+asyncpg://u:p@localhost/db"}):
            from backend.app import _build_agent_input

        self.assertEqual(_build_agent_input("Order biryani"), "Order biryani")

        multimodal = _build_agent_input("What dish is this?", b"imgbytes", "image/png")
        self.assertIsInstance(multimodal, list)
        self.assertEqual(multimodal[0]["text"], "What dish is this?")
        self.assertTrue(multimodal[1]["image_url"]["url"].startswith("data:image/png;base64,"))


if __name__ == "__main__":
    unittest.main()
