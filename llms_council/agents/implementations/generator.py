"""Generator agent - produces initial content."""
from datetime import datetime
from typing import Any

from ..base import Agent
from ..types import AgentRole, GeneratorOutput


class GeneratorAgent(Agent):
    """
    Generator: Creates initial content or response.

    Role: Epistemic responsibility for production.
    """

    def __init__(self, llm_client, name: str = "Generator"):
        super().__init__(role=AgentRole.GENERATOR, llm_client=llm_client, name=name)

    def deliberate(self, context: dict[str, Any]) -> GeneratorOutput:
        """
        Generate initial content based on query.

        Args:
            context: Must contain 'query' key

        Returns:
            GeneratorOutput with generated content and reasoning
        """
        query = context.get("query", "")

        # LLM call - abstracted and mockable
        response = self.llm_client.generate(
            prompt=f"Generate a comprehensive response to: {query}",
            system_prompt="You are an expert generator creating well-researched content.",
            temperature=0.7,
            max_tokens=2000,
        )

        # `generate` returns an LLMResponse; the output field holds the text.
        content = getattr(response, "content", response)

        reasoning = f"Generated content based on query: '{query[:50]}...'. Applied domain expertise to produce comprehensive response."

        return GeneratorOutput(
            agent_role=self.role,
            timestamp=datetime.now(),
            reasoning=reasoning,
            content=content,
            generation_parameters={"temperature": 0.7, "max_tokens": 2000},
        )
