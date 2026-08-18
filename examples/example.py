"""Example usage of the LLMs Council framework."""

from llms_council.agents.implementations import (
    AdversaryAgent,
    FactAuditorAgent,
    GeneratorAgent,
    JudgeAgent,
    UncertaintyEstimatorAgent,
)
from llms_council.llm import MockLLMClient
from llms_council.orchestrator import Council


def main():
    """Run a complete council deliberation example."""

    # Initialize mock LLM client
    llm = MockLLMClient()

    # Create council
    council = Council()

    # Register all agents
    agents = [
        GeneratorAgent(llm),
        FactAuditorAgent(llm),
        AdversaryAgent(llm),
        UncertaintyEstimatorAgent(llm),
        JudgeAgent(llm),
    ]
    council.register_agents(agents)

    # Run deliberation
    query = "What are the implications of AI regulation on innovation?"
    session = council.deliberate(query)

    # Display results
    print(f"\n{'='*60}")
    print(f"Council Deliberation Session: {session.session_id}")
    print(f"{'='*60}")
    print(f"Query: {session.query}\n")

    for role in session.execution_order:
        output = session.outputs[role]
        print(f"\n{'-'*60}")
        print(f"Agent: {output.agent_role.value.upper()}")
        print(f"{'-'*60}")
        print(f"Reasoning:\n{output.reasoning}\n")

        # Display role-specific output
        if hasattr(output, "content"):
            print(f"Content: {output.content[:200]}...\n")
        elif hasattr(output, "confidence"):
            print(f"Confidence: {output.confidence.value}")
            if hasattr(output, "vulnerabilities_found"):
                print(f"Vulnerabilities: {len(output.vulnerabilities_found)}")
        elif hasattr(output, "uncertainty_score"):
            print(f"Uncertainty Score: {output.uncertainty_score:.2f}")
            print(f"Epistemic Uncertainty: {output.epistemic_uncertainty:.2f}")
        elif hasattr(output, "risk_level"):
            print(f"Risk Level: {output.risk_level}")
            print(f"Trust Score: {output.trust_score:.2f}")

    # Export session as JSON
    session_data = session.get_summary()
    print(f"\n{'='*60}")
    print("Session Summary (serializable):")
    print(f"{'='*60}")
    print(f"Execution order: {session_data['execution_order']}")
    print(f"Number of outputs: {len(session_data['outputs'])}")


if __name__ == "__main__":
    main()
