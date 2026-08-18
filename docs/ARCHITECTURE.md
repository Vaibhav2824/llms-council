"""Design rationale and architecture documentation."""

"""
LLMs COUNCIL - ARCHITECTURE DOCUMENTATION

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. DESIGN PHILOSOPHY

The LLMs Council implements a structured, agent-based governance framework
optimized for:

  • Trust and risk assessment (not accuracy optimization)
  • Transparent reasoning and deliberation
  • Separation of epistemic concerns across agents
  • Testability and mockability of LLM interactions

Key constraint: Agents deliberate, they don't vote. Each agent produces
structured reasoning for a specific epistemic role.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

2. AGENT ROLES AND EPISTEMIC RESPONSIBILITIES

┌─────────────────────────────────────────────────────────────────┐
│ GENERATOR                                                       │
├─────────────────────────────────────────────────────────────────┤
│ Epistemic Role: Production                                      │
│ Responsibility: Generate initial content/responses             │
│ Output: GeneratorOutput                                         │
│   - content: str                                                │
│   - generation_parameters: dict                                │
│   - reasoning: transparent explanation                         │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ FACT AUDITOR                                                    │
├─────────────────────────────────────────────────────────────────┤
│ Epistemic Role: Verification & Consistency                     │
│ Responsibility: Verify factual accuracy of claims              │
│ Output: FactAuditOutput                                         │
│   - claims_identified: list[str]                               │
│   - verification_results: dict[str, bool]                      │
│   - confidence: ConfidenceLevel                                │
│   - uncertainties: list[str]                                   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ ADVERSARY                                                       │
├─────────────────────────────────────────────────────────────────┤
│ Epistemic Role: Critical Examination                           │
│ Responsibility: Challenge claims, find vulnerabilities         │
│ Output: AdversaryOutput                                         │
│   - counterarguments: list[str]                                │
│   - vulnerabilities_found: list[str]                           │
│   - attack_vectors: list[str]                                  │
│   - confidence: ConfidenceLevel                                │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ UNCERTAINTY ESTIMATOR                                           │
├─────────────────────────────────────────────────────────────────┤
│ Epistemic Role: Reliability Assessment                         │
│ Responsibility: Quantify confidence and uncertainty            │
│ Output: UncertaintyEstimate                                     │
│   - uncertainty_score: float [0.0, 1.0]                        │
│   - aleatory_uncertainty: data-based uncertainty              │
│   - epistemic_uncertainty: knowledge/model uncertainty        │
│   - confidence_intervals: dict[str, (float, float)]           │
│   - sources_of_uncertainty: list[str]                          │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ JUDGE                                                           │
├─────────────────────────────────────────────────────────────────┤
│ Epistemic Role: Synthesis & Judgment                           │
│ Responsibility: Synthesize all inputs, assess risk             │
│ Output: JudgeOutput                                             │
│   - assessment_summary: str                                    │
│   - risk_level: "low" | "moderate" | "high" | "critical"      │
│   - trust_score: float [0.0, 1.0]                              │
│   - recommendations: list[str]                                 │
│   - concerns: list[str]                                        │
└─────────────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

3. EXECUTION FLOW

When council.deliberate(query) is called:

  1. Session created with unique ID and timestamp
  2. Agents executed sequentially (default order):
     Generator → Fact Auditor → Adversary → Uncertainty → Judge
  3. Each agent receives context with all prior outputs
  4. Agent produces structured AgentOutput
  5. Output added to session.outputs[agent_role]
  6. Session serializable to JSON

Each agent sees the full context chain, enabling downstream agents to
build on prior reasoning. Agents are NOT aware of future agents.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

4. KEY DESIGN DECISIONS

┌─ SEPARATION OF CONCERNS ────────────────────────────────────────┐
│ Each agent has distinct epistemic responsibility. This enables: │
│   • Different prompting strategies per role                    │
│   • Composable risk assessment                                 │
│   • Testable, independently verifiable outputs                 │
│   • Clear auditing trail                                       │
└────────────────────────────────────────────────────────────────┘

┌─ ABSTRACT LLM CLIENT ───────────────────────────────────────────┐
│ LLMClient is an abstract interface (mockable). This enables:     │
│   • Swappable LLM implementations (OpenAI, local, etc.)        │
│   • Full unit testing without API calls                         │
│   • Cost-free test runs                                        │
│   • Reproducible development                                   │
└────────────────────────────────────────────────────────────────┘

┌─ STRUCTURED OUTPUTS ───────────────────────────────────────────┐
│ All agent outputs are dataclasses with clear schemas. This      │
│ enables:                                                        │
│   • Type safety (mypy validation)                              │
│   • JSON serialization                                         │
│   • Downstream processing (metrics, dashboards)                │
│   • Schema validation                                          │
└────────────────────────────────────────────────────────────────┘

┌─ NO HARDCODED PROMPTS ──────────────────────────────────────────┐
│ Prompts live in agent.deliberate() methods or config, NOT in    │
│ business logic. This enables:                                   │
│   • Easy prompt engineering                                    │
│   • A/B testing different prompts                              │
│   • Cleaner code organization                                  │
│   • Future migration to prompt templates                       │
└────────────────────────────────────────────────────────────────┘

┌─ SEQUENTIAL EXECUTION ──────────────────────────────────────────┐
│ Agents run sequentially (not parallel) because:                │
│   • Later agents need prior reasoning                          │
│   • Deterministic reasoning chains                             │
│   • Easier to debug and trace                                  │
│   • Matches deliberation metaphor                              │
└────────────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

5. USAGE EXAMPLE

    from llms_council.orchestrator import Council
    from llms_council.agents.implementations import (
        GeneratorAgent, FactAuditorAgent, JudgeAgent
    )
    from llms_council.llm import MockLLMClient  # or OpenAIClient

    # Initialize
    llm = MockLLMClient()
    council = Council()

    # Register agents
    council.register_agents([
        GeneratorAgent(llm),
        FactAuditorAgent(llm),
        JudgeAgent(llm),
    ])

    # Run deliberation
    session = council.deliberate(
        query="Is this claim credible?",
        execution_order=[AgentRole.GENERATOR, AgentRole.JUDGE]  # optional
    )

    # Access outputs
    for role, output in session.outputs.items():
        print(f"{role}: {output.reasoning}")

    # Serialize
    data = session.get_summary()

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

6. EXTENSIBILITY

To add a new agent:

  1. Create class extending Agent
  2. Implement deliberate(context) → AgentOutput subclass
  3. Define new AgentOutput dataclass in types.py
  4. Add to agents/implementations/
  5. No changes needed to Council or other agents

To change LLM backend:

  1. Implement LLMClient abstract class
  2. Pass to agents during initialization
  3. All agents automatically use new backend

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

7. TESTING STRATEGY

• MockLLMClient provided for unit tests
• Each agent tested independently
• Council orchestration logic tested
• Output serialization verified
• No API calls required
• Full coverage possible with dataclass outputs

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
