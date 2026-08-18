"""Execution flow and data flow diagrams."""

"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXECUTION FLOW
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

User Query
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ Council.deliberate(query, execution_order)                   │
│   • Create session with unique ID                            │
│   • Determine agent order (default or custom)                │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ GENERATOR AGENT                                              │
│   Input: { "query": "..." }                                 │
│   Process: Generate response                                │
│   Output: GeneratorOutput                                   │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ FACT AUDITOR AGENT                                           │
│   Input: { "query": "...", "generator": GeneratorOutput }   │
│   Process: Verify claims                                    │
│   Output: FactAuditOutput                                   │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ ADVERSARY AGENT                                              │
│   Input: Prior outputs + context                            │
│   Process: Find vulnerabilities                             │
│   Output: AdversaryOutput                                   │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ UNCERTAINTY ESTIMATOR AGENT                                  │
│   Input: All prior outputs                                  │
│   Process: Quantify uncertainty                             │
│   Output: UncertaintyEstimate                               │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ JUDGE AGENT                                                  │
│   Input: All prior outputs                                  │
│   Process: Synthesize and assess risk                       │
│   Output: JudgeOutput                                       │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│ CouncilSession                                               │
│   outputs: {                                                 │
│     generator: GeneratorOutput,                              │
│     fact_auditor: FactAuditOutput,                           │
│     adversary: AdversaryOutput,                              │
│     uncertainty_estimator: UncertaintyEstimate,              │
│     judge: JudgeOutput                                       │
│   }                                                          │
│   execution_order: [roles...]                               │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
User (JSON serialized or objects)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CONTEXT FLOW (Sequential Reasoning Chain)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Initial Context:
┌─────────────────────────────────┐
│ context = {                      │
│   "query": "User question..."    │
│ }                               │
└─────────────────────────────────┘
    │
    ├─→ Generator.deliberate(context)
    │
    ▼
┌─────────────────────────────────┐
│ context = {                      │
│   "query": "...",               │
│   "generator": GeneratorOutput   │
│ }                               │
└─────────────────────────────────┘
    │
    ├─→ FactAuditor.deliberate(context)
    │
    ▼
┌─────────────────────────────────┐
│ context = {                      │
│   "query": "...",               │
│   "generator": ...,              │
│   "fact_auditor": FactAuditOut.. │
│ }                               │
└─────────────────────────────────┘
    │
    ├─→ Adversary.deliberate(context)
    │
    ▼
[... and so on for each agent]

KEY: Each agent sees FULL reasoning chain from prior agents.
     This enables context-aware, cumulative deliberation.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AGENT OUTPUT HIERARCHY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            ┌──────────────────────────┐
            │ AgentOutput (base)       │
            │ - agent_role             │
            │ - timestamp              │
            │ - reasoning              │
            │ - metadata               │
            │ - to_dict()              │
            └──────────────────────────┘
                        ▲
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        │               │               │
        ▼               ▼               ▼
    Generator      FactAudit       Adversary
    Output          Output          Output
    ├─ content      ├─ claims      ├─ counterargs
    └─ params       ├─ verified     └─ vulnerabilities
                    └─ confidence

    ┌─────────────────────────────────────┐
    │ UncertaintyEstimate                 │
    ├─ uncertainty_score                 │
    ├─ aleatory_uncertainty              │
    ├─ epistemic_uncertainty             │
    └─ confidence_intervals              │
    └─────────────────────────────────────┘

    ┌─────────────────────────────────────┐
    │ JudgeOutput                         │
    ├─ risk_level                        │
    ├─ trust_score                       │
    ├─ recommendations                   │
    └─ concerns                          │
    └─────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CLASS DEPENDENCY GRAPH
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

┌──────────────┐
│ LLMClient    │ (Abstract interface)
│   •generate()│
│   •parse_json│
└──────────────┘
        ▲
        │ "uses"
        │
        ├─────────────────────┬──────────────────────┐
        │                     │                      │
    ┌───────────────┐  ┌──────────────┐  ┌───────────────────┐
    │ Generator     │  │ FactAuditor  │  │ Uncertainty       │
    │ Agent         │  │ Agent        │  │ Estimator Agent   │
    └───────────────┘  └──────────────┘  └───────────────────┘
            │                │                      │
            └────────────┬───┴──────────────────────┘
                         │
                    ┌────▼────────┐
                    │ Agent       │ (Abstract base)
                    │  •deliberate│
                    └─────────────┘


                    ┌──────────────┐
                    │  Council     │
                    │ •agents[]    │
                    │ •deliberate()│
                    └──────────────┘
                            │
                    "orchestrates"
                            │
                    ┌───────▼────────┐
                    │ CouncilSession │
                    │ •outputs[]     │
                    │ •get_summary() │
                    └────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ERROR HANDLING & EDGE CASES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Scenario 1: Duplicate Agent Registration
  council.register_agent(GeneratorAgent)
  council.register_agent(GeneratorAgent)  ← ValueError: already registered

Scenario 2: Deliberate with no agents
  council.deliberate("query")  ← ValueError: No agents registered

Scenario 3: Agent not in execution order
  If AgentRole.JUDGE not registered but specified in execution_order
  → Silently skipped (graceful degradation)

Scenario 4: Missing context keys
  Each agent checks context.get("key", default_value)
  → No errors, but potentially degraded output

Scenario 5: LLM call fails (in real implementation)
  → Bubble up to caller (for now)
  → Future: Implement retry logic and fallbacks

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
