from langgraph.graph import StateGraph, START, END
from state import AgentState
from nodes import (
    ingest_and_parallel_research_node,
    bull_agent_node,
    bear_agent_node,
    risk_manager_node,
    moderator_guardrail_node
)


def should_continue_debate(state: AgentState) -> str:
    """
    Conditional edge: Run 2 full rounds of Bull vs Bear adversarial rebuttal
    before moving to Risk Manager.
    """
    if state.get("debate_round", 0) < 2:
        return "continue_debate"
    return "to_risk_manager"


def build_financial_graph():
    workflow = StateGraph(AgentState)

    # Add Nodes
    workflow.add_node("research_engine", ingest_and_parallel_research_node)
    workflow.add_node("bull_agent", bull_agent_node)
    workflow.add_node("bear_agent", bear_agent_node)
    workflow.add_node("risk_manager", risk_manager_node)
    workflow.add_node("moderator_cio", moderator_guardrail_node)

    # Define Edges
    workflow.add_edge(START, "research_engine")
    workflow.add_edge("research_engine", "bull_agent")
    workflow.add_edge("bull_agent", "bear_agent")

    # Cyclic Debate Loop (2 Rounds)
    workflow.add_conditional_edges(
        "bear_agent",
        should_continue_debate,
        {
            "continue_debate": "bull_agent",
            "to_risk_manager": "risk_manager"
        }
    )

    workflow.add_edge("risk_manager", "moderator_cio")
    workflow.add_edge("moderator_cio", END)

    return workflow.compile()


# Quick end-to-end backend test
if __name__ == "__main__":
    import json

    app_graph = build_financial_graph()
    result = app_graph.invoke({"ticker": "RELIANCE", "pdf_path": None})
    print("\n=== FINAL CIO REPORT ===")
    print(json.dumps(result["final_report"], indent=2))