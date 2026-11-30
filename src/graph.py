from langgraph.graph import StateGraph, START, END
from src.state import StockAnalysisState
from src.nodes import (
    ticker_node,
    fundamental_node,
    technical_node,
    news_node,
    bull_node,
    bear_node,
    moderator_node,
)

def should_continue_debate(state: StockAnalysisState) -> str:
    """Agar 2 rounds se kam debate hui hai toh wapas Bull ke paas bhejein, warna Moderator ke paas."""
    if state.get("debate_round", 1) < 2:
        return "bull_node"
    return "moderator_node"

def build_stock_graph():
    workflow = StateGraph(StockAnalysisState)

    workflow.add_node("ticker_node", ticker_node)
    workflow.add_node("fundamental_node", fundamental_node)
    workflow.add_node("technical_node", technical_node)
    workflow.add_node("news_node", news_node)
    workflow.add_node("bull_node", bull_node)
    workflow.add_node("bear_node", bear_node)
    workflow.add_node("moderator_node", moderator_node)

    workflow.add_edge(START, "ticker_node")

    # Parallel Fan-Out
    workflow.add_edge("ticker_node", "fundamental_node")
    workflow.add_edge("ticker_node", "technical_node")
    workflow.add_edge("ticker_node", "news_node")

    # Fan-In to Debate
    workflow.add_edge(["fundamental_node", "technical_node", "news_node"], "bull_node")
    workflow.add_edge("bull_node", "bear_node")

    # Conditional Edge for 2-Round Debate Loop
    workflow.add_conditional_edges(
        "bear_node",
        should_continue_debate,
        {
            "bull_node": "bull_node",
            "moderator_node": "moderator_node",
        }
    )

    workflow.add_edge("moderator_node", END)
    return workflow.compile()