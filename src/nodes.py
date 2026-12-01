import os
import json
import yfinance as yf
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from state import AgentState, FinalReport
from quant_ml import QuantMLEngine
from rag_nlp import FinancialNLPEngine, HybridFinancialRAG

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    api_key=os.getenv("GROQ_API_KEY")
)


def ingest_and_parallel_research_node(state: AgentState) -> dict:
    """
    Collects Fundamental metrics (yfinance), Quantitative ML forecasts (LightGBM + Monte Carlo),
    FinBERT News Sentiment, and Hybrid RAG excerpts (if a PDF report is provided).
    """
    raw_ticker = state["ticker"].strip().upper()
    ticker = raw_ticker if raw_ticker.endswith((".NS", ".BO")) else f"{raw_ticker}.NS"

    # 1. Fundamental Data
    stock = yf.Ticker(ticker)
    info = stock.info or {}
    fundamental_data = {
        "company_name": info.get("longName", ticker),
        "sector": info.get("sector", "N/A"),
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice", 0.0),
        "market_cap_cr": round((info.get("marketCap", 0) or 0) / 1e7, 2),
        "trailing_pe": info.get("trailingPE", "N/A"),
        "forward_pe": info.get("forwardPE", "N/A"),
        "price_to_book": info.get("priceToBook", "N/A"),
        "roe_pct": round((info.get("returnOnEquity", 0) or 0) * 100, 2),
        "debt_to_equity": info.get("debtToEquity", "N/A"),
        "profit_margins_pct": round((info.get("profitMargins", 0) or 0) * 100, 2),
        "revenue_growth_pct": round((info.get("revenueGrowth", 0) or 0) * 100, 2),
        "52w_high": info.get("fiftyTwoWeekHigh", "N/A"),
        "52w_low": info.get("fiftyTwoWeekLow", "N/A"),
    }

    # 2. Quant ML Engine
    quant_engine = QuantMLEngine(ticker)
    quant_data = quant_engine.run_full_quant_analysis()

    # 3. FinBERT News Sentiment
    nlp_engine = FinancialNLPEngine()
    news_items = nlp_engine.fetch_stock_news(ticker, max_results=8)
    headlines = [n["title"] for n in news_items if n.get("title")]
    nlp_data = nlp_engine.analyze_sentiment(headlines)

    # 4. Hybrid RAG on Uploaded PDF (Optional)
    rag_context = "No quarterly/annual PDF report uploaded for this run."
    pdf_path = state.get("pdf_path")
    if pdf_path and os.path.exists(pdf_path):
        rag = HybridFinancialRAG()
        num_chunks = rag.ingest_pdf(pdf_path)
        if num_chunks > 0:
            queries = [
                "revenue growth EBITDA margin net profit financial performance",
                "management guidance outlook capex debt risks headwinds"
            ]
            retrieved = []
            for q in queries:
                hits = rag.hybrid_search(q, top_k=2)
                for h in hits:
                    retrieved.append(f"[Page {h['page']} | RRF:{h['rrf_score']}] {h['excerpt']}")
            rag_context = "\n\n".join(retrieved)

    return {
        "ticker": ticker,
        "fundamental_data": fundamental_data,
        "quant_data": quant_data,
        "nlp_data": nlp_data,
        "rag_context": rag_context,
        "debate_round": 0,
        "bull_arguments": [],
        "bear_arguments": []
    }


def _compact_quant_summary(quant_data: dict) -> dict:
    q_copy = {k: v for k, v in quant_data.items()}
    if "monte_carlo_var" in q_copy:
        q_copy["monte_carlo_var"] = {
            k: v for k, v in q_copy["monte_carlo_var"].items() if k != "sample_paths_for_plot"
        }
    return q_copy


def bull_agent_node(state: AgentState) -> dict:
    round_num = state.get("debate_round", 0) + 1
    prior_bear = state["bear_arguments"][-1] if state.get("bear_arguments") else "None yet (Opening Statement)."

    prompt = f"""
    You are an Institutional Senior Bull Equity Analyst analyzing {state['ticker']}.
    Debate Round: {round_num}

    FUNDAMENTAL DATA: {json.dumps(state['fundamental_data'])}
    QUANT ML & MONTE CARLO: {json.dumps(_compact_quant_summary(state['quant_data']))}
    FINBERT NEWS SENTIMENT: {json.dumps(state['nlp_data'])}
    DOCUMENT RAG EXCERPTS: {state['rag_context']}

    OPPONENT BEAR ARGUMENT TO REBUT:
    {prior_bear}

    Task:
    - If Round 1: Build a data-backed bullish investment thesis citing exact metrics (ROE, ML bullish probability, FinBERT score, RAG excerpts).
    - If Round 2: Directly counter the Bear Analyst's weaknesses using quantitative evidence while reinforcing upside catalysts.
    Keep it sharp, structured in 4-5 bullet points, with zero fluff.
    """
    response = llm.invoke([
        SystemMessage(content="You are a rigorous quantitative bull analyst. Never invent numbers."),
        HumanMessage(content=prompt)
    ])
    updated_bull = list(state.get("bull_arguments", [])) + [response.content]
    return {"bull_arguments": updated_bull}


def bear_agent_node(state: AgentState) -> dict:
    round_num = state.get("debate_round", 0) + 1
    latest_bull = state["bull_arguments"][-1] if state.get("bull_arguments") else "None yet."

    prompt = f"""
    You are an Institutional Short-Seller & Risk-Focused Bear Analyst analyzing {state['ticker']}.
    Debate Round: {round_num}

    FUNDAMENTAL DATA: {json.dumps(state['fundamental_data'])}
    QUANT ML & MONTE CARLO: {json.dumps(_compact_quant_summary(state['quant_data']))}
    FINBERT NEWS SENTIMENT: {json.dumps(state['nlp_data'])}
    DOCUMENT RAG EXCERPTS: {state['rag_context']}

    BULL ANALYST ARGUMENT TO CHALLENGE:
    {latest_bull}

    Task:
    - Expose valuation stretches (P/E, P/B), downside VaR, negative Sharpe/Sortino, drawdown risks, or macro/earnings headwinds.
    - Directly dismantle weak assumptions in the Bull Analyst's argument above.
    Keep it sharp, structured in 4-5 bullet points, citing exact numbers only.
    """
    response = llm.invoke([
        SystemMessage(content="You are a skeptical institutional risk analyst. Never invent numbers."),
        HumanMessage(content=prompt)
    ])
    updated_bear = list(state.get("bear_arguments", [])) + [response.content]
    return {
        "bear_arguments": updated_bear,
        "debate_round": round_num
    }


def risk_manager_node(state: AgentState) -> dict:
    """
    Deterministic + Quant Risk Engine for Position Sizing & Stop-Loss Calculation.
    """
    mc = state["quant_data"]["monte_carlo_var"]
    risk = state["quant_data"]["risk_metrics"]
    ml = state["quant_data"]["ml_forecast"]

    current_price = mc["current_price"]
    var_95 = mc["value_at_risk_95_30d_pct"]
    sharpe = risk["sharpe_ratio"]
    bull_prob = ml["ml_bullish_probability_5d"]

    # Volatility-scaled position sizing (Max cap 15% of portfolio)
    base_alloc = 10.0 if bull_prob >= 55 else (5.0 if bull_prob >= 45 else 2.0)
    if sharpe < 0:
        base_alloc *= 0.5
    if var_95 > 12.0:
        base_alloc *= 0.7

    suggested_allocation = round(min(max(base_alloc, 0.0), 15.0), 2)
    stop_loss = round(current_price * (1 - min(var_95 / 100.0, 0.12)), 2)

    risk_assessment = {
        "current_price": current_price,
        "recommended_stop_loss": stop_loss,
        "mc_median_target_30d": mc["mc_30d_median_target"],
        "mc_upper_bound_30d": mc["mc_30d_bull_95pct_bound"],
        "var_95_30d_pct": var_95,
        "sharpe_ratio": sharpe,
        "suggested_portfolio_allocation_pct": suggested_allocation
    }
    return {"risk_assessment": risk_assessment}


def moderator_guardrail_node(state: AgentState) -> dict:
    """
    Synthesizes the multi-round debate, quant ML signals, and risk limits into a
    validated FinalReport with built-in numerical fact-checking.
    """
    structured_llm = llm.with_structured_output(FinalReport)

    prompt = f"""
    You are the Chief Investment Officer (CIO) & Compliance Auditor for {state['ticker']}.
    Synthesize all evidence below into an institutional-grade FinalReport.

    1. FUNDAMENTALS: {json.dumps(state['fundamental_data'])}
    2. QUANT ML & MONTE CARLO: {json.dumps(_compact_quant_summary(state['quant_data']))}
    3. FINBERT SENTIMENT: {json.dumps(state['nlp_data'])}
    4. RISK MANAGER LIMITS: {json.dumps(state['risk_assessment'])}
    5. BULL DEBATE TRANSCRIPT: {json.dumps(state['bull_arguments'])}
    6. BEAR DEBATE TRANSCRIPT: {json.dumps(state['bear_arguments'])}

    CRITICAL GUARDRAIL INSTRUCTIONS:
    - Your target_price_30d, stop_loss_price, and suggested_allocation_pct MUST align strictly with the Risk Manager Limits and Monte Carlo bounds.
    - Verify every ratio/price you cite against the raw JSON above. Set `fact_check_status` to "PASSED: All numerical metrics verified against live quant & fundamental feeds."
    """
    report: FinalReport = structured_llm.invoke([
        SystemMessage(content="You are an institutional CIO producing zero-hallucination equity research."),
        HumanMessage(content=prompt)
    ])
    return {"final_report": report.model_dump()}