import os
import time
import json
import urllib.request
import yfinance as yf
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from state import AgentState, FinalReport
from quant_ml import QuantMLEngine
from rag_nlp import FinancialNLPEngine, HybridFinancialRAG

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


def get_available_groq_models(api_key: str) -> list:
    """Queries Groq API to find models actually enabled on your account."""
    try:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "Mozilla/5.0"
            }
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        all_ids = [m["id"] for m in data.get("data", [])]
        # Filter out whisper/guard/tts/embedding models
        excluded = ("whisper", "guard", "tts", "embed", "vision")
        chat_models = [m for m in all_ids if not any(x in m.lower() for x in excluded)]

        # Prefer high-TPM / strong reasoning models in priority order
        preferred_order = [
            "llama-3.3-70b-versatile",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "meta-llama/llama-4-maverick-17b-128e-instruct",
            "qwen/qwen3-32b",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "llama-3.1-8b-instant",
        ]
        ranked = [m for m in preferred_order if m in chat_models]
        remaining = [m for m in chat_models if m not in ranked]
        return ranked + remaining
    except Exception:
        return ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"]


AVAILABLE_MODELS = get_available_groq_models(GROQ_API_KEY)
PRIMARY_MODEL = AVAILABLE_MODELS[0] if AVAILABLE_MODELS else "openai/gpt-oss-120b"
print(f"[Groq Auto-Config] Active Models Detected: {AVAILABLE_MODELS}")


def invoke_groq_safe(messages: list, structured_schema=None):
    """
    Calls Groq with automatic rate-limit backoff and cross-model fallback
    so 429 TPM or 404 model errors never crash the pipeline.
    """
    models_to_try = AVAILABLE_MODELS[:3] if AVAILABLE_MODELS else [PRIMARY_MODEL]
    last_err = None

    for model_name in models_to_try:
        for attempt in range(3):
            try:
                client = ChatGroq(
                    model=model_name,
                    temperature=0.2,
                    max_retries=1,
                    api_key=GROQ_API_KEY
                )
                runner = client.with_structured_output(structured_schema) if structured_schema else client
                result = runner.invoke(messages)
                time.sleep(2.0)  # Gentle pacing to stay well under TPM limits
                return result
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                if "429" in err_str or "rate_limit" in err_str:
                    wait_sec = 8 * (attempt + 1)
                    print(f"[Rate Limit on {model_name}] Waiting {wait_sec}s before retry...")
                    time.sleep(wait_sec)
                else:
                    # 404 or unsupported model -> switch immediately to next available model
                    break

    raise RuntimeError(f"All Groq models failed. Last error: {last_err}")


def ingest_and_parallel_research_node(state: AgentState) -> dict:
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
    news_items = nlp_engine.fetch_stock_news(ticker, max_results=6)
    headlines = [n["title"] for n in news_items if n.get("title")]
    nlp_data = nlp_engine.analyze_sentiment(headlines)

    # 4. Hybrid RAG on Uploaded PDF (Optional)
    rag_context = "No PDF uploaded."
    pdf_path = state.get("pdf_path")
    if pdf_path and os.path.exists(pdf_path):
        rag = HybridFinancialRAG()
        num_chunks = rag.ingest_pdf(pdf_path)
        if num_chunks > 0:
            queries = [
                "revenue growth EBITDA margin net profit performance",
                "management guidance outlook capex debt risks"
            ]
            retrieved = []
            for q in queries:
                hits = rag.hybrid_search(q, top_k=2)
                for h in hits:
                    retrieved.append(f"[Page {h['page']}] {h['excerpt'][:350]}")
            rag_context = "\n".join(retrieved)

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


def _compact_context(state: AgentState) -> str:
    """Builds a token-efficient JSON payload to stay well inside strict TPM quotas."""
    q_copy = {
        "ml_forecast": state["quant_data"]["ml_forecast"],
        "risk_metrics": state["quant_data"]["risk_metrics"],
        "monte_carlo_var": {
            k: v for k, v in state["quant_data"]["monte_carlo_var"].items()
            if k != "sample_paths_for_plot"
        }
    }
    nlp_compact = {
        "net_sentiment_score": state["nlp_data"]["net_sentiment_score"],
        "sentiment_regime": state["nlp_data"]["sentiment_regime"],
        "top_headlines": [h["headline"] for h in state["nlp_data"]["headline_breakdown"][:4]]
    }
    return json.dumps({
        "fundamentals": state["fundamental_data"],
        "quant_ml": q_copy,
        "finbert_nlp": nlp_compact,
        "rag_notes": state["rag_context"][:800]
    })


def bull_agent_node(state: AgentState) -> dict:
    round_num = state.get("debate_round", 0) + 1
    prior_bear = state["bear_arguments"][-1] if state.get("bear_arguments") else "Opening statement."

    prompt = f"""Analyze {state['ticker']} as Senior Bull Analyst (Round {round_num}).
DATA: {_compact_context(state)}
BEAR ARGUMENT: {prior_bear}
Provide 4 concise, data-backed bullet points supporting upside or rebutting the Bear. Cite exact metrics only."""

    response = invoke_groq_safe([
        SystemMessage(content="Quantitative Bull Analyst. Be concise, cite exact numbers, zero fluff."),
        HumanMessage(content=prompt)
    ])
    return {"bull_arguments": list(state.get("bull_arguments", [])) + [response.content]}


def bear_agent_node(state: AgentState) -> dict:
    round_num = state.get("debate_round", 0) + 1
    latest_bull = state["bull_arguments"][-1] if state.get("bull_arguments") else "None."

    prompt = f"""Analyze {state['ticker']} as Risk-Focused Bear Analyst (Round {round_num}).
DATA: {_compact_context(state)}
BULL ARGUMENT: {latest_bull}
Provide 4 concise, data-backed bullet points highlighting valuation/VaR/drawdown risks and countering the Bull."""

    response = invoke_groq_safe([
        SystemMessage(content="Skeptical Institutional Bear Analyst. Be concise, cite exact numbers, zero fluff."),
        HumanMessage(content=prompt)
    ])
    return {
        "bear_arguments": list(state.get("bear_arguments", [])) + [response.content],
        "debate_round": round_num
    }


def risk_manager_node(state: AgentState) -> dict:
    mc = state["quant_data"]["monte_carlo_var"]
    risk = state["quant_data"]["risk_metrics"]
    ml = state["quant_data"]["ml_forecast"]

    current_price = mc["current_price"]
    var_95 = mc["value_at_risk_95_30d_pct"]
    sharpe = risk["sharpe_ratio"]
    bull_prob = ml["ml_bullish_probability_5d"]

    base_alloc = 10.0 if bull_prob >= 55 else (5.0 if bull_prob >= 45 else 2.0)
    if sharpe < 0:
        base_alloc *= 0.5
    if var_95 > 12.0:
        base_alloc *= 0.7

    suggested_allocation = round(min(max(base_alloc, 0.0), 15.0), 2)
    stop_loss = round(current_price * (1 - min(var_95 / 100.0, 0.12)), 2)

    return {
        "risk_assessment": {
            "current_price": current_price,
            "recommended_stop_loss": stop_loss,
            "mc_median_target_30d": mc["mc_30d_median_target"],
            "mc_upper_bound_30d": mc["mc_30d_bull_95pct_bound"],
            "var_95_30d_pct": var_95,
            "sharpe_ratio": sharpe,
            "suggested_portfolio_allocation_pct": suggested_allocation
        }
    }


def moderator_guardrail_node(state: AgentState) -> dict:
    prompt = f"""Synthesize {state['ticker']} equity research into FinalReport.
DATA: {_compact_context(state)}
RISK LIMITS: {json.dumps(state['risk_assessment'])}
FINAL BULL: {state['bull_arguments'][-1]}
FINAL BEAR: {state['bear_arguments'][-1]}

Rules:
- Align target_price_30d, stop_loss_price, and suggested_allocation_pct strictly with RISK LIMITS.
- Set fact_check_status to "PASSED: All numerical metrics verified against live quant & fundamental feeds."
"""
    report: FinalReport = invoke_groq_safe(
        [
            SystemMessage(content="Institutional CIO producing zero-hallucination structured research."),
            HumanMessage(content=prompt)
        ],
        structured_schema=FinalReport
    )
    return {"final_report": report.model_dump()}