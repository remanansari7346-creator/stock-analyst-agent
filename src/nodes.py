import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from src.state import StockAnalysisState, FinalReport
from src.tools import normalize_ticker, fetch_fundamentals, fetch_technicals, fetch_news

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)

def ticker_node(state: StockAnalysisState):
    ticker = normalize_ticker(state["company_query"])
    return {"ticker": ticker, "debate_round": 0}

def fundamental_node(state: StockAnalysisState):
    return {"fundamental_data": fetch_fundamentals(state["ticker"])}

def technical_node(state: StockAnalysisState):
    return {"technical_data": fetch_technicals(state["ticker"])}

def news_node(state: StockAnalysisState):
    clean_name = state["ticker"].replace(".NS", "").replace(".BO", "")
    return {"news_headlines": fetch_news(clean_name)}

def bull_node(state: StockAnalysisState):
    tech_clean = {k: v for k, v in state["technical_data"].items() if k != "history_df"}
    current_round = state.get("debate_round", 0) + 1

    if current_round == 1:
        prompt = f"""
        Stock: {state['ticker']}
        Fundamentals: {state['fundamental_data']}
        Technicals: {tech_clean}
        News: {state['news_headlines']}
        
        Aap ek optimistic **Bullish Equity Analyst** hain (Round 1 - Opening Statement). 
        Sirf data mein maujood positive strengths, growth triggers, aur bullish signals par 4 concise bullet points likhein.
        """
        new_arg = llm.invoke([
            SystemMessage(content="You are an expert Indian stock market Bull analyst. Be concise and data-driven."),
            HumanMessage(content=prompt)
        ]).content
        formatted_arg = f"#### 🟢 Round 1: Opening Bull Case\n{new_arg}"
    else:
        prompt = f"""
        Stock: {state['ticker']}
        Bear Analyst ke Risks: {state['bear_argument']}
        Fundamentals: {state['fundamental_data']}
        
        Aap **Bullish Analyst** hain (Round 2 - Rebuttal). Bear analyst ne jo risks uthaye hain, unka data-backed 
        counter-argument dein (3 concise bullet points) aur batayein ki long-term upside kyun strong hai.
        """
        rebuttal = llm.invoke([
            SystemMessage(content="You are a sharp Bull analyst defending your thesis against Bear criticisms."),
            HumanMessage(content=prompt)
        ]).content
        formatted_arg = f"{state['bull_argument']}\n\n---\n#### 🟢 Round 2: Bull Rebuttal\n{rebuttal}"

    return {"bull_argument": formatted_arg, "debate_round": current_round}

def bear_node(state: StockAnalysisState):
    tech_clean = {k: v for k, v in state["technical_data"].items() if k != "history_df"}
    current_round = state.get("debate_round", 1)

    if current_round == 1:
        prompt = f"""
        Stock: {state['ticker']}
        Fundamentals: {state['fundamental_data']}
        Technicals: {tech_clean}
        News: {state['news_headlines']}
        Bull Opening Case: {state['bull_argument']}
        
        Aap ek skeptical **Bearish Risk Analyst** hain (Round 1 - Opening Critique). 
        Valuation (P/E), debt, overbought/weak technicals (RSI/DMA), aur news risks par 4 critical bullet points likhein.
        """
        new_arg = llm.invoke([
            SystemMessage(content="You are a critical risk analyst exposing downside risks objectively."),
            HumanMessage(content=prompt)
        ]).content
        formatted_arg = f"#### 🔴 Round 1: Opening Bear Critique\n{new_arg}"
    else:
        prompt = f"""
        Stock: {state['ticker']}
        Bull ka Rebuttal: {state['bull_argument']}
        Technicals: {tech_clean}
        
        Aap **Bearish Risk Analyst** hain (Round 2 - Closing Counter). Bull ke rebuttal mein jo flaws ya 
        near-term downside risks hain unhein highlight karte hue 3 sharp closing points likhein.
        """
        rebuttal = llm.invoke([
            SystemMessage(content="You are a disciplined risk manager delivering a final rebuttal."),
            HumanMessage(content=prompt)
        ]).content
        formatted_arg = f"{state['bear_argument']}\n\n---\n#### 🔴 Round 2: Bear Closing Counter\n{rebuttal}"

    return {"bear_argument": formatted_arg}

def moderator_node(state: StockAnalysisState):
    structured_llm = llm.with_structured_output(FinalReport)
    prompt = f"""
    Stock: {state['ticker']}
    Complete 2-Round Bull Debate: {state['bull_argument']}
    Complete 2-Round Bear Debate: {state['bear_argument']}
    
    Ek senior Chief Investment Officer ki tarah dono rounds ke arguments aur rebuttals ko weigh karein aur final balanced verdict dein.
    """
    report = structured_llm.invoke([
        SystemMessage(content="You are an unbiased Chief Investment Officer making a final structured decision."),
        HumanMessage(content=prompt)
    ])
    return {"final_report": report}