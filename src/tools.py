import yfinance as yf
import pandas as pd
from duckduckgo_search import DDGS

def normalize_ticker(query: str) -> str:
    """User ke input (e.g. 'tcs' ya 'reliance') ko NSE format ('TCS.NS') mein badalta hai."""
    clean = query.strip().upper()
    if not (clean.endswith(".NS") or clean.endswith(".BO")):
        return f"{clean}.NS"
    return clean

def fetch_fundamentals(ticker: str) -> dict:
    """Company ke key financial ratios nikalta hai."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        if not info or "regularMarketPrice" not in info and "currentPrice" not in info:
            return {"error": f"Ticker '{ticker}' ka data nahi mila."}
        
        return {
            "company_name": info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "current_price": info.get("currentPrice") or info.get("regularMarketPrice", "N/A"),
            "market_cap_cr": round(info.get("marketCap", 0) / 1e7, 2) if info.get("marketCap") else "N/A",
            "pe_ratio": round(info.get("trailingPE", 0), 2) if info.get("trailingPE") else "N/A",
            "roe_percent": round(info.get("returnOnEquity", 0) * 100, 2) if info.get("returnOnEquity") else "N/A",
            "debt_to_equity": info.get("debtToEquity", "N/A"),
            "52_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52_week_low": info.get("fiftyTwoWeekLow", "N/A"),
        }
    except Exception as e:
        return {"error": str(e)}

def fetch_technicals(ticker: str) -> dict:
    """Last 6 months ke data se 50-DMA, 200-DMA aur 14-day RSI calculate karta hai."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="6mo")
        if df.empty:
            return {"error": "Historical price data available nahi hai."}

        # Moving Averages
        df["SMA_50"] = df["Close"].rolling(window=50).mean()
        
        # RSI (14-day) calculation
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))

        latest = df.iloc[-1]
        current_close = round(latest["Close"], 2)
        sma_50 = round(latest["SMA_50"], 2) if pd.notna(latest["SMA_50"]) else "N/A"
        rsi_val = round(latest["RSI"], 2) if pd.notna(latest["RSI"]) else "N/A"

        trend = "Above 50-DMA (Bullish Trend)" if (sma_50 != "N/A" and current_close > sma_50) else "Below 50-DMA (Bearish/Weak Trend)"

        return {
            "latest_close": current_close,
            "sma_50": sma_50,
            "rsi_14": rsi_val,
            "trend_signal": trend,
            "history_df": df  # Streamlit chart ke liye save rakhenge
        }
    except Exception as e:
        return {"error": str(e)}

def fetch_news(company_name: str) -> list:
    """DuckDuckGo se latest stock news headlines lata hai."""
    try:
        query = f"{company_name} share price news India"
        results = []
        with DDGS() as ddgs:
            for r in ddgs.news(query, max_results=5):
                results.append(f"{r['title']} ({r['source']})")
        return results if results else ["Koi recent major news nahi mili."]
    except Exception as e:
        return [f"News fetch error: {str(e)}"]