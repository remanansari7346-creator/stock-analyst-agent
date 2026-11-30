# 📈 Multi-Agent AI Stock Research Analyst

An end-to-end financial equity research system built with **LangGraph**, **LangChain**, **Groq (`Llama-3.3-70B`)**, and **Streamlit**. The application orchestrates parallel data-gathering agents and an adversarial 2-round **Bull vs. Bear debate** to generate structured investment briefs for NSE/BSE stocks.

## 🏗️ System Architecture

```text
User Input (Ticker) ──▶ Ticker Normalizer
                              │
         ┌────────────────────┼────────────────────┐
         ▼                    ▼                    ▼
 [Fundamental Agent]  [Technical Agent]     [News Agent]
   (yfinance ratios)   (50-DMA & 14-RSI)   (DuckDuckGo News)
         └────────────────────┼────────────────────┘
                              ▼
                  ┌───────────────────────┐
                  │  2-Round Debate Loop  │
                  │  Bull ◄──► Bear Agent │
                  └───────────────────────┘
                              │
                              ▼
                 [Moderator / CIO Agent]
               (Pydantic Structured Verdict)
