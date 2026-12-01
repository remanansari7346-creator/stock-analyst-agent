from typing import TypedDict, List, Dict, Optional, Any
from pydantic import BaseModel, Field


class FinalReport(BaseModel):
    ticker: str = Field(description="NSE Ticker symbol e.g. RELIANCE.NS")
    recommendation: str = Field(description="STRONG BUY, BUY, HOLD, SELL, or STRONG SELL")
    confidence_score: int = Field(description="Confidence score from 0 to 100")
    target_price_30d: float = Field(description="Realistic 30-day target price in INR")
    stop_loss_price: float = Field(description="Recommended stop-loss price in INR")
    suggested_allocation_pct: float = Field(description="Recommended portfolio allocation % (0 to 15%)")
    executive_summary: str = Field(description="Concise institutional-grade thesis summary")
    bull_key_points: List[str] = Field(description="Top 3 validated bullish catalysts")
    bear_key_points: List[str] = Field(description="Top 3 validated bearish risks")
    quant_risk_verdict: str = Field(description="Interpretation of LightGBM forecast, VaR, and Sharpe ratio")
    fact_check_status: str = Field(description="PASSED or FLAGGED with audit note on numerical accuracy")


class AgentState(TypedDict):
    ticker: str
    pdf_path: Optional[str]
    fundamental_data: Dict[str, Any]
    quant_data: Dict[str, Any]
    nlp_data: Dict[str, Any]
    rag_context: str
    debate_round: int
    bull_arguments: List[str]
    bear_arguments: List[str]
    risk_assessment: Dict[str, Any]
    final_report: Optional[Dict[str, Any]]