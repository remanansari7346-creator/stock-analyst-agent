from typing import TypedDict, List, Optional, Dict, Any
from pydantic import BaseModel, Field

class FinalReport(BaseModel):
    ticker: str = Field(description="Normalized stock ticker symbol")
    overall_stance: str = Field(description="Must be strictly 'Bullish', 'Bearish', or 'Neutral'")
    confidence_score: int = Field(description="Confidence score from 1 to 10")
    bull_summary: List[str] = Field(description="Top 3 key bullish points")
    bear_summary: List[str] = Field(description="Top 3 key bearish points or risks")
    final_verdict: str = Field(description="Balanced 3-4 line conclusion for an investor")

class StockAnalysisState(TypedDict):
    company_query: str
    ticker: str
    fundamental_data: Dict[str, Any]
    technical_data: Dict[str, Any]
    news_headlines: List[str]
    bull_argument: str
    bear_argument: str
    debate_round: int
    final_report: Optional[FinalReport]