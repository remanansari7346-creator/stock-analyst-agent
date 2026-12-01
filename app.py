import os
import sys
import tempfile
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from fpdf import FPDF
from plotly.subplots import make_subplots

# Ensure src/ is importable regardless of working directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from graph import build_financial_graph

st.set_page_config(
    page_title="QuantAI — Multi-Agent Equity Research Terminal",
    page_icon="📈",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
    .metric-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .badge-buy { background-color: #065F46; color: #A7F3D0; padding: 6px 14px; border-radius: 20px; font-weight: bold; }
    .badge-sell { background-color: #7F1D1D; color: #FECACA; padding: 6px 14px; border-radius: 20px; font-weight: bold; }
    .badge-hold { background-color: #78350F; color: #FDE68A; padding: 6px 14px; border-radius: 20px; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


def clean_unicode_for_pdf(text: str) -> str:
    """Sanitizes Unicode punctuation so FPDF standard fonts render cleanly."""
    replacements = {
        "\u2011": "-", "\u2013": "-", "\u2014": "--",
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u20b9": "INR ", "₹": "INR ", "•": "-"
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "ignore").decode("latin-1")


def generate_pdf_memo(state: dict) -> bytes:
    report = state["final_report"]
    fund = state["fundamental_data"]
    quant = state["quant_data"]

    pdf = FPDF()
    pdf.set_margins(left=15, top=15, right=15)
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    w = pdf.epw  # Effective printable page width

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 10, clean_unicode_for_pdf(f"INSTITUTIONAL EQUITY RESEARCH: {report['ticker']}"))
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 6, clean_unicode_for_pdf(f"Company: {fund.get('company_name')} | Sector: {fund.get('sector')}"))
    pdf.ln(4)

    # Verdict Box
    pdf.set_font("Helvetica", "B", 11)
    verdict_line = (
        f"Verdict: {report['recommendation']} | Confidence: {report['confidence_score']}% | "
        f"30D Target: INR {report['target_price_30d']} | Stop-Loss: INR {report['stop_loss_price']} | "
        f"Allocation: {report['suggested_allocation_pct']}%"
    )
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 7, clean_unicode_for_pdf(verdict_line))
    pdf.ln(3)

    # Executive Summary
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 7, "1. Executive Investment Thesis")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 6, clean_unicode_for_pdf(report["executive_summary"]))
    pdf.ln(3)

    # Quant & ML Metrics
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 7, "2. Quantitative ML & Risk Assessment")
    pdf.set_font("Helvetica", "", 10)
    ml = quant["ml_forecast"]
    risk = quant["risk_metrics"]
    mc = quant["monte_carlo_var"]
    quant_summary = (
        f"- LightGBM 5-Day Bullish Probability: {ml['ml_bullish_probability_5d']}% ({ml['ml_signal']}) | OOS Accuracy: {ml['walk_forward_oos_accuracy']}%\n"
        f"- 30-Day Monte Carlo Range: INR {mc['mc_30d_bear_5pct_bound']} (5% VaR Floor) to INR {mc['mc_30d_bull_95pct_bound']} (95% Bound)\n"
        f"- Sharpe Ratio: {risk['sharpe_ratio']} | Sortino Ratio: {risk['sortino_ratio']} | 1Y Max Drawdown: {risk['max_drawdown_1y_pct']}%\n"
        f"- Verdict: {report['quant_risk_verdict']}"
    )
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 6, clean_unicode_for_pdf(quant_summary))
    pdf.ln(3)

    # Bull vs Bear
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 7, "3. Key Bullish Catalysts")
    pdf.set_font("Helvetica", "", 10)
    for pt in report["bull_key_points"]:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w, 6, clean_unicode_for_pdf(f"- {pt}"))
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 7, "4. Key Bearish Risks")
    pdf.set_font("Helvetica", "", 10)
    for pt in report["bear_key_points"]:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w, 6, clean_unicode_for_pdf(f"- {pt}"))
    pdf.ln(3)

    # Audit Status
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(w, 6, clean_unicode_for_pdf(f"Compliance Audit: {report['fact_check_status']}"))

    return bytes(pdf.output())


def plot_pro_chart(ticker: str, timeframe: str = "6M"):
    """
    TradingView-style interactive chart with Timeframe selector,
    Candlesticks, 20/50 EMA, Bollinger Bands, Volume, and RSI.
    """
    tf_map = {
        "1D (5m)": ("1d", "5m"),
        "5D (15m)": ("5d", "15m"),
        "1M (1H)": ("1mo", "1h"),
        "6M (Daily)": ("6mo", "1d"),
        "1Y (Daily)": ("1y", "1d"),
        "5Y (Weekly)": ("5y", "1wk"),
    }
    period, interval = tf_map.get(timeframe, ("6mo", "1d"))
    clean_ticker = ticker.strip().upper()
    if not clean_ticker.endswith((".NS", ".BO")):
        clean_ticker = f"{clean_ticker}.NS"

    df = yf.download(clean_ticker, period=period, interval=interval, progress=False)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Indicators
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    sma20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std()
    df["BB_Upper"] = sma20 + (2 * std20)
    df["BB_Lower"] = sma20 - (2 * std20)

    # RSI (14)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))

    # 3-Row Subplots: Price (60%), Volume (20%), RSI (20%)
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.60, 0.20, 0.20]
    )

    # Row 1: Candlesticks + EMAs + Bollinger Bands
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price", increasing_line_color="#10B981", decreasing_line_color="#EF4444"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["EMA20"], line=dict(color="#38BDF8", width=1.5), name="20 EMA"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["EMA50"], line=dict(color="#F59E0B", width=1.5), name="50 EMA"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_Upper"], line=dict(color="rgba(148, 163, 184, 0.35)", width=1, dash="dot"),
        name="BB Upper"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_Lower"], line=dict(color="rgba(148, 163, 184, 0.35)", width=1, dash="dot"),
        fill="tonexty", fillcolor="rgba(148, 163, 184, 0.06)", name="BB Lower"
    ), row=1, col=1)

    # Row 2: Volume Bars
    vol_colors = ["#10B981" if c >= o else "#EF4444" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], marker_color=vol_colors, name="Volume", opacity=0.75
    ), row=2, col=1)

    # Row 3: RSI
    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"], line=dict(color="#A855F7", width=1.5), name="RSI (14)"
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#EF4444", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#10B981", row=3, col=1)

    fig.update_layout(
        title=f"{clean_ticker} — Interactive Chart [{timeframe}]",
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=680,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_yaxes(title_text="Price (INR)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)

    # Hide weekend/non-trading gaps for intraday charts
    if "m" in interval or "h" in interval:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")])

    return fig


def plot_monte_carlo(mc_data: dict, ticker: str):
    paths = mc_data.get("sample_paths_for_plot", [])
    fig = go.Figure()
    days = list(range(1, len(paths) + 1))

    if paths:
        num_sims = len(paths[0])
        for s in range(num_sims):
            sim_series = [paths[d][s] for d in range(len(paths))]
            fig.add_trace(go.Scatter(
                x=days, y=sim_series, mode="lines",
                line=dict(color="rgba(56, 189, 248, 0.25)", width=1),
                showlegend=False
            ))

    fig.add_hline(y=mc_data["mc_30d_bull_95pct_bound"], line_dash="dash", line_color="#10B981",
                  annotation_text=f"95% Bull Bound: ₹{mc_data['mc_30d_bull_95pct_bound']}")
    fig.add_hline(y=mc_data["mc_30d_median_target"], line_dash="solid", line_color="#FBBF24",
                  annotation_text=f"Median Target: ₹{mc_data['mc_30d_median_target']}")
    fig.add_hline(y=mc_data["mc_30d_bear_5pct_bound"], line_dash="dash", line_color="#EF4444",
                  annotation_text=f"5% VaR Floor: ₹{mc_data['mc_30d_bear_5pct_bound']}")

    fig.update_layout(
        title=f"{ticker} — 30-Day Geometric Brownian Motion Monte Carlo Paths",
        xaxis_title="Trading Days Ahead",
        yaxis_title="Simulated Price (INR)",
        template="plotly_dark",
        height=400
    )
    return fig


def plot_sentiment_gauge(score: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "FinBERT Net Sentiment Index (-100 to +100)"},
        gauge={
            "axis": {"range": [-100, 100]},
            "bar": {"color": "#38BDF8"},
            "steps": [
                {"range": [-100, -15], "color": "#7F1D1D"},
                {"range": [-15, 15], "color": "#374151"},
                {"range": [15, 100], "color": "#065F46"},
            ],
        }
    ))
    fig.update_layout(template="plotly_dark", height=320)
    return fig


# --- UI LAYOUT ---
st.title("📈 QuantAI: Autonomous Multi-Agent Equity Research Terminal")
st.caption("Powered by LangGraph Cyclic Debate • LightGBM Quant ML • Monte Carlo VaR • FinBERT NLP • Hybrid FAISS+BM25 RAG")

with st.sidebar:
    st.header("⚙️ Research Configuration")
    ticker_input = st.text_input("NSE Stock Ticker", value="RELIANCE", help="Example: RELIANCE, TCS, HDFCBANK, INFY")
    uploaded_pdf = st.file_uploader("Upload Quarterly Report / Concall PDF (Optional)", type=["pdf"])
    run_btn = st.button("🚀 Run Multi-Agent Analysis", type="primary", use_container_width=True)

    st.divider()
    st.markdown("**System Architecture:**")
    st.markdown("- **Quant ML:** Walk-Forward LightGBM + 1,000-Path GBM Monte Carlo")
    st.markdown("- **NLP:** `ProsusAI/finbert` Financial Sentiment")
    st.markdown("- **RAG:** Reciprocal Rank Fusion (FAISS + BM25)")
    st.markdown("- **Agents:** 2-Round Adversarial Bull vs. Bear + Risk Manager + CIO Auditor")

if run_btn:
    temp_pdf_path = None
    if uploaded_pdf is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_pdf.read())
            temp_pdf_path = tmp.name

    with st.status("Executing Multi-Agent Quant & Research Pipeline...", expanded=True) as status:
        st.write("🔍 Fetching Fundamentals, Running LightGBM Walk-Forward Model & Monte Carlo VaR...")
        st.write("📰 Scoring Live Financial Headlines with FinBERT & Indexing PDF Documents...")
        st.write("⚔️ Running 2-Round Adversarial Bull vs. Bear Debate & Risk Sizing...")
        graph = build_financial_graph()
        result_state = graph.invoke({"ticker": ticker_input, "pdf_path": temp_pdf_path})
        st.session_state["analysis_state"] = result_state
        status.update(label="Analysis Complete & Fact-Checked!", state="complete", expanded=False)

    if temp_pdf_path and os.path.exists(temp_pdf_path):
        os.remove(temp_pdf_path)

# --- INSTANT INTERACTIVE PRO CHART (Always Accessible) ---
st.subheader("📊 Interactive Price Action & Technical Chart")
chart_col1, chart_col2 = st.columns([3, 1])
with chart_col1:
    selected_tf = st.radio(
        "Select Timeframe:",
        options=["1D (5m)", "5D (15m)", "1M (1H)", "6M (Daily)", "1Y (Daily)", "5Y (Weekly)"],
        index=3,
        horizontal=True
    )
with chart_col2:
    show_chart = st.toggle("Show Full Pro Chart", value=True)

if show_chart and ticker_input.strip():
    pro_fig = plot_pro_chart(ticker_input, selected_tf)
    if pro_fig is not None:
        st.plotly_chart(pro_fig, use_container_width=True)
    else:
        st.warning(f"Chart data unavailable for {ticker_input}. Check NSE symbol.")

st.divider()

if "analysis_state" in st.session_state:
    state = st.session_state["analysis_state"]
    report = state["final_report"]
    fund = state["fundamental_data"]
    quant = state["quant_data"]
    nlp = state["nlp_data"]

    # Header & PDF Download
    col_title, col_dl = st.columns([3, 1])
    with col_title:
        rec = report["recommendation"].upper()
        badge_cls = "badge-buy" if "BUY" in rec else ("badge-sell" if "SELL" in rec else "badge-hold")
        st.markdown(f"### {fund.get('company_name', report['ticker'])} (`{report['ticker']}`) &nbsp; <span class='{badge_cls}'>{rec}</span>", unsafe_allow_html=True)
        st.success(f"🛡️ {report['fact_check_status']}")
    with col_dl:
        pdf_bytes = generate_pdf_memo(state)
        st.download_button(
            label="📄 Download PDF Research Memo",
            data=pdf_bytes,
            file_name=f"{report['ticker']}_Equity_Research.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    # Top KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Current Price", f"₹{fund.get('current_price', 0)}")
    k2.metric("30D Target Price", f"₹{report['target_price_30d']}")
    k3.metric("Stop-Loss Level", f"₹{report['stop_loss_price']}")
    k4.metric("Suggested Allocation", f"{report['suggested_allocation_pct']}%")
    k5.metric("CIO Confidence", f"{report['confidence_score']}%")

    st.info(f"**Executive Thesis:** {report['executive_summary']}")

    # Detailed Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Quant ML & Monte Carlo",
        "📰 FinBERT News Sentiment",
        "⚔️ Adversarial Bull vs. Bear Debate",
        "📑 Fundamentals & Hybrid RAG"
    ])

    with tab1:
        ml = quant["ml_forecast"]
        risk = quant["risk_metrics"]
        mc = quant["monte_carlo_var"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("LightGBM 5D Bull Prob", f"{ml['ml_bullish_probability_5d']}%", ml["ml_signal"])
        m2.metric("Walk-Forward OOS Acc", f"{ml['walk_forward_oos_accuracy']}%")
        m3.metric("30D 95% Value at Risk", f"-{mc['value_at_risk_95_30d_pct']}%")
        m4.metric("Sharpe / Sortino", f"{risk['sharpe_ratio']} / {risk['sortino_ratio']}")

        st.caption(f"**Top ML Predictive Features:** {', '.join(ml['top_predictive_drivers'])} | **Quant Verdict:** {report['quant_risk_verdict']}")

        st.plotly_chart(plot_monte_carlo(mc, report["ticker"]), use_container_width=True)

    with tab2:
        g_col, list_col = st.columns([1, 2])
        with g_col:
            st.plotly_chart(plot_sentiment_gauge(nlp["net_sentiment_score"]), use_container_width=True)
            st.metric("Overall NLP Regime", nlp["sentiment_regime"])
        with list_col:
            st.subheader("FinBERT Headline Scoring")
            if nlp["headline_breakdown"]:
                df_news = pd.DataFrame(nlp["headline_breakdown"])
                st.dataframe(df_news, use_container_width=True, hide_index=True)
            else:
                st.warning("No recent headlines retrieved.")

    with tab3:
        st.subheader("Validated Key Takeaways")
        b_col, s_col = st.columns(2)
        with b_col:
            st.markdown("#### 🐂 Bullish Catalysts")
            for item in report["bull_key_points"]:
                st.markdown(f"- {item}")
        with s_col:
            st.markdown("#### 🐻 Bearish Risks")
            for item in report["bear_key_points"]:
                st.markdown(f"- {item}")

        st.divider()
        st.subheader("Full Multi-Round Debate Transcript")
        for idx in range(len(state["bull_arguments"])):
            with st.expander(f"Round {idx + 1} — Bull vs. Bear Rebuttal", expanded=(idx == 1)):
                r1, r2 = st.columns(2)
                with r1:
                    st.markdown("**🐂 Bull Agent:**")
                    st.markdown(state["bull_arguments"][idx])
                with r2:
                    st.markdown("**🐻 Bear Agent:**")
                    st.markdown(state["bear_arguments"][idx])

    with tab4:
        f_col, rag_col = st.columns([1, 2])
        with f_col:
            st.subheader("Fundamental Snapshot")
            fund_df = pd.DataFrame(list(fund.items()), columns=["Metric", "Value"])
            st.dataframe(fund_df, use_container_width=True, hide_index=True)
        with rag_col:
            st.subheader("Hybrid RAG Document Excerpts (FAISS + BM25)")
            st.text_area("Retrieved Context with Page Citations", value=state["rag_context"], height=380)