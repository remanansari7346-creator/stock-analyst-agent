import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings("ignore")


class QuantMLEngine:
    """
    Quantitative ML & Risk Engine for NSE Stocks:
    1. Feature Engineering (Technical + Volatility + Momentum indicators)
    2. Walk-Forward LightGBM Classifier (5-Day Forward Return Direction)
    3. Monte Carlo Simulation (30-Day Price Paths & 95% Value at Risk)
    4. Risk-Adjusted Metrics (Sharpe, Sortino, Max Drawdown)
    """

    def __init__(self, ticker: str, lookback_years: str = "3y"):
        self.ticker = ticker if ticker.endswith(".NS") or ticker.endswith(".BO") else f"{ticker}.NS"
        self.lookback_years = lookback_years

    def fetch_historical_data(self) -> pd.DataFrame:
        df = yf.download(self.ticker, period=self.lookback_years, interval="1d", progress=False)
        if df.empty:
            raise ValueError(f"No historical data found for {self.ticker}")
        # Flatten MultiIndex columns if returned by newer yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        # 1. Log Returns & Momentum
        data["log_ret_1d"] = np.log(data["Close"] / data["Close"].shift(1))
        data["ret_5d"] = data["Close"].pct_change(5)
        data["ret_20d"] = data["Close"].pct_change(20)

        # 2. Rolling Volatility (Annualized)
        data["vol_20d"] = data["log_ret_1d"].rolling(20).std() * np.sqrt(252)
        data["vol_60d"] = data["log_ret_1d"].rolling(60).std() * np.sqrt(252)

        # 3. Moving Average Ratios (Stationary features instead of raw prices)
        sma_20 = data["Close"].rolling(20).mean()
        sma_50 = data["Close"].rolling(50).mean()
        data["price_to_sma20"] = (data["Close"] / sma_20) - 1
        data["price_to_sma50"] = (data["Close"] / sma_50) - 1

        # 4. Bollinger Band Width (Volatility squeeze detector)
        std_20 = data["Close"].rolling(20).std()
        data["bb_width"] = (4 * std_20) / sma_20

        # 5. RSI (14-day)
        delta = data["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / (loss + 1e-9)
        data["rsi_14"] = 100 - (100 / (1 + rs))

        # 6. MACD Histogram
        ema_12 = data["Close"].ewm(span=12, adjust=False).mean()
        ema_26 = data["Close"].ewm(span=26, adjust=False).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9, adjust=False).mean()
        data["macd_hist"] = (macd - signal) / data["Close"]

        # 7. Average True Range (Normalized ATR)
        high_low = data["High"] - data["Low"]
        high_close = np.abs(data["High"] - data["Close"].shift())
        low_close = np.abs(data["Low"] - data["Close"].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        data["atr_pct"] = tr.rolling(14).mean() / data["Close"]

        # 8. Volume Z-Score (Unusual institutional volume spike)
        vol_mean = data["Volume"].rolling(20).mean()
        vol_std = data["Volume"].rolling(20).std()
        data["volume_zscore"] = (data["Volume"] - vol_mean) / (vol_std + 1e-9)

        # Target Variable: 1 if 5-day forward return > 0 else 0
        data["target"] = (data["Close"].shift(-5) > data["Close"]).astype(int)

        return data

    def train_walk_forward_lgbm(self, data: pd.DataFrame) -> dict:
        feature_cols = [
            "log_ret_1d", "ret_5d", "ret_20d", "vol_20d", "vol_60d",
            "price_to_sma20", "price_to_sma50", "bb_width",
            "rsi_14", "macd_hist", "atr_pct", "volume_zscore"
        ]

        # Latest row (today's features for live inference)
        latest_features = data[feature_cols].iloc[[-1]].dropna()

        # Labeled dataset (drop last 5 rows where target is unknown + initial NaNs)
        labeled = data.iloc[:-5].dropna(subset=feature_cols + ["target"]).copy()
        X = labeled[feature_cols]
        y = labeled["target"]

        # Purged Time-Series Split (80% Train, 5-day purge gap, 20% Out-of-Sample Test)
        split_idx = int(len(X) * 0.8)
        X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
        X_test, y_test = X.iloc[split_idx + 5:], y.iloc[split_idx + 5:]

        model = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            subsample_for_bin=200,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=42,
            verbose=-1
        )
        model.fit(X_train, y_train)

        # Out-of-sample accuracy
        test_preds = model.predict(X_test)
        oos_accuracy = round(float(accuracy_score(y_test, test_preds)) * 100, 2)

        # Retrain on full labeled data for live prediction
        model.fit(X, y)
        bullish_prob = round(float(model.predict_proba(latest_features)[0][1]) * 100, 2)

        # Top 3 driving features
        importances = dict(zip(feature_cols, model.feature_importances_))
        top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:3]

        return {
            "ml_bullish_probability_5d": bullish_prob,
            "ml_signal": "BULLISH" if bullish_prob >= 55 else ("BEARISH" if bullish_prob <= 45 else "NEUTRAL"),
            "walk_forward_oos_accuracy": oos_accuracy,
            "top_predictive_drivers": [f"{k} (imp: {v})" for k, v in top_features],
        }

    def run_monte_carlo_var(self, df: pd.DataFrame, days: int = 30, simulations: int = 1000) -> dict:
        """
        Geometric Brownian Motion (GBM) Monte Carlo simulation for 30-day price distribution & 95% VaR.
        """
        log_returns = np.log(df["Close"] / df["Close"].shift(1)).dropna()
        mu = log_returns.mean()
        sigma = log_returns.std()
        last_price = float(df["Close"].iloc[-1])

        np.random.seed(42)
        # Generate random daily shocks: shape (days, simulations)
        daily_shocks = np.random.normal(
            loc=(mu - 0.5 * sigma**2),
            scale=sigma,
            size=(days, simulations)
        )
        price_paths = last_price * np.exp(np.cumsum(daily_shocks, axis=0))

        final_prices = price_paths[-1, :]
        p5 = float(np.percentile(final_prices, 5))    # Worst 5% scenario
        p50 = float(np.percentile(final_prices, 50))  # Median expected price
        p95 = float(np.percentile(final_prices, 95))  # Best 95% scenario

        var_95_pct = round(((last_price - p5) / last_price) * 100, 2)

        return {
            "current_price": round(last_price, 2),
            "mc_30d_median_target": round(p50, 2),
            "mc_30d_bear_5pct_bound": round(p5, 2),
            "mc_30d_bull_95pct_bound": round(p95, 2),
            "value_at_risk_95_30d_pct": var_95_pct,
            "sample_paths_for_plot": price_paths[:, :30].round(2).tolist()  # 30 paths for Plotly UI
        }

    def compute_risk_metrics(self, df: pd.DataFrame, risk_free_rate: float = 0.065) -> dict:
        """
        Computes Sharpe Ratio, Sortino Ratio, and Max Drawdown (1-Year).
        India 10Y G-Sec ~ 6.5% used as risk-free rate.
        """
        recent = df.tail(252).copy()  # Last 1 trading year
        daily_ret = recent["Close"].pct_change().dropna()

        ann_return = float(daily_ret.mean() * 252)
        ann_vol = float(daily_ret.std() * np.sqrt(252))

        sharpe = (ann_return - risk_free_rate) / (ann_vol + 1e-9)

        downside_ret = daily_ret[daily_ret < 0]
        downside_vol = float(downside_ret.std() * np.sqrt(252))
        sortino = (ann_return - risk_free_rate) / (downside_vol + 1e-9)

        cum_max = recent["Close"].cummax()
        drawdown = (recent["Close"] - cum_max) / cum_max
        max_drawdown = float(drawdown.min()) * 100

        return {
            "annualized_return_1y_pct": round(ann_return * 100, 2),
            "annualized_volatility_1y_pct": round(ann_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "max_drawdown_1y_pct": round(max_drawdown, 2)
        }

    def run_full_quant_analysis(self) -> dict:
        df = self.fetch_historical_data()
        featured_df = self.engineer_features(df)
        ml_results = self.train_walk_forward_lgbm(featured_df)
        mc_results = self.run_monte_carlo_var(df)
        risk_results = self.compute_risk_metrics(df)

        return {
            "ticker": self.ticker,
            "ml_forecast": ml_results,
            "monte_carlo_var": mc_results,
            "risk_metrics": risk_results
        }


# Quick standalone test
if __name__ == "__main__":
    engine = QuantMLEngine("RELIANCE")
    output = engine.run_full_quant_analysis()
    import json
    # Print summary without raw plot paths
    summary = {k: v for k, v in output.items()}
    summary["monte_carlo_var"] = {k: v for k, v in output["monte_carlo_var"].items() if k != "sample_paths_for_plot"}
    print(json.dumps(summary, indent=2))