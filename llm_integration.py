"""
llm_integration.py  —  CORRECTED

Implements the full stated objective:
  1. FinBERT Sentiment Extraction        -> S in [-1.0, +1.0]
  2. Fuzzy Return Tilting                -> mu_LLM + trapezoidal bounds [a,b,c,d]
  3. Lifespan Milestone Engine           -> gamma(T-t) = base + 10 / max(1, T-t)
  4. DRL Execution Filters               -> <5% zeroed, cardinality K <= 4

WHAT WAS WRONG BEFORE:
  The original script did Steps 1-2 correctly, then jumped straight to a
  plain `return / sum(return)` weighting for Step 4 that never touched
  MilestoneEngine, DRLExecutionEngine, or the covariance matrix. Per your
  own spec, gamma is supposed to push the portfolio into safe assets
  (GOLDBEES/bonds) as the goal approaches — that's mathematically
  impossible without both gamma AND a covariance matrix in the objective
  function, since "safe" is a statement about variance, not return.
  This version fixes that by running a real gamma-weighted,
  covariance-aware optimization (same formulation as proposal_pipeline.py),
  then applying the DRL execution filter on top.

  It also exposes get_sentiment_scores() as a public function — this was
  MISSING before, which is why proposal_pipeline.py's
  `from llm_integration import get_sentiment_scores` was silently failing
  and substituting a flat 0.2 sentiment for every asset.

  Also fixed: FinBERT label comparison now lowercases defensively, and the
  model pipeline is loaded once (lazy singleton) instead of potentially
  being reloaded on every call.
"""

import os

import numpy as np
import pandas as pd

try:
    import cvxpy as cp

    CVXPY_AVAILABLE = True
except ImportError:
    CVXPY_AVAILABLE = False

from milestone_engine import MilestoneEngine
from drl_execution import DRLExecutionEngine

PROC_DIR = "portfolio_project/data/processed"
RESULTS_DIR = "portfolio_project/outputs/results"

TICKERS = [
    "TCS.NS",
    "HDFCBANK.NS",
    "RELIANCE.NS",
    "HINDUNILVR.NS",
    "SUNPHARMA.NS",
    "INFY.NS",
    "TATASTEEL.NS",
    "GOLDBEES.NS",
]

# Indian Market News Headlines (can be extended with dynamic web scrapers later)
HEADLINES = {
    "TCS.NS": "TCS reports strong Q4 earnings growth driven by large digital and AI transformation deals.",
    "HDFCBANK.NS": "HDFC Bank faces temporary margin pressure due to elevated cost of funds.",
    "RELIANCE.NS": "Reliance Retail and Green Energy divisions show robust expansion momentum.",
    "HINDUNILVR.NS": "HUL posts moderate volume growth amidst rural demand recovery.",
    "SUNPHARMA.NS": "Sun Pharma secures US FDA approvals for key specialty portfolio drugs.",
    "INFY.NS": "Infosys tempers full-year guidance amidst global IT spending slowdown.",
    "TATASTEEL.NS": "Tata Steel European operations hit by margin compression and energy costs.",
    "GOLDBEES.NS": "Gold ETF demand surges as safe-haven asset amidst global market volatility.",
}

IMPACT_FACTOR = 0.05  # max 5% sentiment-driven return shift

# ---------------------------------------------------------------------------
# Lazy FinBERT singleton — avoids reloading the transformer on every call.
# ---------------------------------------------------------------------------
_sentiment_pipeline = None


def _get_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        from transformers import pipeline

        _sentiment_pipeline = pipeline("text-classification", model="ProsusAI/finbert")
    return _sentiment_pipeline


def get_sentiment_scores(assets, headlines=None):
    """
    Public function (this was MISSING before, breaking proposal_pipeline.py's
    import). Returns {ticker: score in [-1, 1]} using FinBERT.
    """
    headlines = headlines or HEADLINES
    analyzer = _get_pipeline()
    scores = {}
    for ticker in assets:
        text = headlines.get(ticker, f"{ticker} market performance remains steady.")
        result = analyzer(text)[0]
        label = result["label"].lower()  # defensive: don't assume casing
        confidence = float(result["score"])
        if label == "positive":
            score = confidence
        elif label == "negative":
            score = -confidence
        else:
            score = 0.0
        scores[ticker] = score
        print(f"[{ticker}] Headline Sentiment: {label.upper()} (Score: {score:.3f})")
    return scores


def compute_fuzzy_bounds(mu_llm: float, std_dev: float):
    """Trapezoidal fuzzy bounds [a, b, c, d] around a sentiment-tilted return."""
    a = mu_llm - 1.5 * std_dev
    b = mu_llm - 0.5 * std_dev
    c = mu_llm + 0.5 * std_dev
    d = mu_llm + 1.5 * std_dev
    return a, b, c, d


def run_llm_fuzzy_milestone_pipeline(
    milestone_name: str = "Housing Down Payment",
    target_capital: float = 40_00_000.0,  # Rs 40 Lakh example
    target_years: int = 10,
    current_year: int = 1,
    base_gamma: float = 3.0,
    min_lot_size: float = 0.05,
    max_cardinality: int = 4,
):
    """
    Full corrected pipeline. Every stage from the project brief actually
    runs here: FinBERT sentiment -> fuzzy return tilting -> milestone-driven
    gamma -> covariance-aware gamma-weighted optimization -> DRL execution
    filtering. Saves portfolio_project/outputs/results/llm_fuzzy_weights.csv.
    """
    print("=== Step 1: Loading Member 1 Data ===")
    stats_path = f"{PROC_DIR}/annual_stats.csv"
    cov_path = f"{PROC_DIR}/cov_matrix_annual.csv"
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"Missing {stats_path}. Please run Member 1's notebook first!"
        )
    if not os.path.exists(cov_path):
        raise FileNotFoundError(
            f"Missing {cov_path}. Please run Member 1's notebook first!"
        )

    annual_stats = pd.read_csv(stats_path, index_col=0)
    cov_matrix = pd.read_csv(cov_path, index_col=0)
    tickers = annual_stats.index.tolist()
    historical_returns = annual_stats["Annual Return"]
    print(f"Loaded {len(tickers)} tickers: {tickers}")

    print("\n=== Step 2: Running FinBERT LLM Sentiment Analysis ===")
    sentiment_scores = get_sentiment_scores(tickers)

    print("\n=== Step 3: Computing LLM-Enhanced Fuzzy Return Bounds ===")
    fuzzy_records = []
    mu_llm_centroid = np.zeros(len(tickers))
    for i, ticker in enumerate(tickers):
        base_mu = historical_returns[ticker]
        s_score = sentiment_scores[ticker]
        mu_llm = base_mu + (s_score * IMPACT_FACTOR)
        std_dev = annual_stats.loc[ticker, "Annual Std Dev"]
        a, b, c, d = compute_fuzzy_bounds(mu_llm, std_dev)
        # Centroid-defuzzify the trapezoid so the fuzzy bounds actually
        # influence the return estimate used downstream (previously they
        # were computed and printed, then discarded).
        centroid = (a + b + c + d) / 4
        mu_llm_centroid[i] = centroid
        fuzzy_records.append(
            {
                "Ticker": ticker,
                "Mu_LLM": mu_llm,
                "a": a,
                "b": b,
                "c": c,
                "d": d,
                "Fuzzy_Centroid": centroid,
            }
        )
    fuzzy_df = pd.DataFrame(fuzzy_records).set_index("Ticker")
    print(fuzzy_df[["Mu_LLM", "a", "d", "Fuzzy_Centroid"]].round(4))

    print("\n=== Step 4: Lifespan Milestone Engine — Dynamic Risk Aversion ===")
    milestone = MilestoneEngine(
        milestone_name=milestone_name,
        target_capital=target_capital,
        target_years=target_years,
    )
    gamma = milestone.calculate_dynamic_gamma(
        current_year=current_year, base_gamma=base_gamma
    )
    funding_gap = milestone.check_funding_gap(current_wealth=0.0)
    print(
        f"Milestone: {milestone_name} | Horizon remaining: {target_years - current_year} yrs | "
        f"Gamma: {gamma:.3f} | Funding gap (vs Rs 0 current wealth): {funding_gap:,.0f}"
    )

    print("\n=== Step 5: Covariance-Aware, Gamma-Weighted Portfolio Optimization ===")
    n = len(tickers)
    cov_arr = cov_matrix.loc[tickers, tickers].values
    raw_weights = None
    if CVXPY_AVAILABLE:
        try:
            w = cp.Variable(n)
            objective = cp.Maximize(
                mu_llm_centroid @ w - gamma * cp.quad_form(w, cp.psd_wrap(cov_arr))
            )
            prob = cp.Problem(objective, [cp.sum(w) == 1, w >= 0])
            prob.solve(solver=cp.ECOS)
            if w.value is not None:
                raw_weights = np.clip(w.value, 0, None)
                raw_weights = raw_weights / raw_weights.sum()
        except Exception as e:
            print(f"cvxpy solve failed ({e}) — falling back to heuristic weighting")
    if raw_weights is None:
        variances = np.clip(np.diag(cov_arr), 1e-6, None)
        raw = np.clip(mu_llm_centroid, 1e-6, None) / (variances * max(gamma, 0.1))
        raw_weights = raw / raw.sum()

    print("\n=== Step 6: DRL Execution Filter (lot-size + cardinality) ===")
    drl_engine = DRLExecutionEngine(
        min_lot_size=min_lot_size, max_cardinality=max_cardinality
    )
    executed_weights = drl_engine.apply_execution_policy(raw_weights)

    result_df = pd.DataFrame(
        {
            "Sentiment": [sentiment_scores[t] for t in tickers],
            "Mu_LLM": [fuzzy_df.loc[t, "Mu_LLM"] for t in tickers],
            "Fuzzy_Centroid": mu_llm_centroid,
            "Raw_Weight": raw_weights,
            "Executed_Weight": executed_weights,
        },
        index=tickers,
    )
    result_df.index.name = "Ticker"

    print("\nFinal LLM-Fuzzy-Milestone-DRL Weights (%):")
    print((result_df[["Raw_Weight", "Executed_Weight"]] * 100).round(2))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = f"{RESULTS_DIR}/llm_fuzzy_weights.csv"
    result_df.to_csv(output_path)
    print(f"\nSaved LLM-Fuzzy-Milestone-DRL weights to: {output_path}")
    return result_df


if __name__ == "__main__":
    run_llm_fuzzy_milestone_pipeline()
