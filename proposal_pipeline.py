"""
proposal_pipeline.py  —  CORRECTED

BUGS FIXED:
  1. `from llm_integration import get_sentiment_scores` previously failed
     silently, because that function didn't exist in llm_integration.py.
     Every asset was getting a flat, fake 0.2 sentiment regardless of real
     news. Now that llm_integration.py exposes a real get_sentiment_scores(),
     this import actually works.
  2. The asset universe was hardcoded to 5 US tickers (AAPL, MSFT, GOOGL,
     AMZN, TSLA) with made-up mu/Sigma — completely disconnected from the
     real 8-ticker NSE universe used everywhere else in the project. This
     now loads Member 1's real annual_stats.csv / cov_matrix_annual.csv,
     with a clearly-labeled fallback if they haven't been generated yet.
"""

import os

import numpy as np
import pandas as pd
import cvxpy as cp

from milestone_engine import MilestoneEngine
from drl_execution import DRLExecutionEngine

try:
    from llm_integration import get_sentiment_scores
except ImportError:
    def get_sentiment_scores(assets):
        print("WARNING: llm_integration.get_sentiment_scores unavailable — using flat 0.2 sentiment fallback")
        return {a: 0.2 for a in assets}

PROC_DIR = "portfolio_project/data/processed"


def load_real_universe():
    """Loads Member 1's real outputs instead of the previous hardcoded US-ticker demo."""
    stats_path = f"{PROC_DIR}/annual_stats.csv"
    cov_path = f"{PROC_DIR}/cov_matrix_annual.csv"
    if os.path.exists(stats_path) and os.path.exists(cov_path):
        annual_stats = pd.read_csv(stats_path, index_col=0)
        cov_matrix = pd.read_csv(cov_path, index_col=0)
        assets = annual_stats.index.tolist()
        mu = annual_stats["Annual Return"].values
        sigma = cov_matrix.loc[assets, assets].values
        print(f"Loaded real Member 1 universe: {assets}")
        return assets, mu, sigma

    print("WARNING: Member 1 outputs not found — using illustrative fallback data "
          "(run member1_data_engineering.ipynb first for real numbers)")
    assets = ["TCS.NS", "HDFCBANK.NS", "RELIANCE.NS", "HINDUNILVR.NS",
              "SUNPHARMA.NS", "INFY.NS", "TATASTEEL.NS", "GOLDBEES.NS"]
    mu = np.array([0.15, 0.13, 0.16, 0.11, 0.14, 0.15, 0.17, 0.09])
    std = np.array([0.22, 0.24, 0.26, 0.18, 0.25, 0.23, 0.32, 0.13])
    corr = np.eye(len(assets)) * 0.7 + 0.3  # crude illustrative correlation
    np.fill_diagonal(corr, 1.0)
    sigma = np.outer(std, std) * corr
    return assets, mu, sigma


def run_proposal_simulation():
    print("=== RUNNING LIFESPAN MILESTONE FUZZY-DRL PIPELINE ===")

    assets, mu, sigma = load_real_universe()
    n = len(assets)

    # Fetch FinBERT Sentiment & Adjust Returns
    sentiments = get_sentiment_scores(assets)
    mu_adjusted = mu.copy()
    for i, asset in enumerate(assets):
        score = sentiments.get(asset, 0.0)
        mu_adjusted[i] = mu[i] * (1.0 + 0.1 * score)  # Sentiment shift

    # Initialize Goal-Based Milestone (Housing Target: Rs 40 Lakh in 10 Years)
    housing_goal = MilestoneEngine(milestone_name="Housing Downpayment",
                                    target_capital=40_00_000.0, target_years=10)
    # min_lot_size=0.05, max_cardinality=4 matches the project spec exactly
    # (<5% zeroed out, K <= 4) — previously this called K=3, an unexplained
    # departure from the stated spec.
    drl_engine = DRLExecutionEngine(min_lot_size=0.05, max_cardinality=4)

    # Compare Year 1 (9 years away) vs. Year 9 (1 year away)
    for year in [1, 9]:
        gamma = housing_goal.calculate_dynamic_gamma(current_year=year)

        w = cp.Variable(n)
        objective = cp.Maximize(mu_adjusted @ w - gamma * cp.quad_form(w, cp.psd_wrap(sigma)))
        constraints = [cp.sum(w) == 1.0, w >= 0.0]

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.ECOS)

        if w.value is None:
            print(f"\n[Year {year}] Solver failed to find a solution — skipping.")
            continue

        executed_weights = drl_engine.apply_execution_policy(np.clip(w.value, 0, None))

        print(f"\n[Year {year}] Time to Goal: {10 - year} Years | Dynamic Gamma (Risk Aversion): {gamma:.2f}")
        for asset, weight in zip(assets, executed_weights):
            print(f"  - {asset}: {weight * 100:.2f}%")


if __name__ == "__main__":
    run_proposal_simulation()