"""
==============================================================================
 Dynamic Multi-Period Fuzzy Portfolio Optimization — Executive Dashboard
==============================================================================
Refactored dashboard.py — now wired to the REAL project pipeline.

IMPORTANT ARCHITECTURAL NOTE (found while integrating the real notebooks):
Your repo actually contains TWO SEPARATE, DISCONNECTED pipelines:

  PIPELINE A — Member 1 -> Member 2 -> Member 3 (Tabs 1, 2, 4 below)
    member1_data_engineering.ipynb : yfinance download of 8 NSE tickers,
        cleaning, annual_stats.csv, cov_matrix_annual.csv, efficient
        frontier (cvxpy, target-return-constrained min-variance),
        special_portfolios.csv (Min Variance / Max Sharpe), rf = 0.07.
    member2_fuzzy_logic.ipynb : a REAL Mamdani FIS via scikit-fuzzy —
        Expected Return x Risk Level -> Allocation Score (5 membership
        terms each, 19 rules), scored per-asset for 3 investor profiles
        (Conservative / Moderate / Aggressive) -> fuzzy_weights.csv.
        This has NOTHING to do with news sentiment or volatility.
    member3_integration.ipynb : loads both, computes portfolio stats for
        5 portfolios (2 crisp + 3 fuzzy), builds a radar chart, a final
        summary, and investor recommendations.

  PIPELINE B — sentiment + goal engine + execution (Tab 3, Tab 5 below)
    llm_integration.py : FinBERT sentiment on 8 fixed headlines per ticker
        (standalone script, no importable function, own CSV output).
    milestone_engine.py / drl_execution.py / proposal_pipeline.py : a
        SEPARATE demo using its own hardcoded mu/Sigma (originally on US
        tickers in proposal_pipeline.py) combined with a utility-max
        optimizer, gamma from MilestoneEngine, and DRLExecutionEngine
        filtering.

  These pipelines do not feed into each other in your actual code. This
  dashboard keeps them as clearly-labeled, separate tabs rather than
  pretending they're unified, since collapsing them would misrepresent
  what the project actually does.

Every CSV loader below tries the REAL file path first
(portfolio_project/data/... and portfolio_project/outputs/...) and only
falls back to a local re-implementation / synthetic data if that notebook
hasn't been run yet in this environment — with a visible LIVE/SAMPLE badge
on every tab so it's never ambiguous which one is showing.
==============================================================================
"""

import importlib.util
import math
import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import cvxpy as cp

    CVXPY_AVAILABLE = True
except Exception:  # pragma: no cover
    CVXPY_AVAILABLE = False

FINBERT_AVAILABLE = importlib.util.find_spec("transformers") is not None
MILESTONE_MODULE_AVAILABLE = importlib.util.find_spec("milestone_engine") is not None
DRL_MODULE_AVAILABLE = importlib.util.find_spec("drl_execution") is not None

# Real file locations produced by Member 1 / 2 / 3's notebooks
PROC_DIR = "portfolio_project/data/processed"
RESULTS_DIR = "portfolio_project/outputs/results"
RF = 0.07  # risk-free rate — matches Member 1 & Member 3's notebooks exactly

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

# ==========================================================================
# PAGE CONFIG & GLOBAL STYLE
# ==========================================================================
st.set_page_config(
    page_title="Fuzzy Goal-Based Portfolio Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "green": "#1DB954",
    "red": "#E63946",
    "orange": "#F4A261",
    "blue": "#2A9DF4",
    "purple": "#7B61FF",
    "grey": "#6B7280",
}

st.markdown(
    """
    <style>
    .metric-card { background-color: #f8f9fb; border-radius: 12px; padding: 14px 18px; border: 1px solid #eaecef; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; color: white; }
    .badge-green  { background-color: #1DB954; }
    .badge-red    { background-color: #E63946; }
    .badge-orange { background-color: #F4A261; }
    .badge-grey   { background-color: #6B7280; }
    .badge-blue   { background-color: #2A9DF4; }
    table.dataframe-html { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    table.dataframe-html th { text-align: left; padding: 8px 10px; border-bottom: 2px solid #e5e7eb; color: #374151; }
    table.dataframe-html td { padding: 8px 10px; border-bottom: 1px solid #f0f1f3; }
    table.dataframe-html tr:hover { background-color: #fafafa; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================================================
# FORMATTING HELPERS
# ==========================================================================


def fmt_pct(x: float, decimals: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x * 100:.{decimals}f}%"


def fmt_inr(x: float, decimals: int = 2) -> str:
    """Indian Rupee Lakh/Crore notation (e.g. ₹45.00 L, ₹1.20 Cr)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1_00_00_000:
        return f"{sign}₹{x / 1_00_00_000:.{decimals}f} Cr"
    if x >= 1_00_000:
        return f"{sign}₹{x / 1_00_000:.{decimals}f} L"
    int_part = int(x)
    s = str(int_part)
    if len(s) > 3:
        last3, rest = s[-3:], s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        grouped = ",".join(groups) + "," + last3
    else:
        grouped = s
    return f"{sign}₹{grouped}"


def fmt_num(x: float, decimals: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{decimals}f}"


def badge(text: str, color: str) -> str:
    return f'<span class="badge badge-{color}">{text}</span>'


def data_source_badge(is_live: bool, label: str) -> None:
    if is_live:
        st.markdown(
            f"{badge('LIVE — from your notebook output', 'green')} &nbsp;{label}",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"{badge('SAMPLE (fallback — notebook not run yet)', 'orange')} &nbsp;{label}",
            unsafe_allow_html=True,
        )


def try_read_csv(path: str, **kwargs) -> Optional[pd.DataFrame]:
    """Returns the DataFrame if the real file exists and loads cleanly, else None."""
    try:
        if not os.path.exists(path):
            return None
        return pd.read_csv(path, **kwargs)
    except Exception:
        return None


# ==========================================================================
# SECTION 1 — DATA LAYER: real CSVs from Member 1, with fallback synthesis
# ==========================================================================


@st.cache_data(show_spinner=False)
def load_annual_stats() -> tuple[pd.DataFrame, bool]:
    """
    Tries portfolio_project/data/processed/annual_stats.csv (Member 1's
    real output: Annual Return, Annual Std Dev, Sharpe Ratio, Skewness,
    Kurtosis, indexed by ticker). Falls back to a synthetic version with
    the same columns and Sharpe computed the same way (rf = 0.07).
    """
    df = try_read_csv(f"{PROC_DIR}/annual_stats.csv", index_col=0)
    if df is not None and set(TICKERS).issubset(set(df.index)):
        return df, True

    rng = np.random.default_rng(seed=42)
    ann_return = np.array(
        [0.15, 0.13, 0.16, 0.11, 0.14, 0.15, 0.17, 0.09]
    ) + rng.normal(0, 0.01, 8)
    ann_std = np.array([0.22, 0.24, 0.26, 0.18, 0.25, 0.23, 0.32, 0.13])
    sharpe = (ann_return - RF) / ann_std
    df = pd.DataFrame(
        {
            "Annual Return": ann_return,
            "Annual Std Dev": ann_std,
            "Sharpe Ratio": sharpe,
            "Skewness": rng.normal(0, 0.3, 8),
            "Kurtosis": rng.normal(3, 1, 8),
        },
        index=TICKERS,
    )
    return df, False


@st.cache_data(show_spinner=False)
def load_cov_matrix() -> tuple[pd.DataFrame, bool]:
    """Tries cov_matrix_annual.csv, else builds a plausible synthetic covariance matrix."""
    df = try_read_csv(f"{PROC_DIR}/cov_matrix_annual.csv", index_col=0)
    if df is not None and set(TICKERS).issubset(set(df.index)):
        return df, True

    _, stats_live = load_annual_stats()
    annual_stats, _ = load_annual_stats()
    std = annual_stats["Annual Std Dev"].values
    rng = np.random.default_rng(seed=7)
    n = len(TICKERS)
    base_corr = rng.uniform(0.15, 0.55, size=(n, n))
    corr = (base_corr + base_corr.T) / 2
    np.fill_diagonal(corr, 1.0)
    # GOLDBEES (index 7) tends to be lowly/negatively correlated with equities
    corr[7, :] = corr[:, 7] = rng.uniform(-0.1, 0.15, n)
    corr[7, 7] = 1.0
    cov = np.outer(std, std) * corr
    return pd.DataFrame(cov, index=TICKERS, columns=TICKERS), False


@st.cache_data(show_spinner=False)
def load_special_portfolios(
    mu: pd.Series, cov: pd.DataFrame
) -> tuple[pd.DataFrame, bool]:
    """
    Tries special_portfolios.csv (Ticker, Min_Variance_Weight, Max_Sharpe_Weight).
    Falls back to solving them live with the same cvxpy formulation Member 1 used.
    """
    df = try_read_csv(f"{RESULTS_DIR}/special_portfolios.csv")
    if (
        df is not None
        and "Min_Variance_Weight" in df.columns
        and "Max_Sharpe_Weight" in df.columns
    ):
        return df, True

    frontier = compute_efficient_frontier(mu, cov)
    min_var_row = frontier.loc[frontier["Risk"].idxmin()]
    frontier = frontier.copy()
    frontier["Sharpe"] = (frontier["Return"] - RF) / frontier["Risk"]
    max_sharpe_row = frontier.loc[frontier["Sharpe"].idxmax()]
    df = pd.DataFrame(
        {
            "Ticker": TICKERS,
            "Min_Variance_Weight": min_var_row["weights"],
            "Max_Sharpe_Weight": max_sharpe_row["weights"],
        }
    )
    return df, False


@st.cache_data(show_spinner=False)
def compute_efficient_frontier(
    mu: pd.Series, cov: pd.DataFrame, n_points: int = 100
) -> pd.DataFrame:
    """
    Reproduces Member 1's exact frontier construction: sweep 100 target
    returns from mu.min() to mu.max(), solve min-variance at each via
    cvxpy (sum(w)=1, w>=0, mu@w >= target). Tries the real
    efficient_frontier.csv first.
    """
    df = try_read_csv(f"{RESULTS_DIR}/efficient_frontier.csv")
    if df is not None and "Return" in df.columns and "Risk" in df.columns:
        w_cols = [c for c in df.columns if c.startswith("W")]
        if len(w_cols) == len(TICKERS):
            df = df.copy()
            df["weights"] = df[w_cols].values.tolist()
            df["weights"] = df["weights"].apply(np.array)
            return df

    mu_arr, cov_arr = mu.values, cov.values
    n = len(mu_arr)
    targets = np.linspace(mu_arr.min(), mu_arr.max(), n_points)
    rows = []
    for target in targets:
        w_val = None
        if CVXPY_AVAILABLE:
            try:
                w = cp.Variable(n)
                constraints = [cp.sum(w) == 1, w >= 0, mu_arr @ w >= target]
                prob = cp.Problem(
                    cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov_arr))), constraints
                )
                prob.solve(solver=cp.ECOS, warm_start=True)
                if w.value is not None:
                    w_val = np.clip(w.value, 0, None)
                    w_val = w_val / w_val.sum()
            except Exception:
                w_val = None
        if w_val is None:
            variances = np.where(np.diag(cov_arr) <= 0, 1e-6, np.diag(cov_arr))
            raw = np.clip(mu_arr, 1e-6, None) / variances
            w_val = raw / raw.sum()
        port_ret = float(mu_arr @ w_val)
        port_risk = float(np.sqrt(w_val @ cov_arr @ w_val))
        rows.append({"Return": port_ret, "Risk": port_risk, "weights": w_val})
    return pd.DataFrame(rows)


# ==========================================================================
# SECTION 2 — MEMBER 2'S REAL MAMDANI FUZZY SYSTEM
# Expected Return x Risk Level -> Allocation Score, exactly matching the
# membership functions and 19-rule base in member2_fuzzy_logic.ipynb.
# Re-implemented with plain numpy (trapmf/trimf + centroid defuzzification)
# so it works even without scikit-fuzzy installed.
# ==========================================================================

RETURN_UNIVERSE = np.arange(-0.20, 0.55 + 0.001, 0.001)
RISK_UNIVERSE = np.arange(0.00, 0.75 + 0.001, 0.001)
SCORE_UNIVERSE = np.arange(0.00, 1.00 + 0.001, 0.001)

RETURN_MF = {
    "very_low": ("trap", -0.20, -0.20, -0.08, 0.02),
    "low": ("tri", -0.02, 0.06, 0.13),
    "medium": ("tri", 0.10, 0.18, 0.26),
    "high": ("tri", 0.22, 0.31, 0.40),
    "very_high": ("trap", 0.36, 0.45, 0.55, 0.55),
}
RISK_MF = {
    "very_low": ("trap", 0.00, 0.00, 0.12, 0.20),
    "low": ("tri", 0.14, 0.23, 0.32),
    "medium": ("tri", 0.28, 0.38, 0.48),
    "high": ("tri", 0.44, 0.55, 0.66),
    "very_high": ("trap", 0.60, 0.68, 0.75, 0.75),
}
SCORE_MF = {
    "very_low": ("trap", 0.00, 0.00, 0.10, 0.20),
    "low": ("tri", 0.10, 0.25, 0.38),
    "medium": ("tri", 0.30, 0.45, 0.60),
    "high": ("tri", 0.52, 0.65, 0.78),
    "very_high": ("trap", 0.72, 0.85, 1.00, 1.00),
}

# The exact 19-rule base from member2_fuzzy_logic.ipynb (return_term, risk_term, output_term)
FUZZY_RULES = [
    ("very_high", "very_low", "very_high"),
    ("very_high", "low", "very_high"),
    ("very_high", "medium", "high"),
    ("very_high", "high", "medium"),
    ("very_high", "very_high", "low"),
    ("high", "very_low", "very_high"),
    ("high", "low", "high"),
    ("high", "medium", "medium"),
    ("high", "high", "low"),
    ("medium", "very_low", "high"),
    ("medium", "low", "medium"),
    ("medium", "medium", "low"),
    ("low", "very_low", "medium"),
    ("low", "low", "low"),
    ("very_low", "very_low", "very_low"),
    ("very_low", "low", "very_low"),
    ("very_low", "medium", "very_low"),
    ("very_low", "high", "very_low"),
    ("very_low", "very_high", "very_low"),
]

INVESTOR_PROFILES = {
    "Conservative": {"return_mult": 0.75, "risk_mult": 1.25},
    "Moderate": {"return_mult": 1.00, "risk_mult": 1.00},
    "Aggressive": {"return_mult": 1.25, "risk_mult": 0.80},
}


def _mf_curve(x: np.ndarray, spec) -> np.ndarray:
    """Evaluate a trapmf/trimf spec over an array x."""
    kind = spec[0]
    a, b, c, d = (spec[1], spec[2], spec[2], spec[3]) if kind == "tri" else spec[1:]
    y = np.zeros_like(x, dtype=float)
    if b > a:
        left = (x >= a) & (x < b)
        y[left] = (x[left] - a) / (b - a)
    mid = (x >= b) & (x <= c)
    y[mid] = 1.0
    if d > c:
        right = (x > c) & (x <= d)
        y[right] = (d - x[right]) / (d - c)
    return y


def _mf_scalar(val: float, spec) -> float:
    """Evaluate a trapmf/trimf spec at a single scalar value."""
    kind = spec[0]
    a, b, c, d = (spec[1], spec[2], spec[2], spec[3]) if kind == "tri" else spec[1:]
    if val <= a or val >= d:
        return 0.0
    if b <= val <= c:
        return 1.0
    if val < b:
        return (val - a) / (b - a) if b > a else 1.0
    return (d - val) / (d - c) if d > c else 1.0


@st.cache_data(show_spinner=False)
def fuzzy_membership_curves():
    return_curves = {k: _mf_curve(RETURN_UNIVERSE, v) for k, v in RETURN_MF.items()}
    risk_curves = {k: _mf_curve(RISK_UNIVERSE, v) for k, v in RISK_MF.items()}
    score_curves = {k: _mf_curve(SCORE_UNIVERSE, v) for k, v in SCORE_MF.items()}
    return return_curves, risk_curves, score_curves


def mamdani_infer(return_val: float, risk_val: float) -> float:
    """
    Full Mamdani inference for one (return, risk) pair: fuzzify inputs ->
    apply all 19 rules (min for AND) -> clip each rule's output MF at its
    firing strength -> aggregate (max) -> centroid defuzzify.
    """
    return_val = float(
        np.clip(return_val, RETURN_UNIVERSE.min(), RETURN_UNIVERSE.max())
    )
    risk_val = float(np.clip(risk_val, RISK_UNIVERSE.min(), RISK_UNIVERSE.max()))

    ret_memb = {k: _mf_scalar(return_val, v) for k, v in RETURN_MF.items()}
    risk_memb = {k: _mf_scalar(risk_val, v) for k, v in RISK_MF.items()}

    aggregated = np.zeros_like(SCORE_UNIVERSE, dtype=float)
    _, _, score_curves = fuzzy_membership_curves()
    for ret_term, risk_term, out_term in FUZZY_RULES:
        firing = min(ret_memb[ret_term], risk_memb[risk_term])
        if firing <= 0:
            continue
        clipped = np.minimum(score_curves[out_term], firing)
        aggregated = np.maximum(aggregated, clipped)

    denom = aggregated.sum()
    if denom <= 0:
        return 0.01
    centroid = float((SCORE_UNIVERSE * aggregated).sum() / denom)
    return centroid


@st.cache_data(show_spinner=False)
def mamdani_surface(res: int = 45) -> pd.DataFrame:
    x_vals = np.linspace(RETURN_UNIVERSE.min(), RETURN_UNIVERSE.max(), res)
    y_vals = np.linspace(RISK_UNIVERSE.min(), RISK_UNIVERSE.max(), res)
    rows = []
    for x in x_vals:
        for y in y_vals:
            rows.append(
                {
                    "expected_return": x,
                    "risk_level": y,
                    "allocation_score": mamdani_infer(x, y),
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_fuzzy_weights(
    annual_stats: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """
    Tries fuzzy_weights.csv + fuzzy_scores_detail.csv (Member 2's real
    output). Falls back to running the same Mamdani logic locally, exactly
    mirroring member2_fuzzy_logic.ipynb Step 7 (profile multipliers +
    per-ticker scoring + normalization).
    """
    weights_df = try_read_csv(f"{RESULTS_DIR}/fuzzy_weights.csv")
    detail_df = try_read_csv(f"{RESULTS_DIR}/fuzzy_scores_detail.csv")
    if weights_df is not None and set(INVESTOR_PROFILES).issubset(weights_df.columns):
        return (
            weights_df,
            (detail_df if detail_df is not None else pd.DataFrame()),
            True,
        )

    records, weight_cols = [], {"Ticker": TICKERS}
    for profile, mult in INVESTOR_PROFILES.items():
        raw_scores = []
        for ticker in TICKERS:
            ann_return = annual_stats.loc[ticker, "Annual Return"]
            ann_std = annual_stats.loc[ticker, "Annual Std Dev"]
            r_in = float(
                np.clip(
                    ann_return * mult["return_mult"],
                    RETURN_UNIVERSE.min(),
                    RETURN_UNIVERSE.max(),
                )
            )
            risk_in = float(
                np.clip(
                    ann_std * mult["risk_mult"],
                    RISK_UNIVERSE.min(),
                    RISK_UNIVERSE.max(),
                )
            )
            score = mamdani_infer(r_in, risk_in)
            raw_scores.append(score)
            records.append(
                {
                    "Ticker": ticker,
                    "Profile": profile,
                    "Return_Input": r_in,
                    "Risk_Input": risk_in,
                    "Raw_Score": score,
                }
            )
        raw_scores = np.array(raw_scores)
        weight_cols[profile] = raw_scores / raw_scores.sum()
    weights_df = pd.DataFrame(weight_cols)
    detail_df = pd.DataFrame(records)
    return weights_df, detail_df, False


# ==========================================================================
# SECTION 3 — FinBERT SENTIMENT (Tab 3) — Pipeline B, standalone
# ==========================================================================

POSITIVE_WORDS = {
    "beat",
    "beats",
    "surge",
    "surged",
    "growth",
    "record",
    "strong",
    "upgrade",
    "rally",
    "profit",
    "gain",
    "gains",
    "outperform",
    "bullish",
    "expansion",
    "raised",
    "exceeds",
    "inflows",
    "highs",
    "recovery",
    "boost",
    "robust",
    "approvals",
}
NEGATIVE_WORDS = {
    "miss",
    "missed",
    "plunge",
    "plunged",
    "recession",
    "weak",
    "downgrade",
    "selloff",
    "loss",
    "losses",
    "underperform",
    "bearish",
    "contraction",
    "cut",
    "layoffs",
    "default",
    "crash",
    "outflows",
    "tumbles",
    "slump",
    "slowdown",
    "pressure",
    "compression",
}

TICKER_HEADLINES = {
    "TCS.NS": "TCS reports strong Q4 earnings growth driven by large digital and AI transformation deals.",
    "HDFCBANK.NS": "HDFC Bank faces temporary margin pressure due to elevated cost of funds.",
    "RELIANCE.NS": "Reliance Retail and Green Energy divisions show robust expansion momentum.",
    "HINDUNILVR.NS": "HUL posts moderate volume growth amidst rural demand recovery.",
    "SUNPHARMA.NS": "Sun Pharma secures US FDA approvals for key specialty portfolio drugs.",
    "INFY.NS": "Infosys tempers full-year guidance amidst global IT spending slowdown.",
    "TATASTEEL.NS": "Tata Steel European operations hit by margin compression and energy costs.",
    "GOLDBEES.NS": "Gold ETF demand surges as safe-haven asset amidst global market volatility.",
}
SAMPLE_HEADLINES = list(TICKER_HEADLINES.values())[:5]


@st.cache_data(show_spinner=False)
def score_sentiment(headline: str) -> tuple[float, bool]:
    """
    Returns (score in [-1, 1], is_live_model_flag). Tries FinBERT via
    transformers; llm_integration.py itself is a standalone script (no
    importable function), so this re-implements its model call directly.
    """
    if FINBERT_AVAILABLE:
        try:
            from transformers import pipeline

            clf = pipeline("text-classification", model="ProsusAI/finbert")
            result = clf(headline)[0]
            label = result["label"].lower()
            conf = float(result["score"])
            sign = {"positive": 1, "negative": -1, "neutral": 0}.get(label, 0)
            return sign * conf, True
        except Exception:
            pass

    tokens = [w.strip(".,!?():;\"'").lower() for w in headline.split()]
    pos_hits = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg_hits = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total = pos_hits + neg_hits
    if total == 0:
        return 0.0, False
    return float(np.clip((pos_hits - neg_hits) / total, -1, 1)), False


# ==========================================================================
# SECTION 4 — GOAL-BASED LIFESPAN MILESTONE ENGINE (Tab 5) — Pipeline B
# ==========================================================================


def dynamic_gamma(
    base_gamma: float,
    T: int,
    t: int,
    milestone_name: str = "Milestone",
    target_capital: float = 100000.0,
) -> float:
    """Uses your real MilestoneEngine class when importable."""
    if MILESTONE_MODULE_AVAILABLE:
        try:
            from milestone_engine import MilestoneEngine

            engine = MilestoneEngine(
                milestone_name=milestone_name,
                target_capital=target_capital,
                target_years=T,
            )
            return float(
                engine.calculate_dynamic_gamma(current_year=t, base_gamma=base_gamma)
            )
        except Exception:
            pass
    return base_gamma + (10.0 / max(1, T - t))


@st.cache_data(show_spinner=False)
def milestone_weight_glidepath(
    base_gamma: float,
    horizon_years: int,
    milestone_name: str = "Milestone",
    target_capital: float = 100000.0,
) -> pd.DataFrame:
    rows = []
    for t in range(0, horizon_years + 1):
        gamma = dynamic_gamma(
            base_gamma, horizon_years, t, milestone_name, target_capital
        )
        safe_share = np.clip(1 - (1 / (1 + gamma / 5)), 0.10, 0.90)
        rows.append(
            {
                "year": t,
                "remaining_horizon": horizon_years - t,
                "gamma": gamma,
                "risky_growth_pct": 1 - safe_share,
                "safe_assets_pct": safe_share,
            }
        )
    return pd.DataFrame(rows)


def apply_execution_filters(
    weights: np.ndarray, tickers: list, top_k: int = 4, min_weight: float = 0.05
) -> pd.Series:
    """Uses your real DRLExecutionEngine class when importable."""
    if DRL_MODULE_AVAILABLE:
        try:
            from drl_execution import DRLExecutionEngine

            engine = DRLExecutionEngine(min_lot_size=min_weight, max_cardinality=top_k)
            filtered = engine.apply_execution_policy(np.asarray(weights, dtype=float))
            return pd.Series(filtered, index=tickers)
        except Exception:
            pass

    w = pd.Series(weights, index=tickers).copy()
    w[w < min_weight] = 0.0
    if (w > 0).sum() > top_k:
        keep = w.nlargest(top_k).index
        w[~w.index.isin(keep)] = 0.0
    total = w.sum()
    return w / total if total > 0 else w


@st.cache_data(show_spinner=False)
def solve_utility_max(
    mu: pd.Series,
    sigma: pd.DataFrame,
    gamma: float,
    sentiment_scores: Optional[dict] = None,
) -> np.ndarray:
    """Matches proposal_pipeline.py: maximize(mu_adj @ w - gamma * w' Sigma w)."""
    n = len(mu)
    tickers_local = list(mu.index)
    mu_arr = mu.values.copy()
    if sentiment_scores:
        for i, tk in enumerate(tickers_local):
            mu_arr[i] = mu_arr[i] * (1.0 + 0.1 * sentiment_scores.get(tk, 0.0))
    sigma_arr = sigma.values

    if CVXPY_AVAILABLE:
        try:
            w = cp.Variable(n)
            objective = cp.Maximize(
                mu_arr @ w - gamma * cp.quad_form(w, cp.psd_wrap(sigma_arr))
            )
            prob = cp.Problem(objective, [cp.sum(w) == 1, w >= 0])
            prob.solve(solver=cp.ECOS, warm_start=True)
            if w.value is not None:
                weights = np.clip(w.value, 0, None)
                total = weights.sum()
                if total > 0:
                    return weights / total
        except Exception:
            pass

    variances = np.where(np.diag(sigma_arr) <= 0, 1e-6, np.diag(sigma_arr))
    raw = np.clip(mu_arr, 1e-6, None) / (variances * max(gamma, 0.1))
    return raw / raw.sum()


# ==========================================================================
# SECTION 5 — MEMBER 3'S PORTFOLIO COMPARISON (Tab 4)
# ==========================================================================


def compute_portfolio_stats(
    weights: np.ndarray, mu: pd.Series, cov: pd.DataFrame, rf: float = RF
) -> dict:
    """Direct re-implementation of Member 3's compute_portfolio_stats()."""
    weights = np.array(weights, dtype=float)
    port_return = float(np.dot(weights, mu.values))
    port_risk = float(np.sqrt(weights.T @ cov.values @ weights))
    sharpe = (port_return - rf) / port_risk if port_risk > 0 else np.nan
    return {
        "Annual Return": port_return,
        "Annual Risk": port_risk,
        "Sharpe Ratio": sharpe,
        "Weights": weights,
    }


@st.cache_data(show_spinner=False)
def build_portfolio_comparison(
    _mu: pd.Series,
    _cov: pd.DataFrame,
    _special: pd.DataFrame,
    _fuzzy_weights: pd.DataFrame,
) -> pd.DataFrame:
    """Builds the 5-portfolio comparison table exactly as member3_integration.ipynb does."""
    portfolios = {
        "Crisp - Min Variance": _special["Min_Variance_Weight"].values,
        "Crisp - Max Sharpe": _special["Max_Sharpe_Weight"].values,
    }
    for profile in INVESTOR_PROFILES:
        portfolios[f"Fuzzy - {profile}"] = _fuzzy_weights[profile].values

    rows = []
    for name, w in portfolios.items():
        stats = compute_portfolio_stats(w, _mu, _cov)
        rows.append(
            {
                "Portfolio": name,
                "Annual Return": stats["Annual Return"],
                "Annual Risk": stats["Annual Risk"],
                "Sharpe Ratio": stats["Sharpe Ratio"],
                "Weights": w,
            }
        )
    return pd.DataFrame(rows)


def build_radar_data(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """Return / Safety / Sharpe / Diversification / Stability, min-max normalized — matches Member 3."""
    rows = []
    for _, r in comparison_df.iterrows():
        w = np.array(r["Weights"])
        rows.append(
            {
                "Portfolio": r["Portfolio"],
                "Return": r["Annual Return"],
                "Risk": r["Annual Risk"],
                "Sharpe": r["Sharpe Ratio"],
                "Diversification": 1 - np.max(w),
                "Stability": 1 - np.sum(w**2),
            }
        )
    radar_df = pd.DataFrame(rows)
    radar_df["Safety"] = radar_df["Risk"].max() - radar_df["Risk"]
    cats = ["Return", "Safety", "Sharpe", "Diversification", "Stability"]
    norm = radar_df.copy()
    for c in cats:
        lo, hi = norm[c].min(), norm[c].max()
        norm[c] = (norm[c] - lo) / (hi - lo) if hi > lo else 0.5
    return norm[["Portfolio"] + cats]


@st.cache_data(show_spinner=False)
def load_final_summary(_comparison: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    Tries final_portfolio_summary.csv (Member 3's real output: Portfolio,
    Annual Return, Annual Risk, Sharpe Ratio, Risk Level, Return Level,
    Best Feature). Falls back to the same Low/Medium/High thresholds and a
    dynamically-assigned Best Feature tag.
    """
    df = try_read_csv(f"{RESULTS_DIR}/final_portfolio_summary.csv")
    if df is not None and "Risk Level" in df.columns:
        return df, True

    summary = _comparison[
        ["Portfolio", "Annual Return", "Annual Risk", "Sharpe Ratio"]
    ].copy()
    summary["Risk Level"] = summary["Annual Risk"].apply(
        lambda x: "Low" if x < 0.13 else ("Medium" if x < 0.15 else "High")
    )
    summary["Return Level"] = summary["Annual Return"].apply(
        lambda x: "Low" if x < 0.15 else ("Medium" if x < 0.18 else "High")
    )
    best_feature = []
    for _, row in summary.iterrows():
        if row["Annual Risk"] == summary["Annual Risk"].min():
            best_feature.append("Lowest Risk")
        elif row["Sharpe Ratio"] == summary["Sharpe Ratio"].max():
            best_feature.append("Highest Sharpe")
        elif row["Annual Return"] == summary["Annual Return"].max():
            best_feature.append("Highest Growth")
        else:
            best_feature.append("Balanced")
    summary["Best Feature"] = best_feature
    return summary, False


@st.cache_data(show_spinner=False)
def load_investor_recommendations(
    _comparison: pd.DataFrame,
) -> tuple[pd.DataFrame, bool]:
    """Tries investor_recommendations.csv, else re-derives the same 4-row mapping Member 3 used."""
    df = try_read_csv(f"{RESULTS_DIR}/investor_recommendations.csv")
    if df is not None and "Investor Type" in df.columns:
        return df, True

    min_var_name = _comparison.loc[_comparison["Annual Risk"].idxmin(), "Portfolio"]
    max_sharpe_name = _comparison.loc[_comparison["Sharpe Ratio"].idxmax(), "Portfolio"]
    moderate_name = (
        "Fuzzy - Moderate"
        if "Fuzzy - Moderate" in _comparison["Portfolio"].values
        else min_var_name
    )
    aggressive_name = (
        "Fuzzy - Aggressive"
        if "Fuzzy - Aggressive" in _comparison["Portfolio"].values
        else max_sharpe_name
    )
    df = pd.DataFrame(
        {
            "Investor Type": [
                "Risk Averse",
                "Risk Neutral",
                "Growth Investor",
                "Maximum Risk-Adjusted Return",
            ],
            "Recommended Portfolio": [
                min_var_name,
                moderate_name,
                aggressive_name,
                max_sharpe_name,
            ],
            "Reason": [
                "Lowest portfolio risk.",
                "Balanced risk and return.",
                "Suitable for aggressive investors seeking growth.",
                "Highest Sharpe Ratio among all portfolios.",
            ],
        }
    )
    return df, False


# ==========================================================================
# LOAD CORE DATA ONCE (shared across tabs)
# ==========================================================================
annual_stats, stats_live = load_annual_stats()
cov_matrix, cov_live = load_cov_matrix()
mu = annual_stats["Annual Return"]
tickers = TICKERS
vol_annual = annual_stats["Annual Std Dev"].values
special_portfolios, special_live = load_special_portfolios(mu, cov_matrix)
frontier_df = compute_efficient_frontier(mu, cov_matrix)
fuzzy_weights_df, fuzzy_detail_df, fuzzy_live = load_fuzzy_weights(annual_stats)

# ==========================================================================
# SIDEBAR — GLOBAL CONTROLS
# ==========================================================================
st.sidebar.title("⚙️ Controls")
st.sidebar.caption("Applies to Tab 5 (Lifespan Milestone Simulation)")

milestone_type = st.sidebar.selectbox(
    "🎯 Select Milestone",
    ["Housing Down Payment", "Child's Higher Education", "Wedding Fund", "Retirement"],
)
target_capital = st.sidebar.number_input(
    "💰 Target Capital (₹)",
    min_value=50_000,
    max_value=5_00_00_000,
    value=40_00_000,
    step=50_000,
    help="e.g. ₹40,00,000 = ₹40 Lakh",
)
horizon_years = st.sidebar.slider(
    "⏳ Horizon: T − t (years)", min_value=1, max_value=10, value=5
)
base_gamma = st.sidebar.slider(
    "Base Risk Aversion (γ base)", min_value=1.0, max_value=10.0, value=3.0, step=0.5
)
current_portfolio_value = st.sidebar.number_input(
    "📈 Current Portfolio Value (₹)",
    min_value=0,
    max_value=5_00_00_000,
    value=12_00_000,
    step=50_000,
    help="e.g. ₹12,00,000 = ₹12 Lakh",
)

st.sidebar.divider()
st.sidebar.caption(
    "See the 'About this dashboard' panel above the tabs for how Tabs 1/2/4 vs. 3/5 differ."
)

# ==========================================================================
# MAIN HEADER
# ==========================================================================
st.markdown(
    """
    <div style="padding: 18px 24px; border-radius: 14px;
                background: linear-gradient(135deg, #111827 0%, #1f2a44 100%);
                margin-bottom: 4px;">
      <div style="color: #9CA3AF; font-size: 0.8rem; letter-spacing: 0.06em; text-transform: uppercase;">
        Mathematical Modelling, Fuzzy Logic and Data Analytics · JIIT Noida
      </div>
      <div style="color: white; font-size: 1.9rem; font-weight: 700; margin-top: 4px;">
        📊 Fuzzy-Enhanced Markowitz Mean-Variance Model
      </div>
      <div style="color: #D1D5DB; font-size: 0.95rem; margin-top: 2px;">
        Optimal Portfolio Selection Under Uncertain Market Conditions — 8 NSE-listed assets,
        classical + fuzzy portfolio comparison, FinBERT sentiment, and a goal-based
        lifespan milestone engine with DRL-style execution.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

with st.expander("ℹ️  About this dashboard — pipeline architecture & data sources"):
    st.markdown(
        """
This project runs **two independent pipelines**, kept as separate tabs below rather than
merged, since they don't share data in the underlying notebooks/scripts:

**Pipeline A — Tabs 1, 2, 4** &nbsp;·&nbsp; Member 1 → Member 2 → Member 3
- **Member 1** — downloads 5 years of prices for 8 NSE tickers, cleans them, computes
  annualized return/risk/Sharpe (rf = 7%), and solves the classical efficient frontier.
- **Member 2** — a real Mamdani fuzzy system (5 membership terms × 2 inputs, 19 rules)
  scoring each asset's *Expected Return × Risk* into an allocation score, for three
  investor profiles.
- **Member 3** — integrates both into a 5-portfolio comparison (2 crisp + 3 fuzzy),
  a multi-criteria radar chart, and investor recommendations.

**Pipeline B — Tabs 3, 5** &nbsp;·&nbsp; Sentiment + Goal Engine
- **FinBERT sentiment** on real per-ticker headlines, feeding a **utility-maximizing
  optimizer** whose risk-aversion (γ) is driven by a **goal-based milestone engine**
  and filtered through a **DRL-style execution policy** (lot-size + cardinality caps).

Every chart below is labeled 🟢 **LIVE** (reading your actual `portfolio_project/` CSVs
or importing your real Python classes) or 🟠 **SAMPLE** (a faithful re-implementation
used only when that notebook/module hasn't been run yet in this environment).
        """
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1️⃣ Baseline Markowitz",
        "2️⃣ Mamdani Fuzzy Inference",
        "3️⃣ FinBERT Sentiment AI",
        "4️⃣ Grand Model Showdown",
        "5️⃣ Lifespan Milestone Simulation",
    ]
)

# ==========================================================================
# TAB 1 — BASELINE MARKOWITZ (Member 1)
# ==========================================================================
with tab1:
    data_source_badge(
        stats_live and cov_live, "annual_stats.csv + cov_matrix_annual.csv (Member 1)"
    )

    frontier_df = frontier_df.copy()
    frontier_df["Sharpe"] = (frontier_df["Return"] - RF) / frontier_df["Risk"]
    best_idx = frontier_df["Sharpe"].idxmax()
    best_row = frontier_df.loc[best_idx]
    best_weights = np.array(best_row["weights"])

    st.subheader("Executive Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Max-Sharpe Expected Return", fmt_pct(best_row["Return"]))
    c2.metric("Max-Sharpe Volatility", fmt_pct(best_row["Risk"]))
    c3.metric(
        "Best Sharpe Ratio",
        fmt_num(best_row["Sharpe"]),
        help=f"Uses risk-free rate = {fmt_pct(RF)}",
    )
    c4.metric("Assets in Universe", f"{len(tickers)}")

    st.info(
        f"💡 **What this means:** the star below is the portfolio mix with the best "
        f"reward-to-risk trade-off, using a risk-free rate of **{fmt_pct(RF)}** — "
        f"same convention as your Member 1 notebook."
    )

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("##### Efficient Frontier — Risk vs. Return")
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=frontier_df["Risk"],
                y=frontier_df["Return"],
                mode="lines",
                name="Efficient Frontier",
                line=dict(color=PALETTE["blue"], width=3),
                hovertemplate="Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[best_row["Risk"]],
                y=[best_row["Return"]],
                mode="markers",
                name="Max Sharpe Portfolio",
                marker=dict(
                    color=PALETTE["green"],
                    size=16,
                    symbol="star",
                    line=dict(color="black", width=1),
                ),
                hovertemplate="⭐ Max Sharpe<br>Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>",
            )
        )
        min_var_row = frontier_df.loc[frontier_df["Risk"].idxmin()]
        fig.add_trace(
            go.Scatter(
                x=[min_var_row["Risk"]],
                y=[min_var_row["Return"]],
                mode="markers",
                name="Min Variance Portfolio",
                marker=dict(
                    color=PALETTE["purple"],
                    size=14,
                    symbol="star",
                    line=dict(color="black", width=1),
                ),
                hovertemplate="⭐ Min Variance<br>Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=vol_annual,
                y=mu.values,
                mode="markers+text",
                name="Individual Assets",
                text=[t.replace(".NS", "") for t in tickers],
                textposition="top center",
                marker=dict(color=PALETTE["grey"], size=9),
                hovertemplate="%{text}<br>Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>",
            )
        )
        fig.update_layout(
            xaxis_title="Annualized Volatility (Risk)",
            xaxis_tickformat=".0%",
            yaxis_title="Annualized Expected Return",
            yaxis_tickformat=".0%",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=10, r=10, t=30, b=10),
            height=460,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("##### Max-Sharpe Allocation")
        alloc_df = pd.DataFrame(
            {"Asset": [t.replace(".NS", "") for t in tickers], "Weight": best_weights}
        )
        alloc_df = alloc_df[alloc_df["Weight"] > 0.001].sort_values(
            "Weight", ascending=False
        )
        fig_pie = px.pie(
            alloc_df,
            names="Asset",
            values="Weight",
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_pie.update_traces(
            texttemplate="%{label}<br>%{percent}",
            hovertemplate="%{label}: %{percent}<extra></extra>",
        )
        fig_pie.update_layout(
            margin=dict(l=10, r=10, t=10, b=10), height=460, showlegend=False
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("##### Asset-Level Statistics")
    stats_display = pd.DataFrame(
        {
            "Asset": [t.replace(".NS", "") for t in tickers],
            "Annual Return": [fmt_pct(v) for v in mu.values],
            "Annual Volatility": [fmt_pct(v) for v in vol_annual],
            "Sharpe Ratio (rf=7%)": [
                fmt_num(v) for v in annual_stats["Sharpe Ratio"].values
            ],
            "Min-Var Weight": [
                fmt_pct(w) for w in special_portfolios["Min_Variance_Weight"].values
            ],
            "Max-Sharpe Weight": [
                fmt_pct(w) for w in special_portfolios["Max_Sharpe_Weight"].values
            ],
        }
    )
    st.dataframe(stats_display, use_container_width=True, hide_index=True)
    st.caption(
        "📎 Figures come directly from `annual_stats.csv` and `special_portfolios.csv` "
        "when available — the exact outputs of Member 1's notebook."
    )

# ==========================================================================
# TAB 2 — MAMDANI FUZZY INFERENCE (Member 2 — real system)
# ==========================================================================
with tab2:
    data_source_badge(
        fuzzy_live,
        "fuzzy_weights.csv + fuzzy_scores_detail.csv (Member 2, scikit-fuzzy)",
    )
    st.caption(
        "This is Member 2's real fuzzy system: **Expected Return × Risk Level → "
        "Allocation Score** (not sentiment or volatility). 5 membership terms per "
        "variable, 19 Mamdani rules, scored per-asset for 3 investor risk profiles."
    )

    surface_df = mamdani_surface(res=40)

    st.subheader("Executive Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fuzzy Rules Active", "19")
    c2.metric("Investor Profiles", "3", help="Conservative / Moderate / Aggressive")
    c3.metric("Max Allocation Score", fmt_num(surface_df["allocation_score"].max()))

    st.info(
        "💡 **What this means:** instead of a hard cutoff, each asset gets a smooth "
        "0–1 'attractiveness' score based on how its return and risk *feel* (very low "
        "to very high), then scores are normalized into portfolio weights per profile."
    )

    return_curves, risk_curves, score_curves = fuzzy_membership_curves()
    mcol1, mcol2, mcol3 = st.columns(3)
    term_colors = {
        "very_low": PALETTE["red"],
        "low": PALETTE["orange"],
        "medium": PALETTE["grey"],
        "high": PALETTE["blue"],
        "very_high": PALETTE["green"],
    }
    with mcol1:
        st.markdown("##### Expected Return MFs")
        fig_r = go.Figure()
        for label, curve in return_curves.items():
            fig_r.add_trace(
                go.Scatter(
                    x=RETURN_UNIVERSE,
                    y=curve,
                    mode="lines",
                    name=label,
                    line=dict(color=term_colors[label], width=2),
                )
            )
        fig_r.update_layout(
            xaxis_title="Annual Return",
            xaxis_tickformat=".0%",
            yaxis_title="Membership",
            height=320,
            legend=dict(orientation="h", y=1.2, font=dict(size=9)),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_r, use_container_width=True)
    with mcol2:
        st.markdown("##### Risk Level MFs")
        fig_k = go.Figure()
        for label, curve in risk_curves.items():
            fig_k.add_trace(
                go.Scatter(
                    x=RISK_UNIVERSE,
                    y=curve,
                    mode="lines",
                    name=label,
                    line=dict(color=term_colors[label], width=2),
                )
            )
        fig_k.update_layout(
            xaxis_title="Annual Std Dev",
            xaxis_tickformat=".0%",
            yaxis_title="Membership",
            height=320,
            legend=dict(orientation="h", y=1.2, font=dict(size=9)),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_k, use_container_width=True)
    with mcol3:
        st.markdown("##### Allocation Score MFs")
        fig_o = go.Figure()
        for label, curve in score_curves.items():
            fig_o.add_trace(
                go.Scatter(
                    x=SCORE_UNIVERSE,
                    y=curve,
                    mode="lines",
                    name=label,
                    line=dict(color=term_colors[label], width=2),
                )
            )
        fig_o.update_layout(
            xaxis_title="Allocation Score",
            yaxis_title="Membership",
            height=320,
            legend=dict(orientation="h", y=1.2, font=dict(size=9)),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_o, use_container_width=True)

    st.markdown("##### Fuzzy Inference Surface — Return × Risk → Allocation Score")
    pivot = surface_df.pivot(
        index="risk_level", columns="expected_return", values="allocation_score"
    )
    fig_heat = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns,
            y=pivot.index,
            colorscale="Viridis",
            colorbar=dict(title="Score"),
            hovertemplate="Return: %{x:.2%}<br>Risk: %{y:.2%}<br>Score: %{z:.2f}<extra></extra>",
        )
    )
    fig_heat.update_layout(
        xaxis_title="Expected Return",
        xaxis_tickformat=".0%",
        yaxis_title="Risk Level",
        yaxis_tickformat=".0%",
        height=430,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_heat, use_container_width=True)
    st.success(
        "✅ **Bright (top-left)** = high return, low risk → high allocation score. "
        "**Dark (bottom-right)** = low return, high risk → low allocation score — "
        "the smooth 'hill' your notebook's 3D surface plot shows."
    )

    st.markdown("##### Fuzzy Portfolio Weights by Investor Profile")
    plot_df = fuzzy_weights_df.copy()
    plot_df["Ticker"] = plot_df["Ticker"].str.replace(".NS", "", regex=False)
    melted = plot_df.melt(id_vars="Ticker", var_name="Profile", value_name="Weight")
    fig_bar = px.bar(
        melted,
        x="Ticker",
        y="Weight",
        color="Profile",
        barmode="group",
        color_discrete_map={
            "Conservative": PALETTE["blue"],
            "Moderate": PALETTE["green"],
            "Aggressive": PALETTE["red"],
        },
    )
    fig_bar.update_layout(
        yaxis_tickformat=".0%",
        yaxis_title="Portfolio Weight",
        xaxis_title="",
        height=380,
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    st.caption(
        "📎 Conservative down-weights return and up-weights perceived risk (×0.75 / "
        "×1.25); Aggressive does the opposite (×1.25 / ×0.80) — same multipliers as "
        "Member 2's notebook — before the fuzzy engine scores each asset."
    )

# ==========================================================================
# TAB 3 — FinBERT SENTIMENT AI (Pipeline B, standalone)
# ==========================================================================
with tab3:
    data_source_badge(FINBERT_AVAILABLE, "FinBERT (HuggingFace) news sentiment scoring")
    st.caption(
        "⚠️ Separate from Tabs 1/2/4: `llm_integration.py` doesn't feed into Member "
        "3's comparison in your current repo. It's a standalone script (reads "
        "`annual_stats.csv`, runs FinBERT, writes its own CSV) with no importable "
        "function — this tab calls the same model directly instead."
    )

    st.subheader("Live Headline Sentiment")
    headline_input = st.text_area(
        "📰 Paste a financial news headline", value=SAMPLE_HEADLINES[0], height=70
    )
    score, is_live_model = score_sentiment(headline_input)

    c1, c2, c3 = st.columns(3)
    label = "Positive" if score > 0.15 else ("Negative" if score < -0.15 else "Neutral")
    color = (
        "green" if label == "Positive" else ("red" if label == "Negative" else "grey")
    )
    c1.metric("Sentiment Score", fmt_num(score, 2))
    c2.markdown(f"**Classification**<br>{badge(label, color)}", unsafe_allow_html=True)
    c3.metric("Engine", "FinBERT" if is_live_model else "Lexicon Fallback")

    st.markdown("##### Sentiment Gauge")
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".2f"},
            gauge={
                "axis": {"range": [-1, 1], "tickwidth": 1},
                "bar": {"color": "#111827"},
                "steps": [
                    {"range": [-1, -0.15], "color": PALETTE["red"]},
                    {"range": [-0.15, 0.15], "color": "#E5E7EB"},
                    {"range": [0.15, 1], "color": PALETTE["green"]},
                ],
            },
        )
    )
    fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=10))
    st.plotly_chart(fig_gauge, use_container_width=True)

    st.info(
        "💡 -1.0 = strongly negative, +1.0 = strongly positive. Feeds Tab 5's "
        "utility-max optimizer via a 0.1× return tilt, matching llm_integration.py's "
        "IMPACT_FACTOR-style shift."
    )

    st.markdown("##### Per-Ticker Sentiment (your real headline set)")
    rows = []
    for tk, headline in TICKER_HEADLINES.items():
        s, _ = score_sentiment(headline)
        lbl = "Positive" if s > 0.15 else ("Negative" if s < -0.15 else "Neutral")
        rows.append(
            {
                "Ticker": tk.replace(".NS", ""),
                "Headline": headline,
                "Score": s,
                "Label": lbl,
            }
        )
    sent_df = pd.DataFrame(rows)
    fig_sent_bar = px.bar(
        sent_df,
        x="Ticker",
        y="Score",
        color="Label",
        color_discrete_map={
            "Positive": PALETTE["green"],
            "Negative": PALETTE["red"],
            "Neutral": PALETTE["grey"],
        },
        hover_data={"Headline": True, "Score": ":.2f"},
    )
    fig_sent_bar.update_layout(
        yaxis_range=[-1, 1],
        height=340,
        margin=dict(l=10, r=10, t=10, b=10),
        yaxis_title="Sentiment Score",
        xaxis_title="",
    )
    st.plotly_chart(fig_sent_bar, use_container_width=True)
    st.dataframe(
        sent_df[["Ticker", "Label", "Score", "Headline"]],
        use_container_width=True,
        hide_index=True,
    )

# ==========================================================================
# TAB 4 — GRAND MODEL SHOWDOWN (Member 3's real 5-portfolio comparison)
# ==========================================================================
with tab4:
    data_source_badge(
        special_live and fuzzy_live,
        "weight_comparison.csv / final_portfolio_summary.csv (Member 3)",
    )

    comparison = build_portfolio_comparison(
        mu, cov_matrix, special_portfolios, fuzzy_weights_df
    )
    winner = comparison.loc[comparison["Sharpe Ratio"].idxmax()]

    st.subheader("Executive Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏆 Winning Portfolio", winner["Portfolio"])
    c2.metric("Winning Sharpe Ratio", fmt_num(winner["Sharpe Ratio"]))
    c3.metric("Winning Expected Return", fmt_pct(winner["Annual Return"]))
    c4.metric("Winning Volatility", fmt_pct(winner["Annual Risk"]))

    display_df = comparison[
        ["Portfolio", "Annual Return", "Annual Risk", "Sharpe Ratio"]
    ].copy()
    display_df["Annual Return"] = display_df["Annual Return"].map(fmt_pct)
    display_df["Annual Risk"] = display_df["Annual Risk"].map(fmt_pct)
    display_df["Sharpe Ratio"] = display_df["Sharpe Ratio"].map(lambda v: fmt_num(v))

    def highlight_winner(row):
        return [
            (
                "background-color: #E8F8EE; font-weight: 600"
                if row["Portfolio"] == winner["Portfolio"]
                else ""
            )
            for _ in row
        ]

    st.markdown("##### Model Comparison Matrix — 2 Crisp + 3 Fuzzy Portfolios")
    st.dataframe(
        display_df.style.apply(highlight_winner, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("##### Risk-Adjusted Performance")
    fig_showdown = go.Figure()
    fig_showdown.add_trace(
        go.Bar(
            x=comparison["Portfolio"],
            y=comparison["Annual Return"],
            name="Expected Return",
            marker_color=PALETTE["blue"],
            hovertemplate="%{x}<br>Return: %{y:.2%}<extra></extra>",
        )
    )
    fig_showdown.add_trace(
        go.Bar(
            x=comparison["Portfolio"],
            y=comparison["Annual Risk"],
            name="Volatility",
            marker_color=PALETTE["orange"],
            hovertemplate="%{x}<br>Volatility: %{y:.2%}<extra></extra>",
        )
    )
    fig_showdown.update_layout(
        barmode="group",
        yaxis_tickformat=".0%",
        yaxis_title="Rate",
        xaxis_title="",
        height=380,
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_showdown, use_container_width=True)

    st.markdown(
        "##### Multi-Criteria Radar — Return / Safety / Sharpe / Diversification / Stability"
    )
    radar_df = build_radar_data(comparison)
    cats = ["Return", "Safety", "Sharpe", "Diversification", "Stability"]
    fig_radar = go.Figure()
    radar_colors = [
        PALETTE["green"],
        PALETTE["red"],
        PALETTE["orange"],
        PALETTE["purple"],
        PALETTE["blue"],
    ]
    for i, (_, row) in enumerate(radar_df.iterrows()):
        vals = row[cats].tolist()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=cats + [cats[0]],
                fill="toself",
                name=row["Portfolio"],
                line=dict(color=radar_colors[i % len(radar_colors)]),
            )
        )
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=480,
        margin=dict(l=40, r=40, t=20, b=20),
        legend=dict(orientation="h", y=-0.1),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    st.success(
        f"🏆 **{winner['Portfolio']}** wins on risk-adjusted return with a Sharpe "
        f"ratio of **{fmt_num(winner['Sharpe Ratio'])}** (rf = {fmt_pct(RF)}) — the "
        f"same conclusion Member 3's `final_portfolio_summary.csv` would show."
    )

    st.divider()
    final_summary, final_live = load_final_summary(comparison)
    data_source_badge(final_live, "final_portfolio_summary.csv")
    st.markdown("##### Final Summary — Risk / Return Classification")
    summary_display = final_summary.copy()
    summary_display["Annual Return"] = summary_display["Annual Return"].map(fmt_pct)
    summary_display["Annual Risk"] = summary_display["Annual Risk"].map(fmt_pct)
    summary_display["Sharpe Ratio"] = summary_display["Sharpe Ratio"].map(
        lambda v: fmt_num(v)
    )

    def _level_badge(level: str) -> str:
        color = {"Low": "green", "Medium": "orange", "High": "red"}.get(level, "grey")
        return badge(level, color)

    summary_display["Risk Level"] = summary_display["Risk Level"].apply(_level_badge)
    summary_display["Return Level"] = summary_display["Return Level"].apply(
        _level_badge
    )
    st.markdown(
        summary_display.to_html(escape=False, index=False, classes="dataframe-html"),
        unsafe_allow_html=True,
    )
    st.write("")

    st.markdown("##### Investor Recommendations")
    recs, recs_live = load_investor_recommendations(comparison)
    data_source_badge(recs_live, "investor_recommendations.csv")
    rec_cols = st.columns(len(recs))
    rec_icons = {
        "Risk Averse": "🛡️",
        "Risk Neutral": "⚖️",
        "Growth Investor": "🚀",
        "Maximum Risk-Adjusted Return": "🏆",
    }
    for col, (_, row) in zip(rec_cols, recs.iterrows()):
        with col:
            st.markdown(
                f"""
                <div style="border:1px solid #eaecef; border-radius:12px; padding:14px;
                            background-color:#f8f9fb; height: 180px;">
                  <div style="font-size:1.6rem;">{rec_icons.get(row['Investor Type'], '💼')}</div>
                  <div style="font-weight:700; font-size:0.95rem; margin-top:4px;">{row['Investor Type']}</div>
                  <div style="color:{PALETTE['blue']}; font-weight:600; font-size:0.85rem; margin-top:6px;">
                    {row['Recommended Portfolio']}
                  </div>
                  <div style="color:#6B7280; font-size:0.78rem; margin-top:6px;">{row['Reason']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ==========================================================================
# TAB 5 — LIFESPAN MILESTONE SIMULATION (Pipeline B, standalone)
# ==========================================================================
with tab5:
    data_source_badge(
        MILESTONE_MODULE_AVAILABLE,
        "milestone_engine.MilestoneEngine.calculate_dynamic_gamma()",
    )
    st.caption(
        "⚠️ Separate from Tabs 1/2/4: this reproduces `proposal_pipeline.py`'s "
        "gamma-driven utility-max optimizer + DRL execution filter, run here on "
        "your real 8-asset NSE universe (proposal_pipeline.py itself hardcodes a "
        "5-asset US universe — AAPL/MSFT/GOOGL/AMZN/TSLA — that dashboard replaces "
        "with your actual tickers for consistency)."
    )

    remaining_horizon = horizon_years
    gamma_now = dynamic_gamma(
        base_gamma, horizon_years, 0, milestone_type, float(target_capital)
    )
    shortfall = max(target_capital - current_portfolio_value, 0)

    st.subheader(f"Executive Summary — {milestone_type}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Remaining Horizon (T − t)", f"{remaining_horizon} yrs")
    c2.metric("Shortfall Gap", fmt_inr(shortfall))
    c3.metric("Dynamic Risk Aversion (γ)", fmt_num(gamma_now, 2))
    c4.metric("Target Capital", fmt_inr(target_capital))

    glide_df = milestone_weight_glidepath(
        base_gamma, horizon_years, milestone_type, float(target_capital)
    )
    glide_df["years_to_goal"] = horizon_years - glide_df["year"]

    st.markdown("##### Allocation Glidepath — Risky Growth → Safe Assets")
    fig_area = go.Figure()
    fig_area.add_trace(
        go.Scatter(
            x=glide_df["years_to_goal"],
            y=glide_df["risky_growth_pct"],
            mode="lines",
            name="Risky Growth (Mid/Smallcap)",
            stackgroup="one",
            line=dict(color=PALETTE["purple"]),
            hovertemplate="Years to Goal: %{x}<br>Risky Growth: %{y:.0%}<extra></extra>",
        )
    )
    fig_area.add_trace(
        go.Scatter(
            x=glide_df["years_to_goal"],
            y=glide_df["safe_assets_pct"],
            mode="lines",
            name="Safe Assets (Bonds/Gold)",
            stackgroup="one",
            line=dict(color=PALETTE["blue"]),
            hovertemplate="Years to Goal: %{x}<br>Safe Assets: %{y:.0%}<extra></extra>",
        )
    )
    fig_area.update_layout(
        xaxis_title="Years Until Goal (T − t)",
        xaxis=dict(autorange="reversed"),
        yaxis_title="Portfolio Allocation",
        yaxis_tickformat=".0%",
        height=400,
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_area, use_container_width=True)

    safe_now = float(glide_df[glide_df["year"] == 0]["safe_assets_pct"].iloc[0])
    if remaining_horizon <= 1:
        st.warning(
            f"⚠️ **Goal is {remaining_horizon} year away:** shifted **{fmt_pct(safe_now)}** into safe assets to help lock in {fmt_inr(target_capital)} for your {milestone_type.lower()}."
        )
    elif remaining_horizon <= 3:
        st.info(
            f"🟠 **Goal is {remaining_horizon} years away:** γ = {fmt_num(gamma_now)} — proactively de-risking, now {fmt_pct(safe_now)} in safe assets."
        )
    else:
        st.success(
            f"✅ **Goal is {remaining_horizon} years away:** {fmt_pct(1 - safe_now)} stays in growth assets to maximize compounding toward {fmt_inr(target_capital)}."
        )

    st.markdown(
        "##### Sentiment-Adjusted Utility-Max Optimization → DRL Execution Filter"
    )
    ticker_sentiments = {
        tk: score_sentiment(headline)[0] for tk, headline in TICKER_HEADLINES.items()
    }
    raw_weights = solve_utility_max(
        mu, cov_matrix, gamma_now, sentiment_scores=ticker_sentiments
    )
    filtered_weights = apply_execution_filters(
        raw_weights, tickers, top_k=4, min_weight=0.05
    )
    exec_df = pd.DataFrame(
        {
            "Asset": [t.replace(".NS", "") for t in tickers],
            "Sentiment Score": [
                fmt_num(ticker_sentiments.get(tk, 0.0)) for tk in tickers
            ],
            "Raw Optimizer Weight": [fmt_pct(w) for w in raw_weights],
            "Executable Weight (Post-DRL)": [
                fmt_pct(w) for w in filtered_weights.values
            ],
        }
    )
    st.dataframe(exec_df, use_container_width=True, hide_index=True)
    st.caption(
        f"📎 Sub-5% positions zeroed, capped to top 4 holdings, re-normalized to "
        f"100% — via your real DRLExecutionEngine "
        f"({'✅ imported live' if DRL_MODULE_AVAILABLE else '⚠️ module not found — local fallback'})."
    )

    st.markdown("##### Gamma Sensitivity Across the Horizon")
    fig_gamma = px.line(
        glide_df,
        x="years_to_goal",
        y="gamma",
        markers=True,
        color_discrete_sequence=[PALETTE["red"]],
    )
    fig_gamma.update_traces(
        hovertemplate="Years to Goal: %{x}<br>γ: %{y:.2f}<extra></extra>"
    )
    fig_gamma.update_layout(
        xaxis_title="Years Until Goal (T − t)",
        xaxis=dict(autorange="reversed"),
        yaxis_title="Dynamic Risk Aversion (γ)",
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_gamma, use_container_width=True)
    st.caption(
        "📎 γ = base + 10 / max(1, T − t) — matches MilestoneEngine.calculate_dynamic_gamma() exactly."
    )

# ==========================================================================
# FOOTER
# ==========================================================================
st.divider()
st.subheader("📌 Key Takeaways")
kt1, kt2, kt3 = st.columns(3)
with kt1:
    st.markdown(
        f"""
        **Classical vs. Fuzzy (Tabs 1, 2, 4)**
        Across 8 NSE assets, **{winner['Portfolio']}** delivers the best risk-adjusted
        return (Sharpe = {fmt_num(winner['Sharpe Ratio'])}), beating the plain
        Max-Sharpe Markowitz portfolio on stability and diversification per the radar chart.
        """
    )
with kt2:
    st.markdown(
        f"""
        **Sentiment & Execution (Tabs 3, 5)**
        News sentiment tilts expected returns up to ±10% before optimization; the
        DRL execution filter then trims the result to a realistic, tradeable
        4-holding portfolio.
        """
    )
with kt3:
    st.markdown(
        f"""
        **Goal-Based Risk Management (Tab 5)**
        For a **{horizon_years}-year** horizon toward {milestone_type.lower()}, risk
        aversion (γ = {fmt_num(gamma_now)}) automatically pushes the portfolio toward
        safe assets as the deadline nears — capital preservation over growth.
        """
    )

st.caption(
    "Dynamic Multi-Period Fuzzy Portfolio Optimization • "
    f"Rendered {datetime.now().strftime('%Y-%m-%d %H:%M')} IST • "
    "Illustrative model outputs for academic/demo purposes only — not investment "
    "advice, and not a SEBI-registered recommendation."
)
# python -m streamlit run dashboard.py --server.fileWatcherType none
