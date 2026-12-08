"""What the Space computes, kept free of Gradio so it can be tested in the repo."""
from __future__ import annotations

import pandas as pd

METRICS = {
    "discovery_diff": "New-restaurant top-10 hit rate (discovery)",
    "recall_all_orders_diff": "Top-10 recall on all orders, repeats included",
    "discovery_irt_diff": "IRT ability on discovery cases",
    "observed_ab_diff": "A/B test, 600 users per arm",
}
DECISIONS = {"ship": "Should ship", "block": "Should block", "neutral": "Either is fine"}


def summary(df: pd.DataFrame, metric: str) -> dict:
    """Rank agreement and sign agreement between an offline difference and the true conversion lift."""
    if df.empty:
        return {"n": 0, "spearman": float("nan"), "sign_agreement": float("nan")}
    x, y = df[metric], df["true_conversion_lift"]
    return {"n": int(len(df)), "spearman": float(x.rank().corr(y.rank())),
            "sign_agreement": float(((x > 0) == (y > 0)).mean())}


def points(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "offline difference": df[metric].astype(float),
        "true conversion lift (pp)": df["true_conversion_lift"].astype(float) * 100,
        "truth": df["true_decision"].map(DECISIONS).fillna(df["true_decision"]),
        "candidate": df["candidate"], "quarter": df["quarter"].astype(str),
    })
    return out.reset_index(drop=True)


def misleading(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Candidates where the offline number points the other way from the truth, worst true effect first."""
    bad = df[(df[metric] > 0) != (df["true_conversion_lift"] > 0)]
    bad = bad.assign(gap=(bad["true_conversion_lift"]).abs()).sort_values("gap", ascending=False)
    return pd.DataFrame({
        "candidate": bad["candidate"], "quarter": bad["quarter"],
        "offline difference": bad[metric].astype(float).round(4),
        "truth (pp)": (bad["true_conversion_lift"].astype(float) * 100).round(2),
        "should": bad["true_decision"], "platform shipped": bad["platform_ships"],
        "leaderboard shipped": bad["leaderboard_ships"],
    }).reset_index(drop=True)
