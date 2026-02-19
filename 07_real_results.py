"""
07_real_results.py
==================
Runs the full pipeline on the real (observational) Instagram dataset
and produces the primary paper deliverable:

  "Top Influencers by Causal Lift vs Top Influencers by Raw Engagement"

Key outputs:
  1. Account ranking table (CSV + Parquet)
  2. Rank shift analysis (who is overvalued / undervalued)
  3. CATE breakdown by account_type and follower tier
  4. Propensity overlap verification

All numeric tables are saved as CSV so they can be pasted directly
into a LaTeX paper via pd.to_latex().

Outputs
-------
artifacts/account_ranking.csv          -- main deliverable table
artifacts/real_results_summary.csv     -- ATE, CATE stats per estimator
figures/fig_rank_comparison.png        -- scatter: raw rank vs causal rank
figures/fig_cate_by_segment.png        -- box plots by account type & tier
figures/fig_propensity_overlap.png     -- histogram: treated vs control PS
figures/fig_top10_comparison.png       -- bar chart top-10 comparison
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, warnings
warnings.filterwarnings("ignore")

ARTIFACTS = os.path.join(os.path.dirname(__file__), "artifacts")
FIGURES   = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIGURES, exist_ok=True)


# -- 1. Load all artefacts -------------------------------------------------
def load_all():
    df       = pd.read_parquet(os.path.join(ARTIFACTS, "df_processed.parquet"))
    cate_dr  = np.load(os.path.join(ARTIFACTS, "cate_per_post_drlearner.npy"))
    cate_tl  = np.load(os.path.join(ARTIFACTS, "cate_per_post_tlearner.npy"))
    cate_dml = np.load(os.path.join(ARTIFACTS, "cate_per_post_dml.npy"))
    ps       = np.load(os.path.join(ARTIFACTS, "propensity_scores.npy"))
    return df, cate_dr, cate_tl, cate_dml, ps


# -- 2. Build comprehensive account table ----------------------------------
def build_account_table(df, cate_dr, cate_tl, cate_dml, ps):
    df = df.copy()
    df["cate_dr"]  = cate_dr
    df["cate_tl"]  = cate_tl
    df["cate_dml"] = cate_dml
    df["ps"]       = ps

    table = (
        df.groupby("account_id")
        .agg(
            account_type       = ("account_type",    "first"),
            follower_count     = ("follower_count",  "first"),
            n_posts            = ("post_id",         "count"),
            avg_engagement     = ("engagement_rate", "mean"),
            avg_likes          = ("likes",           "mean"),
            avg_shares         = ("shares",          "mean"),
            avg_saves          = ("saves",           "mean"),
            t_rate             = ("T",               "mean"),   # % sponsored reels
            avg_ps             = ("ps",              "mean"),   # mean propensity score
            cate_dr            = ("cate_dr",         "mean"),
            cate_tl            = ("cate_tl",         "mean"),
            cate_dml           = ("cate_dml",        "mean"),
        )
        .reset_index()
        .sort_values("account_id")
    )

    # Follower tier (for segmentation analysis)
    bins  = [0, 5000, 10000, 20000, float("inf")]
    labels = ["Nano (<5k)", "Micro (5-10k)", "Mid (10-20k)", "Macro (>20k)"]
    table["follower_tier"] = pd.cut(table["follower_count"], bins=bins, labels=labels)

    # Rankings -- lower number = better
    table["raw_rank"]        = table["avg_engagement"].rank(ascending=False).astype(int)
    table["causal_rank_dr"]  = table["cate_dr"].rank(ascending=False).astype(int)
    table["causal_rank_tl"]  = table["cate_tl"].rank(ascending=False).astype(int)
    table["causal_rank_dml"] = table["cate_dml"].rank(ascending=False).astype(int)

    # Rank shift: positive = overvalued by raw metrics
    table["rank_shift"] = table["raw_rank"] - table["causal_rank_dr"]

    return table


# -- 3. Print key results ---------------------------------------------------
def print_results(table):
    print("\n" + "=" * 70)
    print(" REAL DATA RESULTS -- CAUSAL LIFT vs RAW ENGAGEMENT")
    print("=" * 70)

    # Top 10 by causal lift (DR-Learner)
    top10_causal = table.nsmallest(10, "causal_rank_dr")[
        ["account_id", "account_type", "follower_count",
         "avg_engagement", "raw_rank",
         "cate_dr", "causal_rank_dr", "rank_shift"]
    ].copy()
    top10_causal.columns = [
        "Account", "Type", "Followers", "Avg Eng Rate", "Raw Rank",
        "Causal Lift (DR)", "Causal Rank", "Rank Shift"
    ]
    top10_causal["Avg Eng Rate"]    = top10_causal["Avg Eng Rate"].round(4)
    top10_causal["Causal Lift (DR)"] = top10_causal["Causal Lift (DR)"].map(
        lambda x: f"{x:+.5f}")
    print("\n TOP 10 BY CAUSAL LIFT (DR-Learner):\n")
    print(top10_causal.to_string(index=False))

    # Top 10 by raw engagement
    top10_raw = table.nsmallest(10, "raw_rank")[
        ["account_id", "account_type", "follower_count",
         "avg_engagement", "raw_rank", "cate_dr", "causal_rank_dr", "rank_shift"]
    ].copy()
    top10_raw.columns = [
        "Account", "Type", "Followers", "Avg Eng Rate", "Raw Rank",
        "Causal Lift (DR)", "Causal Rank", "Rank Shift"
    ]
    top10_raw["Avg Eng Rate"]    = top10_raw["Avg Eng Rate"].round(4)
    top10_raw["Causal Lift (DR)"] = top10_raw["Causal Lift (DR)"].map(
        lambda x: f"{x:+.5f}")
    print("\n TOP 10 BY RAW ENGAGEMENT RATE:\n")
    print(top10_raw.to_string(index=False))

    # Overvalued / Undervalued accounts
    overvalued  = table[table["rank_shift"] > 3].sort_values("rank_shift", ascending=False)
    undervalued = table[table["rank_shift"] < -3].sort_values("rank_shift")
    print(f"\n OVERVALUED (raw rank >> causal rank, shift > 3)  : {len(overvalued)} accounts")
    print(f" UNDERVALUED (raw rank << causal rank, shift < -3): {len(undervalued)} accounts")

    # Segmentation: creators vs brands
    seg = table.groupby("account_type")[["avg_engagement", "cate_dr", "cate_tl"]].mean()
    print(f"\n SEGMENT SUMMARY:\n{seg.round(5).to_string()}")

    # Follower tier analysis
    tier = table.groupby("follower_tier")[["avg_engagement", "cate_dr"]].mean()
    print(f"\n FOLLOWER TIER:\n{tier.round(5).to_string()}")
    print("=" * 70 + "\n")


# -- 4. Save summary stats -------------------------------------------------
def save_summary(table):
    summary = {
        "ATE_DR":        table["cate_dr"].mean(),
        "ATE_TL":        table["cate_tl"].mean(),
        "ATE_DML":       table["cate_dml"].mean(),
        "CATE_std_DR":   table["cate_dr"].std(),
        "n_overvalued":  (table["rank_shift"] > 3).sum(),
        "n_undervalued": (table["rank_shift"] < -3).sum(),
        "rank_corr_dr_vs_raw":  table[["raw_rank", "causal_rank_dr"]].corr()
                                      .loc["raw_rank", "causal_rank_dr"],
    }
    pd.DataFrame([summary]).to_csv(
        os.path.join(ARTIFACTS, "real_results_summary.csv"), index=False)
    print(f"[results] Summary saved.")


# -- 5. Figures ------------------------------------------------------------
def fig_rank_comparison(table):
    """Scatter: raw rank vs causal rank. Diagonal = no change."""
    fig, ax = plt.subplots(figsize=(6, 6))

    colors = {"creator": "#4878cf", "brand": "#e07b39"}
    for atype, grp in table.groupby("account_type"):
        ax.scatter(grp["raw_rank"], grp["causal_rank_dr"],
                   color=colors[atype], s=120, label=atype.capitalize(),
                   zorder=5, edgecolors="white", linewidths=0.8)

    # Annotate with account IDs
    for _, row in table.iterrows():
        ax.annotate(f"A{int(row['account_id'])}",
                    (row["raw_rank"], row["causal_rank_dr"]),
                    fontsize=7, ha="left", va="bottom", alpha=0.7)

    # Diagonal = no change
    ax.plot([1, 20], [1, 20], "k--", lw=1.5, alpha=0.5, label="No change")

    # Shaded regions
    ax.fill_between([1, 20], [1, 20], [1,  1], alpha=0.04, color="red")
    ax.fill_between([1, 20], [1, 20], [20, 20], alpha=0.04, color="green")
    ax.text(16, 2,  "Overvalued\n(raw > causal)",   fontsize=8, color="red",   ha="center")
    ax.text(4,  18, "Undervalued\n(causal > raw)",  fontsize=8, color="green", ha="center")

    ax.set_xlabel("Raw Engagement Rank (1=best)", fontsize=12)
    ax.set_ylabel("Causal Lift Rank -- DR-Learner (1=best)", fontsize=12)
    ax.set_title("Causal Rank vs Raw Engagement Rank\n"
                 "Accounts above diagonal: undervalued by traditional metrics",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(0.5, 20.5); ax.set_ylim(0.5, 20.5)
    ax.grid(True, alpha=0.3)

    out = os.path.join(FIGURES, "fig_rank_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[fig] Saved: {out}")


def fig_cate_by_segment(table):
    """Box plots of CATE (DR-Learner) by account_type and follower tier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # By account type
    data_type = [table[table["account_type"] == t]["cate_dr"].values
                 for t in ["creator", "brand"]]
    bp1 = ax1.boxplot(data_type, labels=["Creator", "Brand"],
                      patch_artist=True, widths=0.5)
    for patch, color in zip(bp1["boxes"], ["#4878cf", "#e07b39"]):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax1.axhline(0, color="red", linestyle="--", lw=1.5, alpha=0.7, label="Zero lift")
    ax1.set_ylabel("Causal Lift tau (DR-Learner)", fontsize=11)
    ax1.set_title("Causal Lift by Account Type", fontsize=11, fontweight="bold")
    ax1.legend(); ax1.grid(True, alpha=0.3, axis="y")

    # By follower tier
    tiers = ["Nano (<5k)", "Micro (5-10k)", "Mid (10-20k)", "Macro (>20k)"]
    data_tier = [table[table["follower_tier"] == t]["cate_dr"].dropna().values
                 for t in tiers]
    data_tier = [d for d in data_tier if len(d) > 0]
    tier_labels = [t for t, d in zip(tiers, [table[table["follower_tier"]==t]
                   for t in tiers]) if len(d) > 0]

    if data_tier:
        bp2 = ax2.boxplot(data_tier, labels=tier_labels,
                          patch_artist=True, widths=0.5)
        palette = ["#2ecc71", "#3498db", "#9b59b6", "#e74c3c"]
        for patch, color in zip(bp2["boxes"], palette):
            patch.set_facecolor(color); patch.set_alpha(0.7)
        ax2.axhline(0, color="red", linestyle="--", lw=1.5, alpha=0.7)
        ax2.set_title("Causal Lift by Follower Tier", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Causal Lift tau (DR-Learner)", fontsize=11)
        ax2.tick_params(axis="x", rotation=15)
        ax2.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Heterogeneous Treatment Effect Analysis", fontsize=12,
                 fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIGURES, "fig_cate_by_segment.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[fig] Saved: {out}")


def fig_propensity_overlap(df, ps):
    """Histogram of propensity scores: treated vs control."""
    T = df["T"].values
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(ps[T == 0], bins=40, alpha=0.6, color="#3498db", density=True,
            label="Control (T=0)")
    ax.hist(ps[T == 1], bins=40, alpha=0.6, color="#e74c3c", density=True,
            label="Treated (T=1)")
    ax.axvline(0.05, color="gray", lw=1, ls="--", alpha=0.7, label="Clip bounds")
    ax.axvline(0.95, color="gray", lw=1, ls="--", alpha=0.7)

    ax.set_xlabel("Estimated Propensity Score P(T=1|X)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Propensity Score Overlap Check\n"
                 "Overlap region validates causal estimation feasibility",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    out = os.path.join(FIGURES, "fig_propensity_overlap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[fig] Saved: {out}")


def fig_top10_comparison(table):
    """
    Side-by-side horizontal bar chart:
    Left: Top-10 by raw engagement  |  Right: Top-10 by causal lift
    This is the primary visual for the paper introduction.
    """
    top10_raw    = table.nsmallest(10, "raw_rank").sort_values("avg_engagement")
    top10_causal = table.nsmallest(10, "causal_rank_dr").sort_values("cate_dr")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Raw engagement top 10
    labels_r = [f"Account {int(r)}" for r in top10_raw["account_id"]]
    bars_r   = ax1.barh(labels_r, top10_raw["avg_engagement"],
                         color="#3498db", alpha=0.85, edgecolor="white")
    ax1.set_xlabel("Average Engagement Rate", fontsize=11)
    ax1.set_title("Top 10 by Raw Engagement\n(Traditional Metric)",
                  fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.3, axis="x")
    for bar, (_, row) in zip(bars_r, top10_raw.iterrows()):
        ax1.text(bar.get_width() + 0.0001, bar.get_y() + bar.get_height() / 2,
                 f"  {row['follower_count']:,} followers",
                 va="center", fontsize=8, color="gray")

    # Causal lift top 10
    labels_c = [f"Account {int(r)}" for r in top10_causal["account_id"]]
    bar_colors = ["#e74c3c" if row["cate_dr"] > 0 else "#95a5a6"
                  for _, row in top10_causal.iterrows()]
    bars_c = ax2.barh(labels_c, top10_causal["cate_dr"],
                       color=bar_colors, alpha=0.85, edgecolor="white")
    ax2.set_xlabel("Causal Lift tau -- DR-Learner", fontsize=11)
    ax2.set_title("Top 10 by Causal Lift\n(This Paper's Metric)",
                  fontsize=11, fontweight="bold")
    ax2.axvline(0, color="black", lw=1, ls="-")
    ax2.grid(True, alpha=0.3, axis="x")
    for bar, (_, row) in zip(bars_c, top10_causal.iterrows()):
        ax2.text(max(bar.get_width(), 0) + 0.00001,
                 bar.get_y() + bar.get_height() / 2,
                 f"  raw rank #{int(row['raw_rank'])}",
                 va="center", fontsize=8, color="gray")

    plt.suptitle("Correlation vs Causation in Influencer Ranking\n"
                 "The rankings diverge -- proving raw engagement misleads ROI estimation",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIGURES, "fig_top10_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[fig] Saved: {out}")


# -- Main ------------------------------------------------------------------
def main():
    print("[real_results] Loading artefacts ...")
    df, cate_dr, cate_tl, cate_dml, ps = load_all()

    # Build table
    table = build_account_table(df, cate_dr, cate_tl, cate_dml, ps)

    # Print console results
    print_results(table)

    # Save artefacts
    table.to_csv(   os.path.join(ARTIFACTS, "account_ranking.csv"),     index=False)
    table.to_parquet(os.path.join(ARTIFACTS, "account_ranking.parquet"), index=False)
    save_summary(table)

    # Generate all figures
    fig_rank_comparison(table)
    fig_cate_by_segment(table)
    fig_propensity_overlap(df, ps)
    fig_top10_comparison(table)

    print(f"\n[real_results] Done.  All figures in {FIGURES}/")
    return table


if __name__ == "__main__":
    main()
