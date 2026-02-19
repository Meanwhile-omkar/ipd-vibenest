"""
08_visualize.py
===============
Generates all publication-quality figures for the paper.
Run this AFTER all prior scripts have completed.

Figure inventory:
  Fig 1 -- Framework architecture diagram (text-based, schematic)
  Fig 2 -- Account similarity graph heatmap
  Fig 3 -- Propensity score overlap  (from 07, also regenerated here)
  Fig 4 -- Semi-synthetic CATE recovery  (best config)
  Fig 5 -- Ablation study table
  Fig 6 -- Rank comparison scatter  (raw vs causal)
  Fig 7 -- Top-10 comparison bar chart
  Fig 8 -- CATE distribution by follower tier (the core insight)
  Fig 9 -- Estimator comparison (T-Learner vs DR vs DML at account level)

All saved to figures/ at 300 dpi for print quality.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr, spearmanr
import os, warnings
warnings.filterwarnings("ignore")

ARTIFACTS = os.path.join(os.path.dirname(__file__), "artifacts")
FIGURES   = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIGURES, exist_ok=True)

# -- Plot style ------------------------------------------------------------
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.linestyle":   "--",
})
PALETTE = {
    "creator":    "#4878cf",
    "brand":      "#e07b39",
    "positive":   "#2ecc71",
    "negative":   "#e74c3c",
    "neutral":    "#95a5a6",
    "highlight":  "#f39c12",
}


# ==========================================================================
# Fig 1 -- Framework architecture diagram
# ==========================================================================
def fig_architecture():
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis("off")

    boxes = [
        (0.03, 0.2, 0.18, "RAW DATA\n30k Posts\n20 Accounts", "#2c3e50", "white"),
        (0.24, 0.2, 0.18, "MODULE 1\nAccount\nSimilarity Graph\n(20 nodes, GAT)", "#2980b9", "white"),
        (0.45, 0.2, 0.18, "MODULE 2\nPropensity\nNetwork\nP(T=1|X)", "#8e44ad", "white"),
        (0.66, 0.2, 0.18, "MODULE 3\nDR-Learner\nCATE Estimation\ntauᵢ = mu1(X)-mu₀(X)", "#27ae60", "white"),
        (0.87, 0.2, 0.10, "CAUSAL\nRANKING\n[OK]", "#e74c3c", "white"),
    ]

    for x, y, w, text, facecolor, textcolor in boxes:
        fancy = mpatches.FancyBboxPatch(
            (x, y), w, 0.6,
            boxstyle="round,pad=0.02",
            facecolor=facecolor, edgecolor="white",
            linewidth=2, transform=ax.transAxes
        )
        ax.add_patch(fancy)
        ax.text(x + w / 2, y + 0.3, text,
                ha="center", va="center", fontsize=9,
                color=textcolor, fontweight="bold",
                transform=ax.transAxes)

    # Arrows
    arrow_props = dict(arrowstyle="->", color="black", lw=2)
    for x_start in [0.21, 0.42, 0.63, 0.84]:
        ax.annotate("", xy=(x_start + 0.03, 0.5),
                    xytext=(x_start, 0.5),
                    xycoords="axes fraction",
                    arrowprops=arrow_props)

    # Labels under arrows
    labels_under = ["Build\nGraph", "Encode\nFeatures", "Estimate\nPropensity", "Compute\nLift tau"]
    x_positions  = [0.215, 0.425, 0.635, 0.845]
    for x, lab in zip(x_positions, labels_under):
        ax.text(x + 0.015, 0.12, lab, ha="center", fontsize=7.5,
                color="#555", transform=ax.transAxes, style="italic")

    ax.set_title(
        "Causal Graph Network Framework for Influencer ROI Estimation",
        fontsize=13, fontweight="bold", pad=15
    )
    out = os.path.join(FIGURES, "fig_architecture.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[viz] Saved: {out}")


# ==========================================================================
# Fig 2 -- Account similarity graph heatmap
# ==========================================================================
def fig_similarity_heatmap(profiles):
    A = np.load(os.path.join(ARTIFACTS, "adj_dense.npy"))

    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = LinearSegmentedColormap.from_list(
        "grey_blue", ["#f0f0f0", "#2980b9"])
    im = ax.imshow(A, cmap=cmap, aspect="auto", vmin=0, vmax=A.max())

    account_labels = [f"A{i}" for i in range(1, 21)]
    ax.set_xticks(range(20)); ax.set_xticklabels(account_labels, fontsize=8, rotation=45)
    ax.set_yticks(range(20)); ax.set_yticklabels(account_labels, fontsize=8)

    # Overlay account_type colour stripe
    types = profiles.sort_values("account_id")["account_type_bin"].values
    for i, t in enumerate(types):
        ax.axhline(i - 0.5, color="orange" if t == 0 else "blue",
                   alpha=0.15, lw=3)

    plt.colorbar(im, ax=ax, label="Cosine Similarity")
    ax.set_title("Account Similarity Graph -- Adjacency Heatmap\n"
                 "Darker = stronger structural connection",
                 fontsize=11, fontweight="bold")

    # Legend
    blue_patch  = mpatches.Patch(color="#4878cf", alpha=0.5, label="Creator")
    orange_patch = mpatches.Patch(color="#e07b39", alpha=0.5, label="Brand")
    ax.legend(handles=[blue_patch, orange_patch], loc="lower right", fontsize=9)

    out = os.path.join(FIGURES, "fig_similarity_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[viz] Saved: {out}")


# ==========================================================================
# Fig 8 -- CATE distribution: the core insight
# ==========================================================================
def fig_cate_insight(table):
    """
    Key paper figure: shows that follower count and causal lift are
    NEGATIVELY correlated -- smaller accounts drive more incremental lift.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: Followers vs CATE scatter
    ax = axes[0]
    colors = [PALETTE["creator"] if t == "creator" else PALETTE["brand"]
              for t in table["account_type"]]
    sc = ax.scatter(table["follower_count"], table["cate_dr"],
                    c=colors, s=100, edgecolors="white", linewidths=0.8, zorder=5)
    # Trend line
    z = np.polyfit(table["follower_count"], table["cate_dr"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(table["follower_count"].min(),
                          table["follower_count"].max(), 100)
    ax.plot(x_line, p(x_line), "r--", lw=2, alpha=0.7, label="Trend")
    ax.axhline(0, color="black", lw=1, ls="-", alpha=0.5)
    ax.set_xlabel("Follower Count", fontsize=11)
    ax.set_ylabel("Causal Lift tau (DR-Learner)", fontsize=11)
    ax.set_title("Core Finding:\nSmaller Accounts -> Higher Causal Lift",
                 fontsize=10, fontweight="bold")
    r, p_val = pearsonr(table["follower_count"], table["cate_dr"])
    ax.text(0.05, 0.95, f"r = {r:.3f}", transform=ax.transAxes,
            fontsize=10, va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    creator_patch = mpatches.Patch(color=PALETTE["creator"], label="Creator")
    brand_patch   = mpatches.Patch(color=PALETTE["brand"],   label="Brand")
    ax.legend(handles=[creator_patch, brand_patch, mpatches.Patch(
        color="red", label="Trend")], fontsize=9)

    # Panel 2: Raw rank vs Causal rank -- divergence
    ax = axes[1]
    ax.scatter(table["raw_rank"], table["causal_rank_dr"],
               c=colors, s=100, edgecolors="white", linewidths=0.8, zorder=5)
    ax.plot([1, 20], [1, 20], "k--", lw=1.5, alpha=0.5)
    for _, row in table.iterrows():
        ax.annotate(f"A{int(row['account_id'])}",
                    (row["raw_rank"], row["causal_rank_dr"]),
                    fontsize=7, ha="left", va="bottom", alpha=0.7)
    ax.set_xlabel("Raw Engagement Rank", fontsize=11)
    ax.set_ylabel("Causal Lift Rank", fontsize=11)
    ax.set_title("Rank Divergence:\nCorrelation != Causation",
                 fontsize=10, fontweight="bold")
    rs, _ = spearmanr(table["raw_rank"], table["causal_rank_dr"])
    ax.text(0.05, 0.95, f"rho = {rs:.3f}", transform=ax.transAxes,
            fontsize=10, va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # Panel 3: CATE by estimator (comparison)
    ax = axes[2]
    width   = 0.25
    x_pos   = np.arange(len(table))
    ax.bar(x_pos - width, table.sort_values("account_id")["cate_dr"],
           width, label="DR-Learner", color=PALETTE["creator"], alpha=0.8)
    ax.bar(x_pos,         table.sort_values("account_id")["cate_tl"],
           width, label="T-Learner",  color=PALETTE["brand"],   alpha=0.8)
    ax.bar(x_pos + width, table.sort_values("account_id")["cate_dml"],
           width, label="DML",        color=PALETTE["neutral"],  alpha=0.8)
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("Account ID", fontsize=11)
    ax.set_ylabel("CATE tau", fontsize=11)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"A{i}" for i in
                         table.sort_values("account_id")["account_id"].astype(int)],
                        rotation=45, fontsize=8)
    ax.set_title("Estimator Comparison:\nT-Learner vs DR vs DML",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=9)

    plt.suptitle("Causal Influence Estimation -- Key Results",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIGURES, "fig_cate_insight.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[viz] Saved: {out}")


# ==========================================================================
# Fig 9 -- GNN embedding visualisation (PCA)
# ==========================================================================
def fig_gnn_embeddings(profiles):
    emb = np.load(os.path.join(ARTIFACTS, "gnn_embeddings.npy"))
    if emb.shape[1] < 2:
        print("[viz] Skipping GNN embedding plot (dim < 2)")
        return

    from sklearn.decomposition import PCA
    pca  = PCA(n_components=2)
    emb2 = pca.fit_transform(emb)

    fig, ax = plt.subplots(figsize=(7, 6))
    types    = profiles.sort_values("account_id")["account_type_bin"].values
    fc_norm  = profiles.sort_values("account_id")["follower_count"].values
    fc_norm  = (fc_norm - fc_norm.min()) / (fc_norm.max() - fc_norm.min() + 1e-8)

    scatter = ax.scatter(emb2[:, 0], emb2[:, 1],
                          c=fc_norm, cmap="coolwarm_r",
                          s=150, edgecolors="white", linewidths=1.2, zorder=5)

    for i, (x, y) in enumerate(emb2):
        acc_id = profiles.sort_values("account_id").iloc[i]["account_id"]
        marker = "*" if types[i] == 1 else "o"
        ax.annotate(f"A{int(acc_id)}{marker}",
                    (x, y), fontsize=8, ha="left", va="bottom", alpha=0.8)

    plt.colorbar(scatter, ax=ax, label="Follower count (normalised, blue=more)")
    ax.set_xlabel(f"PCA dim 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)", fontsize=11)
    ax.set_ylabel(f"PCA dim 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)", fontsize=11)
    ax.set_title("GAT Account Embeddings (PCA 2D)\n"
                 "*=Creator  o=Brand | Color=follower count",
                 fontsize=11, fontweight="bold")

    out = os.path.join(FIGURES, "fig_gnn_embeddings.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[viz] Saved: {out}")


# ==========================================================================
# Fig -- Synthetic validation summary  (abbreviated standalone)
# ==========================================================================
def fig_synthetic_summary():
    synth_path = os.path.join(ARTIFACTS, "synthetic_results.csv")
    if not os.path.exists(synth_path):
        print("[viz] Skipping synthetic summary (run 06 first).")
        return

    metrics = pd.read_csv(synth_path)
    configs = metrics["config"].str.replace("_", " ").values
    r_vals  = metrics["pearson_r"].values
    rm_vals = metrics["rmse"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    colors = [PALETTE["creator"] if "WithGNN" in c else PALETTE["neutral"]
              for c in metrics["config"]]

    ax1.barh(configs, r_vals, color=colors, edgecolor="white", alpha=0.85)
    ax1.axvline(0.7, color="red", ls="--", lw=1.5, label="Target (r=0.70)")
    ax1.axvline(0.5, color="orange", ls="--", lw=1.5, label="Acceptable (r=0.50)")
    ax1.set_xlabel("Pearson r (CATE recovery)", fontsize=11)
    ax1.set_title("Semi-Synthetic Validation\nCATE Recovery (higher = better)",
                  fontsize=10, fontweight="bold")
    ax1.legend(fontsize=9); ax1.set_xlim(-0.1, 1.1)

    ax2.barh(configs, rm_vals, color=colors, edgecolor="white", alpha=0.85)
    ax2.set_xlabel("CATE RMSE (lower = better)", fontsize=11)
    ax2.set_title("Semi-Synthetic Validation\nCATE RMSE (lower = better)",
                  fontsize=10, fontweight="bold")

    # Annotation: which configs use GNN
    ax1.text(0.95, 0.05,
             "Blue bars = With GNN\nGray bars = No GNN",
             transform=ax1.transAxes, fontsize=8, va="bottom", ha="right",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.suptitle("Ablation Study -- Synthetic CATE Recovery",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIGURES, "fig_synthetic_summary.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[viz] Saved: {out}")


# -- Main ------------------------------------------------------------------
def main():
    # Load shared data
    profiles = pd.read_parquet(os.path.join(ARTIFACTS, "account_profiles.parquet"))

    table_path = os.path.join(ARTIFACTS, "account_ranking.parquet")
    if not os.path.exists(table_path):
        print("[viz] account_ranking.parquet not found -- run 05 and 07 first.")
        return
    table = pd.read_parquet(table_path)

    df = pd.read_parquet(os.path.join(ARTIFACTS, "df_processed.parquet"))

    print("[viz] Generating all publication figures ...")
    fig_architecture()
    fig_similarity_heatmap(profiles)
    fig_cate_insight(table)
    fig_gnn_embeddings(profiles)
    fig_synthetic_summary()

    print(f"\n[viz] All figures saved to {FIGURES}/")
    print("      Files:")
    for f in sorted(os.listdir(FIGURES)):
        if f.endswith(".png"):
            size_kb = os.path.getsize(os.path.join(FIGURES, f)) // 1024
            print(f"        {f:45s} {size_kb:4d} KB")


if __name__ == "__main__":
    main()
