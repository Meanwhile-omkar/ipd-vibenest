"""
06_synthetic_validation.py
==========================
Semi-Synthetic Experimental Validation -- the most critical piece for the
research paper.  This proves the causal pipeline works BEFORE making any
claims about the real dataset.

Design (standard in causal ML papers -- see Dorie et al. NeurIPS 2019):
    1. Keep the real covariate structure X (accounts, content features).
    2. Inject a KNOWN causal effect tauᵢ with a specific mathematical form.
    3. Construct semi-synthetic outcomes:  Y_synth = Y_obs + tauᵢ * T
    4. Run the full pipeline on (X, T, Y_synth).
    5. Measure recovery: does predicted CATE ~= true tauᵢ?

True CATE formula (chosen to reflect real marketing theory):
    tauᵢ = beta1 * (1 - follower_norm)       # micro-influencers benefit MORE
       + beta0 * is_creator                 # creators > brands for lift
       + beta₃ * is_fitness_or_beauty       # lifestyle content responds to CTAs
       + eps                               # noise

    beta1 = 0.03,  beta0 = 0.02,  beta₃ = 0.01

Recovery metric: Pearson r between true tau and predicted CATE
Success bar:     r > 0.50  (moderate),  r > 0.70  (strong)

Ablation comparison (all three estimators, two feature sets):
    Config A -- No GNN  (raw post features only)
    Config B -- With GNN embeddings (full pipeline)

Outputs
-------
artifacts/synthetic_true_cate.npy     -- (N,) injected ground-truth CATE
artifacts/synthetic_results.csv       -- recovery metrics table
figures/fig_synthetic_recovery.png    -- scatter plot (true vs predicted CATE)
figures/fig_ablation_table.png        -- ablation summary table
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict
from scipy.stats import pearsonr, spearmanr
import os, warnings
warnings.filterwarnings("ignore")

ARTIFACTS = os.path.join(os.path.dirname(__file__), "artifacts")
FIGURES   = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIGURES, exist_ok=True)

try:
    from econml.metalearners import TLearner
    from econml.dr           import LinearDRLearner
    HAVE_ECONML = True
except ImportError:
    HAVE_ECONML = False


# ==========================================================================
# 1. Inject synthetic CATE
# ==========================================================================
def inject_synthetic_cate(df: pd.DataFrame,
                           X_post: np.ndarray,
                           seed: int = 42) -> tuple:
    """
    Injects known CATE based on:
        - Follower count (inverse: smaller = higher lift)
        - Account type (creator = higher lift)
        - Content category (Fitness/Beauty = higher lift)

    Returns (true_cate_per_post, Y_synthetic)
    """
    rng = np.random.default_rng(seed)

    # Normalise follower count to [0,1]
    fc     = df["follower_count"].values.astype(float)
    fc_norm = (fc - fc.min()) / (fc.max() - fc.min() + 1e-8)

    # Components
    micro_term   = 0.030 * (1.0 - fc_norm)                          # beta1
    creator_term = 0.020 * (df["account_type"] == "creator").astype(float).values
    category_term= 0.010 * df["content_category"].isin(
                       ["Fitness", "Beauty"]).astype(float).values   # beta₃
    noise        = rng.normal(0, 0.003, size=len(df))               # eps ~ N(0, σ)

    true_cate = micro_term + creator_term + category_term + noise

    # Semi-synthetic outcome: Y_synth = Y_obs + tau * T
    T = df["T"].values.astype(float)
    Y_obs  = df["Y"].values.astype(float)
    Y_synth = Y_obs + true_cate * T

    print(f"[synth] True CATE injected:")
    print(f"  mean = {true_cate.mean():.5f}")
    print(f"  std  = {true_cate.std():.5f}")
    print(f"  range = [{true_cate.min():.4f}, {true_cate.max():.4f}]")
    print(f"  Y_synth mean = {Y_synth.mean():.5f}  (Y_obs mean = {Y_obs.mean():.5f})")

    return true_cate, Y_synth


# ==========================================================================
# 2. Run estimators and measure recovery
# ==========================================================================
def run_estimator_and_score(X, Y_synth, T, true_cate, label: str) -> dict:
    """
    Runs T-Learner (manual) and optionally DR-Learner (EconML).
    Returns dict of recovery metrics.
    """
    results = {}

    # -- Manual T-Learner ------------------------------------------------
    X1, Y1 = X[T == 1], Y_synth[T == 1]
    X0, Y0 = X[T == 0], Y_synth[T == 0]

    mu1 = GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                     learning_rate=0.05, random_state=42)
    mu0 = GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                     learning_rate=0.05, random_state=42)
    mu1.fit(X1, Y1)
    mu0.fit(X0, Y0)
    cate_tl = mu1.predict(X) - mu0.predict(X)

    r_tl, _  = pearsonr(true_cate, cate_tl)
    rs_tl, _ = spearmanr(true_cate, cate_tl)
    rmse_tl  = np.sqrt(np.mean((true_cate - cate_tl) ** 2))

    results[f"{label}_TLearner"] = {
        "pearson_r":  round(r_tl,  4),
        "spearman_r": round(rs_tl, 4),
        "rmse":       round(rmse_tl, 6),
        "cate_pred":  cate_tl
    }
    print(f"  [{label}] T-Learner   pearson_r={r_tl:.4f}  spearman_r={rs_tl:.4f}  rmse={rmse_tl:.6f}")

    # -- DR-Learner -------------------------------------------------------
    if HAVE_ECONML:
        est = LinearDRLearner(
            model_propensity = GradientBoostingClassifier(
                                   n_estimators=200, max_depth=4,
                                   learning_rate=0.05, random_state=42),
            model_regression = GradientBoostingRegressor(
                                   n_estimators=200, max_depth=4,
                                   learning_rate=0.05, random_state=42),
            cv               = 5,
            random_state     = 42
        )
        est.fit(Y_synth, T, X=X)
        cate_dr = est.effect(X)

        r_dr, _  = pearsonr(true_cate, cate_dr)
        rs_dr, _ = spearmanr(true_cate, cate_dr)
        rmse_dr  = np.sqrt(np.mean((true_cate - cate_dr) ** 2))

        results[f"{label}_DRLearner"] = {
            "pearson_r":  round(r_dr,  4),
            "spearman_r": round(rs_dr, 4),
            "rmse":       round(rmse_dr, 6),
            "cate_pred":  cate_dr
        }
        print(f"  [{label}] DR-Learner  pearson_r={r_dr:.4f}  spearman_r={rs_dr:.4f}  rmse={rmse_dr:.6f}")

    return results


# ==========================================================================
# 3. Visualise recovery
# ==========================================================================
def plot_recovery(true_cate, results: dict):
    """
    Scatter plots: true CATE (x) vs predicted CATE (y) for each config.
    """
    n_plots = len(results)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    colors = {"NoGNN_TLearner": "#e07b39",
              "NoGNN_DRLearner": "#c44e52",
              "WithGNN_TLearner": "#4878cf",
              "WithGNN_DRLearner": "#6acc65"}

    for ax, (label, res) in zip(axes, results.items()):
        r   = res["pearson_r"]
        pred = res["cate_pred"]
        c    = colors.get(label, "steelblue")

        ax.scatter(true_cate, pred, alpha=0.05, s=5, color=c)

        # Perfect recovery line
        lims = [min(true_cate.min(), pred.min()),
                max(true_cate.max(), pred.max())]
        ax.plot(lims, lims, "k--", lw=1.5, label="Perfect recovery")

        ax.set_xlabel("True CATE (tau)", fontsize=11)
        ax.set_ylabel("Predicted CATE", fontsize=11)
        ax.set_title(f"{label}\nPearson r = {r:.3f}", fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Synthetic CATE Recovery -- Semi-Synthetic Validation",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(FIGURES, "fig_synthetic_recovery.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[synth] Saved: {out}")


def plot_ablation_table(results: dict):
    """
    Renders the ablation metrics as a formatted matplotlib table figure.
    """
    rows = []
    for label, res in results.items():
        parts = label.split("_", 1)
        rows.append({
            "Configuration":  label.replace("NoGNN", "No GNN").replace("WithGNN", "With GNN").replace("_", " + "),
            "Pearson r ^":    f"{res['pearson_r']:.4f}",
            "Spearman r ^":   f"{res['spearman_r']:.4f}",
            "CATE RMSE v":    f"{res['rmse']:.6f}",
        })

    df_table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 1 + 0.6 * len(rows)))
    ax.axis("off")
    tbl = ax.table(
        cellText  = df_table.values,
        colLabels = df_table.columns,
        cellLoc   = "center",
        loc       = "center",
        bbox      = [0, 0, 1, 1]
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    # Header styling
    for j in range(len(df_table.columns)):
        tbl[(0, j)].set_facecolor("#2c3e50")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    # Best row (highest Pearson r) -- highlight green
    r_vals = [float(r["Pearson r ^"]) for r in rows]
    best_i = r_vals.index(max(r_vals))
    for j in range(len(df_table.columns)):
        tbl[(best_i + 1, j)].set_facecolor("#d5f5e3")

    plt.title("Ablation Study -- CATE Recovery on Semi-Synthetic Data",
              fontsize=12, fontweight="bold", pad=10)
    out = os.path.join(FIGURES, "fig_ablation_table.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[synth] Saved: {out}")


# ==========================================================================
# 4. Account-level rank recovery
# ==========================================================================
def account_rank_recovery(df, true_cate, results):
    """
    At the account level (20 accounts): does the predicted CATE
    correctly rank accounts by their true causal lift?
    Spearman rank correlation at account level is the key metric.
    """
    df = df.copy()
    df["true_cate"] = true_cate

    # True account-level CATE
    true_acc = df.groupby("account_id")["true_cate"].mean().sort_index()

    print("\n-- Account-level Rank Recovery --------------------------------")
    for label, res in results.items():
        df["pred_cate"] = res["cate_pred"]
        pred_acc = df.groupby("account_id")["pred_cate"].mean().sort_index()

        rs, p = spearmanr(true_acc.values, pred_acc.values)
        print(f"  {label:35s}  Spearman rho (account level) = {rs:.4f}  p={p:.4f}")
    print("----------------------------------------------------------------\n")


# -- Main ------------------------------------------------------------------
def main():
    # Load
    X_post    = np.load(os.path.join(ARTIFACTS, "X_post.npy"))          # no GNN
    X_aug     = np.load(os.path.join(ARTIFACTS, "X_augmented.npy"))     # with GNN
    df        = pd.read_parquet(os.path.join(ARTIFACTS, "df_processed.parquet"))
    T         = df["T"].values.astype(np.float64)

    print("=" * 65)
    print(" SEMI-SYNTHETIC VALIDATION")
    print("=" * 65)

    # Step 1: Inject known CATE
    true_cate, Y_synth = inject_synthetic_cate(df, X_post)
    np.save(os.path.join(ARTIFACTS, "synthetic_true_cate.npy"), true_cate)

    all_results = {}

    # Step 2: Run ablation
    # Config A -- No GNN (raw features only)
    print("\n[ablation] Config A: No GNN (raw post features only)")
    res_a = run_estimator_and_score(X_post, Y_synth, T, true_cate, "NoGNN")
    all_results.update(res_a)

    # Config B -- With GNN embeddings (full pipeline)
    print("\n[ablation] Config B: With GNN embeddings (full pipeline)")
    res_b = run_estimator_and_score(X_aug, Y_synth, T, true_cate, "WithGNN")
    all_results.update(res_b)

    # Step 3: Account-level rank recovery
    account_rank_recovery(df, true_cate, all_results)

    # Step 4: Save metrics table
    metrics_rows = []
    for label, res in all_results.items():
        metrics_rows.append({
            "config":       label,
            "pearson_r":    res["pearson_r"],
            "spearman_r":   res["spearman_r"],
            "rmse":         res["rmse"]
        })
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(os.path.join(ARTIFACTS, "synthetic_results.csv"), index=False)
    print(f"[synth] Metrics saved to {ARTIFACTS}/synthetic_results.csv")

    # Step 5: Plots
    plot_recovery(true_cate, all_results)
    plot_ablation_table(all_results)

    # Step 6: Final summary for paper
    best_config  = max(all_results, key=lambda k: all_results[k]["pearson_r"])
    best_r       = all_results[best_config]["pearson_r"]
    print("=" * 65)
    print(f" RESULT: Best config = {best_config}")
    print(f"         Pearson r   = {best_r:.4f}")
    if best_r > 0.70:
        print("  [OK]  STRONG RECOVERY -- pipeline validated for paper.")
    elif best_r > 0.50:
        print("  [OK]  MODERATE RECOVERY -- acceptable for paper with caveats.")
    else:
        print("  [!]  WEAK RECOVERY -- investigate model or CATE magnitude.")
    print("=" * 65)

    return all_results, true_cate


if __name__ == "__main__":
    main()
