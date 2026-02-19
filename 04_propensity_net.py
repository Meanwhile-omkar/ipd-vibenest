"""
04_propensity_net.py
====================
Propensity Network -- estimates P(T=1 | X), the probability that an
influencer posts a sponsored reel given their profile and post context.

Why it matters (for the paper):
    Accounts that post sponsored reels are NOT random.  Brands with larger
    followings may be more likely to receive sponsorships.  Without
    correcting for this selection bias (confounding), the naive comparison
    treated vs control overstates or understates the true causal effect.
    The propensity score is the key tool for deconfounding.

Architecture:
    MLP  [input_dim -> 256 -> 128 -> 64 -> 1]
    with BatchNorm, ReLU, Dropout(0.3), final Sigmoid

Training:
    BinaryCrossEntropy, Adam, ReduceLROnPlateau, early stopping
    Metrics reported: AUC-ROC, accuracy

Target diagnostic:
    AUC 0.60 - 0.85  ->  Good confounding structure
    AUC > 0.95       ->  Treatment trivially predictable (revisit T definition)
    AUC < 0.55       ->  Near-random assignment (still valid, less confounding)

Outputs
-------
artifacts/propensity_scores.npy   -- (N,) float32  P(T=1|X) per post
artifacts/propensity_net.pt       -- saved model state dict
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import os

ARTIFACTS = os.path.join(os.path.dirname(__file__), "artifacts")
SEED       = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# -- Model -----------------------------------------------------------------
class PropensityNet(nn.Module):
    """
    Feed-forward classifier: X -> P(T=1)

    Dropout + BatchNorm prevents overfitting on the 30k-row dataset
    and avoids the degenerate propensity scores (0/1) that would break
    Inverse Probability Weighting in the causal estimator.
    """
    def __init__(self, input_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 1),
            # No sigmoid here -- use BCEWithLogitsLoss for numerical stability
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)   # logits, shape (B,)

    @torch.no_grad()
    def predict_proba(self, x):
        self.eval()
        logits = self.forward(x)
        return torch.sigmoid(logits)


# -- Augment X with GNN embeddings -----------------------------------------
def build_X_augmented(X_post: np.ndarray,
                      gnn_embeddings: np.ndarray,
                      df: pd.DataFrame) -> np.ndarray:
    """
    Append the 16-dim GNN account embedding to each post's feature vector.
    This is the key architectural choice: the propensity model sees both
    the raw post features AND the structural position of the account in
    the competitive landscape graph.

    Returns X_aug of shape (N, post_dims + 16).
    """
    # Map account_id -> embedding index (accounts are 1-indexed, sorted)
    account_ids = df["account_id"].values          # (N,)
    unique_ids  = sorted(df["account_id"].unique()) # [1..20]
    id_to_idx   = {aid: i for i, aid in enumerate(unique_ids)}
    emb_idx     = np.array([id_to_idx[aid] for aid in account_ids])  # (N,)
    emb_per_post = gnn_embeddings[emb_idx]         # (N, 16)

    X_aug = np.hstack([X_post, emb_per_post]).astype(np.float32)
    print(f"[propensity] X_post: {X_post.shape}  + GNN emb: {emb_per_post.shape}  "
          f"-> X_aug: {X_aug.shape}")
    return X_aug


# -- Training --------------------------------------------------------------
def train_propensity(X: np.ndarray, T: np.ndarray,
                     epochs: int = 100,
                     batch_size: int = 512,
                     lr: float = 1e-3) -> tuple:
    """
    Train the propensity network.
    Returns (model, propensity_scores_all).
    propensity_scores_all is (N,) float32 predictions for the FULL dataset
    (using the trained model in eval mode).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[propensity] Training on {device}  |  N={len(X)}")

    X_tr, X_val, T_tr, T_val = train_test_split(
        X, T, test_size=0.2, random_state=SEED, stratify=T)

    def to_tensors(Xa, Ta):
        return (torch.tensor(Xa, dtype=torch.float32).to(device),
                torch.tensor(Ta, dtype=torch.float32).to(device))

    X_tr_t, T_tr_t = to_tensors(X_tr, T_tr)
    X_val_t, T_val_t = to_tensors(X_val, T_val)

    train_ds = TensorDataset(X_tr_t, T_tr_t)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model     = PropensityNet(X.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, patience=8, factor=0.5, min_lr=1e-6)

    best_val_loss = float("inf")
    best_state    = None
    patience_cnt  = 0
    PATIENCE      = 20

    for epoch in range(1, epochs + 1):
        # -- train step
        model.train()
        train_loss = 0.0
        for xb, tb in train_dl:
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, tb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(X_tr)

        # -- val step
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss   = criterion(val_logits, T_val_t).item()
            val_probs  = torch.sigmoid(val_logits).cpu().numpy()
            val_preds  = (val_probs > 0.5).astype(int)
            val_auc    = roc_auc_score(T_val, val_probs)
            val_acc    = accuracy_score(T_val, val_preds)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt  = 0
        else:
            patience_cnt += 1

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{epochs}  "
                  f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                  f"val_AUC={val_auc:.4f}  val_acc={val_acc:.4f}")

        if patience_cnt >= PATIENCE:
            print(f"  [propensity] Early stop at epoch {epoch}")
            break

    # Load best weights
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(ARTIFACTS, "propensity_net.pt"))

    # Predict on the full dataset
    model.eval()
    X_all_t = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        all_probs = model.predict_proba(X_all_t).cpu().numpy()

    # -- Final diagnostics ------------------------------------------------
    final_auc = roc_auc_score(T, all_probs)
    final_acc = accuracy_score(T, (all_probs > 0.5).astype(int))
    print(f"\n-- Propensity Score Diagnostics -------------------------------")
    print(f"  Final AUC (full data)  : {final_auc:.4f}")
    print(f"  Final Accuracy         : {final_acc:.4f}")
    print(f"  Score range            : [{all_probs.min():.4f}, {all_probs.max():.4f}]")
    print(f"  Mean P(T=1)            : {all_probs.mean():.4f}  (true rate: {T.mean():.4f})")

    # Overlap check -- critical for valid causal estimation
    treated_scores   = all_probs[T == 1]
    control_scores   = all_probs[T == 0]
    overlap_min      = max(treated_scores.min(), control_scores.min())
    overlap_max      = min(treated_scores.max(), control_scores.max())
    print(f"  Propensity overlap     : [{overlap_min:.4f}, {overlap_max:.4f}]")
    if overlap_min >= overlap_max:
        print("  [!]️  WARNING: No propensity overlap -- IPW will be unreliable.")
    else:
        print("  [OK]  Overlap detected -- causal estimation is feasible.")
    print("----------------------------------------------------------------\n")

    # Clip to avoid extreme weights (standard practice)
    all_probs_clipped = np.clip(all_probs, 0.05, 0.95)

    return model, all_probs_clipped


# -- Main ------------------------------------------------------------------
def main():
    # Load artefacts
    X_post         = np.load(os.path.join(ARTIFACTS, "X_post.npy"))
    gnn_embeddings = np.load(os.path.join(ARTIFACTS, "gnn_embeddings.npy"))
    df             = pd.read_parquet(os.path.join(ARTIFACTS, "df_processed.parquet"))

    T = df["T"].values.astype(np.float32)

    # Augment features with GNN embeddings
    X_aug = build_X_augmented(X_post, gnn_embeddings, df)

    # Save augmented X for use by causal estimator
    np.save(os.path.join(ARTIFACTS, "X_augmented.npy"), X_aug)

    # Train
    model, propensity_scores = train_propensity(X_aug, T)

    # Save propensity scores
    np.save(os.path.join(ARTIFACTS, "propensity_scores.npy"), propensity_scores)
    print(f"[propensity] Propensity scores saved  shape={propensity_scores.shape}")
    return model, propensity_scores


if __name__ == "__main__":
    main()
