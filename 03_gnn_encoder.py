"""
03_gnn_encoder.py
=================
Graph Attention Network (GAT) encoder that operates on the 20-node
account similarity graph.

Architecture:
    Layer 1 : GATConv(in_features -> hidden=32, heads=4, concat=True)
    Layer 2 : GATConv(128 -> out_features=16, heads=1, concat=False)
    Output  : 16-dim embedding per account

Auxiliary training task:
    Predict per-account average engagement rate (regression).
    This gives the GNN a meaningful training signal so embeddings
    capture performance-related structural position in the graph.

Outputs
-------
artifacts/gnn_embeddings.npy  -- (20, 16) float32  one embedding per account
artifacts/gat_weights.pt      -- saved model state dict
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

ARTIFACTS = os.path.join(os.path.dirname(__file__), "artifacts")

# -- Check PyG availability -------------------------------------------------
try:
    from torch_geometric.nn  import GATConv
    from torch_geometric.data import Data
    HAVE_PYG = True
except ImportError:
    HAVE_PYG = False
    print("[gnn] PyTorch Geometric not installed.  "
          "Falling back to a pure-PyTorch GCN implementation.")


# ==========================================================================
# Model A -- GAT (requires torch_geometric)
# ==========================================================================
class AccountGAT(nn.Module):
    """
    Two-layer Graph Attention Network for account-level embeddings.

    Parameters
    ----------
    in_features  : dimensionality of node feature vector
    hidden       : hidden units per attention head
    out_features : final embedding dimension
    heads        : number of attention heads in layer 1
    dropout      : dropout rate applied to attention coefficients
    """
    def __init__(self, in_features: int, hidden: int = 32,
                 out_features: int = 16, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout

        self.gat1 = GATConv(in_features, hidden,
                            heads=heads, dropout=dropout, concat=True)
        # concat=True -> output dim = hidden x heads = 32 x 4 = 128
        self.gat2 = GATConv(hidden * heads, out_features,
                            heads=1,    dropout=dropout, concat=False)

        # Auxiliary head: predict account avg engagement rate
        self.regression_head = nn.Linear(out_features, 1)

    def encode(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.gat1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index)        # (20, out_features)
        return x

    def forward(self, x, edge_index):
        emb  = self.encode(x, edge_index)
        pred = self.regression_head(emb).squeeze(-1)   # (20,)
        return emb, pred


# ==========================================================================
# Model B -- Pure-PyTorch 2-layer GCN fallback (no PyG needed)
# ==========================================================================
class AccountGCN(nn.Module):
    """
    Fallback 2-layer GCN using normalised adjacency A_hat.
    Used when torch_geometric is not installed.
    """
    def __init__(self, in_features: int, hidden: int = 64,
                 out_features: int = 16):
        super().__init__()
        self.W1 = nn.Linear(in_features, hidden)
        self.W2 = nn.Linear(hidden, out_features)
        self.regression_head = nn.Linear(out_features, 1)

    def _gcn_layer(self, A_hat, X, W):
        return F.relu(A_hat @ W(X))

    def encode(self, x, A_hat):
        x = self._gcn_layer(A_hat, x, self.W1)
        x = A_hat @ self.W2(x)
        return x

    def forward(self, x, A_hat):
        emb  = self.encode(x, A_hat)
        pred = self.regression_head(emb).squeeze(-1)
        return emb, pred


def normalise_adj(A: np.ndarray) -> torch.Tensor:
    """Symmetric normalisation: D^{-1/2} (A+I) D^{-1/2}"""
    A  = A + np.eye(A.shape[0])
    D  = np.diag(A.sum(axis=1) ** -0.5)
    A_hat = D @ A @ D
    return torch.tensor(A_hat, dtype=torch.float32)


# ==========================================================================
# Training loop
# ==========================================================================
def train_gnn(X_node: np.ndarray,
              edge_index: np.ndarray,
              A_dense: np.ndarray,
              y_targets: np.ndarray,
              epochs: int = 300,
              lr: float = 1e-3) -> np.ndarray:
    """
    Train the GNN on the auxiliary regression task (predict avg engagement).
    Returns final node embeddings as numpy array.

    Parameters
    ----------
    X_node      : (20, F) node features
    edge_index  : (2, E) COO edges (for GAT)
    A_dense     : (20, 20) dense adjacency (for GCN fallback)
    y_targets   : (20,) per-account average engagement rate
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[gnn] Training on device: {device}")

    X_t = torch.tensor(X_node,   dtype=torch.float32).to(device)
    y_t = torch.tensor(y_targets, dtype=torch.float32).to(device)

    in_features = X_node.shape[1]

    if HAVE_PYG:
        ei_t  = torch.tensor(edge_index, dtype=torch.long).to(device)
        model = AccountGAT(in_features).to(device)
        use_pyg = True
    else:
        A_hat  = normalise_adj(A_dense).to(device)
        model  = AccountGCN(in_features).to(device)
        use_pyg = False

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    best_loss = float("inf")
    best_emb  = None
    patience_counter = 0
    PATIENCE = 50

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        if use_pyg:
            emb, pred = model(X_t, ei_t)
        else:
            emb, pred = model(X_t, A_hat)

        loss = criterion(pred, y_t)
        loss.backward()
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_emb  = emb.detach().cpu().numpy()
            patience_counter = 0
            # Save best weights
            torch.save(model.state_dict(),
                       os.path.join(ARTIFACTS, "gat_weights.pt"))
        else:
            patience_counter += 1

        if epoch % 50 == 0:
            print(f"  Epoch {epoch:4d}/{epochs}  MSELoss: {loss.item():.6f}  "
                  f"Best: {best_loss:.6f}")

        if patience_counter >= PATIENCE:
            print(f"  Early stop at epoch {epoch} (patience={PATIENCE})")
            break

    print(f"[gnn] Final best MSE loss: {best_loss:.6f}")
    return best_emb   # (20, 16)


# -- Main -------------------------------------------------------------------
def main():
    # Load artefacts from Phase 1 & 2
    X_node     = np.load(os.path.join(ARTIFACTS, "node_features.npy"))
    edge_index = np.load(os.path.join(ARTIFACTS, "edge_index.npy"))
    A_dense    = np.load(os.path.join(ARTIFACTS, "adj_dense.npy"))
    profiles   = pd.read_parquet(os.path.join(ARTIFACTS, "account_profiles.parquet"))

    # Auxiliary task targets = per-account average engagement rate
    y_targets = profiles.sort_values("account_id")["avg_engagement"].values.astype(np.float32)

    # Normalise targets to [0,1] for stable training
    y_min, y_max  = y_targets.min(), y_targets.max()
    y_norm        = (y_targets - y_min) / (y_max - y_min + 1e-8)

    print(f"[gnn] Node features  : {X_node.shape}")
    print(f"[gnn] Edge index     : {edge_index.shape}")
    print(f"[gnn] Target range   : [{y_norm.min():.4f}, {y_norm.max():.4f}]")

    embeddings = train_gnn(X_node, edge_index, A_dense, y_norm, epochs=500)

    np.save(os.path.join(ARTIFACTS, "gnn_embeddings.npy"), embeddings)
    print(f"[gnn] Embeddings saved  shape={embeddings.shape}")

    # Sanity: embeddings should have non-trivial variance
    print(f"[gnn] Embedding std (per dim): {embeddings.std(axis=0).mean():.4f}")
    return embeddings


if __name__ == "__main__":
    main()
