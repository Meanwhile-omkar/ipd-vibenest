"""
02_build_graph.py
=================
Constructs an Account Similarity Graph from behavioural profile vectors.

Nodes  : 20 accounts  (one per Instagram account in the dataset)
Edges  : cosine-similarity between account profile vectors  > threshold
Weights: similarity score (used as edge_attr for GAT)

Why this graph?
---------------
In the absence of an explicit follower network, accounts that share
similar posting behaviour (content mix, timing, engagement patterns)
compete for the same audience segments.  A GAT operating on this graph
propagates "peer influence" signals so the causal estimator sees not just
the raw features of an account but also how it sits within the competitive
landscape -- a novel structural prior unavailable to tabular-only baselines.

Outputs
-------
artifacts/edge_index.npy   -- (2, E) int64   COO format edge list
artifacts/edge_weight.npy  -- (E,)   float32  cosine similarity weights
artifacts/node_features.npy-- (20, F) float32  normalised profile features
artifacts/adj_dense.npy    -- (20,20) float32  dense adjacency (for viz)
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import os, pickle

ARTIFACTS = os.path.join(os.path.dirname(__file__), "artifacts")
SIMILARITY_THRESHOLD = 0.70   # edges where sim > this value are kept


# -- 1. Load account profiles -----------------------------------------------
def load_profiles() -> pd.DataFrame:
    path = os.path.join(ARTIFACTS, "account_profiles.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError("Run 01_prepare_data.py first.")
    profiles = pd.read_parquet(path).sort_values("account_id").reset_index(drop=True)
    print(f"[graph] Loaded {len(profiles)} account profiles.")
    return profiles


# -- 2. Build node feature matrix -------------------------------------------
def build_node_features(profiles: pd.DataFrame) -> np.ndarray:
    """
    Node feature vector for account i:
        [follower_count_norm, avg_engagement_norm, reel_rate_norm,
         cta_rate_norm, avg_hashtags_norm, avg_caption_norm,
         peak_hour_norm, treatment_rate_norm, account_type_bin]

    account_type_bin is already in [0,1] (not normalised further).
    """
    norm_cols = [c for c in profiles.columns if c.endswith("_norm")]
    X_node = profiles[norm_cols].values.astype(np.float32)

    # append raw binary (account_type_bin already 0/1)
    X_node = np.hstack([X_node,
                        profiles["account_type_bin"].values.reshape(-1, 1).astype(np.float32)])

    print(f"[graph] Node feature matrix: {X_node.shape}  (accounts x features)")
    return X_node


# -- 3. Build adjacency from cosine similarity ------------------------------
def build_adjacency(X_node: np.ndarray,
                    threshold: float = SIMILARITY_THRESHOLD):
    """
    Returns dense adjacency A [20,20] and COO edge_index [2,E].
    Self-loops excluded.  Undirected (both directions included).
    """
    sim_matrix = cosine_similarity(X_node)           # [20, 20]
    np.fill_diagonal(sim_matrix, 0.0)                # no self-loops

    A = (sim_matrix > threshold).astype(np.float32) * sim_matrix

    # Fallback: if a node has NO edges (too dissimilar), connect it to
    # its single nearest neighbour so the graph stays connected.
    for i in range(A.shape[0]):
        if A[i].sum() == 0:
            j = np.argsort(sim_matrix[i])[-1]
            A[i, j] = sim_matrix[i, j]
            A[j, i] = sim_matrix[j, i]
            print(f"  [graph] Account {i}: no edges above threshold -- "
                  f"connected to nearest neighbour {j}")

    # COO format for PyG
    rows, cols = np.where(A > 0)
    edge_index  = np.vstack([rows, cols]).astype(np.int64)   # (2, E)
    edge_weight = A[rows, cols].astype(np.float32)           # (E,)

    n_edges = edge_index.shape[1]
    density = n_edges / (A.shape[0] * (A.shape[0] - 1))
    print(f"[graph] Edges: {n_edges}  |  Graph density: {density:.2%}")
    print(f"[graph] Similarity threshold: {threshold}")
    return A, edge_index, edge_weight


# -- 4. Print graph summary ------------------------------------------------
def print_graph_summary(profiles, A, edge_index):
    degree = (A > 0).sum(axis=1)
    print("\n-- Graph Summary ----------------------------------------------")
    print(f"  Nodes          : {A.shape[0]}")
    print(f"  Edges (dir.)   : {edge_index.shape[1]}")
    print(f"  Avg degree     : {degree.mean():.1f}")
    print(f"  Min/Max degree : {degree.min()} / {degree.max()}")
    # Show the densest hub
    hub_idx = int(degree.argmax())
    hub_id  = profiles.iloc[hub_idx]["account_id"]
    print(f"  Densest hub    : account_id={hub_id}  degree={degree.max()}")
    print("--------------------------------------------------------------\n")


# -- 5. Save ----------------------------------------------------------------
def save(X_node, A, edge_index, edge_weight):
    np.save(os.path.join(ARTIFACTS, "node_features.npy"),  X_node)
    np.save(os.path.join(ARTIFACTS, "adj_dense.npy"),      A)
    np.save(os.path.join(ARTIFACTS, "edge_index.npy"),     edge_index)
    np.save(os.path.join(ARTIFACTS, "edge_weight.npy"),    edge_weight)
    print(f"[graph] Saved graph artefacts to {ARTIFACTS}/")


# -- 6. Main ---------------------------------------------------------------
def main():
    profiles    = load_profiles()
    X_node      = build_node_features(profiles)
    A, edge_index, edge_weight = build_adjacency(X_node, SIMILARITY_THRESHOLD)
    print_graph_summary(profiles, A, edge_index)
    save(X_node, A, edge_index, edge_weight)
    return X_node, A, edge_index, edge_weight


if __name__ == "__main__":
    main()
