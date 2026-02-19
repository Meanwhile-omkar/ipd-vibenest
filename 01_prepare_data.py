"""
01_prepare_data.py
==================
Data loading, feature engineering, and treatment/outcome definition
for the Causal Graph Network influencer ROI framework.

Treatment:  T=1 -> Reel WITH call-to-action  (Sponsored/Promoted post)
            T=0 -> Everything else            (Organic/Standard post)
Outcome:    Y   -> engagement_rate
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle, os

DATA_PATH  = os.path.join(os.path.dirname(__file__), "data", "Instagram_Analytics.csv")
OUT_DIR    = os.path.join(os.path.dirname(__file__), "artifacts")
os.makedirs(OUT_DIR, exist_ok=True)


# -- 1. Load ----------------------------------------------------------------
def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["post_datetime", "post_date"])
    print(f"[load] {len(df):,} rows x {df.shape[1]} cols")
    return df


# -- 2. Treatment & Outcome -------------------------------------------------
def define_treatment_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """
    T = 1  iff  media_type == 'reel'  AND  has_call_to_action == 1
               (Deliberate sponsored/promoted reel post)
    T = 0  otherwise (organic image / carousel / non-CTA reel)

    Y = engagement_rate  (already computed in raw data)
    """
    df = df.copy()
    df["T"] = ((df["media_type"] == "reel") & (df["has_call_to_action"] == 1)).astype(int)
    df["Y"] = df["engagement_rate"].astype(float)

    print(f"[treatment] T=1: {df['T'].sum():,}  T=0: {(df['T']==0).sum():,}  "
          f"rate={df['T'].mean():.3f}")
    print(f"[outcome]   Y mean={df['Y'].mean():.4f}  std={df['Y'].std():.4f}")
    return df


# -- 3. Feature Engineering -------------------------------------------------
def engineer_features(df: pd.DataFrame):
    """
    Returns:
        X_post  : np.ndarray  [N, post_feature_dim]   -- post-level covariates
        account_profiles : pd.DataFrame [20, account_feature_dim]  -- for graph
        feature_names    : list of str
        encoders         : dict  (for reproducibility / inference)
    """
    df = df.copy()

    # -- 3a. Temporal cyclic encodings --------------------------------------
    df["hour_sin"] = np.sin(2 * np.pi * df["post_hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["post_hour"] / 24)

    dow_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
               "Friday": 4, "Saturday": 5, "Sunday": 6}
    df["dow_int"]  = df["day_of_week"].map(dow_map)
    df["dow_sin"]  = np.sin(2 * np.pi * df["dow_int"] / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * df["dow_int"] / 7)

    # -- 3b. Categorical one-hots ------------------------------------------
    cat_cols = ["content_category", "traffic_source", "media_type"]
    encoders = {}
    ohe_parts = []
    ohe_names = []
    for col in cat_cols:
        le = LabelEncoder().fit(df[col])
        encoders[col] = le
        codes  = le.transform(df[col])
        n_cls  = len(le.classes_)
        ohe    = np.eye(n_cls)[codes]
        ohe_parts.append(ohe)
        ohe_names += [f"{col}_{c}" for c in le.classes_]

    # -- 3c. Scalar features -----------------------------------------------
    scalar_raw = df[["follower_count", "hashtags_count", "caption_length"]].values.astype(float)
    scaler = StandardScaler().fit(scalar_raw)
    scalar_norm = scaler.transform(scalar_raw)
    encoders["scaler"] = scaler

    # account_type binary
    account_type_bin = (df["account_type"] == "creator").astype(float).values.reshape(-1, 1)

    # -- 3d. Assemble X_post -----------------------------------------------
    X_post = np.hstack([
        scalar_norm,                               # 3 dims
        account_type_bin,                          # 1 dim
        df[["hour_sin", "hour_cos",
            "dow_sin",  "dow_cos"]].values,        # 4 dims
        *ohe_parts                                 # cat dims
    ])

    feature_names = (
        ["follower_count_norm", "hashtags_count_norm", "caption_length_norm",
         "is_creator",
         "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
        + ohe_names
    )

    print(f"[features] X_post shape: {X_post.shape}  dims: {len(feature_names)}")

    # -- 3e. Account-level profile (for graph construction) ----------------
    account_profiles = (
        df.groupby("account_id")
        .agg(
            follower_count   = ("follower_count",   "first"),
            account_type_bin = ("account_type",     lambda x: (x == "creator").mean()),
            avg_engagement   = ("engagement_rate",  "mean"),
            reel_rate        = ("media_type",        lambda x: (x == "reel").mean()),
            cta_rate         = ("has_call_to_action","mean"),
            avg_hashtags     = ("hashtags_count",    "mean"),
            avg_caption      = ("caption_length",    "mean"),
            peak_hour        = ("post_hour",         lambda x: x.mode()[0]),
            treatment_rate   = ("T",                "mean"),
            n_posts          = ("post_id",          "count"),
        )
        .reset_index()
        .sort_values("account_id")
    )

    # Normalise account-level numeric cols
    profile_num_cols = [
        "follower_count", "avg_engagement", "reel_rate",
        "cta_rate", "avg_hashtags", "avg_caption",
        "peak_hour", "treatment_rate"
    ]
    ap_scaler = StandardScaler().fit(account_profiles[profile_num_cols])
    account_profiles[[f"{c}_norm" for c in profile_num_cols]] = (
        ap_scaler.transform(account_profiles[profile_num_cols])
    )
    encoders["ap_scaler"] = ap_scaler
    print(f"[profiles] account_profiles shape: {account_profiles.shape}")

    return X_post, account_profiles, feature_names, encoders


# -- 4. Save processed artefacts --------------------------------------------
def save_artifacts(df, X_post, account_profiles, feature_names, encoders):
    df.to_parquet(os.path.join(OUT_DIR, "df_processed.parquet"), index=False)
    np.save(os.path.join(OUT_DIR, "X_post.npy"), X_post)
    account_profiles.to_parquet(os.path.join(OUT_DIR, "account_profiles.parquet"), index=False)
    with open(os.path.join(OUT_DIR, "feature_names.pkl"), "wb") as f:
        pickle.dump(feature_names, f)
    with open(os.path.join(OUT_DIR, "encoders.pkl"), "wb") as f:
        pickle.dump(encoders, f)
    print(f"[save] Artefacts written to {OUT_DIR}/")


# -- 5. Main ----------------------------------------------------------------
def main():
    df = load_raw()
    df = define_treatment_outcome(df)
    X_post, account_profiles, feature_names, encoders = engineer_features(df)
    save_artifacts(df, X_post, account_profiles, feature_names, encoders)

    # Quick sanity prints
    print("\n-- Sanity Checks ----------------------------------------------")
    print(f"  Treatment balance  : T=1 -> {df['T'].mean()*100:.1f}%")
    print(f"  Outcome range      : [{df['Y'].min():.4f}, {df['Y'].max():.4f}]")
    print(f"  Accounts           : {df['account_id'].nunique()}")
    print(f"  X_post dtype       : {X_post.dtype}")
    print(f"  Any NaNs in X_post : {np.isnan(X_post).any()}")
    print("--------------------------------------------------------------\n")
    return df, X_post, account_profiles, feature_names, encoders


if __name__ == "__main__":
    main()
