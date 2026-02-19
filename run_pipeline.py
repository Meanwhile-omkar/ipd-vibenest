"""
run_pipeline.py
===============
Master script -- runs all pipeline stages in order.
Execute this once to produce all artefacts and figures end-to-end.

Usage:
    python run_pipeline.py

Stages:
    01 -> Data preparation & feature engineering
    02 -> Graph construction (account similarity graph)
    03 -> GNN encoder (GAT training)
    04 -> Propensity network (P(T=1|X))
    05 -> Causal estimator (T-Learner, DR-Learner, DML)
    06 -> Synthetic validation (CATE recovery proof)
    07 -> Real results (ranking table)
    08 -> Visualisations (all paper figures)
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

BANNER = "=" * 65

def run_stage(name: str, fn):
    print(f"\n{BANNER}")
    print(f"  STAGE: {name}")
    print(BANNER)
    t0 = time.time()
    result = fn()
    elapsed = time.time() - t0
    print(f"\n  [OK]  Done in {elapsed:.1f}s")
    return result


def main():
    print(BANNER)
    print("  CAUSAL GRAPH NETWORK -- INFLUENCER ROI ESTIMATION")
    print("  Full Pipeline Run")
    print(BANNER)

    import importlib

    stages = [
        ("01  Data Preparation",      "01_prepare_data",     "main"),
        ("02  Graph Construction",     "02_build_graph",      "main"),
        ("03  GNN Encoder (GAT)",      "03_gnn_encoder",      "main"),
        ("04  Propensity Network",     "04_propensity_net",   "main"),
        ("05  Causal Estimator",       "05_causal_estimator", "main"),
        ("06  Synthetic Validation",   "06_synthetic_validation", "main"),
        ("07  Real Results",           "07_real_results",     "main"),
        ("08  Visualisations",         "08_visualize",        "main"),
    ]

    total_start = time.time()

    for label, module_name, fn_name in stages:
        try:
            mod = importlib.import_module(module_name)
            fn  = getattr(mod, fn_name)
            run_stage(label, fn)
        except Exception as e:
            print(f"\n  [X]  FAILED: {e}")
            import traceback; traceback.print_exc()
            print(f"\n  Pipeline halted at stage: {label}")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    print(f"\n{BANNER}")
    print(f"  ALL STAGES COMPLETE  ({total_elapsed:.1f}s total)")
    print(f"  Artefacts : ipd_final/artifacts/")
    print(f"  Figures   : ipd_final/figures/")
    print(f"  Key files :")
    print(f"    account_ranking.csv        <- Main paper table")
    print(f"    synthetic_results.csv      <- Ablation metrics")
    print(BANNER)


if __name__ == "__main__":
    main()
