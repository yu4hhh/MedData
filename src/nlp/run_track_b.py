"""One-command reproducible entrypoint for Track B (Chinese medical text engineering).

Usage:
    .venv/bin/python -m src.nlp.run_track_b --landmarks 0 1 2 3 4 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import (
    DATA_DIR,
    DEFAULT_LANDMARK_DAYS,
    INTERMEDIATE_DIR,
    ensure_output_dirs,
)
from src.nlp.parse_diagnosis import parse_diagnosis_table
from src.nlp.parse_ultrasound import (
    aggregate_ultrasound_for_landmark,
    parse_ultrasound_reports,
)
from src.nlp.qc_audit import run_qc_audit
from src.nlp.text_embeddings import build_landmark_text_corpus


def run_pipeline(landmark_days: list[int], skip_qc: bool = False) -> None:
    ensure_output_dirs()

    print("=== [Track B] Step 1/4: Parsing diagnosis.csv & ultrasound.csv ===")
    dx_struct, _ = parse_diagnosis_table(strict=True)
    us_parsed, _ = parse_ultrasound_reports(strict=True)

    dx_path = INTERMEDIATE_DIR / "diagnosis_structured.parquet"
    us_path = INTERMEDIATE_DIR / "ultrasound_parsed_reports.parquet"
    dx_struct.to_parquet(dx_path, index=False)
    us_parsed.to_parquet(us_path, index=False)
    print(f"  -> Saved {dx_path.name} ({dx_struct.shape})")
    print(f"  -> Saved {us_path.name} ({us_parsed.shape})")

    print("=== [Track B] Step 2/4: Building Landmark-aligned text feature tables ===")
    outcome_df = pd.read_csv(DATA_DIR / "outcome.csv", encoding="utf-8")
    raw_dx = pd.read_csv(DATA_DIR / "diagnosis.csv", encoding="utf-8")
    raw_us = pd.read_csv(DATA_DIR / "ultrasound.csv", encoding="utf-8")

    all_landmark_dfs: list[pd.DataFrame] = []

    for d in landmark_days:
        at_risk = outcome_df.loc[outcome_df["followup_day"] > d, "stay_id"].reset_index(
            drop=True
        )
        us_agg = aggregate_ultrasound_for_landmark(us_parsed, at_risk, landmark_day=d)

        # Combine Day-0 dx_* with dynamic us_* features
        feat_d = (
            pd.DataFrame({"stay_id": at_risk, "landmark_day": int(d)})
            .merge(dx_struct, on="stay_id", how="left")
            .merge(us_agg, on="stay_id", how="left")
        )

        # Integrity & prefix assertions
        assert len(feat_d) == len(at_risk), f"Row mismatch at landmark d={d}"
        assert not feat_d["stay_id"].duplicated().any(), f"Duplicate stay_id at d={d}"
        feature_cols = [c for c in feat_d.columns if c not in ("stay_id", "landmark_day")]
        bad_prefix = [c for c in feature_cols if not (c.startswith("dx_") or c.startswith("us_"))]
        assert not bad_prefix, f"Invalid column prefixes: {bad_prefix}"

        out_feat_path = INTERMEDIATE_DIR / f"features_text_d{d}.parquet"
        feat_d.to_parquet(out_feat_path, index=False)
        all_landmark_dfs.append(feat_d)

        # Save strictly time-aligned text corpus for optional fold-safe TF-IDF+SVD
        corpus_d = build_landmark_text_corpus(
            landmark_day=d,
            at_risk_stays=at_risk,
            diagnosis_df=raw_dx,
            ultrasound_df=raw_us,
        )
        corpus_path = INTERMEDIATE_DIR / f"landmark_corpus_d{d}.parquet"
        corpus_d.to_parquet(corpus_path, index=False)

        print(
            f"  -> Landmark d={d}: {len(feat_d):4d} at-risk stays, "
            f"{len(feature_cols)} features (34 dx_* + {len(feature_cols)-34} us_*) "
            f"| US coverage={feat_d['us_any_done'].mean()*100:5.1f}%"
        )

    print("=== [Track B] Step 3/4: Saving stacked long-format Landmark table ===")
    stacked = pd.concat(all_landmark_dfs, ignore_index=True)
    stacked_path = INTERMEDIATE_DIR / "features_text_all_landmarks.parquet"
    stacked.to_parquet(stacked_path, index=False)
    print(f"  -> Saved {stacked_path.name} ({stacked.shape})")

    if not skip_qc:
        print("=== [Track B] Step 4/4: Running QC audit, manual review sampling & EDA plots ===")
        run_qc_audit(landmark_days=landmark_days)
    else:
        print("=== [Track B] Step 4/4: Skipped QC (--skip-qc) ===")

    print("=== [Track B] Pipeline finished successfully! ===")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Track B Chinese medical text structuring & Landmark feature pipeline."
    )
    parser.add_argument(
        "--landmarks",
        type=int,
        nargs="+",
        default=DEFAULT_LANDMARK_DAYS,
        help="Landmark days d to generate (default: 0 1 2 3 4 5).",
    )
    parser.add_argument(
        "--skip-qc",
        action="store_true",
        help="Skip QC manual sampling and figure regeneration.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(landmark_days=args.landmarks, skip_qc=args.skip_qc)
