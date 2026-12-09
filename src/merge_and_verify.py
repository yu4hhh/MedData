"""Merge Track A (structured longitudinal) and Track B (Chinese clinical text) datasets
and run strict integrity & anti-leakage verification checks.

Modes:
1. Track B standalone self-test (before Track A files are ready):
       .venv/bin/python -m src.merge_and_verify --self-test --landmarks 0 1 2 3 4 5

2. Full merge (once Track A drops `splits.csv`, `labels_d{d}.parquet`, and
   `features_lab_d{d}.parquet` into `outputs/intermediate/`):
       .venv/bin/python -m src.merge_and_verify --landmarks 0 1 2 3 4 5 [--with-embeddings]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_PREFIXES,
    DATA_DIR,
    DEFAULT_LANDMARK_DAYS,
    FINAL_DIR,
    INTERMEDIATE_DIR,
    KEY_COLUMNS,
    SPLIT_COLUMNS,
    ensure_output_dirs,
)
from src.nlp.text_embeddings import generate_split_safe_embeddings


def verify_landmark_dataset(
    df: pd.DataFrame,
    landmark_day: int,
    outcome_df: pd.DataFrame,
    raw_us_df: pd.DataFrame,
    splits_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run 6 strict integrity and anti-leakage assertions on one Landmark table."""
    report: dict[str, Any] = {"landmark_day": int(landmark_day), "checks": {}}

    # 1. Primary key uniqueness & exact at-risk cohort alignment (followup_day > d)
    expected_stays = set(outcome_df.loc[outcome_df["followup_day"] > landmark_day, "stay_id"])
    actual_stays = set(df["stay_id"])
    assert not df.duplicated(subset=list(KEY_COLUMNS)).any(), (
        f"[d={landmark_day}] Duplicate (stay_id, landmark_day) keys!"
    )
    assert (df["landmark_day"] == landmark_day).all(), (
        f"[d={landmark_day}] Unexpected landmark_day values in table!"
    )
    assert actual_stays == expected_stays, (
        f"[d={landmark_day}] At-risk stay mismatch: expected={len(expected_stays)}, "
        f"actual={len(actual_stays)}, missing={len(expected_stays - actual_stays)}, "
        f"extra={len(actual_stays - expected_stays)}"
    )
    report["checks"]["cohort_alignment"] = {
        "pass": True,
        "at_risk_stays": len(expected_stays),
    }

    # 2. Strict ultrasound temporal anti-leakage check against raw ultrasound.csv
    if "us_total_count" in df.columns:
        raw_eligible_cnt = (
            raw_us_df[raw_us_df["report_day"] <= landmark_day]
            .groupby("stay_id")
            .size()
            .reindex(df["stay_id"])
            .fillna(0)
            .astype(int)
            .to_numpy()
        )
        actual_cnt = df["us_total_count"].to_numpy()
        mismatches = int((raw_eligible_cnt != actual_cnt).sum())
        assert mismatches == 0, (
            f"[d={landmark_day}] Temporal leakage/mismatch in us_total_count: {mismatches} stays!"
        )
        # Also verify days_since_last is always >= 0 when non-null
        if "us_days_since_last" in df.columns:
            neg_days = int((df["us_days_since_last"].dropna() < 0).sum())
            assert neg_days == 0, (
                f"[d={landmark_day}] Negative us_days_since_last found ({neg_days} rows) -> future leakage!"
            )
        report["checks"]["ultrasound_anti_leakage"] = {
            "pass": True,
            "verified_stays": int(len(df)),
        }

    # 3. Column prefix contract check
    meta_cols = set(KEY_COLUMNS) | set(SPLIT_COLUMNS)
    feature_cols = [c for c in df.columns if c not in meta_cols]
    bad_cols = [c for c in feature_cols if not c.startswith(ALLOWED_PREFIXES)]
    assert not bad_cols, f"[d={landmark_day}] Columns violating prefix contract: {bad_cols}"
    prefix_counts = {
        p: sum(1 for c in feature_cols if c.startswith(p))
        for p in ALLOWED_PREFIXES
        if any(c.startswith(p) for c in feature_cols)
    }
    report["checks"]["column_prefix_contract"] = {
        "pass": True,
        "total_feature_cols": len(feature_cols),
        "by_prefix": prefix_counts,
    }

    # 4. Numeric sanity check (no +/-inf, no negative durations, no long < short)
    num_df = df.select_dtypes(include=[np.number])
    inf_count = int(np.isinf(num_df.to_numpy(dtype=float, na_value=np.nan)).sum())
    assert inf_count == 0, f"[d={landmark_day}] Found {inf_count} infinite values!"

    for col in [c for c in df.columns if c.endswith("_days") and not c.endswith("_delta_days")]:
        neg = int((df[col].dropna() < 0).sum())
        assert neg == 0, f"[d={landmark_day}] Negative duration in {col}: {neg} rows"

    for reg in ("neck", "abd"):
        lc, sc = f"us_{reg}_ln_long_last_mm", f"us_{reg}_ln_short_last_mm"
        if lc in df.columns and sc in df.columns:
            bad = int(((df[lc].notna()) & (df[sc].notna()) & (df[lc] < df[sc])).sum())
            assert bad == 0, f"[d={landmark_day}] {lc} < {sc} in {bad} rows"

    report["checks"]["numeric_sanity"] = {"pass": True, "inf_count": 0}

    # 5. Cross-fold / split patient integrity check (when splits_df is provided)
    if splits_df is not None:
        assert not splits_df["stay_id"].duplicated().any(), (
            "Duplicate stay_id in splits.csv -> patient cross-split leakage!"
        )
        missing_split = set(df["stay_id"]) - set(splits_df["stay_id"])
        assert not missing_split, (
            f"[d={landmark_day}] {len(missing_split)} stays missing from splits.csv!"
        )
        report["checks"]["split_integrity"] = {"pass": True}

    # 6. Label anti-leakage check (if y_ columns are present from Track A)
    if "y_time_to_event" in df.columns:
        non_pos = int((df["y_time_to_event"].dropna() <= 0).sum())
        assert non_pos == 0, (
            f"[d={landmark_day}] Found y_time_to_event <= 0 ({non_pos} rows) -> event occurred on/before landmark!"
        )
        report["checks"]["label_anti_leakage"] = {"pass": True}

    report["shape"] = [int(df.shape[0]), int(df.shape[1])]
    return report


def run_self_test(landmark_days: list[int]) -> None:
    """Verify Track B intermediate feature tables against raw outcome.csv & ultrasound.csv."""
    ensure_output_dirs()
    outcome_df = pd.read_csv(DATA_DIR / "outcome.csv", encoding="utf-8")
    raw_us_df = pd.read_csv(DATA_DIR / "ultrasound.csv", encoding="utf-8")

    reports = []
    for d in landmark_days:
        text_path = INTERMEDIATE_DIR / f"features_text_d{d}.parquet"
        if not text_path.exists():
            raise FileNotFoundError(
                f"Missing {text_path}. Run `.venv/bin/python -m src.nlp.run_track_b` first."
            )
        df = pd.read_parquet(text_path)
        rep = verify_landmark_dataset(
            df=df, landmark_day=d, outcome_df=outcome_df, raw_us_df=raw_us_df
        )
        reports.append(rep)
        print(
            f"[self-test] d={d}: PASS | shape={rep['shape']} | "
            f"prefixes={rep['checks']['column_prefix_contract']['by_prefix']}"
        )

    out_report = INTERMEDIATE_DIR / "track_b_verification_report.json"
    out_report.write_text(
        json.dumps({"mode": "track_b_self_test", "landmarks": reports}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[self-test] All {len(reports)} landmark tables passed! Saved -> {out_report}")


def run_full_merge(
    landmark_days: list[int],
    splits_path: Path,
    with_embeddings: bool = False,
    n_svd_components: int = 16,
) -> None:
    """Merge Track A (`splits.csv`, `labels_d{d}.parquet`, `features_lab_d{d}.parquet`)
    with Track B (`features_text_d{d}.parquet`) into `outputs/final/dataset_d{d}.parquet`."""
    ensure_output_dirs()
    outcome_df = pd.read_csv(DATA_DIR / "outcome.csv", encoding="utf-8")
    raw_us_df = pd.read_csv(DATA_DIR / "ultrasound.csv", encoding="utf-8")

    if not splits_path.exists():
        raise FileNotFoundError(
            f"Track A split file not found: {splits_path}. "
            f"For Track B standalone verification, pass `--self-test`."
        )
    splits_df = (
        pd.read_parquet(splits_path)
        if splits_path.suffix == ".parquet"
        else pd.read_csv(splits_path, encoding="utf-8")
    )

    reports = []
    for d in landmark_days:
        text_path = INTERMEDIATE_DIR / f"features_text_d{d}.parquet"
        lab_path = INTERMEDIATE_DIR / f"features_lab_d{d}.parquet"
        labels_path = INTERMEDIATE_DIR / f"labels_d{d}.parquet"

        for p in (text_path, lab_path):
            if not p.exists():
                raise FileNotFoundError(f"Required input missing for merge: {p}")

        text_df = pd.read_parquet(text_path)
        lab_df = pd.read_parquet(lab_path)

        # Ensure landmark_day exists in lab_df for clean key join
        if "landmark_day" not in lab_df.columns:
            lab_df["landmark_day"] = int(d)

        merged = lab_df.merge(text_df, on=["stay_id", "landmark_day"], how="inner")

        if labels_path.exists():
            labels_df = pd.read_parquet(labels_path)
            if "landmark_day" not in labels_df.columns:
                labels_df["landmark_day"] = int(d)
            # Avoid duplicate columns if Track A already included labels inside lab_df
            new_lbl_cols = [
                c for c in labels_df.columns if c not in merged.columns or c in KEY_COLUMNS
            ]
            merged = merged.merge(
                labels_df[new_lbl_cols], on=["stay_id", "landmark_day"], how="inner"
            )

        # Merge split/fold info
        split_cols = ["stay_id"] + [c for c in SPLIT_COLUMNS if c in splits_df.columns and c not in merged.columns]
        merged = merged.merge(splits_df[split_cols], on="stay_id", how="left")

        # Optional split-safe TF-IDF + SVD embeddings (fit ONLY on train split)
        if with_embeddings:
            corpus_path = INTERMEDIATE_DIR / f"landmark_corpus_d{d}.parquet"
            corpus_df = pd.read_parquet(corpus_path)
            emb_df, var_sum = generate_split_safe_embeddings(
                corpus_df=corpus_df,
                splits_df=splits_df,
                n_components=n_svd_components,
            )
            merged = merged.merge(emb_df, on=["stay_id", "landmark_day"], how="inner")
            print(f"[merge] d={d}: Added {n_svd_components} train-fitted SVD dims (explained var={var_sum:.3f})")

        rep = verify_landmark_dataset(
            df=merged,
            landmark_day=d,
            outcome_df=outcome_df,
            raw_us_df=raw_us_df,
            splits_df=splits_df,
        )
        reports.append(rep)

        out_path = FINAL_DIR / f"dataset_d{d}.parquet"
        merged.to_parquet(out_path, index=False)
        print(f"[merge] d={d}: VERIFIED & SAVED -> {out_path.name} ({merged.shape})")

    report_path = FINAL_DIR / "merge_verification_report.json"
    report_path.write_text(
        json.dumps({"mode": "full_merge", "landmarks": reports}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[merge] Saved verification report -> {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Track A & Track B datasets and verify zero leakage."
    )
    parser.add_argument(
        "--landmarks",
        type=int,
        nargs="+",
        default=DEFAULT_LANDMARK_DAYS,
        help="Landmark days to process (default: 0 1 2 3 4 5).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run standalone verification on Track B outputs without Track A files.",
    )
    parser.add_argument(
        "--splits-path",
        type=Path,
        default=INTERMEDIATE_DIR / "splits.csv",
        help="Path to Track A's splits.csv or splits.parquet.",
    )
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Append train-fitted TF-IDF+SVD text embeddings (emb_text_svd_*).",
    )
    parser.add_argument(
        "--svd-dims",
        type=int,
        default=16,
        help="Number of SVD components if --with-embeddings is set.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.self_test:
        run_self_test(args.landmarks)
    else:
        run_full_merge(
            landmark_days=args.landmarks,
            splits_path=args.splits_path,
            with_embeddings=args.with_embeddings,
            n_svd_components=args.svd_dims,
        )
