"""Parse and dynamically aggregate longitudinal Chinese ultrasound reports from ultrasound.csv.

Two-stage design:
1. Per-report parsing (`parse_ultrasound_reports`): extracts lymph node enlargement status,
   representative node long/short axis (mm), derived S/L ratio & area, splenomegaly status
   (abdomen), and explicit unreported indicators, with 100% residual-text completeness check.
2. Landmark dynamic aggregation (`aggregate_ultrasound_for_landmark`): strictly enforces
   `report_day <= landmark_day` and `followup_day > landmark_day` to eliminate temporal
   leakage and immortal time bias.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR, INTERMEDIATE_DIR, ensure_output_dirs

_DIM_RE = re.compile(
    r"代表结节长径\s*(?P<long>\d+(?:\.\d+)?)\s*mm，短径\s*(?P<short>\d+(?:\.\d+)?)\s*mm"
)
_PUNCT_SPACE_RE = re.compile(r"[\s，。；、,.;]+")


def _clean_text(text: Any) -> str:
    if pd.isna(text):
        return ""
    return str(text).strip()


def parse_single_ultrasound(
    region: str, report_text: str
) -> tuple[dict[str, Any], str]:
    """Parse one ultrasound report into structured fields and residual text."""
    text = _clean_text(report_text)
    rem = text

    if region == "neck":
        region_cn = "颈部"
    elif region == "abdomen":
        region_cn = "腹部"
    else:
        raise ValueError(f"Unexpected ultrasound region: {region}")

    # --- 1. Lymph node status ---
    ln_status = np.nan
    ln_reported = 0
    if f"{region_cn}可见肿大淋巴结" in rem:
        ln_status = 1.0
        ln_reported = 1
        rem = rem.replace(f"{region_cn}可见肿大淋巴结", "", 1)
    elif f"{region_cn}未见明确肿大淋巴结" in rem:
        ln_status = 0.0
        ln_reported = 1
        rem = rem.replace(f"{region_cn}未见明确肿大淋巴结", "", 1)
    elif f"{region_cn}超声报告，淋巴结大小未描述" in rem:
        ln_status = np.nan
        ln_reported = 0
        rem = rem.replace(f"{region_cn}超声报告，淋巴结大小未描述", "", 1)

    # --- 2. Representative lymph node dimensions ---
    ln_dim_measured = 0
    ln_long_mm = np.nan
    ln_short_mm = np.nan
    ln_sl_ratio = np.nan
    ln_area_mm2 = np.nan

    m_dim = _DIM_RE.search(rem)
    if m_dim:
        ln_long_mm = float(m_dim.group("long"))
        ln_short_mm = float(m_dim.group("short"))
        ln_dim_measured = 1
        if ln_long_mm > 0:
            ln_sl_ratio = ln_short_mm / ln_long_mm
        ln_area_mm2 = ln_long_mm * ln_short_mm
        rem = _DIM_RE.sub("", rem, count=1)

    # --- 3. Spleen status (abdomen only) ---
    spleen_status = np.nan
    spleen_reported = 0
    if region == "abdomen":
        if "未见明确脾大" in rem:
            spleen_status = 0.0
            spleen_reported = 1
            rem = rem.replace("未见明确脾大", "", 1)
        elif "可见脾大" in rem:
            spleen_status = 1.0
            spleen_reported = 1
            rem = rem.replace("可见脾大", "", 1)
        elif "脾脏大小未描述" in rem:
            spleen_status = np.nan
            spleen_reported = 0
            rem = rem.replace("脾脏大小未描述", "", 1)

    residual = _PUNCT_SPACE_RE.sub("", rem)

    parsed = {
        "ln_status": ln_status,
        "ln_reported": ln_reported,
        "ln_dim_measured": ln_dim_measured,
        "ln_long_mm": ln_long_mm,
        "ln_short_mm": ln_short_mm,
        "ln_sl_ratio": ln_sl_ratio,
        "ln_area_mm2": ln_area_mm2,
        "spleen_status": spleen_status,
        "spleen_reported": spleen_reported,
    }
    return parsed, residual


def parse_ultrasound_reports(
    input_path: Path | None = None,
    strict: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all rows of ultrasound.csv into per-report structured records."""
    path = input_path or (DATA_DIR / "ultrasound.csv")
    raw_df = pd.read_csv(path, encoding="utf-8")

    # Verify natural uniqueness of (stay_id, region, report_day)
    if raw_df.duplicated(subset=["stay_id", "region", "report_day"]).any():
        raise ValueError("Duplicate (stay_id, region, report_day) found in ultrasound.csv")

    parsed_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for row in raw_df.itertuples(index=False):
        parsed, residual = parse_single_ultrasound(row.region, row.report_text)
        parsed_rows.append(
            {
                "stay_id": row.stay_id,
                "region": row.region,
                "report_day": int(row.report_day),
                **parsed,
            }
        )
        audit_rows.append(
            {
                "stay_id": row.stay_id,
                "region": row.region,
                "report_day": int(row.report_day),
                "report_text": row.report_text,
                "report_residual": residual,
            }
        )

    parsed_df = pd.DataFrame(parsed_rows).sort_values(
        ["stay_id", "region", "report_day"]
    ).reset_index(drop=True)
    audit_df = pd.DataFrame(audit_rows)

    if strict:
        unparsed = (audit_df["report_residual"] != "").sum()
        if unparsed > 0:
            raise ValueError(f"Unparsed residual text in ultrasound.csv: {unparsed} rows")
        bad_dims = parsed_df[
            parsed_df["ln_long_mm"].notna()
            & parsed_df["ln_short_mm"].notna()
            & (parsed_df["ln_long_mm"] < parsed_df["ln_short_mm"])
        ]
        if len(bad_dims) > 0:
            raise ValueError(f"Found {len(bad_dims)} ultrasound rows with long_mm < short_mm")

    return parsed_df, audit_df


def _aggregate_region(
    reg_df: pd.DataFrame,
    at_risk_stays: pd.Index,
    landmark_day: int,
    prefix: str,
    include_spleen: bool,
) -> pd.DataFrame:
    """Aggregate parsed ultrasound reports for a single region up to landmark_day."""
    base = pd.DataFrame({"stay_id": at_risk_stays})

    if reg_df.empty:
        base[f"{prefix}_done"] = 0
        base[f"{prefix}_count"] = 0
        base[f"{prefix}_days_since_last"] = np.nan
        base[f"{prefix}_done_today"] = 0
        base[f"{prefix}_ln_reported"] = 0
        base[f"{prefix}_ln_enlarged_last"] = np.nan
        base[f"{prefix}_ln_enlarged_ever"] = np.nan
        base[f"{prefix}_ln_dim_measured"] = 0
        base[f"{prefix}_ln_long_last_mm"] = np.nan
        base[f"{prefix}_ln_short_last_mm"] = np.nan
        base[f"{prefix}_ln_sl_ratio_last"] = np.nan
        base[f"{prefix}_ln_area_last_mm2"] = np.nan
        base[f"{prefix}_ln_long_max_mm"] = np.nan
        base[f"{prefix}_ln_short_max_mm"] = np.nan
        base[f"{prefix}_ln_long_delta_mm"] = np.nan
        if include_spleen:
            base[f"{prefix}_spleen_reported"] = 0
            base[f"{prefix}_splenomegaly_last"] = np.nan
            base[f"{prefix}_splenomegaly_ever"] = np.nan
            base[f"{prefix}_splenomegaly_new"] = 0
        return base

    # Sort ascending by report_day so 'last' is always the most recent valid report <= d
    reg_sorted = reg_df.sort_values(["stay_id", "report_day"])

    # Scan frequency & recency (informative observation features)
    cnt = reg_sorted.groupby("stay_id")["report_day"].agg(
        count="size", last_day="max"
    )
    cnt[f"{prefix}_done"] = 1
    cnt[f"{prefix}_count"] = cnt["count"].astype(int)
    cnt[f"{prefix}_days_since_last"] = (landmark_day - cnt["last_day"]).astype(float)
    cnt[f"{prefix}_done_today"] = (cnt["last_day"] == landmark_day).astype(int)
    res = cnt[
        [
            f"{prefix}_done",
            f"{prefix}_count",
            f"{prefix}_days_since_last",
            f"{prefix}_done_today",
        ]
    ]

    # Lymph node status (ignore rows where LN was unreported when taking latest known status)
    ln_known = reg_sorted[reg_sorted["ln_status"].notna()]
    if not ln_known.empty:
        ln_agg = ln_known.groupby("stay_id")["ln_status"].agg(
            last="last", ever="max"
        )
        res[f"{prefix}_ln_reported"] = res.index.isin(ln_agg.index).astype(int)
        res[f"{prefix}_ln_enlarged_last"] = ln_agg["last"]
        res[f"{prefix}_ln_enlarged_ever"] = ln_agg["ever"]
    else:
        res[f"{prefix}_ln_reported"] = 0
        res[f"{prefix}_ln_enlarged_last"] = np.nan
        res[f"{prefix}_ln_enlarged_ever"] = np.nan

    # Lymph node dimensions (only rows with numeric measurements)
    dim_known = reg_sorted[reg_sorted["ln_dim_measured"] == 1]
    if not dim_known.empty:
        dim_last = dim_known.groupby("stay_id").last()
        dim_max = dim_known.groupby("stay_id")[["ln_long_mm", "ln_short_mm"]].max()

        # Longitudinal change (latest - previous measured long axis) for repeat scans
        def _delta_last_two(s: pd.Series) -> float:
            if len(s) < 2:
                return np.nan
            return float(s.iloc[-1] - s.iloc[-2])

        dim_delta = dim_known.groupby("stay_id")["ln_long_mm"].apply(_delta_last_two)

        res[f"{prefix}_ln_dim_measured"] = res.index.isin(dim_last.index).astype(int)
        res[f"{prefix}_ln_long_last_mm"] = dim_last["ln_long_mm"]
        res[f"{prefix}_ln_short_last_mm"] = dim_last["ln_short_mm"]
        res[f"{prefix}_ln_sl_ratio_last"] = dim_last["ln_sl_ratio"]
        res[f"{prefix}_ln_area_last_mm2"] = dim_last["ln_area_mm2"]
        res[f"{prefix}_ln_long_max_mm"] = dim_max["ln_long_mm"]
        res[f"{prefix}_ln_short_max_mm"] = dim_max["ln_short_mm"]
        res[f"{prefix}_ln_long_delta_mm"] = dim_delta
    else:
        res[f"{prefix}_ln_dim_measured"] = 0
        for col in (
            "ln_long_last_mm",
            "ln_short_last_mm",
            "ln_sl_ratio_last",
            "ln_area_last_mm2",
            "ln_long_max_mm",
            "ln_short_max_mm",
            "ln_long_delta_mm",
        ):
            res[f"{prefix}_{col}"] = np.nan

    # Spleen status (abdomen only)
    if include_spleen:
        sp_known = reg_sorted[reg_sorted["spleen_status"].notna()]
        if not sp_known.empty:
            sp_agg = sp_known.groupby("stay_id")["spleen_status"].agg(
                first="first", last="last", ever="max"
            )
            res[f"{prefix}_spleen_reported"] = res.index.isin(sp_agg.index).astype(int)
            res[f"{prefix}_splenomegaly_last"] = sp_agg["last"]
            res[f"{prefix}_splenomegaly_ever"] = sp_agg["ever"]
            res[f"{prefix}_splenomegaly_new"] = (
                (sp_agg["first"] == 0.0) & (sp_agg["ever"] == 1.0)
            ).astype(int)
        else:
            res[f"{prefix}_spleen_reported"] = 0
            res[f"{prefix}_splenomegaly_last"] = np.nan
            res[f"{prefix}_splenomegaly_ever"] = np.nan
            res[f"{prefix}_splenomegaly_new"] = 0

    out = base.merge(res.reset_index(), on="stay_id", how="left")

    # Fill count/binary indicator columns for stays without any scan in this region by day d
    zero_fill_cols = [
        f"{prefix}_done",
        f"{prefix}_count",
        f"{prefix}_done_today",
        f"{prefix}_ln_reported",
        f"{prefix}_ln_dim_measured",
    ]
    if include_spleen:
        zero_fill_cols.extend([f"{prefix}_spleen_reported", f"{prefix}_splenomegaly_new"])

    for col in zero_fill_cols:
        out[col] = out[col].fillna(0).astype(int)

    return out


def aggregate_ultrasound_for_landmark(
    parsed_us_df: pd.DataFrame,
    at_risk_stays: pd.Index | pd.Series | list[str],
    landmark_day: int,
) -> pd.DataFrame:
    """Build leakage-free dynamic ultrasound features (`us_*`) at end of `landmark_day`.

    Only uses reports with `report_day <= landmark_day` for stays in `at_risk_stays`.
    """
    stays_idx = pd.Index(at_risk_stays, name="stay_id")
    if stays_idx.duplicated().any():
        raise ValueError("at_risk_stays contains duplicate stay_id values")

    # Strict temporal cut: report_day <= landmark_day
    eligible = parsed_us_df[
        (parsed_us_df["report_day"] <= landmark_day)
        & (parsed_us_df["stay_id"].isin(stays_idx))
    ].copy()

    # Defensive assertion against future leakage
    if not eligible.empty and (eligible["report_day"] > landmark_day).any():
        raise AssertionError("Temporal leakage detected in ultrasound aggregation!")

    # Overall US utilization features
    base = pd.DataFrame({"stay_id": stays_idx})
    if not eligible.empty:
        tot = eligible.groupby("stay_id")["report_day"].agg(
            us_total_count="size", last_day="max"
        )
        tot["us_any_done"] = 1
        tot["us_days_since_last"] = (landmark_day - tot["last_day"]).astype(float)
        tot["us_done_today"] = (tot["last_day"] == landmark_day).astype(int)
        base = base.merge(
            tot[
                [
                    "us_any_done",
                    "us_total_count",
                    "us_days_since_last",
                    "us_done_today",
                ]
            ].reset_index(),
            on="stay_id",
            how="left",
        )
    else:
        base["us_any_done"] = 0
        base["us_total_count"] = 0
        base["us_days_since_last"] = np.nan
        base["us_done_today"] = 0

    for col in ("us_any_done", "us_total_count", "us_done_today"):
        base[col] = base[col].fillna(0).astype(int)

    # Region-specific aggregations
    neck_df = _aggregate_region(
        eligible[eligible["region"] == "neck"],
        stays_idx,
        landmark_day,
        prefix="us_neck",
        include_spleen=False,
    )
    abd_df = _aggregate_region(
        eligible[eligible["region"] == "abdomen"],
        stays_idx,
        landmark_day,
        prefix="us_abd",
        include_spleen=True,
    )

    merged = base.merge(neck_df, on="stay_id", how="inner").merge(
        abd_df, on="stay_id", how="inner"
    )

    # Cross-region summary features
    merged["us_both_regions_done"] = (
        (merged["us_neck_done"] == 1) & (merged["us_abd_done"] == 1)
    ).astype(int)
    merged["us_any_ln_enlarged_ever"] = merged[
        ["us_neck_ln_enlarged_ever", "us_abd_ln_enlarged_ever"]
    ].max(axis=1)
    merged["us_ln_long_max_overall_mm"] = merged[
        ["us_neck_ln_long_max_mm", "us_abd_ln_long_max_mm"]
    ].max(axis=1)

    return merged


def main() -> None:
    ensure_output_dirs()
    parsed_df, audit_df = parse_ultrasound_reports(strict=True)
    out_path = INTERMEDIATE_DIR / "ultrasound_parsed_reports.parquet"
    parsed_df.to_parquet(out_path, index=False)
    print(
        f"[parse_ultrasound] Parsed {len(parsed_df)} reports across "
        f"{parsed_df['stay_id'].nunique()} stays."
    )
    print(
        f"[parse_ultrasound] Residual unparsed rows: "
        f"{(audit_df['report_residual'] != '').sum()}"
    )
    print(f"[parse_ultrasound] Saved to {out_path}")


if __name__ == "__main__":
    main()
