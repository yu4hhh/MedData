"""Parse and structure Day-0 Chinese admission texts from diagnosis.csv.

Extracts:
1. Admission diagnosis impression certainty level & liver dysfunction comorbidity (prefix: dx_).
2. Chief complaint symptoms (10 clinical symptoms) & duration standardized to days
   (converting '小时' to days via hours / 24.0), plus explicit unreported indicator
   and clinical composite summary features.
3. Exact residual-character completeness check to guarantee 100% parse coverage.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR, INTERMEDIATE_DIR, ensure_output_dirs

# Ordered mapping from Chinese symptom terms to clean English feature slugs
SYMPTOM_MAP: dict[str, str] = {
    "发热": "fever",
    "眼睑浮肿": "eyelid_edema",
    "咳嗽": "cough",
    "咽痛": "sore_throat",
    "颈部肿块": "neck_mass",
    "鼻塞": "nasal_congestion",
    "皮疹": "rash",
    "鼻鼾": "snoring",
    "腹痛": "abdominal_pain",
    "呕吐": "vomiting",
}

UNREPORTED_CC_PHRASE = "入院前症状及持续时间未明确"

_SYMPTOM_PATTERN = re.compile(
    r"(?P<symptom>" + "|".join(re.escape(k) for k in SYMPTOM_MAP) + r")"
    r"(?P<value>\d+(?:\.\d+)?)"
    r"(?P<unit>天|小时)"
)

# Admission diagnosis canonical patterns
_ADMISSION_PATTERNS: list[tuple[str, int, str]] = [
    ("传染性单核细胞增多症（临床初步诊断）", 2, "im_provisional"),
    ("疑似传染性单核细胞增多症", 1, "im_suspected"),
    ("急性感染待查", 0, "acute_infection_unspecified"),
]
_LIVER_PHRASE = "伴肝功能异常"

_PUNCT_SPACE_RE = re.compile(r"[\s，。；、,.;]+")


def _clean_text(text: Any) -> str:
    if pd.isna(text):
        return ""
    return str(text).strip()


def parse_single_diagnosis(
    chief_complaint: str, admission_diagnosis: str
) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse one row of diagnosis.csv into structured dx_* features and residual text audit info."""
    cc_raw = _clean_text(chief_complaint)
    adx_raw = _clean_text(admission_diagnosis)

    feat: dict[str, Any] = {}

    # --- 1. Parse admission_diagnosis_text ---
    im_level = np.nan
    im_slug = None
    adx_rem = adx_raw
    for phrase, level, slug in _ADMISSION_PATTERNS:
        if phrase in adx_rem:
            im_level = level
            im_slug = slug
            adx_rem = adx_rem.replace(phrase, "", 1)
            break

    has_liver = int(_LIVER_PHRASE in adx_rem)
    if has_liver:
        adx_rem = adx_rem.replace(_LIVER_PHRASE, "", 1)
    adx_residual = _PUNCT_SPACE_RE.sub("", adx_rem)

    feat["dx_im_certainty_level"] = im_level
    feat["dx_is_im_provisional"] = int(im_slug == "im_provisional")
    feat["dx_is_im_suspected"] = int(im_slug == "im_suspected")
    feat["dx_is_acute_infection_unspecified"] = int(
        im_slug == "acute_infection_unspecified"
    )
    feat["dx_has_liver_dysfunction"] = has_liver

    # --- 2. Parse chief_complaint_text ---
    cc_rem = cc_raw
    cc_unreported = int(UNREPORTED_CC_PHRASE in cc_rem)
    if cc_unreported:
        cc_rem = cc_rem.replace(UNREPORTED_CC_PHRASE, "", 1)

    # Initialize symptom indicators & durations
    for slug in SYMPTOM_MAP.values():
        feat[f"dx_sym_{slug}"] = 0
        feat[f"dx_dur_{slug}_days"] = np.nan

    durations: list[float] = []
    any_subday = 0

    def _consume_match(m: re.Match[str]) -> str:
        nonlocal any_subday
        cn_sym = m.group("symptom")
        val = float(m.group("value"))
        unit = m.group("unit")
        if unit == "小时":
            dur_days = val / 24.0
            any_subday = 1
        else:
            dur_days = val
        slug = SYMPTOM_MAP[cn_sym]
        feat[f"dx_sym_{slug}"] = 1
        # If the same symptom ever appeared multiple times, keep max duration safely
        prev = feat[f"dx_dur_{slug}_days"]
        feat[f"dx_dur_{slug}_days"] = (
            dur_days if pd.isna(prev) else max(float(prev), dur_days)
        )
        durations.append(dur_days)
        return ""

    cc_rem = _SYMPTOM_PATTERN.sub(_consume_match, cc_rem)
    cc_residual = _PUNCT_SPACE_RE.sub("", cc_rem)

    feat["dx_cc_unreported"] = cc_unreported
    feat["dx_symptom_count"] = int(
        sum(feat[f"dx_sym_{slug}"] for slug in SYMPTOM_MAP.values())
    )
    feat["dx_any_subday_symptom"] = any_subday
    feat["dx_onset_max_days"] = float(max(durations)) if durations else np.nan
    feat["dx_onset_min_days"] = float(min(durations)) if durations else np.nan
    feat["dx_onset_span_days"] = (
        float(max(durations) - min(durations)) if durations else np.nan
    )

    # Clinically meaningful composite symptom groups
    feat["dx_has_gi_symptom"] = int(
        feat["dx_sym_abdominal_pain"] == 1 or feat["dx_sym_vomiting"] == 1
    )
    feat["dx_has_upper_airway_symptom"] = int(
        feat["dx_sym_cough"] == 1
        or feat["dx_sym_sore_throat"] == 1
        or feat["dx_sym_nasal_congestion"] == 1
        or feat["dx_sym_snoring"] == 1
    )
    feat["dx_ebv_classic_symptom_score"] = int(
        feat["dx_sym_fever"]
        + feat["dx_sym_sore_throat"]
        + feat["dx_sym_neck_mass"]
        + feat["dx_sym_eyelid_edema"]
    )

    audit = {
        "cc_residual": cc_residual,
        "adx_residual": adx_residual,
    }
    return feat, audit


def parse_diagnosis_table(
    input_path: Path | None = None,
    strict: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all rows of diagnosis.csv.

    Returns:
        structured_df: DataFrame keyed by `stay_id` with all `dx_*` structured columns.
        audit_df: DataFrame with `stay_id`, raw texts, and residual unparsed text columns.
    """
    path = input_path or (DATA_DIR / "diagnosis.csv")
    raw_df = pd.read_csv(path, encoding="utf-8")

    if raw_df["stay_id"].duplicated().any():
        raise ValueError("Duplicate stay_id found in diagnosis.csv")

    feature_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for row in raw_df.itertuples(index=False):
        feat, audit = parse_single_diagnosis(
            row.chief_complaint_text, row.admission_diagnosis_text
        )
        feat_with_id = {"stay_id": row.stay_id, **feat}
        feature_rows.append(feat_with_id)
        audit_rows.append(
            {
                "stay_id": row.stay_id,
                "chief_complaint_text": row.chief_complaint_text,
                "admission_diagnosis_text": row.admission_diagnosis_text,
                **audit,
            }
        )

    structured_df = pd.DataFrame(feature_rows)
    audit_df = pd.DataFrame(audit_rows)

    if strict:
        unparsed_cc = (audit_df["cc_residual"] != "").sum()
        unparsed_adx = (audit_df["adx_residual"] != "").sum()
        if unparsed_cc > 0 or unparsed_adx > 0:
            raise ValueError(
                f"Unparsed residual text detected: cc={unparsed_cc}, adx={unparsed_adx}"
            )
        if structured_df["dx_im_certainty_level"].isna().any():
            raise ValueError("Unrecognized admission_diagnosis_text detected.")

    return structured_df, audit_df


def main() -> None:
    ensure_output_dirs()
    structured_df, audit_df = parse_diagnosis_table(strict=True)
    out_path = INTERMEDIATE_DIR / "diagnosis_structured.parquet"
    structured_df.to_parquet(out_path, index=False)
    print(
        f"[parse_diagnosis] Parsed {len(structured_df)} stays -> {structured_df.shape[1] - 1} dx_* features."
    )
    print(
        f"[parse_diagnosis] Residual unparsed rows: cc={(audit_df['cc_residual'] != '').sum()}, "
        f"adx={(audit_df['adx_residual'] != '').sum()}"
    )
    print(f"[parse_diagnosis] Saved to {out_path}")


if __name__ == "__main__":
    main()
