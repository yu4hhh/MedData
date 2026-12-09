"""Leakage-free Chinese clinical text representation (char n-gram TF-IDF + TruncatedSVD).

Design principle:
- Concatenates Day-0 diagnosis texts and all ultrasound reports with `report_day <= d`
  into a strictly time-aligned corpus per `(stay_id, landmark_day)`.
- Exposes a fit/transform API so TF-IDF vocabulary and SVD projections are ALWAYS fitted
  exclusively on the training split / training fold (zero transductive leakage).
- Outputs `emb_text_svd_00` .. `emb_text_svd_{k-1}` to support ablation studies comparing
  rule-based clinical structuring (`dx_*`, `us_*`) vs. bag-of-text embeddings (`emb_*`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from src.config import DATA_DIR, RANDOM_SEED


def build_landmark_text_corpus(
    landmark_day: int,
    at_risk_stays: pd.Index | pd.Series | list[str],
    diagnosis_df: pd.DataFrame | None = None,
    ultrasound_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly time-aligned combined clinical text per stay at end of `landmark_day`.

    Returns DataFrame with columns: `stay_id`, `landmark_day`, `combined_text`.
    """
    dx = (
        diagnosis_df
        if diagnosis_df is not None
        else pd.read_csv(DATA_DIR / "diagnosis.csv", encoding="utf-8")
    )
    us = (
        ultrasound_df
        if ultrasound_df is not None
        else pd.read_csv(DATA_DIR / "ultrasound.csv", encoding="utf-8")
    )

    stays_idx = pd.Index(at_risk_stays, name="stay_id")
    base = pd.DataFrame({"stay_id": stays_idx})
    base = base.merge(
        dx[["stay_id", "chief_complaint_text", "admission_diagnosis_text"]],
        on="stay_id",
        how="left",
    )

    # Strictly filter ultrasound reports to report_day <= landmark_day
    us_elig = us[
        (us["report_day"] <= landmark_day) & (us["stay_id"].isin(stays_idx))
    ].sort_values(["stay_id", "report_day", "region"])

    if not us_elig.empty and (us_elig["report_day"] > landmark_day).any():
        raise AssertionError("Temporal leakage detected while building text corpus!")

    if not us_elig.empty:
        us_elig = us_elig.copy()
        us_elig["_tagged"] = (
            "["
            + us_elig["region"].map({"neck": "颈部超声", "abdomen": "腹部超声"}).fillna("超声")
            + "] "
            + us_elig["report_text"].fillna("").astype(str)
        )
        us_concat = (
            us_elig.groupby("stay_id")["_tagged"]
            .apply(lambda s: " ".join(s))
            .rename("us_text_by_d")
            .reset_index()
        )
        base = base.merge(us_concat, on="stay_id", how="left")
    else:
        base["us_text_by_d"] = ""

    base["us_text_by_d"] = base["us_text_by_d"].fillna("")
    base["combined_text"] = (
        "[主诉] "
        + base["chief_complaint_text"].fillna("").astype(str)
        + " [初诊] "
        + base["admission_diagnosis_text"].fillna("").astype(str)
        + np.where(base["us_text_by_d"] != "", " " + base["us_text_by_d"], "")
    )
    base["landmark_day"] = int(landmark_day)

    return base[["stay_id", "landmark_day", "combined_text"]]


class ClinicalTextSVDTransformer:
    """Deterministic character n-gram TF-IDF + TruncatedSVD transformer."""

    def __init__(
        self,
        n_components: int = 16,
        ngram_range: tuple[int, int] = (2, 4),
        min_df: int = 3,
        max_features: int = 5000,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.n_components = n_components
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.random_state = random_state
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=self.ngram_range,
                        min_df=self.min_df,
                        max_features=self.max_features,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "svd",
                    TruncatedSVD(
                        n_components=self.n_components,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    @property
    def feature_names(self) -> list[str]:
        return [f"emb_text_svd_{i:02d}" for i in range(self.n_components)]

    def fit(self, texts: Iterable[str]) -> "ClinicalTextSVDTransformer":
        self.pipeline.fit(list(texts))
        return self

    def transform(self, texts: Iterable[str]) -> pd.DataFrame:
        arr = self.pipeline.transform(list(texts))
        return pd.DataFrame(arr, columns=self.feature_names)

    def fit_transform(self, texts: Iterable[str]) -> pd.DataFrame:
        arr = self.pipeline.fit_transform(list(texts))
        return pd.DataFrame(arr, columns=self.feature_names)

    @property
    def explained_variance_ratio_sum(self) -> float:
        svd: TruncatedSVD = self.pipeline.named_steps["svd"]
        return float(svd.explained_variance_ratio_.sum())


def generate_split_safe_embeddings(
    corpus_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    train_split_value: str = "train",
    split_col: str = "split",
    n_components: int = 16,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, float]:
    """Fit TF-IDF + SVD ONLY on `splits_df[split_col] == train_split_value`, then transform all stays."""
    merged = corpus_df.merge(
        splits_df[["stay_id", split_col]], on="stay_id", how="inner"
    )
    train_mask = merged[split_col] == train_split_value
    if train_mask.sum() == 0:
        raise ValueError(
            f"No rows matched {split_col} == '{train_split_value}' in splits_df."
        )

    transformer = ClinicalTextSVDTransformer(
        n_components=n_components, random_state=random_state
    )
    transformer.fit(merged.loc[train_mask, "combined_text"])
    emb = transformer.transform(merged["combined_text"])
    out = pd.concat(
        [merged[["stay_id", "landmark_day"]].reset_index(drop=True), emb], axis=1
    )
    return out, transformer.explained_variance_ratio_sum
