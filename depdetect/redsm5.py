"""Load ReDSM5 from two local CSV files and derive one label per post.

ReDSM5 (Bao, Perez, Parapar, CIKM 2025) is a gated dataset: keep the files on your
own machine, never upload them, and publish only summary statistics.

The annotations file has one row per (post, sentence, symptom) with a `status`
(1 = the symptom is present, 0 = a clinician marked it absent). The pipeline needs
one label per post, so we use this rule (decided on 9-10 Dec 2026, see the paper):

  positive   at least one row with status 1 for a DSM-5 symptom (SPECIAL_CASE does
             not count, because it is not one of the nine DSM-5 symptoms)
  negative   the post has annotation rows, but none has status 1
  ambiguous  no annotation rows at all, or its only status-1 rows are SPECIAL_CASE

For the primary experiment `ambiguous` is mapped to negative (this gives the 392
hard negatives the dataset card describes). For a sensitivity run drop those posts
with `--target-exclude-values ambiguous`.
"""

from __future__ import annotations

import pandas as pd

SPECIAL_CASE = "SPECIAL_CASE"
_POST_COLS = ("post_id", "text")
_ANNOTATION_COLS = ("post_id", "DSM5_symptom", "status")


def _require(frame: pd.DataFrame, cols, what: str) -> None:
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise KeyError(f"{what} is missing columns {missing}. Available columns: {list(frame.columns)}")


def derive_post_labels(posts: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    """Return one row per post with columns post_id, text, label_raw.

    label_raw is 'positive', 'negative' or 'ambiguous' (see the module docstring).
    The function fails loudly on unexpected input instead of mislabelling rows.
    """
    _require(posts, _POST_COLS, "The posts file")
    _require(annotations, _ANNOTATION_COLS, "The annotations file")
    if posts["post_id"].duplicated().any():
        raise ValueError("The posts file has duplicate post_id values.")
    unknown_ids = set(annotations["post_id"]) - set(posts["post_id"])
    if unknown_ids:
        raise ValueError(f"{len(unknown_ids)} post_id values in the annotations file are not in the posts file.")
    bad_status = set(annotations["status"].dropna().unique()) - {0, 1}
    if bad_status or annotations["status"].isna().any():
        raise ValueError(f"Unexpected status values {sorted(map(str, bad_status))} (expected only 0 and 1, no blanks).")

    present = annotations[annotations["status"] == 1]
    dsm5_positive = set(present.loc[present["DSM5_symptom"] != SPECIAL_CASE, "post_id"])
    special_only = set(present["post_id"]) - dsm5_positive
    annotated = set(annotations["post_id"])

    def label(post_id) -> str:
        if post_id in dsm5_positive:
            return "positive"
        if post_id in annotated and post_id not in special_only:
            return "negative"
        return "ambiguous"

    out = posts[list(_POST_COLS)].copy()
    out["label_raw"] = [label(pid) for pid in out["post_id"]]
    return out


def load_redsm5(cfg: dict) -> pd.DataFrame:
    """Read the two local CSV files named in the config and derive post labels."""
    posts = pd.read_csv(cfg["posts_path"])
    annotations = pd.read_csv(cfg["annotations_path"])
    return derive_post_labels(posts, annotations)
