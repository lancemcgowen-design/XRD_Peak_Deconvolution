#!/usr/bin/env python3
"""
PD7Predictor.py

Turns a Stage-3 results CSV (each row = a complete hypothesis for the window)
into:
  (1) phase-set posterior P(S) over unique phase-sets (sums to 1),
  (2) phase marginals P(phase present) (do NOT sum to 1),
  (3) P(k) over number of phases in the set,
  (4) diagnostics + (optional) tau-sensitivity + (optional) validation vs synth key.

Design goals (your workflow):
- Works in PyCharm / Windows
- Writes outputs NEXT TO the input CSV (no subfolders)
- Does NOT overwrite by default (auto suffix __r001, __r002, ...)
- Modular: you can tinker with small functions safely

Core method (count-neutral, removes phase-count penalty):
- evidence score per row: s_e = score_after - pen_phases
- weights: w_i = exp(-(s_e - s_e_min)/tau)
- collapse to unique set S by mean weight: W(S) = mean_{i in I(S)} w_i
- apply prior over k = |S| (uniform or geometric) and normalize within k:
    P(S|k) = W(S)/sum_{|S'|=k} W(S')
    P(S)   = P(k) * P(S|k)
- phase marginal: P(phi present) = sum_{S: phi in S} P(S)

Typical usage:
  python PD7Predictor.py --csv al2o3_priority_sparse_lexi_stage3_best5000.csv --tau 5 --prior geometric --lam 0.8 --kmax 5

If you run without --csv, it will auto-find "*stage3*.csv" in the current folder.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------- config -----------------------------
DEFAULT_TAU_GRID = [2.0, 3.0, 5.0, 8.0, 12.0]

@dataclass
class Config:
    tau: float = 5.0
    prior: str = "data"  # data | uniform | geometric
    lam: float = 0.8  # only used for geometric
    delta: Optional[float] = None   # keep only rows with (s_e - s_e_min) <= delta
    kmax: Optional[int] = None      # hard cap on k (phases-in-set)
    top_sets: int = 15
    top_phases: int = 30

    col_sel: str = "sel_after_json"
    col_score: str = "score_after"
    col_pen: str = "pen_phases"

    overwrite: bool = False
    plot_pk: bool = True
    tau_grid: Optional[List[float]] = None

    # optional validation
    key_path: Optional[str] = None
    validation_out: Optional[str] = None  # if None: write in CWD


# ----------------------------- tiny utils -----------------------------

def eprint(*a: Any) -> None:
    print(*a, flush=True)


def normalize_phase(p: str) -> str:
    """Normalize phase labels for consistent set/marginal counting."""
    if p is None:
        return ""
    s = str(p).strip().lower()
    s = s.replace("\u200b", "")  # zero-width
    s = re.sub(r"\s+", "", s)
    # Keep unicode markers if you use them (ⓜ etc.); don't strip aggressively.
    return s


def safe_float(x: Any, default: float = np.nan) -> float:
    try:
        v = float(x)
        if np.isfinite(v):
            return v
        return default
    except Exception:
        return default


def try_parse_jsonish(s: Any) -> Any:
    """Parse JSON (or python-literal) strings robustly; return None if fails."""
    if s is None:
        return None
    if isinstance(s, (list, dict)):
        return s
    if isinstance(s, float) and np.isnan(s):
        return None
    txt = str(s).strip()
    if not txt:
        return None
    # Fast path: JSON
    try:
        return json.loads(txt)
    except Exception:
        pass
    # Fallback: python literal
    try:
        return ast.literal_eval(txt)
    except Exception:
        return None


def format_set(phases: FrozenSet[str]) -> str:
    return "{" + ",".join(sorted(phases)) + "}"


def entropy_from_probs(p: np.ndarray) -> float:
    p = np.asarray(p, float)
    p = p[(p > 0) & np.isfinite(p)]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log(p)))


def effective_number(p: np.ndarray) -> float:
    """1 / sum p^2 (Hill number of order 2)."""
    p = np.asarray(p, float)
    p = p[(p > 0) & np.isfinite(p)]
    if p.size == 0:
        return 0.0
    return float(1.0 / np.sum(p * p))


# ----------------------------- input discovery -----------------------------

def expand_csv_inputs(csv_args: Optional[Sequence[str]]) -> List[str]:
    """
    Accepts:
      --csv file.csv
      --csv a.csv b.csv
      --csv *syn*.csv
    If omitted: auto find *stage3*.csv in CWD.
    """
    paths: List[str] = []
    if not csv_args:
        # default discovery
        for p in sorted(Path(".").glob("*stage3*.csv")):
            paths.append(str(p))
        return paths

    for token in csv_args:
        if any(ch in token for ch in ["*", "?", "["]):
            matches = sorted([str(p) for p in Path(".").glob(token)])
            paths.extend(matches)
        else:
            paths.append(token)
    # de-dup, preserve order
    out = []
    seen = set()
    for p in paths:
        pp = str(Path(p))
        if pp not in seen:
            seen.add(pp)
            out.append(pp)
    return out


# ----------------------------- stage3 parsing -----------------------------

def extract_phase_set_from_sel(sel_obj: Any) -> FrozenSet[str]:
    """
    sel_obj is expected to be a list of peak dicts (or similar).
    We extract unique 'phase' fields.
    """
    phases: List[str] = []
    if sel_obj is None:
        return frozenset()
    if isinstance(sel_obj, dict):
        # sometimes wrapped
        sel_obj = [sel_obj]
    if not isinstance(sel_obj, (list, tuple)):
        return frozenset()

    for item in sel_obj:
        if isinstance(item, dict):
            ph = normalize_phase(item.get("phase", ""))
            if ph:
                phases.append(ph)
        else:
            # if it's a string-like "v5o9" etc
            ph = normalize_phase(item)
            if ph:
                phases.append(ph)
    return frozenset(sorted(set(phases)))


def get_phase_sets(df: pd.DataFrame, col_sel: str) -> List[FrozenSet[str]]:
    out: List[FrozenSet[str]] = []
    if col_sel not in df.columns:
        raise KeyError(f"Selection column '{col_sel}' not found. Available cols: {list(df.columns)[:30]} ...")
    for v in df[col_sel].values:
        obj = try_parse_jsonish(v)
        S = extract_phase_set_from_sel(obj)
        out.append(S)
    return out


def compute_evidence_scores(
    df: pd.DataFrame,
    col_score: str,
    col_pen: str,
) -> np.ndarray:
    if col_score not in df.columns:
        raise KeyError(f"Score column '{col_score}' not found.")
    if col_pen not in df.columns:
        raise KeyError(f"Penalty column '{col_pen}' not found.")
    score = pd.to_numeric(df[col_score], errors="coerce").to_numpy(dtype=float)
    pen = pd.to_numeric(df[col_pen], errors="coerce").to_numpy(dtype=float)
    return score - pen


def make_row_weights(evidence: np.ndarray, tau: float) -> Tuple[np.ndarray, float]:
    """
    w_i = exp(-(e_i - e_min)/tau), numerically stable.
    Returns weights and e_min.
    """
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be > 0")
    e = np.asarray(evidence, float)
    finite = np.isfinite(e)
    if not np.any(finite):
        raise ValueError("No finite evidence values.")
    e_min = float(np.min(e[finite]))
    x = (e - e_min) / tau
    # weights: exp(-x); for huge x, underflow -> 0 (fine)
    w = np.zeros_like(e, dtype=float)
    w[finite] = np.exp(-x[finite])
    return w, e_min


# ----------------------------- posterior construction -----------------------------

def aggregate_by_set(
    phase_sets: Sequence[FrozenSet[str]],
    weights: np.ndarray,
    evidence: np.ndarray,
    score_raw: np.ndarray,
    pen_raw: np.ndarray,
) -> Dict[FrozenSet[str], Dict[str, Any]]:
    """
    Collapse rows into unique phase-sets with count-neutral aggregation:
      W(S) = mean(w_i) over rows having that set.
    Also store some useful diagnostics (count, best evidence, etc.)
    """
    stats: Dict[FrozenSet[str], Dict[str, Any]] = {}
    for i, S in enumerate(phase_sets):
        if not S:
            continue
        wi = float(weights[i]) if np.isfinite(weights[i]) else 0.0
        ei = float(evidence[i]) if np.isfinite(evidence[i]) else np.inf
        si = float(score_raw[i]) if np.isfinite(score_raw[i]) else np.inf
        pi = float(pen_raw[i]) if np.isfinite(pen_raw[i]) else np.nan

        d = stats.get(S)
        if d is None:
            d = {
                "count": 0,
                "w_sum": 0.0,
                "best_e": np.inf,
                "best_score": np.inf,
                "best_pen": np.nan,
            }
            stats[S] = d
        d["count"] += 1
        d["w_sum"] += wi
        if ei < d["best_e"]:
            d["best_e"] = ei
            d["best_score"] = si
            d["best_pen"] = pi

    # finalize mean weights
    for S, d in stats.items():
        c = max(1, int(d["count"]))
        d["W_mean"] = float(d["w_sum"] / c)
        d["k"] = int(len(S))
    return stats


def compute_prior_k(K: int, prior: str, lam: float, kmax: Optional[int]) -> Dict[int, float]:
    if K <= 0:
        return {}
    if kmax is not None:
        K = int(min(K, int(kmax)))
    ks = list(range(1, K + 1))
    if not ks:
        return {}

    if prior == "uniform":
        p = np.ones(len(ks), float)
    elif prior == "geometric":
        lam = float(lam)
        if not np.isfinite(lam) or lam < 0:
            lam = 0.0
        # p(k) ∝ exp(-lam*(k-1))
        p = np.array([math.exp(-lam * (k - 1)) for k in ks], dtype=float)
    else:
        raise ValueError("prior must be 'uniform' or 'geometric'")

    p_sum = float(np.sum(p))
    if p_sum <= 0 or not np.isfinite(p_sum):
        p = np.ones(len(ks), float) / len(ks)
    else:
        p = p / p_sum

    return {k: float(p[i]) for i, k in enumerate(ks)}

def compute_data_informed_pk_from_stats(
    stats: Dict[FrozenSet[str], Dict[str, Any]],
    kmax: Optional[int],
) -> Dict[int, float]:
    """
    Data-informed P(k) with NO hand-tuned prior:
      - For each k, take the MEAN of W_mean over sets of size k
        (count-neutral across number of sets).
      - Normalize across k to sum to 1.

    This avoids:
      - forcing small/large k via uniform/geometric priors
      - inflating k just because there are many distinct sets at that k
    """
    by_k: Dict[int, List[float]] = {}
    for S, d in stats.items():
        k = int(d.get("k", len(S)))
        if k <= 0:
            continue
        if kmax is not None and k > int(kmax):
            continue
        w = float(d.get("W_mean", 0.0))
        if np.isfinite(w) and w > 0:
            by_k.setdefault(k, []).append(w)

    if not by_k:
        return {}

    pk_raw = {k: float(np.mean(vs)) for k, vs in by_k.items()}
    tot = float(sum(pk_raw.values()))
    if tot <= 0 or not np.isfinite(tot):
        ks = sorted(pk_raw.keys())
        return {k: 1.0 / len(ks) for k in ks}

    return {k: float(v / tot) for k, v in pk_raw.items()}

def compute_set_posterior(
    stats: Dict[FrozenSet[str], Dict[str, Any]],
    prior_k: Dict[int, float],
    update_k_with_data: bool = True,
) -> Tuple[Dict[FrozenSet[str], float], Dict[int, float], Dict[int, float]]:
    """
    If update_k_with_data=True:
      Z_k = sum_{|S|=k} W(S)
      P(k|data) ∝ P(k) * Z_k
      P(S) = P(k|data) * W(S)/Z_k

    If update_k_with_data=False:
      P(k|data) = normalized P(k) over supported k (i.e., use prior_k directly)
      P(S) = P(k) * W(S)/Z_k

    Returns: (P_S, Pk_induced, Pk_prior_used)
    """

    # group sets by k
    sets_by_k: Dict[int, List[FrozenSet[str]]] = {}
    for S, d in stats.items():
        k = int(d.get("k", len(S)))
        if k <= 0:
            continue
        sets_by_k.setdefault(k, []).append(S)

    supported_ks = sorted([k for k in prior_k.keys() if k in sets_by_k and len(sets_by_k[k]) > 0])
    if not supported_ks:
        return {}, {}, {}

    # renormalize prior onto supported ks
    p0 = np.array([prior_k[k] for k in supported_ks], dtype=float)
    p0_sum = float(np.sum(p0))
    if p0_sum <= 0 or not np.isfinite(p0_sum):
        p0 = np.ones_like(p0) / len(p0)
    else:
        p0 = p0 / p0_sum
    prior_used = {k: float(p0[i]) for i, k in enumerate(supported_ks)}

    # compute Z_k = sum W(S) in each k
    Zk: Dict[int, float] = {}
    for k in supported_ks:
        sets_k = sets_by_k[k]
        W = np.array([float(stats[S]["W_mean"]) for S in sets_k], dtype=float)
        W = np.where(np.isfinite(W) & (W > 0), W, 0.0)
        Zk[k] = float(np.sum(W))

    # posterior over k
    if update_k_with_data:
        raw = np.array([prior_used[k] * Zk.get(k, 0.0) for k in supported_ks], dtype=float)
        raw_sum = float(np.sum(raw))
        if raw_sum <= 0 or not np.isfinite(raw_sum):
            pk_post = {k: prior_used[k] for k in supported_ks}
        else:
            raw = raw / raw_sum
            pk_post = {k: float(raw[i]) for i, k in enumerate(supported_ks)}
    else:
        # IMPORTANT: do NOT multiply by Zk again for data-informed P(k)
        pk_post = dict(prior_used)

    # now build P(S)
    P_S: Dict[FrozenSet[str], float] = {}
    for k in supported_ks:
        sets_k = sets_by_k[k]
        W = np.array([float(stats[S]["W_mean"]) for S in sets_k], dtype=float)
        W = np.where(np.isfinite(W) & (W > 0), W, 0.0)
        denom = float(np.sum(W))

        if denom <= 0:
            P_cond = np.ones(len(sets_k), float) / len(sets_k)
        else:
            P_cond = W / denom

        for i, S in enumerate(sets_k):
            P_S[S] = float(pk_post[k] * P_cond[i])

    # normalize P_S to sum to 1 (safety)
    total = float(sum(P_S.values()))
    if total > 0 and np.isfinite(total):
        for S in list(P_S.keys()):
            P_S[S] = float(P_S[S] / total)

    # induced P(k) from P(S)
    Pk_induced: Dict[int, float] = {}
    for S, p in P_S.items():
        kk = len(S)
        Pk_induced[kk] = Pk_induced.get(kk, 0.0) + float(p)
    s2 = float(sum(Pk_induced.values()))
    if s2 > 0 and np.isfinite(s2):
        for k in list(Pk_induced.keys()):
            Pk_induced[k] = float(Pk_induced[k] / s2)

    return P_S, Pk_induced, prior_used

def compute_phase_marginals(P_S: Dict[FrozenSet[str], float]) -> Dict[str, float]:
    marg: Dict[str, float] = {}
    for S, p in P_S.items():
        for ph in S:
            marg[ph] = marg.get(ph, 0.0) + float(p)
    return marg

def compute_phase_cooccurrence(P_S: Dict[FrozenSet[str], float]) -> Dict[Tuple[str, str], float]:
    """
    P(phi & psi) under the set posterior (unordered pairs, including diagonal).
    Useful for seeing "these two phases almost always come together".
    """
    out: Dict[Tuple[str, str], float] = {}
    for S, p in P_S.items():
        phases = sorted(S)
        for i, a in enumerate(phases):
            out[(a, a)] = out.get((a, a), 0.0) + float(p)
            for b in phases[i + 1:]:
                key = (a, b)
                out[key] = out.get(key, 0.0) + float(p)
    return out


# ----------------------------- output paths (no overwrite) -----------------------------

def choose_output_prefix(csv_path: str, overwrite: bool) -> str:
    """
    Writes next to input CSV.
    Default: do NOT overwrite. If outputs exist, add __rNNN suffix.
    """
    p = Path(csv_path)
    base = p.with_suffix("")  # path without .csv
    base_str = str(base)

    if overwrite:
        return base_str

    # If any expected outputs exist, bump run id
    expected_suffixes = [
        "__phase_set_posterior.csv",
        "__phase_marginals.csv",
        "__k_distribution.csv",
        "__diagnostics.csv",
        "__phase_cooccurrence.csv",
        "__plot_groups.png",
        "__plot_marginals.png",
        "__plot_pk.png",
        "__tau_sensitivity.csv",
    ]

    def any_exists(prefix: str) -> bool:
        for suf in expected_suffixes:
            if Path(prefix + suf).exists():
                return True
        return False

    if not any_exists(base_str):
        return base_str

    for r in range(1, 1000):
        pref = f"{base_str}__r{r:03d}"
        if not any_exists(pref):
            return pref

    # last resort
    return f"{base_str}__r999"


# ----------------------------- plotting -----------------------------

def plot_barh(labels: List[str], values: List[float], title: str, xlabel: str, out_png: str) -> None:
    plt.figure(figsize=(12, max(4, 0.35 * len(labels) + 1)))
    y = np.arange(len(labels))
    plt.barh(y, values)
    plt.yticks(y, labels)
    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_pk(pk: Dict[int, float], prior_pk: Dict[int, float], title: str, out_png: str) -> None:
    ks = sorted(set(pk.keys()) | set(prior_pk.keys()))
    if not ks:
        return
    post = [pk.get(k, 0.0) for k in ks]
    prior = [prior_pk.get(k, 0.0) for k in ks]

    plt.figure(figsize=(8, 4.5))
    x = np.arange(len(ks))
    width = 0.42
    same = np.allclose(np.asarray(prior), np.asarray(post), rtol=1e-6, atol=1e-12)

    plt.figure(figsize=(8, 4.5))
    x = np.arange(len(ks))
    if same:
        plt.bar(x, post, 0.6, label="P(k) (data-informed)")
    else:
        width = 0.42
        plt.bar(x - width / 2, prior, width, label="prior P(k)")
        plt.bar(x + width / 2, post, width, label="posterior P(k)")

    plt.xticks(x, ks)
    plt.xlabel("k = number of phases in set")
    plt.ylabel("probability")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


# ----------------------------- validation (optional) -----------------------------

def read_synth_key(key_path: str) -> Dict[str, FrozenSet[str]]:
    """
    Attempts to interpret a synth key CSV. We support common layouts:
    A) columns: sample, phase1, phase2, phase3, ...
    B) columns: file, phases   (phases is comma-separated)
    C) first column is sample id, remaining columns are phases

    Returns mapping: sample_id -> frozenset(unique_phases)
    """
    df = pd.read_csv(key_path)
    if df.empty:
        return {}

    cols = list(df.columns)
    lower_cols = [c.strip().lower() for c in cols]

    # Identify sample id column
    sample_col = None
    for cand in ["sample", "id", "name", "file", "csv", "dataset"]:
        if cand in lower_cols:
            sample_col = cols[lower_cols.index(cand)]
            break
    if sample_col is None:
        sample_col = cols[0]

    # Identify phases columns
    phases_cols: List[str] = []
    if any(c in lower_cols for c in ["phases", "truth", "gt", "groundtruth"]):
        phases_cols = [cols[lower_cols.index(c)] for c in lower_cols if c in ["phases", "truth", "gt", "groundtruth"]]
        phases_cols = phases_cols[:1]  # take one
    else:
        phases_cols = [c for c in cols if c != sample_col]

    out: Dict[str, FrozenSet[str]] = {}
    for _, row in df.iterrows():
        sid = str(row.get(sample_col, "")).strip()
        if not sid:
            continue
        phases: List[str] = []
        if len(phases_cols) == 1 and phases_cols[0].strip().lower() in ["phases", "truth", "gt", "groundtruth"]:
            raw = row.get(phases_cols[0], "")
            if pd.isna(raw):
                raw = ""
            parts = re.split(r"[,\s;|]+", str(raw).strip())
            for p in parts:
                p2 = normalize_phase(p)
                if p2:
                    phases.append(p2)
        else:
            for c in phases_cols:
                v = row.get(c, "")
                if pd.isna(v):
                    continue
                # allow comma-separated within a cell
                parts = re.split(r"[,\s;|]+", str(v).strip())
                for p in parts:
                    p2 = normalize_phase(p)
                    if p2:
                        phases.append(p2)

        out[sid] = frozenset(sorted(set(phases)))
    return out


def match_key_for_csv(csv_path: str, key_map: Dict[str, FrozenSet[str]]) -> Optional[FrozenSet[str]]:
    """
    Try to match a CSV to key rows.
    Strategy:
      - exact basename (without extension)
      - contains 'synN' pattern
      - substring match
    """
    name = Path(csv_path).stem
    if name in key_map:
        return key_map[name]

    m = re.search(r"(syn\d+)", name.lower())
    if m:
        syn = m.group(1)
        for k in key_map.keys():
            if syn == k.lower():
                return key_map[k]
            if syn in k.lower():
                return key_map[k]

    # substring fallback
    name_l = name.lower()
    for k in key_map.keys():
        kl = k.lower()
        if kl in name_l or name_l in kl:
            return key_map[k]
    return None


def validation_metrics(
    truth: FrozenSet[str],
    P_S: Dict[FrozenSet[str], float],
    marg: Dict[str, float],
    pk: Dict[int, float],
) -> Dict[str, Any]:
    if not truth:
        return {}

    # top set
    topS = None
    topP = -1.0
    for S, p in P_S.items():
        if p > topP:
            topP = p
            topS = S

    p_truth_set = float(P_S.get(truth, 0.0))
    # mass on any superset of truth (useful when truth is "core phases")
    p_superset = 0.0
    for S, p in P_S.items():
        if truth.issubset(S):
            p_superset += float(p)

    # marginals on truth phases
    truth_margs = [float(marg.get(ph, 0.0)) for ph in truth]
    avg_truth_marg = float(np.mean(truth_margs)) if truth_margs else 0.0
    min_truth_marg = float(np.min(truth_margs)) if truth_margs else 0.0

    # false positive mass (sum of marginals for phases not in truth) — not a prob, but a diagnostic
    fp_mass = 0.0
    for ph, v in marg.items():
        if ph not in truth:
            fp_mass += float(v)

    # k stats
    true_k = len(truth)
    exp_k = 0.0
    for k, v in pk.items():
        exp_k += float(k) * float(v)

    # set overlap
    jacc = 0.0
    if topS is not None:
        inter = len(set(topS) & set(truth))
        union = len(set(topS) | set(truth))
        jacc = float(inter / union) if union else 0.0

    return {
        "truth_set": format_set(truth),
        "truth_k": int(true_k),
        "P(truth_set)": float(p_truth_set),
        "P(any_superset_of_truth)": float(p_superset),
        "top_set": format_set(topS) if topS else "",
        "P(top_set)": float(topP),
        "top_set_jaccard_vs_truth": float(jacc),
        "avg_marginal_on_truth_phases": float(avg_truth_marg),
        "min_marginal_on_truth_phases": float(min_truth_marg),
        "false_positive_marginal_mass": float(fp_mass),
        "E[k]_posterior": float(exp_k),
    }


# ----------------------------- core runner -----------------------------

def evaluate_one_csv(csv_path: str, cfg: Config) -> Dict[str, Any]:
    csv_path = str(Path(csv_path))
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Empty CSV: {csv_path}")

    # columns
    if cfg.col_sel not in df.columns:
        # small auto-detect convenience
        for cand in ["sel_after_json", "sel_json", "sel_after", "sel"]:
            if cand in df.columns:
                cfg.col_sel = cand
                break

    if cfg.col_score not in df.columns:
        for cand in ["score_after", "total_score_after", "total_score", "score"]:
            if cand in df.columns:
                cfg.col_score = cand
                break

    if cfg.col_pen not in df.columns:
        for cand in ["pen_phases", "pen_phase", "phase_penalty", "penalty_phases"]:
            if cand in df.columns:
                cfg.col_pen = cand
                break

    phase_sets = get_phase_sets(df, cfg.col_sel)

    score_raw = pd.to_numeric(df[cfg.col_score], errors="coerce").to_numpy(dtype=float)
    pen_raw = pd.to_numeric(df[cfg.col_pen], errors="coerce").to_numpy(dtype=float)

    evidence = score_raw - pen_raw
    weights, e_min = make_row_weights(evidence, cfg.tau)

    # delta gating (optional): keep only near-best evidence rows
    mask = np.isfinite(evidence)
    if cfg.delta is not None:
        mask &= (evidence - e_min) <= float(cfg.delta)

    # drop empty sets
    mask2 = np.array([bool(S) for S in phase_sets], dtype=bool)
    mask &= mask2

    idx = np.where(mask)[0]
    if idx.size == 0:
        raise ValueError("After filtering (and empty-set removal), no rows remain.")

    df2 = df.iloc[idx].reset_index(drop=True)
    sets2 = [phase_sets[i] for i in idx]
    w2 = weights[idx]
    e2 = evidence[idx]
    s2 = score_raw[idx]
    p2 = pen_raw[idx]

    # cap k (optional): enforce physical plausibility
    if cfg.kmax is not None:
        kmax = int(cfg.kmax)
        keep = [i for i, S in enumerate(sets2) if len(S) <= kmax]
        if not keep:
            raise ValueError(f"kmax={kmax} removed all sets; increase kmax.")
        df2 = df2.iloc[keep].reset_index(drop=True)
        sets2 = [sets2[i] for i in keep]
        w2 = w2[keep]
        e2 = e2[keep]
        s2 = s2[keep]
        p2 = p2[keep]

    # aggregate to sets
    stats = aggregate_by_set(sets2, w2, e2, s2, p2)

    # Estimate K for the prior:
    # Use max k observed after filters, then apply cfg.kmax (if provided).
    K_obs = max((d["k"] for d in stats.values()), default=0)
    K = int(K_obs)
    if cfg.kmax is not None:
        K = int(min(K, int(cfg.kmax)))

    if cfg.prior == "data":
        prior_k = compute_data_informed_pk_from_stats(stats, cfg.kmax)
    else:
        prior_k = compute_prior_k(K, cfg.prior, cfg.lam, cfg.kmax)

    update_k = (cfg.prior != "data")  # data-informed P(k) should not be updated again
    P_S, Pk_post, Pk_prior_used = compute_set_posterior(stats, prior_k, update_k_with_data=update_k)
    marg = compute_phase_marginals(P_S)
    cooc = compute_phase_cooccurrence(P_S)

    # Make outputs dataframes
    rows_sets = []
    for S, pS in P_S.items():
        d = stats.get(S, {})
        rows_sets.append({
            "phase_set": format_set(S),
            "k": int(len(S)),
            "P_S": float(pS),
            "W_mean": float(d.get("W_mean", np.nan)),
            "n_rows_in_set": int(d.get("count", 0)),
            "best_evidence": float(d.get("best_e", np.nan)),
            "best_score_after": float(d.get("best_score", np.nan)),
            "best_pen_phases": float(d.get("best_pen", np.nan)),
        })
    df_sets = pd.DataFrame(rows_sets).sort_values(["P_S", "k"], ascending=[False, True]).reset_index(drop=True)

    rows_m = [{"phase": ph, "P_present": float(v)} for ph, v in marg.items()]
    df_marg = pd.DataFrame(rows_m).sort_values("P_present", ascending=False).reset_index(drop=True)

    ks_all = sorted(set(Pk_post.keys()) | set(Pk_prior_used.keys()))
    rows_k = []
    for k in ks_all:
        rows_k.append({
            "k": int(k),
            "P_k_posterior": float(Pk_post.get(k, 0.0)),
            "P_k_prior_used": float(Pk_prior_used.get(k, 0.0)),
            "n_sets_k": int(sum(1 for S in P_S.keys() if len(S) == k)),
        })
    df_k = pd.DataFrame(rows_k).sort_values("k").reset_index(drop=True)

    # co-occurrence
    phases_sorted = sorted(marg.keys())
    rows_co = []
    for (a, b), v in cooc.items():
        rows_co.append({"phase_a": a, "phase_b": b, "P_cooccur": float(v)})
    df_co = pd.DataFrame(rows_co).sort_values("P_cooccur", ascending=False).reset_index(drop=True)

    # diagnostics
    pvals = df_sets["P_S"].to_numpy(dtype=float) if not df_sets.empty else np.array([], float)
    top_mass = float(np.sum(np.sort(pvals)[-min(cfg.top_sets, len(pvals)):])) if pvals.size else 0.0
    ent = entropy_from_probs(pvals)
    eff = effective_number(pvals)
    exp_k = float(sum(float(k) * float(v) for k, v in Pk_post.items()))

    diag = {
        "csv": csv_path,
        "n_rows_total": int(len(df)),
        "n_rows_used": int(len(df2)),
        "n_unique_sets": int(len(P_S)),
        "tau": float(cfg.tau),
        "prior": str(cfg.prior),
        "lam": float(cfg.lam),
        "delta": "" if cfg.delta is None else float(cfg.delta),
        "kmax": "" if cfg.kmax is None else int(cfg.kmax),
        "evidence_min": float(e_min),
        "E_k_posterior": float(exp_k),
        "entropy_sets_nats": float(ent),
        "effective_n_sets": float(eff),
        "topN_set_mass": float(top_mass),
    }
    df_diag = pd.DataFrame([diag])

    return {
        "df_sets": df_sets,
        "df_marg": df_marg,
        "df_k": df_k,
        "df_diag": df_diag,
        "df_co": df_co,
        "P_S": P_S,
        "marg": marg,
        "Pk_post": Pk_post,
        "Pk_prior_used": Pk_prior_used,
        "evidence_min": e_min,
        "K_used": K,
        "used_cols": {"col_sel": cfg.col_sel, "col_score": cfg.col_score, "col_pen": cfg.col_pen},
    }


def write_outputs(csv_path: str, cfg: Config, result: Dict[str, Any]) -> Dict[str, str]:
    prefix = choose_output_prefix(csv_path, overwrite=cfg.overwrite)
    out = {"prefix": prefix}

    # CSVs
    f_sets = prefix + "__phase_set_posterior.csv"
    f_marg = prefix + "__phase_marginals.csv"
    f_k = prefix + "__k_distribution.csv"
    f_diag = prefix + "__diagnostics.csv"
    f_co = prefix + "__phase_cooccurrence.csv"

    result["df_sets"].to_csv(f_sets, index=False)
    result["df_marg"].to_csv(f_marg, index=False)
    result["df_k"].to_csv(f_k, index=False)
    result["df_diag"].to_csv(f_diag, index=False)
    result["df_co"].to_csv(f_co, index=False)

    out["phase_set_posterior"] = f_sets
    out["phase_marginals"] = f_marg
    out["k_distribution"] = f_k
    out["diagnostics"] = f_diag
    out["phase_cooccurrence"] = f_co

    # Plots
    df_sets = result["df_sets"]
    df_marg = result["df_marg"]
    df_k = result["df_k"]

    top_sets = df_sets.head(cfg.top_sets)
    labels_sets = top_sets["phase_set"].tolist()
    values_sets = top_sets["P_S"].tolist()
    f_pg = prefix + "__plot_groups.png"
    plot_barh(
        labels_sets,
        values_sets,
        title=f"Top phase-sets P(S) (tau={cfg.tau}, prior={cfg.prior})",
        xlabel="P_S (sums to 1 over sets)",
        out_png=f_pg,
    )
    out["plot_groups"] = f_pg

    top_ph = df_marg.head(cfg.top_phases)
    labels_ph = top_ph["phase"].tolist()
    values_ph = top_ph["P_present"].tolist()
    f_pm = prefix + "__plot_marginals.png"
    plot_barh(
        labels_ph,
        values_ph,
        title=f"Phase marginals P(phase present) (tau={cfg.tau})",
        xlabel="P_present (does NOT sum to 1)",
        out_png=f_pm,
    )
    out["plot_marginals"] = f_pm

    if cfg.plot_pk:
        f_pk = prefix + "__plot_pk.png"
        pk_post = {int(r["k"]): float(r["P_k_posterior"]) for _, r in df_k.iterrows()}
        pk_prior = {int(r["k"]): float(r["P_k_prior_used"]) for _, r in df_k.iterrows()}
        plot_pk(pk_post, pk_prior, title=f"P(k) induced by P(S) (tau={cfg.tau}, prior={cfg.prior})", out_png=f_pk)
        out["plot_pk"] = f_pk

    return out


# ----------------------------- tau sensitivity (optional) -----------------------------

def _normalize_prob_vec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    v = np.where(np.isfinite(v) & (v > 0), v, 0.0)
    s = float(np.sum(v))
    if s <= 0 or not np.isfinite(s):
        return np.zeros_like(v)
    return v / s


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """
    Jensen–Shannon divergence in nats. 0 = identical.
    Safe for zeros.
    """
    p = _normalize_prob_vec(p)
    q = _normalize_prob_vec(q)
    m = 0.5 * (p + q)
    p2 = np.clip(p, eps, 1.0)
    q2 = np.clip(q, eps, 1.0)
    m2 = np.clip(m, eps, 1.0)
    kl_pm = float(np.sum(p2 * np.log(p2 / m2)))
    kl_qm = float(np.sum(q2 * np.log(q2 / m2)))
    return 0.5 * (kl_pm + kl_qm)


def run_tau_grid(
    csv_path: str,
    cfg: Config,
    taus: List[float],
    top_phases_trace: int = 10,
    ref_tau: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Returns:
      df_summary: one row per tau (top-set, E[k], dominance, stability metrics)
      df_marg_long: long format (tau, phase, P_present)
      phases_trace: phases chosen for plotting across tau
    """
    taus = [float(t) for t in taus if np.isfinite(float(t)) and float(t) > 0]
    taus = sorted(list(dict.fromkeys(taus)))
    if not taus:
        raise ValueError("tau_grid is empty or invalid.")

    # pick reference tau for stability comparisons
    if ref_tau is None:
        ref_tau = float(taus[0])
    else:
        ref_tau = float(ref_tau)

    summary_rows: List[Dict[str, Any]] = []
    marg_rows: List[Dict[str, Any]] = []

    # collect all phases seen across sweep (for stable vector comparisons)
    all_phases: List[str] = []

    # store ref marginals vector once computed
    ref_marg_map: Optional[Dict[str, float]] = None
    ref_phase_list: Optional[List[str]] = None

    # First pass: evaluate all taus, store marginals long, union phases
    cache: Dict[float, Dict[str, Any]] = {}
    for t in taus:
        cfg2 = Config(**{**cfg.__dict__})
        cfg2.tau = float(t)
        res = evaluate_one_csv(csv_path, cfg2)
        cache[t] = res

        df_sets = res["df_sets"]
        df_marg = res["df_marg"]
        df_diag = res["df_diag"]

        # long marginals
        for _, r in df_marg.iterrows():
            ph = str(r["phase"])
            pv = float(r["P_present"])
            marg_rows.append({"tau": float(t), "phase": ph, "P_present": pv})
            all_phases.append(ph)

        # base summary fields
        top_set = str(df_sets.iloc[0]["phase_set"]) if not df_sets.empty else ""
        p_top_set = float(df_sets.iloc[0]["P_S"]) if not df_sets.empty else 0.0

        # dominance & concentration
        pvals = df_sets["P_S"].to_numpy(dtype=float) if not df_sets.empty else np.array([], float)
        p_sorted = np.sort(pvals)[::-1] if pvals.size else np.array([], float)
        top5_mass = float(np.sum(p_sorted[: min(5, len(p_sorted))])) if p_sorted.size else 0.0

        # E[k] and mode k
        df_k = res["df_k"]
        mode_k = ""
        p_mode_k = 0.0
        if not df_k.empty:
            j = int(df_k["P_k_posterior"].to_numpy(dtype=float).argmax())
            mode_k = int(df_k.iloc[j]["k"])
            p_mode_k = float(df_k.iloc[j]["P_k_posterior"])

        summary_rows.append({
            "csv": str(Path(csv_path).name),
            "tau": float(t),
            "top_set": top_set,
            "P_top_set": float(p_top_set),
            "E_k_posterior": float(df_diag.iloc[0]["E_k_posterior"]),
            "mode_k": mode_k,
            "P_mode_k": float(p_mode_k),
            "n_unique_sets": int(res["df_diag"].iloc[0]["n_unique_sets"]),
            "entropy_sets_nats": float(df_diag.iloc[0]["entropy_sets_nats"]),
            "effective_n_sets": float(df_diag.iloc[0]["effective_n_sets"]),
            "top5_set_mass": float(top5_mass),
        })

    df_summary = pd.DataFrame(summary_rows).sort_values("tau").reset_index(drop=True)
    df_marg_long = pd.DataFrame(marg_rows)

    # Choose phases to trace (top phases at reference tau)
    # (If reference tau wasn't evaluated exactly, use nearest)
    t_ref = min(taus, key=lambda x: abs(x - ref_tau))
    df_ref_m = df_marg_long[df_marg_long["tau"] == t_ref].copy()
    df_ref_m = df_ref_m.sort_values("P_present", ascending=False).reset_index(drop=True)
    phases_trace = df_ref_m.head(top_phases_trace)["phase"].astype(str).tolist()

    # Build union phase list for stability metrics
    phase_union = sorted(list(set(all_phases)))
    if not phase_union:
        phase_union = phases_trace[:]

    def marg_map_for_tau(t: float) -> Dict[str, float]:
        sub = df_marg_long[df_marg_long["tau"] == t]
        return {str(r["phase"]): float(r["P_present"]) for _, r in sub.iterrows()}

    # reference marginal vector
    ref_marg_map = marg_map_for_tau(t_ref)
    ref_vec = np.array([ref_marg_map.get(ph, 0.0) for ph in phase_union], dtype=float)
    ref_vec = _normalize_prob_vec(ref_vec)

    # Add stability columns to summary: L1 + JSD against reference tau
    l1_list: List[float] = []
    jsd_list: List[float] = []
    for t in df_summary["tau"].to_numpy(dtype=float):
        m = marg_map_for_tau(float(t))
        v = np.array([m.get(ph, 0.0) for ph in phase_union], dtype=float)
        v = _normalize_prob_vec(v)

        l1 = float(np.sum(np.abs(v - ref_vec)))
        jsd = float(js_divergence(v, ref_vec))

        l1_list.append(l1)
        jsd_list.append(jsd)

    df_summary["ref_tau"] = float(t_ref)
    df_summary["L1_marg_vs_ref"] = l1_list
    df_summary["JSD_marg_vs_ref_nats"] = jsd_list
    df_summary["n_phases_union_for_stability"] = int(len(phase_union))

    return df_summary, df_marg_long, phases_trace

def write_tau_sweep_outputs(prefix: str, df_summary: pd.DataFrame, df_marg_long: pd.DataFrame, phases_trace: List[str]) -> Dict[str, str]:
    """
    Writes:
      - __tau_sensitivity_summary.csv
      - __tau_sensitivity_marginals_long.csv
      - __plot_tau_topset.png
      - __plot_tau_Ek.png
      - __plot_tau_marginals_trace.png
      - __plot_tau_stability_divergence.png
    """
    out: Dict[str, str] = {}

    f_sum = prefix + "__tau_sensitivity_summary.csv"
    f_marg = prefix + "__tau_sensitivity_marginals_long.csv"
    df_summary.to_csv(f_sum, index=False)
    df_marg_long.to_csv(f_marg, index=False)
    out["tau_summary"] = f_sum
    out["tau_marginals_long"] = f_marg

    # Plot 1: P(top set) vs tau
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(df_summary["tau"], df_summary["P_top_set"], marker="o")
    plt.xlabel("tau")
    plt.ylabel("P(top set)")
    plt.title("Tau sweep: P(top phase-set) vs tau")
    plt.tight_layout()
    f1 = prefix + "__plot_tau_topset.png"
    plt.savefig(f1, dpi=200)
    plt.close()
    out["plot_tau_topset"] = f1

    # Plot 2: E[k] vs tau
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(df_summary["tau"], df_summary["E_k_posterior"], marker="o")
    plt.xlabel("tau")
    plt.ylabel("E[k] (posterior)")
    plt.title("Tau sweep: expected number of phases vs tau")
    plt.tight_layout()
    f2 = prefix + "__plot_tau_Ek.png"
    plt.savefig(f2, dpi=200)
    plt.close()
    out["plot_tau_Ek"] = f2

    # Plot 3: traced phase marginals vs tau (top phases at ref tau)
    if phases_trace:
        plt.figure(figsize=(8.5, 5.2))
        for ph in phases_trace:
            sub = df_marg_long[df_marg_long["phase"] == ph].sort_values("tau")
            if sub.empty:
                continue
            plt.plot(sub["tau"], sub["P_present"], marker="o", label=ph)
        plt.xlabel("tau")
        plt.ylabel("P(phase present)")
        plt.title("Tau sweep: phase marginals (trace)")
        plt.legend(loc="best", fontsize=9)
        plt.tight_layout()
        f3 = prefix + "__plot_tau_marginals_trace.png"
        plt.savefig(f3, dpi=200)
        plt.close()
        out["plot_tau_marginals_trace"] = f3

    # Plot 4: stability divergence vs tau
    plt.figure(figsize=(7.8, 4.8))
    plt.plot(df_summary["tau"], df_summary["JSD_marg_vs_ref_nats"], marker="o", label="JSD vs ref")
    plt.plot(df_summary["tau"], df_summary["L1_marg_vs_ref"], marker="o", label="L1 vs ref")
    plt.xlabel("tau")
    plt.ylabel("divergence")
    plt.title(f"Tau sweep stability vs ref tau={float(df_summary['ref_tau'].iloc[0])}")
    plt.legend(loc="best")
    plt.tight_layout()
    f4 = prefix + "__plot_tau_stability_divergence.png"
    plt.savefig(f4, dpi=200)
    plt.close()
    out["plot_tau_stability_divergence"] = f4

    return out

# ----------------------------- CLI -----------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluate Stage-3 CSVs into phase-set posterior + marginals.")
    ap.add_argument(
        "--csv",
        nargs="*",
        default=None,
        help="One or more CSVs (supports glob like *syn*.csv). If omitted, auto-finds *stage3*.csv in CWD.",
    )
    ap.add_argument("--tau", type=float, default=5.0, help="Temperature for soft weights (smaller=sharper).")
    ap.add_argument("--prior", choices=["data", "uniform", "geometric"], default="data",
                    help="P(k) mode: data (recommended) | uniform | geometric.")
    ap.add_argument(
        "--no_tau_sweep",
        action="store_true",
        help="Disable automatic tau sweep (default: tau sweep runs on every Run).",
    )
    ap.add_argument("--lam", type=float, default=0.8, help="Geometric prior strength (only for prior=geometric).")
    ap.add_argument("--delta", type=float, default=None, help="Keep only rows with (evidence - min_evidence) <= delta.")
    ap.add_argument("--kmax", type=int, default=None, help="Hard cap on k=|S| (physical limit).")
    ap.add_argument("--top_sets", type=int, default=15, help="How many phase-sets to show in the groups plot.")
    ap.add_argument("--top_phases", type=int, default=30, help="How many phases to show in the marginals plot.")
    ap.add_argument(
        "--tau_sweep",
        action="store_true",
        help="Run a default tau sweep (2,3,5,8,12) and write tau stability outputs.",
    )
    ap.add_argument("--col_sel", type=str, default="sel_after_json", help="Column holding selection JSON (after).")
    ap.add_argument("--col_score", type=str, default="score_after", help="Column holding total score (after).")
    ap.add_argument("--col_pen", type=str, default="pen_phases", help="Column holding phase-count penalty.")

    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting outputs (default: no overwrite).")
    ap.add_argument("--no_plot_pk", action="store_true", help="Disable P(k) plot (still writes CSV).")

    ap.add_argument(
        "--tau_grid",
        type=str,
        default=None,
        help="Comma-separated taus for a stability sweep, e.g. 2,3,5,8,12 (writes __tau_sensitivity.csv).",
    )

    ap.add_argument(
        "--key",
        type=str,
        default=None,
        help="Optional synth cheat-sheet CSV for validation (writes validation_summary__ALL.csv).",
    )
    ap.add_argument(
        "--validation_out",
        type=str,
        default=None,
        help="Optional path for validation_summary__ALL.csv (default: CWD).",
    )
    return ap


def main() -> None:
    ap = build_argparser()
    args = ap.parse_args()

    csvs = expand_csv_inputs(args.csv)
    if not csvs:
        eprint("[ERROR] No CSVs found. Provide --csv or put *stage3*.csv in this folder.")
        sys.exit(2)

    cfg = Config(
        tau=float(args.tau),
        prior=str(args.prior),
        lam=float(args.lam),
        delta=None if args.delta is None else float(args.delta),
        kmax=None if args.kmax is None else int(args.kmax),
        top_sets=int(args.top_sets),
        top_phases=int(args.top_phases),
        col_sel=str(args.col_sel),
        col_score=str(args.col_score),
        col_pen=str(args.col_pen),
        overwrite=bool(args.overwrite),
        plot_pk=not bool(args.no_plot_pk),
        key_path=str(args.key) if args.key else None,
        validation_out=str(args.validation_out) if args.validation_out else None,
    )

    # Tau sweep behavior:
    # - DEFAULT: runs automatically on every Run (no args needed)
    # - --no_tau_sweep disables
    # - --tau_grid overrides the default grid
    if getattr(args, "no_tau_sweep", False):
        cfg.tau_grid = None
    elif args.tau_grid:
        try:
            cfg.tau_grid = [float(x.strip()) for x in args.tau_grid.split(",") if x.strip()]
        except Exception:
            cfg.tau_grid = list(DEFAULT_TAU_GRID)
    else:
        # default ON
        cfg.tau_grid = list(DEFAULT_TAU_GRID)

    eprint(f"[INFO] Found {len(csvs)} CSV(s).")
    for p in csvs:
        eprint(f"  - {p}")

    # optional validation setup
    key_map = {}
    if cfg.key_path:
        try:
            key_map = read_synth_key(cfg.key_path)
            eprint(f"[INFO] Loaded synth key: {cfg.key_path} (n={len(key_map)})")
        except Exception as ex:
            eprint(f"[WARN] Failed to read key '{cfg.key_path}': {type(ex).__name__}: {ex}")
            key_map = {}

    validation_rows = []

    for path in csvs:
        eprint(f"\n[RUN] Evaluating: {Path(path).name}")
        try:
            res = evaluate_one_csv(path, cfg)
            outs = write_outputs(path, cfg, res)

            eprint(f"[OK] Wrote outputs next to CSV (no overwrite={not cfg.overwrite}).")
            eprint(f"     - {Path(outs['phase_set_posterior']).name}")
            eprint(f"     - {Path(outs['phase_marginals']).name}")
            eprint(f"     - {Path(outs['k_distribution']).name}")
            eprint(f"     - {Path(outs['diagnostics']).name}")
            eprint(f"     - {Path(outs['phase_cooccurrence']).name}")
            eprint(f"     - {Path(outs['plot_groups']).name}")
            eprint(f"     - {Path(outs['plot_marginals']).name}")
            if cfg.plot_pk and "plot_pk" in outs:
                eprint(f"     - {Path(outs['plot_pk']).name}")

            # tau stability sweep
            if cfg.tau_grid:
                df_tau_sum, df_tau_marg_long, phases_trace = run_tau_grid(path, cfg, cfg.tau_grid, top_phases_trace=10)

                # IMPORTANT: use the SAME prefix as the main outputs (no new __r### surprise)
                prefix = outs.get("prefix", choose_output_prefix(path, overwrite=cfg.overwrite))

                tau_outs = write_tau_sweep_outputs(prefix, df_tau_sum, df_tau_marg_long, phases_trace)

                eprint(f"     - {Path(tau_outs['tau_summary']).name} (tau sweep summary)")
                eprint(f"     - {Path(tau_outs['tau_marginals_long']).name} (tau sweep marginals)")
                eprint(f"     - {Path(tau_outs['plot_tau_topset']).name}")
                eprint(f"     - {Path(tau_outs['plot_tau_Ek']).name}")
                if 'plot_tau_marginals_trace' in tau_outs:
                    eprint(f"     - {Path(tau_outs['plot_tau_marginals_trace']).name}")
                eprint(f"     - {Path(tau_outs['plot_tau_stability_divergence']).name}")

            # validation
            if key_map:
                truth = match_key_for_csv(path, key_map)
                if truth:
                    mets = validation_metrics(truth, res["P_S"], res["marg"], res["Pk_post"])
                    mets["csv_file"] = str(Path(path).name)
                    mets["used_cols"] = json.dumps(res["used_cols"], separators=(",", ":"))
                    mets["tau"] = float(cfg.tau)
                    mets["prior"] = str(cfg.prior)
                    mets["lam"] = float(cfg.lam)
                    mets["delta"] = "" if cfg.delta is None else float(cfg.delta)
                    mets["kmax"] = "" if cfg.kmax is None else int(cfg.kmax)
                    validation_rows.append(mets)
                else:
                    eprint("[INFO] No matching key row found for this CSV (validation skipped).")

        except Exception as ex:
            eprint(f"[ERROR] {Path(path).name}: {type(ex).__name__}: {ex}")

    # write validation summary if requested & any results exist
    if validation_rows:
        dfv = pd.DataFrame(validation_rows)
        out_path = cfg.validation_out or "validation_summary__ALL.csv"
        dfv.to_csv(out_path, index=False)
        eprint(f"\n[OK] Wrote validation summary: {out_path}")

    eprint("\n[DONE]")


if __name__ == "__main__":
    main()
