#!/usr/bin/env python3
"""
Stage-3 (Role-wise): per-role exhaustive enumeration + slow monotonic peak dynamics
for the *single global-best* blueprint coming out of Stage-2.

This script is designed to match the rules you set for Stage-3:

Core rules (your constraints)
-----------------------------
1) ONLY these degrees of freedom are allowed to change:
   - amplitude (solved by NNLS each time)
   - peak choice (which bank entries are selected, but ONLY within the active role being enumerated)
   - center (micro_shift, guided toward CIF because base_center is the CIF line)

2) NO cross-role Cartesian enumeration:
   - We never enumerate (role1 × role2 × ...).
   - We enumerate one role at a time and score each trial in the *full* model context
     (all roles present), but only the active role's picked peaks are changed.

3) Slow greedy dynamics (monotonic):
   - A move is accepted ONLY if total_score improves (decreases).
   - Dynamics are small steps: micro-shifts from your MICRO_SHIFT_GRID (or a fallback schedule).
   - Optional "swap" move inside a role: swap micro_shifts between two peaks in the SAME role
     to allow "crossing" / assignment switching.

4) Blueprint geometry is frozen:
   - roles, k_vec, and d0 are taken from the Stage-2 global winner (best total_score row).
   - d0 is frozen during Stage-3. We only adjust micro_shift + amplitudes + peak selection.

Outputs
-------
Writes a new SQLite DB:

    {OUT_PREFIX}_stage3_rolewise.sqlite

Key tables:
- meta: run metadata (winner blueprint, weights, etc.)
- role_scan: every evaluated combo for each (pass_idx, role), with:
    score_before, score_after, accepted, and detailed peak identity (phase/hkl/sid) + refined result JSON.
- best: best global selection after each pass (for resume / audit)
- bestN CSV (optional): {OUT_PREFIX}_stage3_rolewise_best{N}.csv

Usage
-----
Put this file in the same folder as PeakDecon7.py and run:

  python Stage3PD7Addon.py

If you want to be explicit:

  python Stage3PD7Addon.py --out_prefix YOUR_PREFIX

If you omit --out_prefix, the script tries (in order):
  1) PeakDecon7.OUT_PREFIX (or .OUT_PREFIX if present) and checks files exist
  2) autodetect by scanning for "*_stage2_enums.sqlite" in the current directory
     (chooses the newest if multiple)

Important Stage-2 prerequisites
-------------------------------
This script expects Stage-2 produced:
  {OUT_PREFIX}_stage2_enums.sqlite
  {OUT_PREFIX}_blueprints_sorted.csv
and a tiles container (usually referenced in the CSV):
  {OUT_PREFIX}_tiles_all.sqlite  (or tile_path stored in blueprints CSV)

Notes
-----
- This is a separate script. It does not modify Stage-1/1.5/2 code.
- It is intentionally "audit-heavy": every role-combo trial is written to SQLite.
  If your banks are large, the DB can grow quickly.

"""
import os
import argparse
import ast
import glob
import json
import os
import sqlite3
import sys
from itertools import combinations
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import PeakDecon7 as P
import re
import itertools

# --- Stage-3 penalty knobs (default = Stage-2 constants from PeakDecon7) ---
PEN_MUL = 1.0          # multiplies ONLY *_LAMBDA penalties (not thresholds like 41° wall)
PEN_SET = {}           # per-constant overrides, e.g. {"MS_SHIFT_LAMBDA": 3000.0}

def PEN(name: str) -> float:
    """
    Stage-3 penalty constant with optional overrides.

    IMPORTANT:
      - PEN_MUL applies ONLY to *_LAMBDA values
      - thresholds / geometry constants must NOT be scaled
        (e.g. VOX_SIMPLETON_TTH_MAX, EXH_K_LEFT_MIN/MAX, WEAK_PHASE_MIN_FRAC)
    """
    base = float(PEN_SET.get(name, getattr(P, name)))
    if name.endswith("_LAMBDA"):
        return base * float(PEN_MUL)
    return base
PEN_SET["MS_SHIFT_LAMBDA"] = 4000.0
PEN_SET["VOX_FWHM_LAMBDA"] = 50.0
PEN_MUL = 0.5

# =========================
# Small parsing helpers
# =========================

def _parse_list(v) -> List[Any]:
    if isinstance(v, (list, tuple, np.ndarray)):
        return list(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    if isinstance(v, str):
        s = v.strip()
        for parser in (json.loads, ast.literal_eval):
            try:
                obj = parser(s)
                if isinstance(obj, (list, tuple)):
                    return list(obj)
            except Exception:
                pass
        if "|" in s:
            return [p for p in s.split("|") if p]
        return [s] if s else []
    return [v]


def _parse_float(v, default=np.nan) -> float:
    try:
        if v is None:
            return float(default)
        if isinstance(v, str) and v.strip() == "":
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _safe_table_pick(con: sqlite3.Connection, preferred: List[str]) -> str:
    cur = con.cursor()
    tables = [r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()]
    for t in preferred:
        if t in tables:
            return t
    # fallback: first table that looks like an enum table
    for t in tables:
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})").fetchall()]
        if "bp_rank" in cols and ("BIC" in cols or "bic" in cols) and ("penalty" in cols or "pen" in cols):
            return t
    raise RuntimeError(f"Could not find enum table in SQLite. Tables={tables}")


def _guess_out_prefix_from_cwd() -> Optional[str]:
    """
    If the user doesn't provide --out_prefix, try to find a Stage-2 DB in the CWD.
    Chooses the newest "*_stage2_enums.sqlite" if multiple exist.
    """
    cands = sorted(glob.glob("*_stage2_enums.sqlite"))
    if not cands:
        return None
    if len(cands) == 1:
        f = cands[0]
        return f[:-len("_stage2_enums.sqlite")]
    # choose newest by mtime
    newest = max(cands, key=lambda p: os.path.getmtime(p))
    return newest[:-len("_stage2_enums.sqlite")]


def _resolve_out_prefix(arg_out_prefix: str) -> str:
    """
    Resolve OUT_PREFIX robustly (no "must pass --out_prefix" failure).
    Accepts:
      - "" (auto)
      - "prefix"
      - "prefix_stage2_enums.sqlite" (treated as file)
    """
    s = (arg_out_prefix or "").strip()

    # if they passed the DB filename, derive prefix
    if s.lower().endswith("_stage2_enums.sqlite") and os.path.exists(s):
        return s[:-len("_stage2_enums.sqlite")]

    # if they passed a normal prefix and the expected Stage-2 DB exists, use it
    if s:
        if os.path.exists(f"{s}_stage2_enums.sqlite") and os.path.exists(f"{s}_blueprints_sorted.csv"):
            return s

    # try PeakDecon7 OUT_PREFIX / OUT_PREFIX-like globals
    for name in ("OUT_PREFIX", "OUTPREFIX", "OUTPUT_PREFIX"):
        if hasattr(P, name):
            pfx = str(getattr(P, name) or "").strip()
            if pfx and os.path.exists(f"{pfx}_stage2_enums.sqlite") and os.path.exists(f"{pfx}_blueprints_sorted.csv"):
                return pfx

    # last: scan current directory
    auto = _guess_out_prefix_from_cwd()
    if auto and os.path.exists(f"{auto}_stage2_enums.sqlite") and os.path.exists(f"{auto}_blueprints_sorted.csv"):
        return auto

    # nothing worked
    raise RuntimeError(
        "Could not determine OUT_PREFIX.\n"
        "Fix: run with --out_prefix YOUR_PREFIX (the same prefix used for Stage-2 output files),\n"
        "or run this script in the folder that contains '*_stage2_enums.sqlite' + '*_blueprints_sorted.csv'."
    )


# =========================
# Penalty logic (match Stage-2 philosophy; uses PeakDecon7 globals/functions)
# =========================

def penalty_terms_for_sel(sel_rows: List[dict], d0_star: float) -> Tuple[float, dict]:
    """
    Stage-2-consistent penalty (FIXES micro_shift being pinned at 0).

    Returns (penalty_total, terms_dict).
    terms_dict keys mirror Stage-2:
        weak, phase_count, rolesplits, ms, fwhm_over, shrink, instr, barrier, kleft

    IMPORTANT:
      - kleft is a COUNT for logging only (NOT included in penalty_total).
      - micro_shift penalty is amplitude-weighted (wf), like Stage-2.
    """
    empty_terms = {
        "weak": 0.0,
        "phase_count": 0.0,
        "rolesplits": 0.0,
        "ms": 0.0,
        "fwhm_over": 0.0,
        "shrink": 0.0,
        "instr": 0.0,
        "barrier": 0.0,
        "kleft": 0.0,  # COUNT ONLY
    }

    if not sel_rows:
        return 0.0, dict(empty_terms)

    # ignore Al2O3 in penalties
    peaks = [r for r in sel_rows if str(r.get("phase", "")).lower() != "al2o3"]
    if not peaks:
        return 0.0, dict(empty_terms)

    def _coalesce(v, default):
        try:
            return default if v is None else v
        except Exception:
            return default

    # ============================================================
    # STRICT: load *exact* Stage-2 penalty constants from PeakDecon7
    # - NO getattr defaults (defaults silently break penalties)
    # - Cache so we don't do this per-call
    # ============================================================
    C = getattr(penalty_terms_for_sel, "_PEN_CONST_CACHE", None)
    if C is None:
        required = [
            "WEAK_PHASE_MIN_FRAC",
            "WEAK_PHASE_LAMBDA",
            "PHASE_COUNT_LAMBDA",
            "ROLESPLIT_COUNT_LAMBDA",
            "MS_SHIFT_LAMBDA",
            "VOX_FWHM_LAMBDA",
            "WIDTH_SHRINK_LAMBDA",
            "INSTR_PENALTY_LAMBDA",
            "VOX_SIMPLETON_TTH_MAX",
            "BARRIER_LAMBDA",
            "EXH_K_LEFT_MIN",
            "EXH_K_LEFT_MAX",
        ]
        missing = [n for n in required if not hasattr(P, n)]
        if missing:
            raise RuntimeError(
                "[Stage3] Penalty constants missing in imported PeakDecon7.py.\n"
                f"Missing: {missing}\n"
                "This usually means Stage3 imported the WRONG PeakDecon7 module.\n"
                "Fix: ensure Stage3PD7Addon.py and the intended PeakDecon7.py are in the same folder, "
                "and you are running from that folder (so Python imports the correct file)."
            )

        C = {
            "WEAK_PHASE_MIN_FRAC": PEN("WEAK_PHASE_MIN_FRAC"),
            "WEAK_PHASE_LAMBDA": PEN("WEAK_PHASE_LAMBDA"),
            "PHASE_COUNT_LAMBDA": PEN("PHASE_COUNT_LAMBDA"),
            "ROLESPLIT_COUNT_LAMBDA": PEN("ROLESPLIT_COUNT_LAMBDA"),
            "MS_SHIFT_LAMBDA": PEN("MS_SHIFT_LAMBDA"),
            "VOX_FWHM_LAMBDA": PEN("VOX_FWHM_LAMBDA"),
            "WIDTH_SHRINK_LAMBDA": PEN("WIDTH_SHRINK_LAMBDA"),
            "INSTR_PENALTY_LAMBDA": PEN("INSTR_PENALTY_LAMBDA"),
            "VOX_SIMPLETON_TTH_MAX": PEN("VOX_SIMPLETON_TTH_MAX"),
            "BARRIER_LAMBDA": PEN("BARRIER_LAMBDA"),
            "EXH_K_LEFT_MIN": int(PEN("EXH_K_LEFT_MIN")),
            "EXH_K_LEFT_MAX": int(PEN("EXH_K_LEFT_MAX")),
        }
        penalty_terms_for_sel._PEN_CONST_CACHE = C

        # Optional: print once so you can VERIFY these match Stage-2
        if not getattr(penalty_terms_for_sel, "_PEN_CONST_PRINTED", False):
            print("[Stage3] Penalty constants loaded from PeakDecon7:", C)
            penalty_terms_for_sel._PEN_CONST_PRINTED = True

    _EPS = 1e-12
    VoxMax = float(C["VOX_SIMPLETON_TTH_MAX"])
    allowed_by_separator = getattr(P, "allowed_by_separator", None)

    # -------------------------
    # Stage-2 amplitude weights
    # -------------------------
    coef = np.array([_coalesce(r.get("coef", 0.0), 0.0) for r in peaks], float)
    rel  = np.array([_coalesce(r.get("rel", 1.0), 1.0) for r in peaks], float)

    w_raw = coef * rel
    if not np.any(w_raw > 0):
        w_raw = np.clip(rel, 0, None)
    if not np.any(w_raw > 0):
        w_raw = np.ones(len(peaks), float)

    W = float(w_raw.sum()) or 1.0
    w_frac = w_raw / W

    # -------------------------
    # k_left + barrier gating
    # -------------------------
    k_left = 0
    pen_barrier = 0.0
    BARRIER_LAMBDA = float(C["BARRIER_LAMBDA"])

    for r in peaks:
        try:
            center_obs = float(r["center"])
        except Exception:
            raise RuntimeError(f"[Stage3 strict] Missing/non-finite 'center' for barrier/k_left in row: {r}")
        if not np.isfinite(center_obs):
            raise RuntimeError(f"[Stage3 strict] Non-finite 'center' for barrier/k_left in row: {r}")

        if center_obs < VoxMax - _EPS:
            k_left += 1

        ph = str(r.get("phase", "")).lower()
        if allowed_by_separator is not None:
            try:
                ok = bool(allowed_by_separator(ph, center_obs))
            except Exception:
                ok = True
        else:
            ok = True

        # 41° hard wall OR separator illegal => barrier penalty
        if (not ok) or (center_obs >= VoxMax - _EPS):
            pen_barrier += BARRIER_LAMBDA

    kmin = int(C["EXH_K_LEFT_MIN"])
    kmax = int(C["EXH_K_LEFT_MAX"])
    if (k_left < kmin) or (k_left > kmax):
        pen_barrier += BARRIER_LAMBDA

    # -------------------------
    # Per-peak penalties
    # -------------------------
    pen_ms = 0.0
    pen_over = 0.0
    pen_shrink = 0.0
    pen_instr = 0.0

    many_peaks = (len(peaks) >= 2)

    MS_SHIFT_LAMBDA = float(C["MS_SHIFT_LAMBDA"])
    VOX_FWHM_LAMBDA = float(C["VOX_FWHM_LAMBDA"])
    WIDTH_SHRINK_LAMBDA = float(C["WIDTH_SHRINK_LAMBDA"])
    INSTR_PENALTY_LAMBDA = float(C["INSTR_PENALTY_LAMBDA"])

    # ------------------------------------------------------------
    # Stage-2 ms_pen contract (STRICT + least-walk, NO fallbacks)
    #   - fitted center MUST be pk["center"] (final fitted peak center)
    #   - CIF center MUST be pk["base_center"] + d0_star
    #   - least-walk pairing (sort+pair) to prevent swapping
    # ------------------------------------------------------------
    fit_centers = []
    cif_centers = []
    fit_weights = []
    for rr, wf0 in zip(peaks, w_frac):
        try:
            base0 = float(rr["base_center"])
        except Exception:
            raise RuntimeError(f"[Stage3 ms_pen] Missing/non-finite base_center (CIF) in row: {rr}")
        try:
            ctr0 = float(rr["center"])
        except Exception:
            ctr0 = np.nan
        if (not np.isfinite(base0)) or (not np.isfinite(ctr0)):
            raise RuntimeError(f"[Stage3 ms_pen] Missing/non-finite center/base_center in row: {rr}")
        fit_centers.append(float(ctr0))
        cif_centers.append(float(base0) + float(d0_star))
        fit_weights.append(float(wf0))

    if len(fit_centers) > 0:
        f_order = np.argsort(np.asarray(fit_centers, float))
        c_order = np.argsort(np.asarray(cif_centers, float))
        pen_ms = 0.0
        for k in range(len(fit_centers)):
            fi = int(f_order[k])
            ci = int(c_order[k])
            pen_ms += float(MS_SHIFT_LAMBDA) * float(fit_weights[fi]) * abs(float(fit_centers[fi]) - float(cif_centers[ci]))
    else:
        pen_ms = 0.0

    for r, wf in zip(peaks, w_frac):
        try:
            c_obs = float(r["center"])
        except Exception:
            raise RuntimeError(f"[Stage3 strict] Missing/non-finite 'center' for width penalties in row: {r}")
        if not np.isfinite(c_obs):
            raise RuntimeError(f"[Stage3 strict] Non-finite 'center' for width penalties in row: {r}")

        # fwhm penalties (Stage-2 form: compare (sigma+gamma) to reference widths_at_tth)
        sig = float(_coalesce(r.get("sigma", 0.0), 0.0))
        gam = float(_coalesce(r.get("gamma", 0.0), 0.0))
        fwhm = sig + gam

        sg0, gm0 = P.widths_at_tth(c_obs)
        f_ref = float(sg0) + float(gm0)
        if f_ref <= 0:
            f_ref = 1e-9

        pen_over += VOX_FWHM_LAMBDA * float(wf) * max(0.0, (fwhm - f_ref) / f_ref)
        pen_shrink += WIDTH_SHRINK_LAMBDA * float(wf) * max(0.0, (f_ref - fwhm) / f_ref)

        # instrument deviation (only when multi-peak)
        if many_peaks:
            sg41, gm41 = P.widths_at_tth(41.0 + float(d0_star))
            s_sig = float(sig / max(float(sg41), 1e-9))
            s_gam = float(gam / max(float(gm41), 1e-9))
            dev = 0.5 * ((s_sig - 1.0) ** 2 + (s_gam - 1.0) ** 2)
            pen_instr += INSTR_PENALTY_LAMBDA * float(wf) * float(dev)

    # -------------------------
    # Phase-count + weak-phase
    # -------------------------
    phases_present: Dict[str, int] = {}
    for r in peaks:
        ph = str(r.get("phase", "")).lower().strip()
        if ph:
            phases_present[ph] = phases_present.get(ph, 0) + 1

    n_present = len(phases_present)
    PHASE_COUNT_LAMBDA = float(C["PHASE_COUNT_LAMBDA"])
    pen_phase = PHASE_COUNT_LAMBDA * float(n_present)

    phase_w: Dict[str, float] = {}
    for r, wf in zip(peaks, w_frac):
        ph = str(r.get("phase", "")).lower()
        phase_w[ph] = phase_w.get(ph, 0.0) + float(wf)

    WEAK_PHASE_LAMBDA = float(C["WEAK_PHASE_LAMBDA"])
    WEAK_PHASE_MIN_FRAC = float(C["WEAK_PHASE_MIN_FRAC"])
    pen_weak = sum(
        WEAK_PHASE_LAMBDA * (WEAK_PHASE_MIN_FRAC - frac)
        for frac in phase_w.values()
        if frac < WEAK_PHASE_MIN_FRAC
    )

    # rolesplit-count penalty (TOTAL): depends only on number of peaks (Stage-2 rule)
    npeaks = int(len(peaks))
    rolesplits = int(max(0, npeaks - 1))
    ROLESPLIT_COUNT_LAMBDA = float(C["ROLESPLIT_COUNT_LAMBDA"])
    pen_rolesplits = ROLESPLIT_COUNT_LAMBDA * float(rolesplits)

    # -------------------------
    # Assemble + total
    # -------------------------
    terms = {
        "weak": float(pen_weak),
        "phase_count": float(pen_phase),
        "rolesplits": float(pen_rolesplits),
        "ms": float(pen_ms),
        "fwhm_over": float(pen_over),
        "shrink": float(pen_shrink),
        "instr": float(pen_instr),
        "barrier": float(pen_barrier),
        "kleft": float(k_left),  # COUNT ONLY
    }

    # CRITICAL: kleft is NOT part of penalty total
    penalty_total = float(sum(v for k, v in terms.items() if k != "kleft"))
    return penalty_total, terms


# =========================
# Peak columns + scoring
# =========================

_PP_MODE = [None]  # cached call mode for peak_profile

def _pp(xarr: np.ndarray, cen: float, sig: float, gam: float) -> np.ndarray:
    """
    Signature-safe peak_profile wrapper.

    IMPORTANT (your current PeakDecon7.py):
        peak_profile(delta, sigma, gamma)
    where delta = x - center.

    Stage-3 always calls this as:
        xarr = x - center   and (typically) cen = 0.0

    So the correct call for your codebase is:
        peak_profile(xarr, sig, gam)
    """
    peak_profile_fn = getattr(P, "peak_profile")

    mode = _PP_MODE[0]
    if mode == "sg":          # peak_profile(delta, sigma, gamma)
        return peak_profile_fn(xarr, sig, gam)
    if mode == 4:             # peak_profile(x, mu, sigma, gamma)
        return peak_profile_fn(xarr, cen, sig, gam)
    if mode == "sg_tuple":    # peak_profile(x, mu, (sigma, gamma))
        return peak_profile_fn(xarr, cen, (sig, gam))
    if mode == "fwhm":        # peak_profile(x, mu, fwhm)
        tch_fwhm_fn = getattr(P, "tch_fwhm")
        return peak_profile_fn(xarr, cen, tch_fwhm_fn(sig, gam))

    # --- autodetect ONCE (prefer signature names; fall back to trial calls) ---
    try:
        import inspect
        ps = list(inspect.signature(peak_profile_fn).parameters.values())
        if len(ps) == 3:
            p1 = ps[1].name.lower()
            p2 = ps[2].name.lower()
            # PeakDecon7.py case: (x, sigma, gamma)
            if ("sigma" in p1 or p1 in ("sig",)) and ("gamma" in p2 or p2 in ("gam",)):
                _PP_MODE[0] = "sg"
                return peak_profile_fn(xarr, sig, gam)
            # Other possible 3-arg form: (x, mu, fwhm)
            if (p1 in ("mu", "cen", "center") or "cen" in p1) and ("fwhm" in p2 or "width" in p2):
                _PP_MODE[0] = "fwhm"
                tch_fwhm_fn = getattr(P, "tch_fwhm")
                return peak_profile_fn(xarr, cen, tch_fwhm_fn(sig, gam))
        elif len(ps) == 4:
            _PP_MODE[0] = 4
            return peak_profile_fn(xarr, cen, sig, gam)
    except Exception:
        pass

    # Trial calls (order matters)
    try:
        yv = peak_profile_fn(xarr, sig, gam)
        _PP_MODE[0] = "sg"
        return yv
    except TypeError:
        pass
    try:
        yv = peak_profile_fn(xarr, cen, sig, gam)
        _PP_MODE[0] = 4
        return yv
    except TypeError:
        pass
    try:
        yv = peak_profile_fn(xarr, cen, (sig, gam))
        _PP_MODE[0] = "sg_tuple"
        return yv
    except TypeError:
        pass

    tch_fwhm_fn = getattr(P, "tch_fwhm")
    yv = peak_profile_fn(xarr, cen, tch_fwhm_fn(sig, gam))
    _PP_MODE[0] = "fwhm"
    return yv


def _sel_to_cols(x: np.ndarray, sel: List[dict], d0_star: float) -> List[np.ndarray]:
    """
    Build peak-profile columns for NNLS.

    CRITICAL (Stage-2/Stage-1.5 convention):
    Evaluate peak_profile in local coordinates (x - center) with mu=0.0.
    Widths (sigma/gamma) are computed separately, so peak_profile should only
    see the local coordinate for the line shape.
    """
    cols: List[np.ndarray] = []
    for pk in sel:
        if str(pk.get("phase", "")).lower() == "al2o3":
            continue

        if "base_center" not in pk:
            raise RuntimeError(f"[Stage3] Missing 'base_center' in peak row: {pk}")
        base = float(pk["base_center"])

        try:
            ms = float(pk["micro_shift"])
        except Exception:
            raise RuntimeError(f"[Stage3] Missing/non-finite 'micro_shift' in peak row: {pk}")

        rel = pk.get("rel", 1.0)
        try:
            rel = float(rel)
        except Exception:
            rel = 1.0
        if not np.isfinite(rel) or rel <= 0.0:
            rel = 1.0

        cen = float(base + float(d0_star) + float(ms))

        sg0 = pk.get("sigma", np.nan)
        gm0 = pk.get("gamma", np.nan)
        try:
            sg0 = float(sg0)
        except Exception:
            sg0 = np.nan
        try:
            gm0 = float(gm0)
        except Exception:
            gm0 = np.nan

        # If widths missing/invalid, prefer per-peak stored templates (Stage-1.5-like),
        # otherwise fall back to widths_at_tth.
        if (not np.isfinite(sg0)) or (not np.isfinite(gm0)) or (sg0 <= 0.0) or (gm0 <= 0.0):
            sgT = pk.get("sigma0", np.nan)
            gmT = pk.get("gamma0", np.nan)
            try:
                sgT = float(sgT)
            except Exception:
                sgT = np.nan
            try:
                gmT = float(gmT)
            except Exception:
                gmT = np.nan

            if np.isfinite(sgT) and np.isfinite(gmT) and (sgT > 0.0) and (gmT > 0.0):
                sg0, gm0 = float(sgT), float(gmT)
            else:
                sg0, gm0 = P.widths_at_tth(float(cen))
                sg0, gm0 = float(sg0), float(gm0)
                if (not np.isfinite(sg0)) or (not np.isfinite(gm0)) or (sg0 <= 0.0) or (gm0 <= 0.0):
                    raise RuntimeError(
                        f"[Stage3] widths_at_tth returned invalid widths at {cen}: sigma={sg0} gamma={gm0}"
                    )

            pk["sigma"] = float(sg0)
            pk["gamma"] = float(gm0)

        # KEY FIX: local-coordinate evaluation
        cols.append(float(rel) * _pp(x - float(cen), 0.0, float(sg0), float(gm0)))

    return cols


def _solve_amps_and_fit(y_corr_wo_al: np.ndarray, cols: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    if not hasattr(P, "solve_nnls_cols"):
        raise RuntimeError("[Stage3 strict] PeakDecon7.solve_nnls_cols is required (no SciPy/other fallbacks).")
    a, yfit = P.solve_nnls_cols(y_corr_wo_al, cols)
    return np.asarray(a, float), np.asarray(yfit, float)

def _score_sel(x: np.ndarray,
               y_corr_wo_al: np.ndarray,
               sel: List[dict],
               d0_star: float,
               w_bic: float,
               w_pen: float) -> Tuple[float, float, float, dict, List[dict]]:
    """
    Stage-3 fitting rule (Stage-1.5 inspired):
      - Width template should come from the bank/simpleton widths (sigma0/gamma0),
        NOT widths_at_tth. widths_at_tth is last resort only.
    """
    # Ensure endpoint centers + seed templates once from bank widths if present
    for pk in sel:
        if str(pk.get("phase", "")).lower() == "al2o3":
            continue

        if "base_center" not in pk:
            raise RuntimeError(f"[Stage3] Missing 'base_center' in peak row: {pk}")

        try:
            ms = float(pk["micro_shift"])
        except Exception:
            raise RuntimeError(f"[Stage3] Missing/non-finite 'micro_shift' in peak row: {pk}")

        base = float(pk["base_center"])
        center_obs = float(base + float(d0_star) + float(ms))
        if not np.isfinite(center_obs):
            raise RuntimeError(f"[Stage3] Non-finite endpoint center for peak row: {pk}")

        pk["center"] = float(center_obs)

        # Seed sigma0/gamma0 once from bank widths if present
        sg_bank = pk.get("sigma", np.nan)
        gm_bank = pk.get("gamma", np.nan)
        try:
            sg_bank = float(sg_bank)
        except Exception:
            sg_bank = np.nan
        try:
            gm_bank = float(gm_bank)
        except Exception:
            gm_bank = np.nan

        if "sigma0" not in pk:
            pk["sigma0"] = float(sg_bank) if (np.isfinite(sg_bank) and sg_bank > 0.0) else float("nan")
        if "gamma0" not in pk:
            pk["gamma0"] = float(gm_bank) if (np.isfinite(gm_bank) and gm_bank > 0.0) else float("nan")

        # Enforce widths (never keep 0.0); prefer sigma0/gamma0 over widths_at_tth
        sg = pk.get("sigma", np.nan)
        gm = pk.get("gamma", np.nan)
        try:
            sg = float(sg)
        except Exception:
            sg = np.nan
        try:
            gm = float(gm)
        except Exception:
            gm = np.nan

        if (not np.isfinite(sg)) or (not np.isfinite(gm)) or (sg <= 0.0) or (gm <= 0.0):
            sg0 = pk.get("sigma0", np.nan)
            gm0 = pk.get("gamma0", np.nan)
            try:
                sg0 = float(sg0)
            except Exception:
                sg0 = np.nan
            try:
                gm0 = float(gm0)
            except Exception:
                gm0 = np.nan

            if np.isfinite(sg0) and np.isfinite(gm0) and (sg0 > 0.0) and (gm0 > 0.0):
                sg, gm = float(sg0), float(gm0)
            else:
                sg, gm = P.widths_at_tth(float(center_obs))
                sg, gm = float(sg), float(gm)
                if (not np.isfinite(sg)) or (not np.isfinite(gm)) or (sg <= 0.0) or (gm <= 0.0):
                    raise RuntimeError(f"[Stage3] widths_at_tth returned invalid widths at {center_obs}: sigma={sg} gamma={gm}")
                pk["sigma0"] = float(sg)
                pk["gamma0"] = float(gm)

            pk["sigma"] = float(sg)
            pk["gamma"] = float(gm)

    cols = _sel_to_cols(x, sel, d0_star)
    amps, yfit = _solve_amps_and_fit(y_corr_wo_al, cols)

    # Store amplitudes back (in order of non-anchor peaks)
    i = 0
    n_non_anchor = 0
    for pk in sel:
        if str(pk.get("phase", "")).lower() == "al2o3":
            continue
        pk["coef"] = float(amps[i])
        i += 1
        n_non_anchor += 1

    npeaks = int(n_non_anchor)
    n_params = int(max(1, len(cols) + 1))  # match Stage-2 BIC: k = ncols + 1
    g = P.goodness(y_corr_wo_al, yfit, n_params)
    bic = float(g.get("BIC", np.inf))
    if not np.isfinite(bic):
        raise RuntimeError(f"[Stage3] Non-finite BIC returned by PeakDecon7.goodness: {g}")

    pen, pen_terms = penalty_terms_for_sel(sel, d0_star)
    total = float(w_bic) * float(bic) + float(w_pen) * float(pen)
    return total, bic, pen, pen_terms, sel

# =========================
# Role banks loading
# =========================

def load_role_banks_for_bp(tile_path: str, tile_id: str) -> Dict[str, List[dict]]:
    """
    Load role banks for a blueprint tile from the single-file SQLite container.

    STRICT MODE (no fallbacks):
      - Requires meta_json.role_banks to exist.
      - Refuses to fabricate banks from columns_json (columns_json stores fitted slot columns,
        not the full per-role candidate banks).

    Returns: { role_str: [normalized_pk, ...], ... } where pk includes sid/bank_idx.
    """
    if not (tile_path and os.path.exists(tile_path)):
        raise RuntimeError(f"Missing tile container: {tile_path}")
    con = sqlite3.connect(tile_path)
    try:
        cur = con.cursor()
        row = cur.execute(
            "SELECT meta_json, columns_json FROM jsn WHERE uid=? LIMIT 1",
            (str(tile_id),),
        ).fetchone()
        if not row:
            raise RuntimeError(f"Tile uid not found in jsn: uid={tile_id}")
        meta_json, columns_json = row

        cols = []
        if columns_json:
            try:
                cols = json.loads(columns_json) or []
            except Exception:
                cols = []

        sid_to_full = {}
        for c in cols:
            try:
                sid = str(c.get("sid", ""))
                if sid:
                    sid_to_full[sid] = c
            except Exception:
                pass

        # Try meta_json.role_banks (REQUIRED)
        meta = None
        if meta_json:
            try:
                meta = json.loads(meta_json)
            except Exception:
                meta = None

        if not (isinstance(meta, dict) and isinstance(meta.get("role_banks"), dict) and meta["role_banks"]):
            raise RuntimeError(
                "[Stage3 strict] tiles meta_json.role_banks is missing/empty. "
                "Refusing columns_json fallback (columns_json contains only fitted slot columns, not full banks)."
            )

        role_banks: Dict[str, List[dict]] = {}
        for r, lst in (meta["role_banks"] or {}).items():
            buf = []
            for pk in (lst or []):
                try:
                    sid = str(pk.get("sid", ""))
                    col = sid_to_full.get(sid, None)
                    if isinstance(col, dict):
                        # Merge: keep CIF identity from pk (phase/hkl/base_center/rel/...) while
                        # also inheriting any extra fields stored in columns_json for this sid (if any).
                        src = dict(col)
                        src.update(pk)
                    else:
                        src = pk
                    n = P._norm_simpleton_pk(src)
                    if not n:
                        continue
                    if str(n.get("phase", "")).lower() == "al2o3":
                        continue
                    buf.append(n)
                except Exception:
                    continue
            buf.sort(key=lambda d: int(d.get("bank_idx", 10**9)))
            role_banks[str(r)] = buf

        return role_banks

    finally:
        try:
            con.close()
        except Exception:
            pass



# =========================
# Stage-2 winner discovery + selection seed
# =========================

def read_stage2_winner_blueprint(out_prefix: str) -> dict:
    """
    Returns:
      bp_rank, roles, k_vec, d0, tile_path, tile_id, labeling_idx
    based on Stage-2 enums DB (global best by total_score) + blueprints_sorted.csv.
    """
    db_path = f"{out_prefix}_stage2_enums.sqlite"
    bp_csv = f"{out_prefix}_blueprints_sorted.csv"

    if not os.path.exists(db_path):
        raise RuntimeError(f"Missing Stage-2 enums DB: {db_path}")
    if not os.path.exists(bp_csv):
        raise RuntimeError(f"Missing Stage-2 blueprints CSV: {bp_csv}")

    con = sqlite3.connect(db_path)
    try:
        enum_table = _safe_table_pick(con, preferred=["enum", "enums", "enumerations"])
        cur = con.cursor()

        # weights from meta if present; otherwise from PeakDecon7
        w_bic = float(getattr(P, "STAGE2_W_BIC", 1.0))
        w_pen = float(getattr(P, "STAGE2_W_PENALTY", 1.0))
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "meta" in tables:
            try:
                meta = dict(cur.execute("SELECT key, value FROM meta").fetchall())
                if "W_BIC" in meta:
                    w_bic = float(meta["W_BIC"])
                if "W_PEN" in meta:
                    w_pen = float(meta["W_PEN"])
            except Exception:
                pass

        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({enum_table})").fetchall()]
        has_total = "total_score" in cols
        if has_total:
            row = cur.execute(
                f"SELECT bp_rank, roles, d0, k_vec, labeling_idx, BIC, penalty, total_score "
                f"FROM {enum_table} ORDER BY total_score ASC, BIC ASC LIMIT 1"
            ).fetchone()
        else:
            row = cur.execute(
                f"SELECT bp_rank, roles, d0, k_vec, labeling_idx, BIC, penalty "
                f"FROM {enum_table} ORDER BY (BIC*? + penalty*?) ASC, BIC ASC LIMIT 1",
                (w_bic, w_pen),
            ).fetchone()

        if not row:
            raise RuntimeError(f"No rows in Stage-2 enum table: {enum_table}")

        if has_total:
            bp_rank, roles_s, d0, k_vec_s, labeling_idx, bic, pen, total_score = row
        else:
            bp_rank, roles_s, d0, k_vec_s, labeling_idx, bic, pen = row
            total_score = float(bic) * w_bic + float(pen) * w_pen

        roles = [str(r) for r in _parse_list(roles_s)]
        k_vec = [int(k) for k in _parse_list(k_vec_s)]

    finally:
        con.close()

    df_bp = pd.read_csv(bp_csv)
    bp_rank_int = int(bp_rank)

    # robust match
    hit = None
    if "bp_rank" in df_bp.columns:
        try:
            hit = df_bp.loc[df_bp["bp_rank"].astype(int) == bp_rank_int]
        except Exception:
            hit = None
    if hit is None or (isinstance(hit, pd.DataFrame) and hit.empty):
        # try off-by-one
        if "bp_rank" in df_bp.columns:
            try:
                hit = df_bp.loc[df_bp["bp_rank"].astype(int) == (bp_rank_int - 1)]
            except Exception:
                hit = None

    if hit is None or (isinstance(hit, pd.DataFrame) and hit.empty):
        bp_row = df_bp.iloc[0].to_dict()
    else:
        bp_row = hit.iloc[0].to_dict()

    tile_path = str(bp_row.get("tile_path", "")) if "tile_path" in bp_row else str(bp_row.get("tile_container", ""))
    tile_id = str(bp_row.get("tile_id", "")) if "tile_id" in bp_row else str(bp_row.get("uid", ""))

    out = {
        "bp_rank": int(bp_rank_int),
        "roles": roles,
        "k_vec": k_vec,
        "d0": float(d0),
        "tile_path": tile_path,
        "tile_id": tile_id,
        "stage2_best_labeling_idx": int(labeling_idx),
        "stage2_best_bic": float(bic),
        "stage2_best_penalty": float(pen),
        "stage2_best_total_score": float(total_score),
    }
    if not out["tile_path"] or not out["tile_id"]:
        raise RuntimeError(
            f"Could not resolve tile_path/tile_id for bp_rank={bp_rank_int}. "
            f"Check columns in {bp_csv}."
        )
    return out


def load_stage2_selection_seed(out_prefix: str,
                              bp_rank: int,
                              labeling_idx: int,
                              tile_path: str,
                              tile_id: str,
                              d0_star: float) -> List[dict]:
    """
    STRICT winner importer for Stage-3.

    Stage-2 enum_line provides *identity* (phase/hkl/base_center/rel/sid) for the winner labeling,
    but its micro_shift is anchor-forced (it places each peak exactly on the role anchor), and is
    NOT the fitted per-slot geometry.

    The true fitted per-slot geometry (center/sigma/gamma/coef) lives in the tiles container
    (jsn.columns_json) for the winner tile_id.

    This function joins:
      - Stage-2 identity lines from enum_line (by role, then least-walk via sorted order),
      - Tile fitted slots from columns_json (by role, sorted by fitted center),
    and recomputes:
      micro_shift = fitted_center_abs - (base_center + d0_star)

    No fallbacks: if any required table/rows are missing or counts mismatch, raises.
    """
    if not np.isfinite(float(d0_star)):
        raise RuntimeError(f"[Stage3 strict] Non-finite d0_star passed to load_stage2_selection_seed: {d0_star}")

    # --- Stage-2 enum_line: identity ---
    db_path = f"{out_prefix}_stage2_enums.sqlite"
    if not os.path.exists(db_path):
        raise RuntimeError(f"[Stage3 strict] Missing Stage-2 enums DB: {db_path}")

    con = sqlite3.connect(db_path)
    try:
        cur = con.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "enum_line" not in tables:
            raise RuntimeError(f"[Stage3 strict] Missing enum_line table in Stage-2 DB: {db_path}")

        rows = cur.execute(
            "SELECT role, phase, hkl, base_center, rel, sid "
            "FROM enum_line WHERE bp_rank=? AND labeling_idx=?",
            (int(bp_rank), int(labeling_idx)),
        ).fetchall()
    finally:
        try:
            con.close()
        except Exception:
            pass

    if not rows:
        raise RuntimeError(
            f"[Stage3 strict] enum_line has no rows for bp_rank={int(bp_rank)} labeling_idx={int(labeling_idx)}"
        )

    # Normalize enum_line rows
    lines_by_role: Dict[str, List[dict]] = {}
    for r in rows:
        role, phase, hkl, base_center, rel, sid = r
        if base_center is None:
            raise RuntimeError(
                f"[Stage3 strict] enum_line missing base_center for role={role} phase={phase} hkl={hkl} sid={sid}"
            )
        ph = str(phase).lower()
        if ph == "al2o3":
            continue
        pk = {
            "role": str(role),
            "phase": ph,
            "hkl": str(hkl),
            "base_center": float(base_center),
            "rel": float(rel) if rel is not None else 1.0,
            "sid": str(sid) if sid is not None else "",
        }
        lines_by_role.setdefault(str(role), []).append(pk)

    if not lines_by_role:
        raise RuntimeError("[Stage3 strict] enum_line rows contained no non-Al2O3 peaks to import.")

    # --- Tiles columns_json: fitted slot geometry ---
    if not (tile_path and os.path.exists(tile_path)):
        raise RuntimeError(f"[Stage3 strict] Missing tiles container: {tile_path}")

    con = sqlite3.connect(tile_path)
    try:
        cur = con.cursor()
        row = cur.execute(
            "SELECT columns_json FROM jsn WHERE uid=? LIMIT 1",
            (str(tile_id),),
        ).fetchone()
        if not row:
            raise RuntimeError(f"[Stage3 strict] Tile uid not found in jsn: uid={tile_id}")
        columns_json = row[0]
    finally:
        try:
            con.close()
        except Exception:
            pass

    try:
        cols = json.loads(columns_json) if columns_json else []
    except Exception:
        cols = []

    if not isinstance(cols, list) or len(cols) == 0:
        raise RuntimeError(f"[Stage3 strict] Empty/invalid columns_json for tile_id={tile_id} in {tile_path}")

    slots_by_role: Dict[str, List[dict]] = {}
    for c in cols:
        role = str(c.get("role", ""))
        if (not role) or role == "__al_stub__":
            continue

        # Keep only roles present in the Stage-2 winner labeling.
        if role not in lines_by_role:
            continue

        # center_abs: prefer explicit center; else reconstruct from base_center + d0_star + micro_shift (if present)
        ctr = c.get("center", None)
        try:
            ctr = float(ctr)
        except Exception:
            ctr = float("nan")

        if not np.isfinite(ctr):
            bc = c.get("base_center", None)
            ms = c.get("micro_shift", 0.0)
            if bc is None:
                raise RuntimeError(f"[Stage3 strict] Slot column missing center and base_center: {c}")
            ctr = float(bc) + float(d0_star) + float(ms)

        sg = c.get("sigma", np.nan)
        gm = c.get("gamma", np.nan)
        try:
            sg = float(sg)
        except Exception:
            sg = float("nan")
        try:
            gm = float(gm)
        except Exception:
            gm = float("nan")

        coef = c.get("coef", 0.0)
        try:
            coef = float(coef)
        except Exception:
            coef = 0.0

        slots_by_role.setdefault(role, []).append(
            {"role": role, "center": float(ctr), "sigma": sg, "gamma": gm, "coef": float(coef)}
        )

    if not slots_by_role:
        raise RuntimeError(f"[Stage3 strict] No non-Al2O3 fitted slots found in columns_json for tile_id={tile_id}")

    # --- Join per role (least-walk via sorted order) ---
    sel: List[dict] = []
    for role_key, lines in lines_by_role.items():
        slots = slots_by_role.get(role_key, None)
        if slots is None:
            raise RuntimeError(
                f"[Stage3 strict] Tile fitted slots missing role={role_key} (present in enum_line)."
            )

        if len(lines) != len(slots):
            raise RuntimeError(
                f"[Stage3 strict] Count mismatch for role={role_key}: "
                f"enum_line has {len(lines)} peaks, tile columns_json has {len(slots)} slots."
            )

        slots_sorted = sorted(slots, key=lambda d: float(d["center"]))
        lines_sorted = sorted(lines, key=lambda d: float(d["base_center"]) + float(d0_star))

        for j in range(len(lines_sorted)):
            lab = dict(lines_sorted[j])
            sl = slots_sorted[j]

            center_abs = float(sl["center"])
            base = float(lab["base_center"])
            ms = float(center_abs - (base + float(d0_star)))

            lab["micro_shift"] = ms
            lab["sigma"] = float(sl["sigma"]) if np.isfinite(float(sl["sigma"])) else float("nan")
            lab["gamma"] = float(sl["gamma"]) if np.isfinite(float(sl["gamma"])) else float("nan")
            lab["coef"] = float(sl["coef"])
            lab["center"] = float(center_abs)

            if (not np.isfinite(lab["sigma"])) or (not np.isfinite(lab["gamma"])) or (lab["sigma"] <= 0.0) or (lab["gamma"] <= 0.0):
                s0, g0 = P.widths_at_tth(float(center_abs))
                lab["sigma"] = float(s0)
                lab["gamma"] = float(g0)

            sel.append(lab)

    return sel


# =========================
# Minimal pipeline to build y_corr_wo_al (same philosophy as reference script)
# =========================

def build_y_corr_wo_al():
    import os
    """
    Build y_corr_wo_al exactly like Stage-2 expects.

    CRITICAL FIX:
      Stage-3 was blindly using P.DAT_FILE, which can be stale / wrong.
      We now *prefer* a file that matches the current out_prefix (set in main),
      then fall back to P.DAT_FILE if nothing is found.
    """
    # --- NEW: resolve the correct experimental data file ---
    out_prefix = globals().get("_STAGE3_OUT_PREFIX", "") or ""
    dat_file = getattr(P, "DAT_FILE", None)

    # Candidate names derived from out_prefix (RAS first, then common exports)
    candidates = []
    if out_prefix:
        candidates.extend(
            [
                f"{out_prefix}.ras",
                f"{out_prefix}.RAS",
                f"{out_prefix}.txt",
                f"{out_prefix}.dat",
                f"{out_prefix}_xy.csv",
                f"{out_prefix}_xy.txt",
            ]
        )

    # If PeakDecon7 has OUT_PREFIX, use that too (often matches)
    try:
        p_out = getattr(P, "OUT_PREFIX", None)
        if p_out and (p_out != out_prefix):
            candidates.extend(
                [
                    f"{p_out}.ras",
                    f"{p_out}.RAS",
                    f"{p_out}.txt",
                    f"{p_out}.dat",
                    f"{p_out}_xy.csv",
                    f"{p_out}_xy.txt",
                ]
            )
    except Exception:
        pass

    # Pick the first existing candidate
    chosen = None
    for c in candidates:
        if os.path.exists(c):
            chosen = c
            break

    # Fall back to P.DAT_FILE if nothing else exists
    if chosen is None:
        if dat_file is None:
            raise RuntimeError("[build_y_corr_wo_al] No experimental data file found (no out_prefix match and P.DAT_FILE missing).")
        chosen = dat_file

    print(f"[Stage3] using experimental data file: {chosen}")

    # --- Load experimental / compute baseline / y_corr like PeakDecon7 does ---
    exp = P.load_ras(chosen, P.TTH_MIN, P.TTH_MAX)
    x = exp.two_theta.values.astype(float)
    y_raw = exp.intensity.values.astype(float)

    baseline = P.baseline_from_edges(x, y_raw, 10)
    baseline = np.asarray(baseline, float)

    y_corr = y_raw - baseline
    if np.min(y_corr) < 0:
        y_corr = y_corr - np.min(y_corr) + 10.0

    # --- Build and lock Al2O3 anchor exactly like Stage-2 ---
    # Use PeakDecon7's own anchor refine routine to get (d0, coef, sigma, gamma, lines)
    # and then build the anchor contribution y_al_fix.

    # Force linear space for anchor fitting (Stage-2 behavior)
    LOG10_FIT_BAK = getattr(P, "LOG10_FIT", False)
    P.LOG10_FIT = False

    # Get all Al2O3 anchor lines from PeakDecon7
    import os
    import pandas as pd

    cif_list = getattr(P, "CIF_FILES", None)
    if not cif_list:
        raise RuntimeError("[Stage3] PeakDecon7.CIF_FILES not found; cannot build lines_all for Al2O3 anchor.")

    cif_base = os.path.dirname(getattr(P, "__file__", "")) or ""
    all_lines = []
    for cif in cif_list:
        path = cif
        if (not os.path.exists(path)) and cif_base:
            path = os.path.join(cif_base, cif)
        if not os.path.exists(path):
            raise RuntimeError(f"[Stage3] Missing CIF file needed for anchor lines: {path}")
        all_lines.append(P.cif_lines(path, P.WAVELENGTH, P.TTH_MIN, P.TTH_MAX, P.INTENSITY_CUTOFF))

    lines_all = pd.concat(all_lines, ignore_index=True)
    lines_all["phase"] = lines_all["phase"].astype(str).str.lower()

    LOG10_FIT_BAK = getattr(P, "LOG10_FIT", False)
    P.LOG10_FIT = False

    d0_al2o3, locked_al2o3, y_al_fix = P.refine_al2o3_anchor(x, y_corr, lines_all)
    y_al_fix = np.asarray(y_al_fix, float)

    if y_al_fix.shape != x.shape:
        P.LOG10_FIT = LOG10_FIT_BAK
        raise RuntimeError(f"y_al_fix shape mismatch: {y_al_fix.shape} vs x {x.shape}")
    if not np.all(np.isfinite(y_al_fix)):
        P.LOG10_FIT = LOG10_FIT_BAK
        raise RuntimeError("y_al_fix contains non-finite values")

    P.AL2O3_Y_LOCKED = y_al_fix
    P.AL2O3_LOCKED_COMPS = locked_al2o3

    y_corr_wo_al = np.clip(y_corr - y_al_fix, 0.0, None)

    P.LOG10_FIT = LOG10_FIT_BAK

    # Some PeakDecon7 routines read this global
    P.y_corr_wo_al = y_corr_wo_al

    return x, baseline, y_corr, float(d0_al2o3), y_al_fix, y_corr_wo_al

def _micro_grid_default() -> List[float]:
    # Use PeakDecon7 grid if available; else fallback
    g = getattr(P, "MICRO_SHIFT_GRID", None)
    if isinstance(g, (list, tuple, np.ndarray)) and len(g) > 0:
        try:
            gg = [float(v) for v in g]
            # order by abs so it's "slow"
            return sorted(set(gg), key=lambda z: (abs(z), z))
        except Exception:
            pass
    # fallback schedule (degrees 2θ)
    gg = [0.0, -0.01, 0.01, -0.02, 0.02, -0.005, 0.005, -0.03, 0.03]
    return sorted(set(gg), key=lambda z: (abs(z), z))


def refine_sel_slow(x, y_corr_wo_al, sel0, roles, d0_star, sweeps, w_bic, w_pen, allow_swaps=True, verbose_dyn=False):
    """
    Slow coupled refinement over the FULL selection (all roles at once).

    NEW: "tunneling" / threshold-acceptance
      - We keep a current walk state (sel_cur) that can accept small worse moves
        to cross local barriers, while always tracking the best-ever state (sel_best).
      - Deterministic (no RNG): accept if total <= cur_total + threshold.

    Returns:
      sel_best, best_total, best_bic, best_pen, best_terms
    """
    import numpy as np

    # -------------------------
    # Aggressive knobs (existing style)
    # -------------------------
    ROLE_CENTER_LOCK_DEG = float(getattr(P, "STAGE3_ROLE_LOCK_DEG", 0.06))
    MS_TOTAL_SPAN        = float(getattr(P, "STAGE3_MS_TOTAL_SPAN", 0.06))

    step_bank = list(getattr(P, "STAGE3_MS_STEP_BANK", [0.004, 0.008, 0.012, 0.020, 0.030, 0.050]))
    width_scales = list(getattr(P, "STAGE3_WIDTH_SCALES", [0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.35, 1.50]))

    base_max_evals = int(getattr(P, "STAGE3_MAX_EVALS", max(4000, 2000 * max(1, len(sel0)))))

    # -------------------------
    # TUNNEL knobs (new)
    # -------------------------
    tunnel_enable      = bool(getattr(P, "STAGE3_TUNNEL_ENABLE", True))
    tunnel_start       = float(getattr(P, "STAGE3_TUNNEL_START", 250.0))   # allowed worsen early (total_score units)
    tunnel_decay       = float(getattr(P, "STAGE3_TUNNEL_DECAY", 0.65))    # per-sweep decay
    tunnel_min         = float(getattr(P, "STAGE3_TUNNEL_MIN", 0.0))       # floor
    tunnel_max_accepts = int(getattr(P, "STAGE3_TUNNEL_MAX_ACCEPTS", max(8, 2 * max(1, len(sel0)))))
    tunnel_eval_mult   = float(getattr(P, "STAGE3_TUNNEL_EVAL_MULT", 2.0)) # spend more compute when tunneling

    max_evals = int(base_max_evals * (tunnel_eval_mult if tunnel_enable and tunnel_eval_mult > 1 else 1.0))

    # Optional: cap swap-pairs per sweep so swaps don't explode
    swap_pairs_max = int(getattr(P, "STAGE3_SWAP_PAIRS_MAX", 200))

    EPS = 1e-12

    # -------------------------
    # Helpers
    # -------------------------
    def _clone_sel(sel):
        return [dict(pk) for pk in (sel or [])]

    def _center_of(pk, d0):
        base = pk.get("center", pk.get("cif_center", pk.get("tth0", pk.get("tth", 0.0))))
        try:
            base = float(base)
        except Exception:
            base = 0.0
        try:
            ms = float(pk.get("micro_shift", 0.0) or 0.0)
        except Exception:
            ms = 0.0
        return base + float(d0) + ms

    def _role_groups(sel):
        g = {}
        for idx, pk in enumerate(sel):
            r = str(pk.get("role", ""))
            g.setdefault(r, []).append(idx)
        return g

    def _apply_wscale(pk, sc):
        pk2 = dict(pk)
        try:
            sc = float(sc)
        except Exception:
            sc = 1.0
        pk2["w_scale"] = sc

        # Use sigma0/gamma0 if present; otherwise treat current sigma/gamma as sigma0/gamma0 baseline.
        try:
            sig0 = float(pk2.get("sigma0", pk2.get("sigma", np.nan)))
        except Exception:
            sig0 = np.nan
        try:
            gam0 = float(pk2.get("gamma0", pk2.get("gamma", np.nan)))
        except Exception:
            gam0 = np.nan

        if np.isfinite(sig0) and np.isfinite(gam0) and sc > 0:
            pk2["sigma0"] = float(sig0)
            pk2["gamma0"] = float(gam0)
            pk2["sigma"] = float(sig0) * sc
            pk2["gamma"] = float(gam0) * sc

        return pk2

    def _score(sel):
        t, bic, pen, terms, sel_fit = _score_sel(x, y_corr_wo_al, sel, d0_star, w_bic, w_pen)
        terms = terms if isinstance(terms, dict) else {}
        sel_fit = sel_fit if isinstance(sel_fit, list) else sel
        return float(t), float(bic), float(pen), terms, _clone_sel(sel_fit)

    # -------------------------
    # Init: score starting sel0
    # -------------------------
    t0, b0, p0, terms0, sel_fit0 = _score(sel0)

    sel_best  = _clone_sel(sel_fit0)
    best_total, best_bic, best_pen = float(t0), float(b0), float(p0)
    best_terms = dict(terms0) if isinstance(terms0, dict) else {}

    # Current walk state starts at best
    sel_cur = _clone_sel(sel_best)
    cur_total, cur_bic, cur_pen = best_total, best_bic, best_pen
    cur_terms = dict(best_terms)

    evals = 0
    sweeps = int(sweeps or 0)
    if sweeps <= 0:
        return sel_best, best_total, best_bic, best_pen, best_terms

    for s in range(sweeps):
        thr = 0.0
        if tunnel_enable:
            thr = max(tunnel_min, tunnel_start * (tunnel_decay ** s))

        accept_budget = int(tunnel_max_accepts)
        moved_any = False
        improved_best = False

        groups = _role_groups(sel_cur)

        # --- coordinate passes (role-ordered) ---
        for role_name in roles:
            idxs = groups.get(str(role_name), [])
            for i in idxs:
                if evals >= max_evals:
                    break

                pk0 = dict(sel_cur[i])
                c0_abs = _center_of(pk0, d0_star)

                # micro_shift candidates (more aggressive, but deterministic ordering)
                try:
                    ms0 = float(pk0.get("micro_shift", 0.0) or 0.0)
                except Exception:
                    ms0 = 0.0

                ms_vals = set([ms0, 0.0])
                for step in step_bank:
                    try:
                        step = float(step)
                    except Exception:
                        continue
                    for mult in (1, 2, 3):
                        ms_vals.add(ms0 + mult * step)
                        ms_vals.add(ms0 - mult * step)
                        ms_vals.add(0.0 + mult * step)
                        ms_vals.add(0.0 - mult * step)

                ms_list = []
                for v in ms_vals:
                    if abs(v) <= (MS_TOTAL_SPAN + 1e-15):
                        ms_list.append(float(v))

                ms_list = sorted(set(ms_list), key=lambda v: (abs(v - ms0), abs(v)))

                # local best neighbor search, starting from CURRENT state (not global-best-only)
                best_local_total = float("inf")
                best_local_bic = float("nan")
                best_local_pen = float("nan")
                best_local_terms = {}
                best_local_sel = None

                for v in ms_list:
                    if evals >= max_evals:
                        break
                    pk_try = dict(pk0)
                    pk_try["micro_shift"] = float(v)

                    # center lock relative to this peak's current center
                    if abs(_center_of(pk_try, d0_star) - c0_abs) > ROLE_CENTER_LOCK_DEG:
                        continue

                    sel_try = _clone_sel(sel_cur)
                    sel_try[i] = pk_try

                    t, bic, pen, terms, sel_fit = _score(sel_try)
                    evals += 1

                    if t < best_local_total - EPS:
                        best_local_total = t
                        best_local_bic = bic
                        best_local_pen = pen
                        best_local_terms = dict(terms) if isinstance(terms, dict) else {}
                        best_local_sel = _clone_sel(sel_fit)

                # If nothing evaluated (unlikely), fall back to current
                if best_local_sel is None:
                    best_local_total = cur_total
                    best_local_bic = cur_bic
                    best_local_pen = cur_pen
                    best_local_terms = dict(cur_terms) if isinstance(cur_terms, dict) else {}
                    best_local_sel = _clone_sel(sel_cur)

                # width scaling around the best ms-choice (even if ms didn't improve)
                pk_base = dict(best_local_sel[i])
                try:
                    sc0 = float(pk_base.get("w_scale", 1.0))
                except Exception:
                    sc0 = 1.0

                wlist = sorted(set([sc0] + [float(w) for w in width_scales]), key=lambda w: abs(w - sc0))

                for sc in wlist:
                    if evals >= max_evals:
                        break
                    pk_try = _apply_wscale(pk_base, sc)

                    sel_try = _clone_sel(best_local_sel)
                    sel_try[i] = pk_try

                    t, bic, pen, terms, sel_fit = _score(sel_try)
                    evals += 1

                    if t < best_local_total - EPS:
                        best_local_total = t
                        best_local_bic = bic
                        best_local_pen = pen
                        best_local_terms = dict(terms) if isinstance(terms, dict) else {}
                        best_local_sel = _clone_sel(sel_fit)
                        pk_base = dict(best_local_sel[i])  # keep chaining around improved

                # Update global-best tracker (always)
                if best_local_total < best_total - EPS:
                    sel_best = _clone_sel(best_local_sel)
                    best_total = float(best_local_total)
                    best_bic = float(best_local_bic)
                    best_pen = float(best_local_pen)
                    best_terms = dict(best_local_terms) if isinstance(best_local_terms, dict) else {}
                    improved_best = True

                # Decide whether to MOVE the walk state (tunneling / threshold acceptance)
                if best_local_total < cur_total - EPS:
                    sel_cur = _clone_sel(best_local_sel)
                    cur_total = float(best_local_total)
                    cur_bic = float(best_local_bic)
                    cur_pen = float(best_local_pen)
                    cur_terms = dict(best_local_terms) if isinstance(best_local_terms, dict) else {}
                    moved_any = True
                elif tunnel_enable and (best_local_total > cur_total + EPS) and (best_local_total <= cur_total + thr + EPS) and (accept_budget > 0):
                    sel_cur = _clone_sel(best_local_sel)
                    cur_total = float(best_local_total)
                    cur_bic = float(best_local_bic)
                    cur_pen = float(best_local_pen)
                    cur_terms = dict(best_local_terms) if isinstance(best_local_terms, dict) else {}
                    accept_budget -= 1
                    moved_any = True

            if evals >= max_evals:
                break

        # --- Optional swaps (same acceptance logic) ---
        if allow_swaps and len(sel_cur) > 1 and evals < max_evals and swap_pairs_max > 0:
            n_pairs = 0
            n = len(sel_cur)
            for i in range(n):
                for j in range(i + 1, n):
                    if evals >= max_evals or n_pairs >= swap_pairs_max:
                        break
                    n_pairs += 1

                    # If centers are nearly identical, swapping is pointless; skip.
                    if abs(_center_of(sel_cur[i], d0_star) - _center_of(sel_cur[j], d0_star)) < (ROLE_CENTER_LOCK_DEG * 0.5):
                        continue

                    sel_try = _clone_sel(sel_cur)
                    sel_try[i], sel_try[j] = sel_try[j], sel_try[i]

                    t, bic, pen, terms, sel_fit = _score(sel_try)
                    evals += 1

                    if t < best_total - EPS:
                        sel_best = _clone_sel(sel_fit)
                        best_total = float(t)
                        best_bic = float(bic)
                        best_pen = float(pen)
                        best_terms = dict(terms) if isinstance(terms, dict) else {}
                        improved_best = True

                    if t < cur_total - EPS:
                        sel_cur = _clone_sel(sel_fit)
                        cur_total = float(t)
                        cur_bic = float(bic)
                        cur_pen = float(pen)
                        cur_terms = dict(terms) if isinstance(terms, dict) else {}
                        moved_any = True
                    elif tunnel_enable and (t > cur_total + EPS) and (t <= cur_total + thr + EPS) and (accept_budget > 0):
                        sel_cur = _clone_sel(sel_fit)
                        cur_total = float(t)
                        cur_bic = float(bic)
                        cur_pen = float(pen)
                        cur_terms = dict(terms) if isinstance(terms, dict) else {}
                        accept_budget -= 1
                        moved_any = True

                if evals >= max_evals or n_pairs >= swap_pairs_max:
                    break

        if verbose_dyn:
            used = int(tunnel_max_accepts) - int(accept_budget)
            print(
                f"[refine_sel_slow] sweep={s+1}/{sweeps} "
                f"best_total={best_total:.6f} best_bic={best_bic:.6f} best_pen={best_pen:.6f} | "
                f"cur_total={cur_total:.6f} thr={thr:.6f} tunnel_used={used} | "
                f"evals={evals}/{max_evals}"
            )

        # Stop if nothing changed AND no best improvement (i.e., truly stuck)
        if (not moved_any) and (not improved_best):
            break

    return sel_best, best_total, best_bic, best_pen, best_terms



# =========================
# DB schema (audit-heavy, but simple)
# =========================

def init_stage3_db(db_path: str, overwrite: bool) -> sqlite3.Connection:
    if overwrite and os.path.exists(db_path):
        try:
            os.remove(db_path)
        except Exception:
            pass

    con = sqlite3.connect(db_path)
    cur = con.cursor()

    # speed-ish pragmas
    try:
        cur.execute("PRAGMA journal_mode=MEMORY;")
        cur.execute("PRAGMA synchronous=OFF;")
    except Exception:
        pass

    cur.execute("""
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS role_scan (
            pass_idx INTEGER,
            role TEXT,
            combo_idx INTEGER,
            combo_sids TEXT,
            combo_phase_hkl TEXT,
            accepted INTEGER,
            score_before REAL,
            score_after REAL,
            bic_after REAL,
            penalty_after REAL,
            k_left REAL,
            pen_terms_json TEXT,
            sel_after_json TEXT,
            PRIMARY KEY(pass_idx, role, combo_idx)
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_role_scan_score ON role_scan(score_after)")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS best (
            pass_idx INTEGER PRIMARY KEY,
            total_score REAL,
            bic REAL,
            penalty REAL,
            sel_json TEXT,
            pen_terms_json TEXT
        )
    """)
    con.commit()
    return con


def db_get_last_pass(con: sqlite3.Connection) -> int:
    cur = con.cursor()
    row = cur.execute("SELECT MAX(pass_idx) FROM best").fetchone()
    if not row or row[0] is None:
        return -1
    return int(row[0])


def db_get_best_sel(con: sqlite3.Connection) -> Tuple[Optional[List[dict]], float]:
    cur = con.cursor()
    row = cur.execute("SELECT sel_json, total_score FROM best ORDER BY pass_idx DESC LIMIT 1").fetchone()
    if not row:
        return None, float("inf")
    sel_json, total = row
    try:
        sel = json.loads(sel_json) if sel_json else None
    except Exception:
        sel = None
    return sel, float(total) if total is not None else float("inf")


# =========================
# Main role-wise enumerator
# =========================

def _pk_id(pk: dict) -> str:
    sid = str(pk.get("sid", "")).strip()
    if sid:
        return sid
    # fallback id
    return f"{pk.get('phase','')}|{pk.get('hkl','')}|{float(pk.get('base_center',np.nan)):.6f}|{pk.get('role','')}"


def _combo_identity(combo: Tuple[dict, ...]) -> Tuple[str, str]:
    """
    Returns (combo_sids, combo_phase_hkl) as stable strings for logging.
    """
    sids = [str(pk.get("sid","")) for pk in combo]
    phkl = [f"{str(pk.get('phase','')).lower()}:{str(pk.get('hkl',''))}" for pk in combo]
    return json.dumps(sids, ensure_ascii=False), json.dumps(phkl, ensure_ascii=False)


def _seed_current_sel(roles: List[str], k_vec: List[int], role_banks: Dict[str, List[dict]], sel_seed: List[dict]) -> List[dict]:
    """
    Build a valid starting selection with exactly k_vec peaks per role.
    Preference:
      1) use sel_seed entries if they match role + are in bank by sid/base_center
      2) fill missing using the first k entries of each role bank
    """
    # map bank by sid for quick match
    bank_by_role_sid: Dict[str, Dict[str, dict]] = {}
    for r in roles:
        bb = {}
        for pk in role_banks.get(r, []) or []:
            sid = str(pk.get("sid",""))
            if sid:
                bb[sid] = pk
        bank_by_role_sid[r] = bb

    current: List[dict] = []
    # group seed by role
    seed_by_role: Dict[str, List[dict]] = {}
    for pk in sel_seed or []:
        r = str(pk.get("role",""))
        seed_by_role.setdefault(r, []).append(pk)

    for r, k in zip(roles, k_vec):
        k = int(k)
        picked: List[dict] = []
        # 1) from seed
        for pk in seed_by_role.get(r, [])[:k]:
            sid = str(pk.get("sid","")).strip()
            if sid and sid in bank_by_role_sid.get(r, {}):
                src = dict(bank_by_role_sid[r][sid])
            else:
                # try match by base_center
                src = None
                try:
                    bc = float(pk.get("base_center", np.nan))
                except Exception:
                    bc = np.nan
                if np.isfinite(bc):
                    for cand in role_banks.get(r, []) or []:
                        if abs(float(cand.get("base_center", np.nan)) - bc) < 1e-8:
                            src = dict(cand)
                            break
                if src is None:
                    src = dict(pk)
            # carry micro_shift from seed if present (STRICT: no defaults)
            src["role"] = r
            if str(src.get("phase", "")).lower() != "al2o3":
                if "micro_shift" not in src:
                    raise RuntimeError(f"[Stage3 strict] Missing micro_shift in seed selection peak: {src}")
                src["micro_shift"] = float(src["micro_shift"])
            picked.append(src)

        # 2) fill from bank
        if len(picked) < k:
            for cand in role_banks.get(r, []) or []:
                sid = _pk_id(cand)
                if any(_pk_id(p) == sid for p in picked):
                    continue
                src = dict(cand)
                src["role"] = r
                picked.append(src)
                if len(picked) >= k:
                    break

        # ensure exactly k
        picked = picked[:k]
        current.extend(picked)

    return current

def plot_best_stage3_enumeration(
    out_prefix: str,
    stage3_sqlite_path: str = None,
    stage3_best_csv_path: str = None,
    save_png_path: str = None,
    show: bool = True,
):
    """
    Stage-2-style plot for Stage-3 best enumeration:
      - Experimental (as used by pipeline) = baseline + y_corr
      - Baseline
      - Fit total = baseline + Al2O3(sum) + sum(all non-anchor peaks)
      - Per-phase sums for non-anchor phases
      - Al2O3 sum
    """
    import json
    import sqlite3

    if stage3_sqlite_path is None and stage3_best_csv_path is None:
        stage3_sqlite_path = f"{out_prefix}_stage3_fullroles.sqlite"
        stage3_best_csv_path = f"{out_prefix}_stage3_best5000.csv"

    if save_png_path is None:
        save_png_path = f"{out_prefix}_stage3_best_plot.png"

    # ---- Load best row (prefer sqlite; fallback csv) ----
    best_sel_json = None
    best_total = None
    best_bic = None
    best_pen = None

    if stage3_sqlite_path is not None and os.path.exists(stage3_sqlite_path):
        con = sqlite3.connect(stage3_sqlite_path)
        try:
            cur = con.cursor()
            # Find which tables exist
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tbls = {r[0] for r in cur.fetchall()}

            if "best" in tbls:
                cur.execute(
                    "SELECT sel_json, total_score, bic, penalty FROM best ORDER BY total_score ASC LIMIT 1"
                )
                row = cur.fetchone()
                if row:
                    best_sel_json, best_total, best_bic, best_pen = row

            elif "stage3_fullroles" in tbls:
                # backward compatibility if you ever used this name
                cur.execute(
                    "SELECT sel_json, total_score, bic, penalty FROM stage3_fullroles ORDER BY total_score ASC LIMIT 1"
                )
                row = cur.fetchone()
                if row:
                    best_sel_json, best_total, best_bic, best_pen = row

            elif "role_scan" in tbls:
                # fallback: role_scan stores the full selection too (sel_after_json)
                cur.execute(
                    "SELECT sel_after_json, score_after, bic_after, penalty_after FROM role_scan ORDER BY score_after ASC LIMIT 1"
                )
                row = cur.fetchone()
                if row:
                    best_sel_json, best_total, best_bic, best_pen = row

            else:
                raise RuntimeError(
                    f"[plot_best_stage3_enumeration] No usable tables found in {stage3_sqlite_path}. Tables={sorted(tbls)}")
        finally:
            con.close()

    if best_sel_json is None:
        if stage3_best_csv_path is None or (not os.path.exists(stage3_best_csv_path)):
            raise RuntimeError(
                "[plot_best_stage3_enumeration] Could not find best selection in sqlite or csv."
            )
        df = pd.read_csv(stage3_best_csv_path)
        if len(df) == 0:
            raise RuntimeError("[plot_best_stage3_enumeration] Best CSV is empty.")
        r0 = df.iloc[0]
        best_sel_json = r0.get("sel_json", None)
        best_total = float(r0.get("total_score", np.nan))
        best_bic = float(r0.get("bic", np.nan))
        best_pen = float(r0.get("penalty", np.nan))

    if best_sel_json is None or (not isinstance(best_sel_json, str)) or (len(best_sel_json.strip()) == 0):
        raise RuntimeError("[plot_best_stage3_enumeration] sel_json missing/empty for best row.")

    try:
        sel = json.loads(best_sel_json)
    except Exception as e:
        raise RuntimeError(f"[plot_best_stage3_enumeration] Failed to json.loads(sel_json): {e}")

    # ---- Build x, baseline, y_corr, y_al_fix using the SAME pipeline helpers ----
    # Ensure build_y_corr_wo_al resolves the correct DAT file for this out_prefix
    globals()["_STAGE3_OUT_PREFIX"] = out_prefix
    x, baseline, y_corr, d0_al2o3, y_al_fix, y_corr_wo_al = build_y_corr_wo_al()

    y_exp = baseline + y_corr

    # ---- Sum non-anchor peaks by phase ----
    phase_sums = {}
    y_vox_sum = np.zeros_like(x, dtype=float)
    n_used = 0

    # selection is a list of dict peaks (your format)
    for pk in sel:
        if not isinstance(pk, dict):
            continue
        ph = str(pk.get("phase", "")).strip().lower()
        if ph == "al2o3":
            continue

        cen = float(pk.get("center", np.nan))
        sig = float(pk.get("sigma", np.nan))
        gam = float(pk.get("gamma", np.nan))
        coef = float(pk.get("coef", np.nan))
        rel = float(pk.get("rel", 1.0))

        if (not np.isfinite(cen)) or (not np.isfinite(sig)) or (not np.isfinite(gam)) or (not np.isfinite(coef)) or (not np.isfinite(rel)):
            raise RuntimeError(f"[plot_best_stage3_enumeration] Non-finite peak params: {pk}")
        if sig <= 0.0 or gam <= 0.0:
            raise RuntimeError(f"[plot_best_stage3_enumeration] Invalid widths (<=0) for peak: {pk}")

        # CRITICAL: PeakDecon7.peak_profile expects delta = x - center
        ypk = (coef * rel) * np.asarray(P.peak_profile(x - cen, sig, gam), float)
        y_vox_sum += ypk

        if ph not in phase_sums:
            phase_sums[ph] = np.zeros_like(x, dtype=float)
        phase_sums[ph] += ypk
        n_used += 1

    if n_used == 0:
        raise RuntimeError("[plot_best_stage3_enumeration] No non-anchor peaks in best selection (nothing to plot).")

    y_fit_total = baseline + y_al_fix + y_vox_sum

    # ---- Plot (Stage-2 style) ----
    plt.figure(figsize=(14, 7))
    plt.plot(x, y_exp, label="Experimental")
    plt.plot(x, baseline, label="Baseline")
    plt.plot(x, y_fit_total, label="Fit (Stage-3 best)")

    # phase sums (sorted for stable legend)
    for ph in sorted(phase_sums.keys()):
        plt.plot(x, phase_sums[ph], label=f"{ph} sum")

    plt.plot(x, y_al_fix, label="al2o3 sum")

    ttl = f"{out_prefix} | Stage-3 best"
    if best_total is not None:
        ttl += f" | total={best_total:.3f}"
    if best_bic is not None:
        ttl += f" | BIC={best_bic:.3f}"
    if best_pen is not None:
        ttl += f" | pen={best_pen:.3f}"
    plt.title(ttl)

    plt.xlabel(r"2$\theta$ (deg)")
    plt.ylabel("Intensity (counts)")
    plt.legend(loc="upper left")
    plt.tight_layout()

    plt.savefig(save_png_path, dpi=160)
    if show:
        plt.show()
    plt.close()

    print(f"[Stage3] wrote plot -> {save_png_path}")
    return save_png_path


def build_role_slot_templates_from_stage2_seed(sel_seed: List[dict],
                                              role_banks: Dict[str, List[dict]],
                                              roles: List[str],
                                              k_vec: List[int],
                                              d0_star: float) -> Dict[str, dict]:
    """Build *absolute-center* slot templates from the Stage-2 winner seed selection (STRICT).

    STRICT MODE:
      - Requires the seed to provide exactly k peaks for every role (no bank fallbacks).
    """
    out: Dict[str, dict] = {}

    seed_by_role: Dict[str, List[dict]] = {str(r): [] for r in (roles or [])}
    for pk in (sel_seed or []):
        rk = str(pk.get("role", ""))
        if rk in seed_by_role:
            seed_by_role[rk].append(pk)

    for role_name, k_need in zip(roles, k_vec):
        role_key = str(role_name)
        k_need = int(k_need)

        peaks = list(seed_by_role.get(role_key, []) or [])
        if len(peaks) != k_need:
            raise RuntimeError(
                f"[Stage3 strict] Stage-2 winner seed missing/extra peaks for role={role_key}: "
                f"need k={k_need}, have {len(peaks)}. Refusing bank fallback."
            )

        def _cabs(p: dict) -> float:
            if "base_center" not in p:
                raise RuntimeError(f"[Stage3 strict] seed peak missing base_center: {p}")
            if "micro_shift" not in p:
                raise RuntimeError(f"[Stage3 strict] seed peak missing micro_shift: {p}")
            base = float(p.get("base_center", 0.0))
            ms = float(p.get("micro_shift", 0.0) or 0.0)
            return base + float(d0_star) + ms

        peaks_sorted = sorted(peaks, key=_cabs)

        centers_abs: List[float] = []
        sig0_list: List[float] = []
        gam0_list: List[float] = []

        for j in range(k_need):
            p = peaks_sorted[j]
            cabs = float(_cabs(p))

            s0 = p.get("sigma", p.get("sigma0", float("nan")))
            g0 = p.get("gamma", p.get("gamma0", float("nan")))
            try:
                s0 = float(s0)
            except Exception:
                s0 = float("nan")
            try:
                g0 = float(g0)
            except Exception:
                g0 = float("nan")

            if (not (s0 > 0.0 and g0 > 0.0)) or (not (s0 == s0 and g0 == g0)):
                s0, g0 = P.widths_at_tth(float(cabs))
                s0, g0 = float(s0), float(g0)

            centers_abs.append(float(cabs))
            sig0_list.append(float(s0))
            gam0_list.append(float(g0))

        out[role_key] = {"center_abs": centers_abs, "sigma0": sig0_list, "gamma0": gam0_list}

    return out


def main():
    import argparse, os, json, sqlite3, csv
    import itertools
    import numpy as np
    from itertools import combinations

    ap = argparse.ArgumentParser()
    ap.add_argument("--out_prefix", default="", help="Stage-2 output prefix (auto if blank).")
    ap.add_argument("--w_bic", type=float, default=None)
    ap.add_argument("--w_pen", type=float, default=None)

    ap.add_argument("--sweeps", type=int, default=8)
    ap.add_argument("--allow_swaps", action="store_true")
    ap.add_argument("--verbose_dyn", action="store_true")

    ap.add_argument("--cap_total", type=int, default=0, help="Global cap on full assignments (0=no cap).")
    ap.add_argument("--commit_every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bestN", type=int, default=5000, help="Write top-N rows (lowest score_after) to CSV (0=skip).")
    ap.add_argument("--cif_topk", type=int, default=5, help="Top-K nearest CIF simpletons per frozen slot for enumeration (0=disable).")

    args = ap.parse_args()

    cif_topk = int(getattr(args, "cif_topk", 0) or 0)
    cif_mode = bool(cif_topk > 0)
    if cif_mode:
        # Keep Stage-2 baseline geometry fixed (no Stage-3 dynamics that move centers)
        args.sweeps = 0

    out_prefix = _resolve_out_prefix(str(args.out_prefix))
    globals()["_STAGE3_OUT_PREFIX"] = out_prefix
    w_bic = float(args.w_bic) if args.w_bic is not None else float(getattr(P, "STAGE2_W_BIC", 1.0))
    w_pen = float(args.w_pen) if args.w_pen is not None else float(getattr(P, "STAGE2_W_PENALTY", 1.0))

    win = read_stage2_winner_blueprint(out_prefix)

    bp_rank = int(win["bp_rank"])
    roles = [str(r) for r in win["roles"]]
    k_vec = [int(k) for k in win["k_vec"]]
    d0_init = float(win["d0"])
    tile_path = str(win["tile_path"])
    tile_id = str(win["tile_id"])
    winner_labeling_idx = int(win["stage2_best_labeling_idx"])

    print(f"[Stage3] OUT_PREFIX = {out_prefix}")
    print(f"[Stage3] Winner blueprint: bp_rank={bp_rank}")
    print(f"[Stage3] roles={roles}")
    print(f"[Stage3] k_vec={k_vec}")
    print(f"[Stage3] d0_init(frozen)={d0_init:.6f}")
    print(f"[Stage3] tile_path={tile_path}")
    print(f"[Stage3] tile_id={tile_id}")
    print(f"[Stage3] Stage-2 winner labeling_idx={winner_labeling_idx}")
    print(f"[Stage3] weights: W_BIC={w_bic}  W_PEN={w_pen}")

    # Data
    x, baseline, y_corr, d0_al2o3, y_al_fix, y_corr_wo_al = build_y_corr_wo_al()

    # Banks
    role_banks = load_role_banks_for_bp(tile_path, tile_id)

    # --- FIX: reconcile Stage-2 short role keys (e.g. "OBS") with tile bank keys
    #          that are often tuple-like strings (e.g. "('OBS', 38.24)").
    for r in roles:
        rr = str(r)
        cur = role_banks.get(rr, []) or []
        if len(cur) > 0:
            continue

        merged = []
        for k, lst in (role_banks or {}).items():
            ks = str(k)

            # Match tuple-like role keys whose first token equals rr
            # Handles: "('OBS', 38.24)" or '("OBS", 38.24)' or "(OBS, 38.24)"
            if ks.startswith("("):
                if (f"'{rr}'" in ks) or (f"\"{rr}\"" in ks) or (ks.lstrip().startswith(f"({rr},")) or (
                ks.lstrip().startswith(f"({rr})")):
                    merged.extend(list(lst or []))

        if len(merged) > 0:
            # Deduplicate merged candidates stably (prefer sid; else phase/hkl/base_center)
            seen = set()
            ded = []
            for pk in merged:
                sid = str(pk.get("sid", "") or "").strip()
                if sid:
                    key = ("sid", sid)
                else:
                    try:
                        bc = float(pk.get("base_center", float("nan")))
                    except Exception:
                        bc = float("nan")
                    key = ("ph", str(pk.get("phase", "")).lower(), str(pk.get("hkl", "")), f"{bc:.12f}")
                if key in seen:
                    continue
                seen.add(key)
                ded.append(pk)

            ded.sort(key=lambda d: int(d.get("bank_idx", 10 ** 9)))
            role_banks[rr] = ded
    # --- end FIX ---

    for r, k in zip(roles, k_vec):
        n = len(role_banks.get(str(r), []) or [])
        print(f"[Stage3] bank[{r}] size={n}  (need k={k})")
        if k < 0 or k > n:
            raise RuntimeError(f"Role bank too small: role={r} need k={k} have n={n}")

    # Optional Stage-2 seed
    # Stage-2 winner seed (STRICT: import fitted slot geometry from tiles; no fallbacks)
    sel_seed = load_stage2_selection_seed(
        out_prefix, bp_rank, winner_labeling_idx,
        tile_path=tile_path, tile_id=tile_id, d0_star=d0_init
    )

    # --- FIX: normalize tuple-like role strings in Stage-2 seed to match winner 'roles' ---
    # Example: "('FREE', 41.59)"  ->  "FREE"
    role_set = set(str(r) for r in (roles or []))

    def _short_role_key(role_str: str) -> str:
        s = str(role_str or "").strip()
        if not s:
            return s
        if s.startswith("("):
            # Try quoted first token: ('OBS', 38.24) or ("OBS", 38.24)
            m = re.search(r"^\(\s*['\"]([^'\"]+)['\"]", s)
            if m:
                return m.group(1).strip()
            # Try bare token: (OBS, 38.24)
            m = re.search(r"^\(\s*([A-Za-z0-9_]+)\s*(?:,|\))", s)
            if m:
                return m.group(1).strip()
        return s

    for pk in (sel_seed or []):
        rr0 = str(pk.get("role", "") or "")
        rr1 = _short_role_key(rr0)
        if rr1 in role_set and rr1 != rr0:
            pk["role"] = rr1
    # --- end FIX ---

    # Validate seed completeness per role (must match k_vec exactly)
    need_total = int(sum(int(k) for k in (k_vec or [])))
    if len(sel_seed) != need_total:
        raise RuntimeError(
            f"[Stage3 strict] Stage-2 seed size mismatch: need {need_total} peaks (sum(k_vec)), "
            f"got {len(sel_seed)}. Refusing fallback."
        )
    for r, k in zip(roles, k_vec):
        rk = str(r)
        kk = int(k)
        cnt = sum(1 for pk in sel_seed if str(pk.get("role", "")) == rk)
        if cnt != kk:
            raise RuntimeError(
                f"[Stage3 strict] Stage-2 seed role count mismatch for role={rk}: "
                f"need k={kk}, got {cnt}. Refusing fallback."
            )

    # Stage-3 DB
    out_db = f"{out_prefix}_stage3_fullroles.sqlite"

    overwrite = (not bool(args.resume))
    try:
        con = init_stage3_db(out_db, overwrite=overwrite)
    except TypeError:
        con = init_stage3_db(out_db)

    cur = con.cursor()

    meta_pairs = {
        "out_prefix": out_prefix,
        "bp_rank": str(bp_rank),
        "roles": json.dumps(roles),
        "k_vec": json.dumps(k_vec),
        "d0_init": str(d0_init),
        "tile_path": tile_path,
        "tile_id": tile_id,
        "stage2_best_labeling_idx": str(winner_labeling_idx),
        "w_bic": str(w_bic),
        "w_pen": str(w_pen),
        "sweeps": str(int(args.sweeps)),
        "allow_swaps": str(bool(args.allow_swaps)),
        "cap_total": str(int(args.cap_total)),
        "cif_topk": str(int(cif_topk)),
    }
    for k, v in meta_pairs.items():
        try:
            cur.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (str(k), str(v)))
        except Exception:
            cur.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (str(k), str(v)))
    con.commit()

    # Track best
    best_total = float("inf")
    best_bic = float("nan")
    best_pen = float("nan")
    best_sel = None
    best_terms = {}

    # Resume best
    if bool(args.resume):
        try:
            row = cur.execute(
                "SELECT total_score, bic, penalty, sel_json, pen_terms_json FROM best ORDER BY total_score ASC LIMIT 1"
            ).fetchone()
            if row:
                best_total = float(row[0])
                best_bic = float(row[1]) if row[1] is not None else float("nan")
                best_pen = float(row[2]) if row[2] is not None else float("nan")
                best_sel = json.loads(row[3]) if row[3] else None
                best_terms = json.loads(row[4]) if row[4] else {}
                print(f"[Stage3] RESUME: best_total(from db)={best_total:.6f}")
        except Exception:
            pass

    # Initialize best from seed
    if not (best_sel and best_total < float("inf")):
        if isinstance(sel_seed, list) and len(sel_seed) > 0:
            seed0 = [dict(pk) for pk in sel_seed]
            t0, b0, p0, terms0, sel_fit0 = _score_sel(x, y_corr_wo_al, seed0, d0_init, w_bic, w_pen)

            if int(args.sweeps or 0) > 0:
                try:
                    sel_fit0, t0, b0, p0, terms0 = refine_sel_slow(
                        x, y_corr_wo_al, sel_fit0, roles, d0_init,
                        int(args.sweeps), w_bic, w_pen,
                        bool(args.allow_swaps), bool(args.verbose_dyn)
                    )
                except Exception:
                    pass

            best_total = float(t0)
            best_bic = float(b0)
            best_pen = float(p0)
            best_sel = [dict(pk) for pk in sel_fit0]
            best_terms = dict(terms0) if isinstance(terms0, dict) else {}
            print(f"[Stage3] initial(best from Stage-2 seed) total={best_total:.6f}  bic={best_bic:.6f}  pen={best_pen:.6f}")
        else:
            best_total = float("inf")
            best_bic = float("nan")
            best_pen = float("nan")
            best_sel = None
            best_terms = {}

    # Slot templates
    slot_tpl = build_role_slot_templates_from_stage2_seed(
        sel_seed=sel_seed,
        role_banks=role_banks,
        roles=roles,
        k_vec=k_vec,
        d0_star=d0_init,
    )

    # Precompute per-role combo lists (NO repeats; orderless within each role)
    combos_by_role = []

    if cif_mode:
        print(f"[Stage3] CIF-nearest enumeration: cif_topk={cif_topk}  (peaks frozen; sweeps=0)")

        import pandas as pd, heapq

        # Rebuild global CIF simpleton pool (Stage-1 style templates)
        cif_list = getattr(P, "CIF_FILES", None)
        if not cif_list:
            raise RuntimeError("[Stage3] PeakDecon7.CIF_FILES not found; cannot rebuild CIF simpletons for enumeration.")
        cif_base = os.path.dirname(getattr(P, "__file__", "")) or ""
        all_lines = []
        for cif in cif_list:
            path = cif
            if (not os.path.exists(path)) and cif_base:
                path = os.path.join(cif_base, cif)
            if not os.path.exists(path):
                raise RuntimeError(f"[Stage3] Missing CIF file: {path}")
            all_lines.append(P.cif_lines(path, P.WAVELENGTH, P.TTH_MIN, P.TTH_MAX, P.INTENSITY_CUTOFF))

        lines_all = pd.concat(all_lines, ignore_index=True)
        try:
            lines_all["phase"] = lines_all["phase"].astype(str).str.lower()
        except Exception:
            pass

        simpletons = P.build_simpletons(lines_all, x, y_corr_wo_al) or []
        if len(simpletons) == 0:
            raise RuntimeError("[Stage3] CIF simpleton pool is empty; cannot do cif_topk enumeration.")

        sid_fn = getattr(P, "_simpleton_sid", None)

        # Pack as (pred_abs_center, pk_dict) for fast nearest search
        cand_pack = []
        bank_i = 0
        for t in simpletons:
            try:
                if len(t.get("pred_tth", [])) != 1:
                    continue
                ph = str(t.get("phase", "")).lower()
                if ph == "al2o3":
                    continue
                tt = float(t["pred_tth"][0])
                rr = float((t.get("pred_rel", [1.0]) or [1.0])[0])
                hkl = str((t.get("pred_hkl", [""]) or [""])[0])

                pkc = {
                    "phase": ph,
                    "hkl": hkl,
                    "base_center": tt,
                    "micro_shift": 0.0,
                    "rel": rr,
                    "tpl_id": str(t.get("id", "")),
                    "tpl_r": float(t.get("r", 1.0)),
                    "bank_idx": int(bank_i),
                }
                bank_i += 1
                if callable(sid_fn):
                    pkc["sid"] = str(sid_fn(pkc))

                pred_abs = float(tt + float(d0_init))
                cand_pack.append((pred_abs, pkc))
            except Exception:
                continue

        if len(cand_pack) == 0:
            raise RuntimeError("[Stage3] CIF simpleton pool produced no usable candidates.")

        # Build ordered-slot combos per role: (slot0 choice, slot1 choice, ...), enforcing no repeats.
        for role_name, k_need in zip(roles, k_vec):
            role_key = str(role_name)
            k_need = int(k_need)

            tpl = slot_tpl.get(role_key, None)
            if not tpl:
                raise RuntimeError(f"[Stage3] Missing slot template for role={role_key}")

            tgt_centers_abs = list(tpl.get("center_abs", []) or [])
            if len(tgt_centers_abs) != k_need:
                raise RuntimeError(
                    f"[Stage3] Slot template mismatch for role={role_key}: need k={k_need}, have {len(tgt_centers_abs)}"
                )

            slot_lists = []
            for cabs in tgt_centers_abs:
                top = heapq.nsmallest(int(cif_topk), cand_pack, key=lambda z: abs(float(cabs) - float(z[0])))
                if not top:
                    raise RuntimeError(f"[Stage3] No CIF candidates found for role={role_key} slot center={cabs}")
                slot_lists.append([dict(pk) for _, pk in top])

            combos = []
            for tup in itertools.product(*slot_lists):
                # disallow repeats (sid preferred; fallback id)
                seen_ids = set()
                ok = True
                for pk in tup:
                    sid = str(pk.get("sid", "")).strip()
                    if not sid:
                        sid = f"{pk.get('phase','')}|{pk.get('hkl','')}|{float(pk.get('base_center',np.nan)):.6f}"
                    if sid in seen_ids:
                        ok = False
                        break
                    seen_ids.add(sid)
                if not ok:
                    continue
                combos.append(tuple(tup))

            combos_by_role.append(combos)

            # For visibility / existing prints: replace role_banks[role] with the union of its slot-wise topK candidates
            union = []
            seen = set()
            for lst in slot_lists:
                for pk in lst:
                    sid = str(pk.get("sid", "")).strip()
                    if not sid:
                        sid = f"{pk.get('phase','')}|{pk.get('hkl','')}|{float(pk.get('base_center',np.nan)):.6f}"
                    if sid in seen:
                        continue
                    seen.add(sid)
                    union.append(pk)
            role_banks[role_key] = union

    else:
        for role_name, k_need in zip(roles, k_vec):
            bank0 = list(role_banks.get(str(role_name), []) or [])
            k_need = int(k_need)

            # dedupe within role (sid preferred; else phase/hkl/base_center)
            seen = set()
            bank = []
            for pk in bank0:
                sid = str(pk.get("sid", "") or "").strip()
                if sid:
                    key = ("sid", sid)
                else:
                    try:
                        bc = float(pk.get("base_center", float("nan")))
                    except Exception:
                        bc = float("nan")
                    key = ("ph", str(pk.get("phase", "")).lower(), str(pk.get("hkl", "")), f"{bc:.12f}")
                if key in seen:
                    continue
                seen.add(key)
                bank.append(pk)

            if k_need <= 1:
                combos = [(pk,) for pk in bank]
            else:
                combos = list(itertools.combinations(bank, k_need))
            combos_by_role.append(combos)

    total_assignments = 1
    for combos in combos_by_role:
        total_assignments *= max(1, len(combos))

    print(f"[Stage3] FULL enumeration across all roles: total_assignments={total_assignments} cap_total={args.cap_total or 'none'}")

    commit_every = max(1, int(args.commit_every))
    cap_total = int(args.cap_total or 0)
    sweeps = int(args.sweeps or 0)
    allow_swaps = bool(args.allow_swaps)
    verbose_dyn = bool(args.verbose_dyn)

    inserted = 0
    labeling_idx = -1

    for assignment in itertools.product(*combos_by_role):
        labeling_idx += 1
        if cap_total and labeling_idx >= cap_total:
            break

        # Build trial selection from this full assignment.
        # CRITICAL: force each role-slot to the frozen Stage-2 observed center.
        sel_trial = []
        for role_name, role_assignment in zip(roles, assignment):
            role_key = str(role_name)
            tpl = slot_tpl.get(role_key, None)
            if not tpl:
                raise RuntimeError(f"[Stage3] Missing slot template for role={role_key}")

            tgt_centers_abs = list(tpl.get("center_abs", []) or [])
            tgt_sig0 = list(tpl.get("sigma0", []) or [])
            tgt_gam0 = list(tpl.get("gamma0", []) or [])

            # assign slots left-to-right (stable) based on CIF base_center
            if cif_mode:
                cand_list = list(role_assignment)
            else:
                cand_list = sorted(list(role_assignment), key=lambda p: float(p.get("base_center", 0.0)))
            if len(cand_list) != len(tgt_centers_abs):
                cand_list = cand_list[:len(tgt_centers_abs)]

            for j, pk in enumerate(cand_list):
                pk2 = dict(pk)
                pk2["role"] = role_key
                pk2["slot"] = int(j)
                if "base_center" not in pk2:
                    raise RuntimeError(f"[Stage3] Bank/seed peak missing base_center: {pk2}")
                base_c = float(pk2["base_center"])

                # Force absolute center match to the Stage-2 seed slot center
                pk2["micro_shift"] = float(tgt_centers_abs[j]) - (base_c + float(d0_init))

                # Freeze width seeds per slot (Stage-2 widths if available)
                pk2["sigma0"] = float(tgt_sig0[j])
                pk2["gamma0"] = float(tgt_gam0[j])
                pk2["sigma"] = float(tgt_sig0[j])
                pk2["gamma"] = float(tgt_gam0[j])

                sel_trial.append(pk2)

        score_before, bic_before, pen_before, terms_before, sel_fit0 = _score_sel(
            x, y_corr_wo_al, sel_trial, d0_init, w_bic, w_pen
        )

        if sweeps > 0:
            import inspect
            sig = inspect.signature(refine_sel_slow).parameters
            kw = {}

            if "x" in sig:
                kw["x"] = x
            if "y_corr_wo_al" in sig:
                kw["y_corr_wo_al"] = y_corr_wo_al

            if "sel" in sig:
                kw["sel"] = sel_fit0
            elif "sel0" in sig:
                kw["sel0"] = sel_fit0

            if "roles" in sig:
                kw["roles"] = roles

            if "d0_star" in sig:
                kw["d0_star"] = d0_init
            elif "d0" in sig:
                kw["d0"] = d0_init

            if "w_bic" in sig:
                kw["w_bic"] = w_bic
            if "w_pen" in sig:
                kw["w_pen"] = w_pen

            if "sweeps" in sig:
                kw["sweeps"] = sweeps

            if "allow_swaps" in sig:
                kw["allow_swaps"] = allow_swaps

            if "verbose" in sig:
                kw["verbose"] = verbose_dyn
            elif "verbose_dyn" in sig:
                kw["verbose_dyn"] = verbose_dyn

            try:
                sel_after, score_after, bic_after, pen_after, terms_after = refine_sel_slow(**kw)
            except TypeError:
                sel_after, score_after, bic_after, pen_after, terms_after = refine_sel_slow(
                    x, y_corr_wo_al, sel_fit0, roles, d0_init, sweeps, w_bic, w_pen, allow_swaps, verbose_dyn
                )
        else:
            sel_after = sel_fit0
            score_after = score_before
            bic_after = bic_before
            pen_after = pen_before
            terms_after = terms_before

        accepted = 0
        if float(score_after) < float(best_total) - 1e-12:
            accepted = 1
            best_total = float(score_after)
            best_bic = float(bic_after)
            best_pen = float(pen_after)
            best_sel = [dict(pk) for pk in sel_after]
            best_terms = dict(terms_after) if isinstance(terms_after, dict) else {}
            print(f"[Stage3]   ACCEPT labeling={labeling_idx} best_total={best_total:.6f}  bic={best_bic:.6f}  pen={best_pen:.6f}")

        sids = []
        phkl = []
        for pk in sel_after:
            sids.append(str(pk.get("sid", "")))
            ph = str(pk.get("phase", "")).lower()
            hk = str(pk.get("hkl", ""))
            phkl.append(f"{ph}{hk}")

        kleft_val = 0.0
        if isinstance(terms_after, dict):
            try:
                kleft_val = float(terms_after.get("kleft", 0.0))
            except Exception:
                kleft_val = 0.0

        cur.execute(
            "INSERT OR REPLACE INTO role_scan("
            "pass_idx, role, combo_idx, combo_sids, combo_phase_hkl, "
            "accepted, score_before, score_after, bic_after, penalty_after, k_left, pen_terms_json, sel_after_json"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                0,
                "__ALL__",
                int(labeling_idx),
                "|".join(sids),
                "|".join(phkl),
                int(accepted),
                float(score_before),
                float(score_after),
                float(bic_after),
                float(pen_after),
                float(kleft_val),
                json.dumps(terms_after if isinstance(terms_after, dict) else {}),
                json.dumps(sel_after),
            ),
        )

        inserted += 1
        if inserted % commit_every == 0:
            con.commit()

    con.commit()

    # Keep best table (authoritative best)
    if best_sel is not None:
        cur.execute(
            "INSERT OR REPLACE INTO best(pass_idx,total_score,bic,penalty,sel_json,pen_terms_json) VALUES (?,?,?,?,?,?)",
            (0, float(best_total), float(best_bic), float(best_pen), json.dumps(best_sel), json.dumps(best_terms)),
        )
        con.commit()

    con.close()
    print(f"[Stage3] DONE. best_total={best_total:.6f}  bic={best_bic:.6f}  pen={best_pen:.6f}")
    print(f"[Stage3] wrote SQLite -> {out_db}")

    # Optional CSV export (FIXED: export enumerations only; excludes any synthetic rows)
    bestN = int(args.bestN or 0)
    if bestN > 0:
        con2 = sqlite3.connect(out_db)
        try:
            rows = con2.execute(
                "SELECT pass_idx, role, combo_idx, combo_sids, combo_phase_hkl, accepted, "
                "score_before, score_after, bic_after, penalty_after, k_left, pen_terms_json, sel_after_json "
                "FROM role_scan "
                "WHERE role='__ALL__' AND combo_idx >= 0 "
                "ORDER BY score_after ASC, combo_idx ASC LIMIT ?",
                (bestN,),
            ).fetchall()
        finally:
            con2.close()

        out_csv = f"{out_prefix}_stage3_best{bestN}.csv"

        def _loads(s):
            try:
                return json.loads(s) if s else {}
            except Exception:
                return {}

        headers = [
            "pass_idx", "role", "combo_idx", "combo_sids", "combo_phase_hkl", "accepted",
            "score_before", "score_after", "bic_after", "penalty_after", "k_left", "pen_terms_json", "sel_after_json",
            "pen_weak", "pen_phases", "pen_rolesplits", "pen_ms", "pen_fwhm", "pen_shrink", "pen_instr", "pen_barrier",
            "pen_kleft"
        ]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(headers)
            for r in rows:
                d = _loads(r[11])
                w.writerow(list(r) + [
                    float(d.get("weak", 0.0)),
                    float(d.get("phase_count", 0.0)),
                    float(d.get("rolesplits", 0.0)),
                    float(d.get("ms", 0.0)),
                    float(d.get("fwhm_over", 0.0)),
                    float(d.get("shrink", 0.0)),
                    float(d.get("instr", 0.0)),
                    float(d.get("barrier", 0.0)),
                    float(d.get("kleft", 0.0)),
                ])

        print(f"[Stage3] wrote best{bestN} CSV -> {out_csv}")

    plot_best_stage3_enumeration(out_prefix)



if __name__ == "__main__":
    main()