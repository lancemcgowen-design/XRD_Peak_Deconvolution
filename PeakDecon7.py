#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Superposition Objective Lens for BIC Improvement

import os, warnings, time, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt, pi
from typing import Dict, Tuple, List
from scipy.signal import find_peaks
from scipy.optimize import nnls, least_squares, minimize
from scipy.special import wofz
from numpy.linalg import pinv
from pymatgen.core import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

# ============================ FILES ============================
DAT_FILE = "3162026.ras"
CIF_FILES = ["al2o3.cif","v2o3.cif","v3o5.cif","v4o7.cif","v5o9.cif","v6o11.cif","v7o13.cif"]
OUT_PREFIX = "al2o3_priority_sparse_lexi"
TTH_MIN, TTH_MAX = 36.0, 43.0
WAVELENGTH = 1.5406

# ===================== ε-PARETO / VETO / ELBOW =================
EPS_BIC_GATE = 14.0
EPS_BIC_DOM = 4.0
EPS_PENALTY_FRAC = 0.25
VETO_NPEAKS_MAX = 5
VETO_NPHASES_MAX = 3
VETO_MS_MEDIAN_MAX= 0.03
VETO_MS_MAX_MAX = 0.08
VETO_FWHM_CV_MAX = 0.60
ELBOW_DBIC_FOR_MORE_PEAKS = 2.0

# ===== Observed-peak picking / matching =====
OBS_MIN_PEAK_SEP = 0.05
OBS_MATCH_TOL = 0.07
COMPLIANCE_ALPHA = 0.5

# ======================== TEMPLATES / BEAM =====================
# Wider branching if BEAM is in play (Stage-2).
BEAM_WIDTH = 64        # ↑ from 30
BEAM_TOP_ACTIONS = 12  # ↑ from 7
BEAM_MAX_TEMPLATES= 3  # ↑ from 2
ORIENTATION_GRID = [0.6,0.8,1.0,1.2,1.5,1.8]
WIDTH_SCALE_GRID = [0.85, 1.00, 1.25]
TEMPLATE_STRONG_REL = 0.001
TEMPLATE_TOP_L = 6
TEMPLATE_K_PER_PHASE= 56  # ↑ from 50
TEMPLATE_SIG_ROUND = 0.010
PERPHASE_JACCARD = 0.99
CROSS_JACCARD_MAX = 0.90
MICRO_SHIFT_GRID = [-0.03,-0.02,-0.01,0.0,0.01,0.02,0.03]
LAST_ROLE_EXPORT = {}

STAGE2_ENUM_FULL_TOP_BP_BY_TOTAL_FRAC = 0.01
# ===== Stage-1 tile competition (forward selection / beam layers) =====
STAGE1_COMP_POOL = 600           # ↑ from 240 (more tiles compete)
STAGE1_FWD_MAX_STEPS = 14        # ↑ from 10 (deeper per-seed path)
STAGE1_FWD_DBIC_MIN = 0.40       # slightly stronger entry gate (reactive tuning below)
STAGE1_PRUNE_DBIC_DROP = 0.25
STAGE1_FWD_COLLINEARITY = 0.995
STAGE1_KEEP_PATH = True          # emit every prefix (feed Stage-2)

# ---- Reactive gating (used by the layered/beam Stage-1 path) ----
STAGE1_REACTIVE_GATE = True
STAGE1_TARGET_ACCEPT_RATE = 0.33  # aim 1/3 children accepted after post-refine
STAGE1_GATE_RANGE = (0.25, 0.85)
STAGE1_GATE_ADAPT = 0.08         # step to push DBIC_MIN up/down per layer
STAGE1_LAYER_BEAM = 16           # max parents kept per layer (global cap)
STAGE1_LAYER_TOP_ACTIONS = 8     # max children evaluated per parent per layer


STAGE2_KEEP_TOP_FRAC_PER_BP = 0.01   # 1% per blueprint (default)
STAGE2_KEEP_TOP_MIN_PER_BP  = 20     # at least this many per bp
STAGE2_KEEP_TOP_MAX_PER_BP  = 20000  # 0 ⇒ no max
SOLBI_EFFORT = 10.0



# ---- Legacy VOx gate (kept for backward compat; usually bypassed) ----
STAGE1_DBIC_MIN = 0.05
STAGE1_EXP_POWER_MIN = 0.002
STAGE1_MIN_KEEP = 16

# ---- Hand-off to Stage-2 ----
STAGE2_FROM_ROLE_BLUEPRINT = True
STAGE2_KEEP_TOP_LINEAR = None    # None = keep all into Stage-2 sort
STAGE2_NO_GATES = True           # score first, filter later

globals()["ROLESPLIT_MAX_PEAKS"] = 8
# ===== HARD 41.5° SEPARATOR =====
SPLIT_TTH = 41.5
AL2O3_SPLIT_CENTER = None
def allowed_by_separator(phase: str, tth: float) -> bool:
    """Hard barrier: all non-Al2O3 peaks must be strictly left of 41.5°."""
    ph = str(phase).lower()
    if ph == "al2o3":
        return True
    return float(tth) < float(SPLIT_TTH) - 1e-9

# ===== PRIORITY =====
PRIORITY_ORDER = ["v2o3","v4o7","v5o9","v6o11","v7o13","v3o5"]
PHASE_START = {"v2o3":-40.0,"v4o7":-30.0,"v5o9":-14.0,"v6o11":-7.0,"v7o13":-3.0,"v3o5":+30.0}
PHASE_PERPEAK = {"v2o3":-10.0,"v4o7":-7.0,"v5o9":-3.5,"v6o11":-1.8,"v7o13":-1.0,"v3o5":+9.0}
MISSING_HIGHER = {"v4o7":+6.0,"v5o9":+6.0,"v6o11":+6.0,"v7o13":+5.0,"v3o5":+14.0}
DR_ALPHA = {"v2o3":0.5,"v4o7":0.6,"v5o9":0.9,"v6o11":1.1,"v7o13":1.3,"v3o5":2.2}
PHASE_EXTRA_GAIN = {"v2o3":0.0,"v4o7":0.0,"v5o9":1.0,"v6o11":2.0,"v7o13":3.0,"v3o5":6.0}
COUNT_WEIGHT = 2.4  # ↑ slightly
MIX_WEIGHT = 5.8    # ↑ slightly
SAME_PHASE_DISCOUNT = 1.0

STAGE2_ENUM_FULL_TOP_BP_FRAC = 0.01
# ===== Relaxed selection =====
BIC_TOL_EQ = 8.0
CHEM_SOFT_WINDOW = 12.0
CHEM_POOL_CAP = 200  # ↑

# ===== BOTTOM-UP JOIN (Stage-2 legacy path) =====
JOIN_BU_USE = True
JOIN_BU_MAX_LEVEL = 5     # ↑ deeper joins
JOIN_BU_L1_KEEP = 10000   # ↑ broader Level-1 intake
JOIN_BU_KEEP_PER_LEVEL = 100  # ↑ per-level keep
JOIN_BU_MIN_DBIC = 0.40   # a touch easier to keep borderline
JOIN_BU_SIG_ROUND = 0.018
JOIN_BU_ALLOW_SAME_PHASE= True
JOIN_BU_COL_CAP = 0.9997  # slightly stricter to avoid duplicates
JOIN_BU_PAIRWISE_MODE = "chain"
JOIN_BU_RETUNE_PASS = True
ROLESPLIT_BEAM_WIDTH = 5
ROLESPLIT_CREDIT_SCALE = 1.0

# --- Exploration/selection toggles ---
STAGE1_NO_CAPS = False
STAGE1_KEEP_ALL_R1 = True
SOLBI_CHILD_MIN_DBIC = 0.5  # monotone: child cannot worsen parent
# Stage-2: let everything score and sort
STAGE2_NO_GATES = True

# ===== STAGE SEPARATION / SNAPSHOTS =====
STAGE1_R2_MIN = 0.01
STAGE1_D0_GRID = __import__("numpy").linspace(-2.0, 2.0, 42)
STAGE1_USE_EXH = False
OUT_STAGE1_CSV = f"{OUT_PREFIX}_stage1_candidates.csv"
OUT_STAGE2_SUM = f"{OUT_PREFIX}_stage2_peaks_summary.csv"
OUT_STAGE2_SCORES = f"{OUT_PREFIX}_stage2_candidate_scores.csv"
STAGE1_GATE_VOX_ONLY= True

# ===== Optional candidate pre-tune =====
PRETUNE_CANDIDATES = True
PRETUNE_BOUNDS_MS = (-0.10, 0.10)
PRETUNE_BOUNDS_S = (0.02, 20.0)
PRETUNE_MAX_NFEV = 1200  # ↓ slightly to keep per-candidate cost in check

ROLE_W_DBIC = float(globals().get("ROLE_W_DBIC", 1.0))   # weight on (baseline_BIC - bic1)
ROLE_W_AMP  = float(globals().get("ROLE_W_AMP", 0.35))   # weight on normalized amplitude
# ===== EXHAUSTIVE SEARCH BUDGET (Stage-2 ceilings) =====
EXH_BUDGET_MIN = 0
AUTO_TUNE_BY_BUDGET= True
EXH_K_LEFT_MIN = 0
EXH_K_LEFT_MAX = 10
EXH_MAX_AL_CAND = 16     # ↑
EXH_PER_PHASE_LIMIT= 800 # ↑ ~5x
EXH_MAX_VOX_TOTAL = 100 # ↑ ~5x
EXH_USE_MICRO_SHIFT= True
EXH_SHIFT_SCAN = __import__("numpy").linspace(-2.0, 2.0, 402)
EXH_MAX_COMBOS = 40_000_000  # ↑ 5× from 8M

# ===== PEAK MODEL / WIDTHS / LOG LOSS =====
PROFILE = "voigt"  # or "tch"
USE_CAGLIOTI = True
U,V,W = 8e-4, 6e-4, 1.0e-3
X,Y = 1.0e-3, 0.0
MIN_FWHM = 0.02
FWHM_CAP = 5

# ===== Template retention / provenance =====
KEEP_PER_PHASE_DEDUP = False
RETURN_ALL_BEAM_STATES = True
SAVE_TPL_SCOREBOARD = True
OUT_TPL_SCOREBOARD = f"{OUT_PREFIX}_tpl_scoreboard.csv"
TPL_REG = {}
TPL_NEXT_ID = 0

# ===== Stage-1 snapshots =====
STAGE1_PER_PHASE_LIMIT = 120  # ↑
STAGE1_MAX_CANDS = 4000       # ↑ (~5× downstream feed)
STAGE1_SHIFT_SCAN = __import__("numpy").linspace(-0.5, 0.5, 101)
STAGE1_CAPTURE_ALL_TRIALS = False
STAGE1_SNAPSHOT_LIMIT = 10000 # ↑

# ===== Global =====
COLLINEARITY_CAP = 0.995

# ===== SOLBI explorer (if used to seed Stage-2) =====
USE_SOLBI = True
SOLBI_RNG_SEED = 1234
SOLBI_MAX_PATTERNS = 5000  # ↑
SOLBI_SIG_ROUND = 0.005
SOLBI_MAX_RANK = 7         # ↑
SOLBI_PAIR_TRIALS = 1000   # ↑
SOLBI_NEXT_RANK_TRIALS = 1250 # ↑
SOLBI_IMPROVE_EPS = 1e-7
SOLBI_PARTIAL_R2_MIN = 2e-4
SOLBI_HIT_R2_MIN = 1e-3
SOLBI_DBIC_MIN_BASE = 0.012
SOLBI_DBIC_MIN_STEP = 0.01
SOLBI_RES_CORR_BASE = 0.032
SOLBI_RES_CORR_STEP = 0.01
SOLBI_DBIC_MIN = 0.06
SOLBI_MIN_RES_CORR = 0.03
SOLBI_SIG_INCLUDE_HKL = True

# ===== Tile quality nudges =====
FILTER_TEMPLATES_BY_COMPLIANCE = False
PHASE_TEMPLATE_KEEP_TOP_FRAC = 1.0
TILE_MIN_HITS = 0
TILE_HIT_TOL = 0.16
SINGLETON_REQUIRE_HIT = False

# ===== Magnetic refine knobs =====
ROBUST_LOSS = True  # pseudo-Huber
HUBER_DELTA_FRAC = 0.02  # ~2% IQR of y_corr

# Multistart seeds (coarse grid around anchors)
MULTISTART_D0 = [-0.04, 0.00, 0.04]
MULTISTART_MS = [-0.02, 0.00, 0.02]
MULTISTART_SCALE = [0.90, 1.00, 1.10]

# “Magnet” strength: fraction of baseline RSS allocated to anchor pull
MAGNET_W_FRAC = 0.02
ANCHOR_TOL = OBS_MATCH_TOL

# Role-tile compact parameterization
ROLEWISE_WIDTHS = True  # one scale per role (fast & stable)
ROLEWISE_MS = True      # one ms per role
ROLEWISE_D0_WINDOW= 0.35  # ± around anchor for role-tiles

# ===== Combinational limiting =====
COMB_LIMITS_ENABLED = True
COMB_PHASE_BUDGET = 9.0    # ↑ from 4.0
COMB_CORR_PERCENTILE = 95  # ↑ from 90
COMB_CORR_SAMPLE_PER_PHASE = 150  # ↑ from 60

# ===== Widths / bounds =====
FREE_WIDTH_MODE = "full"  # "full" or "scale"
SCALE_BOUNDS = (0.02, 20.0)
SIGMA_BOUNDS = (1e-4, 0.8)
GAMMA_BOUNDS = (1e-4, 0.8)

# ===== Loss transform =====
LOG10_FIT = False
LOG_EPS_STRATEGY= "percentile"
LOG_EPS_FIXED = 1.0
LOG_EPS_P = 20
AL2O3_LOCKED = None

# ===== Single-peak templates =====
INCLUDE_SINGLETON_TEMPLATES = True
SINGLETON_PER_PHASE_CAP = None

# ===== Selection / refinement / exhaustive =====
INTENSITY_CUTOFF = 1e-5
RUN_BACKWARD_PRUNE = True
MAX_PEAKS_FWD = 80     # ↑ (headroom for deeper Stage-2)
ALLOW_MICRO_SHIFT = True
SHIFT_SCAN = __import__("numpy").linspace(-2.0, 2.0, 402)
FINAL_REFINE = True
MAX_NFEV_REFINE = 3500  # ↓ faster final refine
INIT_D0 = 0.0

# ===== Score combination (legacy CSV field) =====
SCORE_COMBINE_METHOD = "rank"
SCORE_WEIGHTS = {"bic": 1.0, "priority": 1.0, "penalty": 1.0}

# ===== Penalties =====
WEAK_PHASE_MIN_FRAC   = 0.02
BARRIER_LAMBDA        = 1e4

RUN_EXHAUSTIVE        = True
EXH_K_LEFT_MIN        = 0
EXH_K_LEFT_MAX        = 10

# ---- Stage-1.5 escape-grid knobs ----
SOLBI_MS_MAX_STEP_MULT = 16.0
SOLBI_MS_FINE_STEP = 0.1

SOLBI_LN_MAX_STEP_MULT = 10.0
SOLBI_LN_FINE_STEP = 0.25
# ===== Stage-2 score weights =====
STAGE2_W_BIC     = 1.0
STAGE2_W_PENALTY = 0.1

# ===== Penalty lambdas (biased toward multi-peak, nonnegative) =====
WEAK_PHASE_LAMBDA      = 0
PHASE_COUNT_LAMBDA     = 50.0

VOX_FWHM_LAMBDA        = 0.006 #60 for default 0.006 last used
WIDTH_SHRINK_LAMBDA    = 150.0 #1500 for default 150 last used
MS_SHIFT_LAMBDA        = 0.0 #200 for default 1000 last used

INSTR_PENALTY_LAMBDA   = 0.2 #1.0 for default 0.2 last used

VOX_SIMPLETON_TTH_MAX  = 41.5
ROLESPLIT_COUNT_LAMBDA = 50.0 #150 for default

# ===== Legacy knobs → flat globals (drop-in, no functions) =====
# --- MAIN DIALS you’ll actually touch most often ---
ROLES_MAX_ROLES       = 4        # hard cap on number of anchors/roles kept (controls rolesets: 2^R - 1)
TEMPLATE_SIG_ROUND    = 0.010    # anchor clumping granularity (smaller → more anchors)
OBS_MATCH_TOL         = 0.070    # observed↔template match tolerance (smaller → fewer candidates)
USE_SOLBI             = True     # True: SOLBI explorer; False: BEAM explorer
SOLBI_MAX_PATTERNS    = 5000     # SOLBI budget
SOLBI_MAX_RANK        = 7        # max lines per candidate pattern
ROLES_CARTESIAN_CAP   = 50_000   # safety cap on Cartesian growth

# --- Stage-1 intake / refinement (restored from old “balance”) ---
SOLBI_SIG_ROUND       = 0.005
KEEP_PER_PHASE_DEDUP  = False
CROSS_JACCARD_MAX     = 0.90
ALLOW_MICRO_SHIFT     = True
MICRO_SHIFT_GRID      = [-0.03,-0.02,-0.01,0.0,0.01,0.02,0.03]
PRETUNE_CANDIDATES    = True
PRETUNE_BOUNDS_MS     = (-0.10, 0.10)
PRETUNE_BOUNDS_S      = (0.02, 20.0)
PRETUNE_MAX_NFEV      = 1200
TEMPLATE_TOP_L        = 6        # top lines per template to keep
TEMPLATE_K_PER_PHASE  = 56       # max template instances per phase
TILE_HIT_TOL          = 0.16
FREE_WIDTH_MODE       = "full"
BEAM_WIDTH            = 64       # used if USE_SOLBI=False
BEAM_TOP_ACTIONS      = 12       # used if USE_SOLBI=False
BEAM_MAX_TEMPLATES    = 3        # used if USE_SOLBI=False
COLLINEARITY_CAP      = 0.995

# --- Stage-1 join/back-up search (bank/union growth) ---
JOIN_BU_MAX_LEVEL       = 5
JOIN_BU_KEEP_PER_LEVEL  = 100
JOIN_BU_SIG_ROUND       = 0.018
JOIN_BU_ALLOW_SAME_PHASE= True

# --- Stage-1 pipeline comfort knobs (safe defaults; edit if you want) ---
STAGE1_COMP_POOL        = 1.0     # (kept for compatibility; multiplier for comp sampling)
STAGE1_FWD_MAX_STEPS    = 9999    # fwd search steps (only if your code uses it)
STAGE1_REACTIVE_GATE    = False   # reactive pruning toggle (only if referenced)

# --- Stage-2 enumeration / scoring (non-penalty controls only) ---
# (Penalties come ONLY from your global penalty block; nothing redefined here.)
STAGE2_FROM_ROLE_BLUEPRINT = True     # read Stage-1 blueprints from SQLite
STAGE2_NO_GATES            = True     # Stage-2 ranks everything (you can set False to enable veto/gates)
ELBOW_DBIC_FOR_MORE_PEAKS  = 2.0      # “more peaks” elbow (used if you later turn on gates)
EPS_BIC_GATE               = 14.0     # gate threshold (used if gates on)
EPS_BIC_DOM                = 4.0      # dominance margin (used if gates on)
VETO_NPEAKS_MAX            = 5        # hard veto (only if STAGE2_NO_GATES=False)
VETO_NPHASES_MAX           = 3
VETO_MS_MEDIAN_MAX         = 0.03
VETO_MS_MAX_MAX            = 0.08
VETO_FWHM_CV_MAX           = 0.60

# Stage-2 enumeration budgets (affects runtime/coverage, not penalties)
STAGE2_ENUM_ALL            = True     # enumerate all BPs (else use TOP_N)
STAGE2_ENUM_TOP_N          = 0        # when ENUM_ALL=False, take top-N BPs by BIC
STAGE2_BANK_TOP_M_PER_ROLE = 0        # 0 = keep all variants per role
STAGE2_ENUM_CAP_PER_BP     = 0        # 0 = unlimited labelings per BP
STAGE2_STRICT_X_HASH       = False    # ensure x matches saved blueprint (safety)
STAGE2_TILE_MIN_COEF       = 0.0      # drop tiny tile coefs when reconstructing
STAGE2_INCLUDE_ANCHOR_IN_SUM = True   # include locked Al2O3 contribution in yfit display
STAGE2_PREFER_TILE_FOR_BP  = False    # prefer tile labeling when choosing BP-best

# Stage-2 score combine weights (BIC + penalty are summed without normalization)
SCORE_COMBINE_METHOD       = "sum_no_norm"   # informational; your code sums directly

# --- FYI: these are read elsewhere; keep them defined for compatibility ---
ROLE_MODE        = "balance"         # informational only (no function uses it)
STAGE2_POLICY    = "least_penalty"   # informational only
STAGE2_BIAS      = "med"
BIC_LEVEL        = "med"

# ---- Delete the old “Knobs A/B/C” code.
# If other parts of your program still call these, keep these NO-OP shims:
def apply_role_mode(mode: str | None):            return
def apply_stage2_policy(policy: str | None, bias: str | None = None): return
def apply_bic_level(level: str | None):           return
def apply_knobs(*args, **kwargs):                 return

# ===== Phase-scale option =====
PHASE_SCALE_MODE = False
PHASE_DEV_LAMBDA = 0.5
PHASE_DEV_BOUNDS = (-2.0, 2.0)

# ===== Bootstrap =====
N_BOOT = 0
BOOT_NOISE = "poisson"
BOOT_G_SIGMA = 1.0
BOOT_MATCH_TOL = 0.05
BOOT_USE_EXH = False
BOOT_RANDOM_SEED = 12345

# --- NEW knobs ---
ROLE_SPLIT_JOINT_WITH_AL = bool(globals().get("ROLE_SPLIT_JOINT_WITH_AL", True))
ROLE_AL_JOINT_WINDOW = float(globals().get("ROLE_AL_JOINT_WINDOW", 0.50))  # deg 2θ window around any rolesplit line
# ----- Roles cartesian cap & behavior -----
ROLES_CARTESIAN_CAP = 50_000
ROLES_ALLOW_OPTIONAL_SKIP= True

# ===================== THREE MASTER KNOBS ======================
import os, warnings, numpy as np
ROLE_MODE = os.getenv("PD_ROLE_MODE", "balance").strip().lower()
STAGE2_POLICY = os.getenv("PD_STAGE2_POLICY","least_penalty").strip().lower()
STAGE2_BIAS = os.getenv("PD_STAGE2_BIAS", "high").strip().lower()
BIC_LEVEL = os.getenv("PD_BIC_LEVEL", "low").strip().lower()

def _set(**kw):
    g = globals()
    for k, v in kw.items():
        g[k] = v

# ============================ IO ==============================
def load_ras(path, tth_min=None, tth_max=None):
    """
    Load Rigaku .ras file with columns:
        col1 = two-theta (degrees)
        col2 = intensity
        col3 = (optional) error/weight (ignored).
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, comment="#", engine="python")
    if df.shape[1] < 2:
        raise ValueError(f"File {path} must have at least 2 columns (2θ, intensity).")
    df.columns = ["two_theta", "intensity"] + [f"extra{i}" for i in range(df.shape[1]-2)]
    if tth_min is not None and tth_max is not None:
        df = df[(df.two_theta >= tth_min) & (df.two_theta <= tth_max)].copy()
        if df.empty:
            raise ValueError(
                f"Window [{tth_min},{tth_max}] outside file range "
                f"[{df.two_theta.min():.4f},{df.two_theta.max():.4f}]"
            )
    return df.reset_index(drop=True)

# ===== Robust helpers =====
def _robust_delta_from_y(y_corr: np.ndarray) -> float:
    q1, q3 = np.percentile(y_corr, [25, 75])
    iqr = max(float(q3 - q1), 1e-9)
    return float(max(HUBER_DELTA_FRAC * iqr, 1e-8))

def _pseudo_huber_sum(resid: np.ndarray, delta: float) -> float:
    r = np.asarray(resid, float)
    d = float(max(delta, 1e-12))
    return float((d*d) * (np.sqrt(1.0 + (r/d)**2) - 1.0).sum())

def _nearest_anchor(c: float, anchors: np.ndarray, tol: float) -> Tuple[float, float, bool]:
    """Return (anchor_value, |c-anchor|, within_tol_flag)."""
    if anchors.size == 0:
        return float(c), 0.0, False
    j = int(np.argmin(np.abs(anchors - c)))
    dist = float(abs(float(c) - float(anchors[j])))
    return float(anchors[j]), dist, bool(dist <= tol)

def _obs_anchors_for(x: np.ndarray, y_corr: np.ndarray) -> np.ndarray:
    """Return observed-peak anchors safely, even before roles export exists."""
    roles_pack = globals().get("LAST_ROLE_EXPORT") or {}
    anchors = roles_pack.get("obs_anchors", None)
    if anchors is not None and len(anchors):
        return np.asarray(anchors, float)
    # fall back to picking from the current signal
    return find_observed_peaks(x, y_corr, tol_deg=OBS_MATCH_TOL, sep_deg=OBS_MIN_PEAK_SEP)

def _magnet_weight(y_corr: np.ndarray, tol_deg: float) -> float:
    # scale to ~MAGNET_W_FRAC of trivial RSS over a 1-degree^2 penalty
    rss0 = float(np.dot(y_corr, y_corr))
    return float(MAGNET_W_FRAC * rss0 / max(tol_deg**2, 1e-6))

def baseline_from_edges(x,y,n_edge=10):
    if len(x)<2*n_edge:
        n_edge=max(1,len(x)//2)
    y1=float(np.mean(y[:n_edge])); y2=float(np.mean(y[-n_edge:]))
    slope=(y2-y1)/(float(x[-1])-float(x[0]));
    b=y1-slope*float(x[0])
    return slope*x+b

# --- Stage-1 role mapping export (CSV) ---
OUT_STAGE1_SIDMAP = f"{OUT_PREFIX}_stage1_sid_to_role.csv"

def _role_to_str(rk):
    """Canonical string for a role key (tuples like ('OBS', 37.30) turn into the same string everywhere)."""
    return str(rk)

def _simpleton_sid(pk):
    """Role-agnostic stable SID for a simpleton peak."""
    import hashlib, json, numpy as _np
    key = {
        "phase": str(pk.get("phase","")).lower(),
        "hkl":   str(pk.get("hkl","")),
        "base_center": round(float(pk.get("base_center", _np.nan)), 5),
        "rel":   round(float(pk.get("rel", 1.0)), 6),
        "tpl_id": str(pk.get("tpl_id","")),   # included if present, harmless if empty
    }
    blob = json.dumps(key, sort_keys=True, separators=(",",":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]

def _norm_simpleton_pk(pk):
    """Keep only physics-relevant fields + SID for bank rows."""
    import numpy as _np
    return {
        "phase": str(pk.get("phase","")).lower(),
        "hkl":   str(pk.get("hkl","")),
        "base_center": float(pk.get("base_center", _np.nan)),
        "micro_shift": float(pk.get("micro_shift", 0.0)),
        "rel":   float(pk.get("rel", 1.0)),
        "sigma": float(pk.get("sigma", pk.get("sg", _np.nan))),
        "gamma": float(pk.get("gamma", pk.get("gm", _np.nan))),
        "coef":  float(pk.get("coef", 0.0)),
        "sid":   str(pk.get("sid","") or _simpleton_sid(pk)),
        "bank_idx": int(pk.get("bank_idx", 10**9)),
    }

def assert_roles_are_disjoint_from_csv(path=OUT_STAGE1_SIDMAP):
    """Quick check: a SID must appear in exactly ONE role."""
    import os, pandas as _pd
    if not os.path.exists(path):
        print(f"[SIDMAP] CSV not found: {path}")
        return False
    df = _pd.read_csv(path)
    dup = df.duplicated(subset=["sid"], keep=False)
    if dup.any():
        print("[SIDMAP] ERROR: some SIDs map to multiple roles:")
        print(df[dup].sort_values("sid"))
        return False
    print(f"[SIDMAP] OK: {len(df)} rows; all SIDs unique across roles.")
    return True


def cif_lines(cif_path, wavelength, tth_min, tth_max, intensity_cutoff):
    phase=os.path.splitext(os.path.basename(cif_path))[0].lower()
    struct=Structure.from_file(cif_path)
    patt=XRDCalculator(wavelength=wavelength).get_pattern(struct,two_theta_range=(tth_min,tth_max))
    if len(patt.x)==0:
        return pd.DataFrame(columns=["phase","two_theta","rel","hkl"])
    tth=np.array(patt.x,float); inten=np.array(patt.y,float)
    rel=inten/max(inten.max(),1e-12)
    keep=rel>=intensity_cutoff; tth=tth[keep]; rel=rel[keep]
    hkls=[]
    for i in np.where(keep)[0]:
        groups=patt.hkls[i]
        hkls.append(str(groups[0]["hkl"]) if groups and "hkl" in groups[0] else "")
    return pd.DataFrame({"phase":phase,"two_theta":tth,"rel":rel,"hkl":hkls})

# ---- config (optional override via globals) ----
ROLE_SMALL_BAND = int(globals().get("ROLE_SMALL_BAND", 2))  # band width; 2 → group sizes {min, min+1, min+2}
ROLE_CARTESIAN_CAP = int(globals().get("ROLE_CARTESIAN_CAP", 50_000))

def _widths_at_tth(c):
    """Compat shim so older calls to _widths_at_tth still work."""
    return widths_at_tth(c)

# --- helpers used by Stage-1 role export / consumers (global scope) ---
import hashlib, json as _json, numpy as _np

def _phys_key_for_bank(pk, sig_decimals=int(globals().get("STAGE2_SIG_DECIMALS", 6))):
    return (
        str(pk.get("phase","")).lower(),
        str(pk.get("hkl","")),
        round(float(pk.get("base_center", _np.nan)), sig_decimals),
        round(float(pk.get("micro_shift", 0.0)),     sig_decimals),
        round(float(pk.get("sigma", _np.nan)),       sig_decimals),
        round(float(pk.get("gamma", _np.nan)),       sig_decimals),
    )

def _stable_sid(pk):
    """Stable, role-agnostic identity for a simpleton (so cross-role dupes collide)."""
    key = {
        "phase": str(pk.get("phase","")).lower(),
        "hkl":   str(pk.get("hkl","")),
        "base_center": round(float(pk.get("base_center", 0.0)), 6),
        "rel":   round(float(pk.get("rel", 1.0)), 6),
        "tpl":   str(pk.get("tpl_id","")),          # optional, if present
        "pred":  str(pk.get("pred_id","")),         # optional, if present
    }
    blob = _json.dumps(key, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]

def _norm_pk_for_bank(pk_like, role=None):
    """Minimal normalized dict for role banks (kept general)."""
    try:
        d = {
            "phase": str(pk_like.get("phase","")).lower(),
            "hkl":   str(pk_like.get("hkl","")),
            "base_center": float(pk_like.get("base_center", _np.nan)),
            "micro_shift": float(pk_like.get("micro_shift", 0.0)),
            "rel":   float(pk_like.get("rel", 1.0)),
            "sigma": float(pk_like.get("sigma", pk_like.get("sg", _np.nan))),
            "gamma": float(pk_like.get("gamma", pk_like.get("gm", _np.nan))),
            "coef":  float(pk_like.get("coef", 0.0)),
            "sid":   str(pk_like.get("sid","") or _stable_sid(role, pk_like)),
            "bank_idx": int(pk_like.get("bank_idx", 10**9)),
        }
        return d
    except Exception:
        return None

def _estimate_combo_count_from_sizes(sizes, allow_skip=True):
    sizes = [max(0, int(s)) for s in sizes]
    if not sizes:
        return 0
    if allow_skip:
        est = 1
        for s in sizes:
            est *= (1 + s)
        return max(0, est - 1)  # exclude empty selection
    else:
        est = 1
        for s in sizes:
            est *= max(1, s)
        return est

def _prune_roles_by_cap_roles_only(
    roles_map, cap, allow_skip, band_width, min_roles_keep,
    best_bic_by_role=None, best_score_by_role=None,
):
    """
    Prune WHOLE roles until the estimated Cartesian combo count is <= cap.

    Selection rule inside the current "smallest-size" band:
      • Prefer a provided best_score_by_role (higher is better): drop the role with the LOWEST score.
      • Otherwise fall back to best_bic_by_role (lower is better): drop the role with the WORST (largest) BIC.
    Tie-breaks (both cases): larger size first, then role key for determinism.

    Returns
    -------
    pruned_map : dict
        roles_map with some roles removed.
    ok : bool
        True iff the estimated combos with the remaining roles <= cap.
    """
    import numpy as np

    # defensive copy
    pruned = {rk: list(lst) for rk, lst in (roles_map or {}).items()}

    def _est_from_map(rmap):
        sizes = [len(lst) for lst in rmap.values()]
        if not sizes:
            return 0
        if allow_skip:
            est = 1
            for s in sizes:
                est *= (1 + max(0, int(s)))
            return max(0, est - 1)
        else:
            est = 1
            for s in sizes:
                est *= max(1, int(s))
            return est

    # Build safe metric accessors
    score_map = dict(best_score_by_role or {})
    bic_map   = dict(best_bic_by_role   or {})

    finite_scores = [float(v) for v in score_map.values() if np.isfinite(float(v))]
    score_fallback = (min(finite_scores) - 1e9) if finite_scores else -1e12  # very low → easy to drop

    finite_bics = [float(v) for v in bic_map.values() if np.isfinite(float(v))]
    bic_fallback = (max(finite_bics) + 1e6) if finite_bics else +1e12        # very high → easy to drop

    def _score(rk):
        try:
            v = float(score_map.get(rk, score_fallback))
        except Exception:
            v = score_fallback
        if not np.isfinite(v): v = score_fallback
        return v

    def _bic(rk):
        try:
            v = float(bic_map.get(rk, bic_fallback))
        except Exception:
            v = bic_fallback
        if not np.isfinite(v): v = bic_fallback
        return v

    bw = int(max(0, band_width))
    cap = int(max(0, cap))
    min_roles_keep = int(max(1, min_roles_keep))

    # Main loop
    while _est_from_map(pruned) > cap and len(pruned) > min_roles_keep:
        if not pruned:
            break
        sizes_now = [(rk, len(lst)) for rk, lst in pruned.items()]
        min_size = min(s for _, s in sizes_now)
        band_max = min_size + bw
        band = [(rk, s) for rk, s in sizes_now if min_size <= s <= band_max]
        if not band:
            bw += 1
            continue

        # Prefer dropping by LOWEST score if scores are present; otherwise by WORST (largest) BIC.
        if score_map:
            rk_drop, _ = min(band, key=lambda t: (_score(t[0]), t[1], str(t[0])))
        else:
            rk_drop, _ = max(band, key=lambda t: (_bic(t[0]), t[1], str(t[0])))

        pruned.pop(rk_drop, None)
        score_map.pop(rk_drop, None)
        bic_map.pop(rk_drop, None)

    ok = (_est_from_map(pruned) <= cap)
    return pruned, ok

def compute_phase_fractions(peaks_df: pd.DataFrame, cif_files: List[str]) -> pd.DataFrame:
    """
    Compute weight fractions from peak areas + CIF crystallographic data.
    Requires CIF files for all phases present.
    """
    if peaks_df.empty:
        return pd.DataFrame(columns=["phase","weight_fraction_percent"])
    cif_info = {}
    for cif in cif_files:
        if not os.path.exists(cif):
            continue
        phase = os.path.splitext(os.path.basename(cif))[0].lower()
        try:
            struct = Structure.from_file(cif)
            comp = struct.composition
            Z = struct.composition.num_atoms / comp.reduced_composition.num_atoms  # formula units per cell
            M = comp.weight                     # molar mass
            V = struct.lattice.volume           # unit-cell volume
            rho = struct.density                # density
            cif_info[phase] = {"Z": Z, "M": M, "V": V, "rho": rho}
        except Exception as e:
            warnings.warn(f"Could not parse CIF {cif}: {e}")
    ph_areas = peaks_df.groupby("phase")["peak_area"].sum().to_dict()
    weights = {}
    for ph, A in ph_areas.items():
        if ph not in cif_info:
            warnings.warn(f"No CIF info for {ph}, skipping weight fraction.")
            continue
        Z = cif_info[ph]["Z"]; M = cif_info[ph]["M"]; V = cif_info[ph]["V"]; rho = cif_info[ph]["rho"]
        weights[ph] = A * (Z * M) / (rho * V)
    tot = sum(weights.values()) or 1.0
    rows = [{"phase": ph, "weight_fraction_percent": 100.0 * val / tot} for ph, val in weights.items()]
    return pd.DataFrame(rows)

def _load_role_banks_for_bp(bp):
    """
    Build {role: [simpleton_pk, ...]} for this blueprint (ONE role per simpleton).
    Priority:
      (0) CSV produced by Stage-1:  {OUT_PREFIX}_stage1_sid_to_role.csv
      (1) bp['role_banks']          (already normalized)
      (2) meta_json.role_banks      (normalized)
      (3) meta SID→role + columns   (filtered)
      (4) columns_json (first-win disjoint)
    """
    import sqlite3, json as _json, os, pandas as _pd, numpy as _np

    # (0) CSV from Stage-1 (hard source of truth)
    sidmap_path = str(bp.get("sidmap_path", globals().get("OUT_STAGE1_SIDMAP", "")) or "")
    if not sidmap_path:
        sidmap_path = f"{str(globals().get('OUT_PREFIX','run'))}_stage1_sid_to_role.csv"
    if os.path.exists(sidmap_path):
        try:
            df = _pd.read_csv(sidmap_path)
            out = {}
            for rks, g in df.groupby("role"):
                lst = []
                for _, row in g.iterrows():
                    pk = {
                        "phase": str(row.get("phase","")).lower(),
                        "hkl":   str(row.get("hkl","")),
                        "base_center": float(row.get("base_center", _np.nan)),
                        "micro_shift": 0.0,
                        "rel":   float(row.get("rel", 1.0)),
                        "sigma": float(row.get("sigma", _np.nan)),
                        "gamma": float(row.get("gamma", _np.nan)),
                        "coef":  0.0,
                        "sid":   str(row.get("sid","")),
                        "bank_idx": int(row.get("bank_idx", 10**9)),
                    }
                    if pk["phase"] == "al2o3":  # never bank anchors
                        continue
                    lst.append(pk)
                lst.sort(key=lambda d: d.get("bank_idx", 10**9))
                out[str(rks)] = lst
            # prove we used the CSV
            print(f"[RoleBanks] from CSV: {sidmap_path} | roles={len(out)} | items={sum(len(v) for v in out.values())}")
            return out
        except Exception as e:
            print(f"[RoleBanks] CSV read failed ({sidmap_path}): {e}")

    # 1) Prefer in-memory post-role banks
    roles_pack = globals().get("LAST_ROLE_EXPORT") or {}
    rb_mem = roles_pack.get("role_banks")
    if isinstance(rb_mem, dict) and rb_mem:
        # already disjoint and normalized; just filter anchors and return
        out = {}
        for r, lst in rb_mem.items():
            buf, seen = [], set()
            for pk in (lst or []):
                n = _norm_pk_for_bank(pk, role=r)
                if not n or n["phase"] == "al2o3":
                    continue
                sig = (n["sid"], _phys_key_for_bank(n))
                if sig in seen:
                    continue
                seen.add(sig)
                buf.append(n)
            buf.sort(key=lambda d: d.get("bank_idx", 10**9))
            out[str(r)] = buf
        return out

    # 2) Fallbacks: meta.role_banks → meta.sid_to_role → columns (safe but secondary)
    path, uid = bp.get("tile_path"), bp.get("tile_id")
    if not (path and uid):
        return {}

    con = None
    try:
        con = sqlite3.connect(path); cur = con.cursor()
        row = cur.execute("SELECT meta_json, columns_json FROM jsn WHERE uid=? LIMIT 1",(uid,)).fetchone()
        if not row:
            return {}
        meta_json, columns_json = row
        meta = {}
        if meta_json:
            try: meta = _json.loads(meta_json) or {}
            except Exception: meta = {}

        # meta.role_banks
        if isinstance(meta.get("role_banks"), dict):
            out = {}
            for r, lst in meta["role_banks"].items():
                buf, seen = [], set()
                for pk in (lst or []):
                    n = _norm_pk_for_bank(pk, role=r)
                    if not n or n["phase"]=="al2o3": continue
                    sig = (n["sid"], _phys_key_for_bank(n))
                    if sig in seen: continue
                    seen.add(sig); buf.append(n)
                buf.sort(key=lambda d: d.get("bank_idx", 10**9))
                out[str(r)] = buf
            return out

        # meta.sid_to_role + columns
        sid_to_role = None
        for key in ("sid_to_role","sid_role_map","role_by_sid","simpleton_roles",
                    ("role_tiles","sid_to_role"),("roletiles","sid_to_role")):
            try:
                cand = meta.get(key, None) if not isinstance(key, tuple) else meta.get(key[0],{}).get(key[1],None)
                if isinstance(cand, dict):
                    sid_to_role = {str(k): str(v) for k, v in cand.items()}
                    break
            except Exception:
                pass

        out = {}
        cols = []
        if columns_json:
            try: cols = _json.loads(columns_json) or []
            except Exception: cols = []
        for c in cols:
            try:
                r = str(c.get("role",""))
                if not r or r == "__al_stub__": continue
                n = _norm_pk_for_bank(c, role=r)
                if not n or n["phase"] == "al2o3": continue
                if sid_to_role:
                    sid = n.get("sid","")
                    if sid and sid_to_role.get(sid, None) != r: continue
                out.setdefault(r, []).append(n)
            except Exception:
                continue
        for r in list(out.keys()):
            # stable + in-role de-dup by (sid,phys)
            seen, buf = set(), []
            for n in out[r]:
                sig = (n["sid"], _phys_key_for_bank(n))
                if sig in seen: continue
                seen.add(sig); buf.append(n)
            buf.sort(key=lambda d: d.get("bank_idx", 10**9))
            out[r] = buf
        return out

    except Exception:
        return {}
    finally:
        try: con and con.close()
        except Exception: pass


def _enumerate_role_assignments(role_banks, roles, k_vec, allow_skip=True):
    if not roles or not k_vec or len(roles) != len(k_vec):
        return

    roles_s = [str(r) for r in roles]
    k_int = [int(k) for k in k_vec]

    # Validate feasibility up front (matches legacy behavior)
    for rname, k in zip(roles_s, k_int):
        bank = role_banks.get(str(rname), []) or []
        if k < 0:
            return
        if k == 0 and (not allow_skip):
            return
        if k > len(bank):
            return

    def _recurse(i, cur):
        if i >= len(roles_s):
            yield dict(cur)
            return

        rname = roles_s[i]
        k = k_int[i]
        bank = role_banks.get(str(rname), []) or []

        if k == 0:
            cur[rname] = tuple()
            yield from _recurse(i + 1, cur)
            return

        from itertools import combinations as _combinations
        for c in _combinations(bank, k):
            cur[rname] = tuple(c)
            yield from _recurse(i + 1, cur)
    yield from _recurse(0, {})


def build_simpletons(lines: pd.DataFrame, x: np.ndarray, y_corr: np.ndarray):
    # simpletons
    return build_singleton_templates(lines, x, y_corr)

# ====================== Profiles & widths ======================
def profile_voigt(x,sigma,gamma):
    sigma=max(float(sigma),1e-12); gamma=max(float(gamma),1e-12)
    z=(x+1j*gamma)/(sigma*np.sqrt(2))
    return np.real(wofz(z))/(sigma*np.sqrt(2*np.pi))

def profile_tch(x,sigma,gamma):
    sigma=max(float(sigma),1e-12); gamma=max(float(gamma),1e-12)
    fG=2.0*sigma*sqrt(2.0*np.log(2.0)); fL=2.0*gamma
    f=(fG**5+2.69269*fG**4*fL+2.42843*fG**3*fL**2+4.47163*fG**2*fL**3+0.07842*fG*fL**4+fL**5)**(1/5)
    eta=1.36603*(fL/f)-0.47719*(fL/f)**2+0.11116*(fL/f)**3; eta=np.clip(eta,0,1)
    G=np.exp(-(x**2)/(2*sigma**2))/(sigma*sqrt(2*pi))
    L=(gamma/pi)/(x**2+gamma**2)
    return eta*L+(1-eta)*G

def tch_fwhm(sigma,gamma):
    fG=2.0*sigma*sqrt(2.0*np.log(2.0)); fL=2.0*gamma
    f=(fG**5+2.69269*fG**4*fL+2.42843*fG**3*fL**2+4.47163*fG**2*fL**3+0.07842*fG*fL**4+fL**5)**(1/5)
    return float(min(f,FWHM_CAP))

def peak_profile(x,sigma,gamma):
    return profile_voigt(x,sigma,gamma) if PROFILE.lower()=="voigt" else profile_tch(x,sigma,gamma)

def widths_at_tth(tth_deg):
    if not USE_CAGLIOTI:
        return 0.05,0.05
    theta=np.deg2rad(0.5*tth_deg); tanth=np.tan(theta); secth=1/np.cos(theta)
    FG2=max(U*tanth*tanth+V*tanth+W,0.0); FG=max(np.sqrt(FG2),MIN_FWHM)
    FL=max(X*secth+Y*tanth,MIN_FWHM*0.5)
    sigma=FG/(2.0*np.sqrt(2.0*np.log(2.0))); gamma=FL/2.0
    return float(sigma),float(gamma)

# ====================== Loss & goodness ========================
def _log_eps_from_y(y):
    if LOG_EPS_STRATEGY=="fixed":
        return float(LOG_EPS_FIXED)
    return float(np.percentile(y[y>0],LOG_EPS_P)) if np.any(y>0) else 1.0

def transform_for_loss(y, yfit, eps):
    if not LOG10_FIT:
        return y, yfit
    # --- safe clipping before log ---
    y = np.clip(y, eps, None)   # ensure y >= eps
    yfit = np.clip(yfit, eps, None)
    return np.log10(y), np.log10(yfit)

def goodness(y,yfit,n_params,eps=None):
    if LOG10_FIT:
        eps=_log_eps_from_y(y) if eps is None else eps
        y_t,yf_t=transform_for_loss(y,yfit,eps)
        r=yf_t-y_t; rss=float(np.dot(r,r)); n=len(y_t); k=int(n_params); dof=max(1,n-k)
        tss=float(np.dot(y_t-y_t.mean(),y_t-y_t.mean()))
    else:
        r=yfit-y; rss=float(np.dot(r,r)); n=len(y); k=int(n_params); dof=max(1,n-k)
        tss=float(np.dot(y-y.mean(),y-y.mean()))
    r2=1.0-(rss/tss if tss>0 else 0.0); rmse=float(np.sqrt(rss/n)); aic=n*np.log(rss/n)+2*k; bic=n*np.log(rss/n)+k*np.log(n)
    return {"n":n,"k":k,"dof":dof,"RSS":rss,"R2":r2,"RMSE":rmse,"AIC":aic,"BIC":bic}

def refine_roletiles_collect(role_tiles, x, y_corr_wo_al):
    """
    Magnetic role-tile refine (penalties OFF):
    • one representative peak per role; variables = d0 + {ms_r, scale_r}_roles
    • magnet each role to its role anchor (from observed peaks)
    • robust loss + magnet; HARD split guard on all VOx via allowed_by_separator(...)

    FIXES:
    • Cross-tile de-dup of the FULL Cartesian expansion (one simpleton per role).
    • Per-role variant lists de-duplicated before product() to avoid redundant combos.
    • Honors ROLES_CARTESIAN_CAP and never silently drops or repeats combos.

    Returns a list of ROLE_TILE dicts:
      - first, the refined representative per input tile
      - then, one ROLE_TILE per unique variant combination across all tiles (deduped)
    """
    import numpy as np
    from itertools import product
    from scipy.optimize import minimize, nnls

    # -------------------- knobs / context --------------------
    refined = []
    role_step = float(globals().get("TEMPLATE_SIG_ROUND", 0.01))
    match_tol = float(globals().get("OBS_MATCH_TOL", 0.07))
    cart_cap = int(globals().get("ROLES_CARTESIAN_CAP", 50_000))
    roles_pack = globals().get("LAST_ROLE_EXPORT") or {}
    obs_anchors = np.array(roles_pack.get("obs_anchors", []), float)
    anchors = obs_anchors if obs_anchors.size else _obs_anchors_for(x, y_corr_wo_al)

    # robust loss + magnet strength
    delta = _robust_delta_from_y(y_corr_wo_al) if ROBUST_LOSS else 0.0
    wmag = _magnet_weight(y_corr_wo_al, match_tol)

    # -------- helpers (local, pure) --------
    def _role_key_for_center(c):
        if anchors.size == 0:
            return None
        j = int(np.argmin(np.abs(anchors - c)))
        if abs(float(c) - float(anchors[j])) <= match_tol:
            rounded = float(np.round(float(anchors[j]) / role_step) * role_step)
            return ("OBS", rounded)
        return None

    def _pk_sig_unit(pk):
        """Per-variant signature used to dedup variant lists themselves."""
        ph = str(_ph(pk))
        hkl = str(pk.get("hkl", "")).strip().lower().replace(",", " ").replace("(", "").replace(")", "")
        base = round(float(pk.get("base_center", 0.0)), 5)
        return (ph, hkl, base)

    def _combo_sig_role_aware(combo):
        """
        Cross-tile dedup signature (order-insensitive across tiles, but **role-aware**
        within a tile’s role index) — prevents collisions when the same line appears
        under different roles.
        """
        # enumerate over the combo list so the index (role position) is in the signature
        return tuple(sorted((j, _pk_sig_unit(pk)) for j, pk in enumerate(combo)))

    def _canon_variant_key(pkv):
        return (str(_ph(pkv)), str(pkv.get("hkl","")), round(float(pkv.get("base_center", 0.0)), 5))

    def _widths_at_center(c):
        sg0, gm0 = widths_at_tth(float(c))
        sg0 = float(_np.clip(sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
        gm0 = float(_np.clip(gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))
        return sg0, gm0

    def _cols_from_combo(d0_star, ls_star, ms_star, combo):
        cols, centers, widths = [], [], []
        for j, pkv in enumerate(combo):
            base = float(pkv["base_center"])
            rel = float(pkv["rel"])
            c = base + d0_star + float(ms_star[j])
            if not allowed_by_separator(_ph(pkv), c):
                return None, None, None
            sg0, gm0 = _widths_at_center(c)
            s = float(np.exp(ls_star[j]))
            sg = float(np.clip(s * sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
            gm = float(np.clip(s * gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))
            cols.append(rel * peak_profile(x - c, sg, gm))
            centers.append(c)
            widths.append((sg, gm))
        return cols, centers, widths

    def _nnls(cols):
        if not cols:
            return np.zeros(0, float), np.zeros_like(y_corr_wo_al)
        M = np.vstack(cols).T
        a, _ = nnls(M, y_corr_wo_al)
        return a, M @ a

    # ====== GLOBAL COMBO DEDUP ACROSS ALL TILES ======
    combo_seen = set()

    # ====== main: refine each incoming tile once, then expand variants ======
    for rt in role_tiles:
        d0_anchor = float(rt.get("d0", 0.0))
        reps = list(rt.get("sel", []))
        roles = list(rt.get("roles", []))

        # Try to reconstruct reps from export if missing/mismatch.
        if (not reps) or (not roles) or (len(reps) != len(roles)):
            roles_bundle = globals().get("LAST_ROLE_EXPORT", {})
            if not roles_bundle or not roles:
                continue
            reps = []
            rbmap = roles_bundle.get("roles", {})
            for rk in roles:
                lst = rbmap.get(rk, [])
                if not lst:
                    reps = []
                    break
                # ensure bic1 exists if not computed yet for a
                for a in lst:
                    if not np.isfinite(float(a.get("bic1", np.inf))) and a.get("sel"):
                        a["bic1"] = _bic_for_one_refined_peak(
                            x, y_corr_wo_al, float(a.get("d0", d0_anchor)), a["sel"][0]
                        )
                lst = sorted(lst, key=lambda z: float(z.get("bic1", np.inf)))
                reps.append(lst[0]["sel"][0])
            if len(reps) != len(roles):
                continue

        R = len(roles)
        if R == 0:
            continue

        # ---- bounds ----
        ms_lo, ms_hi = globals().get("PRETUNE_BOUNDS_MS", (-0.10, 0.10))
        s_lo, s_hi = globals().get("SCALE_BOUNDS", (0.02, 20.0))
        s_lo = float(max(s_lo, 1e-12)); s_hi = float(max(s_hi, s_lo*(1+1e-12)))
        d0_lo = float(d0_anchor - abs(ROLEWISE_D0_WINDOW))
        d0_hi = float(d0_anchor + abs(ROLEWISE_D0_WINDOW))
        log_s_lo, log_s_hi = float(np.log(s_lo)), float(np.log(s_hi))

        # per-role anchors (nearest observed)
        role_anchor = []
        for j in range(R):
            pk = reps[j]
            c0 = float(pk["base_center"]) + d0_anchor + float(pk.get("micro_shift", 0.0))
            a_k, _, _ = _nearest_anchor(c0, anchors, match_tol)
            role_anchor.append(float(a_k))
        role_anchor = np.array(role_anchor, float)

        # ----- build columns for reps given (d0, ms, log s) -----
        def cols_from(d0, ms_vec, log_s_vec):
            if len(ms_vec) != R or len(log_s_vec) != R:
                return None, None, None
            cols = []; centers = []; widths = []
            for j in range(R):
                pk = reps[j]
                ph = _ph(pk)
                base = float(pk["base_center"])
                rel = float(pk["rel"])
                c = base + d0 + float(ms_vec[j])
                if not allowed_by_separator(ph, c):
                    return None, None, None
                sg0, gm0 = widths_at_tth(c)
                s = float(np.exp(log_s_vec[j]))
                sg = float(np.clip(s * sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
                gm = float(np.clip(s * gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))
                cols.append(rel * peak_profile(x - c, sg, gm))
                centers.append(c)
                widths.append((sg, gm))
            return cols, np.array(centers, float), widths

        def nnls_fit(cols):
            if not cols:
                return np.array([], float), np.zeros_like(y_corr_wo_al)
            M = np.vstack(cols).T
            a, _ = nnls(M, y_corr_wo_al)
            return a, M @ a

        def loss(p):
            d0 = float(p[0]); ms = np.asarray(p[1:1+R], float); ls = np.asarray(p[1+R:1+2*R], float)
            built = cols_from(d0, ms, ls)
            if built[0] is None: return 1e30
            cols, centers, _ = built
            a, yfit = nnls_fit(cols)
            if LOG10_FIT:
                eps = _log_eps_from_y(y_corr_wo_al)
                y_t, yf_t = transform_for_loss(y_corr_wo_al, yfit, eps)
                resid = yf_t - y_t
                rss = float(np.dot(resid, resid))
            else:
                r = yfit - y_corr_wo_al
                rss = _pseudo_huber_sum(r, delta) if ROBUST_LOSS else float(np.dot(r, r))
            mag = float(np.sum((centers - role_anchor)**2)) * wmag
            return rss + mag

        # ---- seeds & bounds ----
        seeds = []
        for d0s in globals().get("MULTISTART_D0", [-0.04, 0.00, 0.04]):
            d0_try = np.clip(d0_anchor + d0s, d0_lo, d0_hi)
            for mss in globals().get("MULTISTART_MS", [-0.02, 0.00, 0.02]):
                ms_try = np.full(R, np.clip(mss, ms_lo, ms_hi), float)
                for s in globals().get("MULTISTART_SCALE", [0.90, 1.00, 1.10]):
                    ls_try = np.full(R, np.log(np.clip(s, s_lo, s_hi)), float)
                    seeds.append(np.concatenate([[d0_try], ms_try, ls_try]))
        log_s0 = np.log(np.clip(1.0, s_lo, s_hi))
        seeds.append(np.concatenate([[d0_anchor], np.zeros(R, float), np.full(R, log_s0, float)]))

        bounds = [(d0_lo, d0_hi)] + [(ms_lo, ms_hi)]*R + [(log_s_lo, log_s_hi)]*R
        MAX_ITERS = int(globals().get("MAX_ITERS", 1200))
        FTOL = float(globals().get("FTOL", 1e-9))
        GTOL = float(globals().get("GTOL", 1e-6))
        OPTS = dict(maxiter=MAX_ITERS, ftol=FTOL, gtol=GTOL)

        # ---- solve reps ----
        best = None
        for p0 in seeds:
            # clamp x0 inside bounds
            p = np.asarray(p0, float).copy()
            bnds = []
            for (l, h) in bounds:
                l = None if (l is None or not np.isfinite(l)) else float(l)
                h = None if (h is None or not np.isfinite(h)) else float(h)
                if (l is not None) and (h is not None) and (h < l): l, h = h, l
                if (l is not None) and (h is not None) and (h == l): h = l + 1e-12
                bnds.append((l, h))
            for i, (l, h) in enumerate(bnds):
                if (l is not None) and (p[i] < l): p[i] = l
                if (h is not None) and (p[i] > h): p[i] = h

            def fd_grad(q):
                q = np.asarray(q, float)
                g = np.zeros_like(q)
                f0 = loss(q)
                for k_i, (l, h) in enumerate(bnds):
                    scale = max(abs(q[k_i]), 1.0); step = 1e-6 * scale
                    hi = np.inf if h is None else float(h)
                    lo = -np.inf if l is None else float(l)
                    max_minus = q[k_i] - lo
                    max_plus  = hi - q[k_i]
                    if np.isfinite(max_minus) and np.isfinite(max_plus) and max_minus > 1e-12 and max_plus > 1e-12:
                        huse = min(step, 0.5*max_minus, 0.5*max_plus)
                        dq = np.zeros_like(q); dq[k_i] = huse
                        fp = loss(q + dq); fm = loss(q - dq)
                        g[k_i] = (fp - fm) / (2.0*huse) if huse > 0 else 0.0
                    elif np.isfinite(max_plus) and max_plus > 1e-12:
                        huse = min(step, 0.5*max_plus)
                        dq = np.zeros_like(q); dq[k_i] = huse
                        fp = loss(q + dq)
                        g[k_i] = (fp - f0) / huse if huse > 0 else 0.0
                    elif np.isfinite(max_minus) and max_minus > 1e-12:
                        huse = min(step, 0.5*max_minus)
                        dq = np.zeros_like(q); dq[k_i] = huse
                        fm = loss(q - dq)
                        g[k_i] = (f0 - fm) / huse if huse > 0 else 0.0
                    else:
                        g[k_i] = 0.0
                return g

            res = minimize(loss, x0=p, jac=fd_grad, bounds=bnds, method="L-BFGS-B", options=OPTS)
            cand = (float(res.fun), res.x)
            if (best is None) or (cand[0] < best[0]): best = cand

        _, pstar = best
        d0_star = float(pstar[0])
        ms_star = np.asarray(pstar[1:1+R], float)
        ls_star = np.asarray(pstar[1+R:1+2*R], float)
        cols_rep, centers_rep, widths_rep = cols_from(d0_star, ms_star, ls_star)
        if cols_rep is None: continue
        a_vec, yfit_corr_rep = nnls_fit(cols_rep)

        sel_rep = []
        role_scale = {}
        role_ms = {}
        for j in range(R):
            pk = dict(reps[j])
            pk["micro_shift"] = float(ms_star[j])
            pk["sigma"] = float(widths_rep[j][0])
            pk["gamma"] = float(widths_rep[j][1])
            pk["coef"] = float(a_vec[j] if j < len(a_vec) else 0.0)
            sel_rep.append(pk)
            rk = roles[j] if j < len(roles) else _role_key_for_center(centers_rep[j])
            if rk is not None:
                sg0, gm0 = widths_at_tth(centers_rep[j])
                s_hat = float(max(1e-6, 0.5*((pk["sigma"]/max(sg0,1e-12)) + (pk["gamma"]/max(gm0,1e-12)))))
                role_scale[rk] = s_hat
                role_ms[rk] = float(ms_star[j])

        # --- emit representative (same as before) ---
        refined.append({
            "mode": "ROLE_TILE",
            "roles": list(roles),
            "d0": float(d0_star),
            "sel": sel_rep,
            "role_scale": role_scale,
            "role_ms": role_ms,
            "yfit_corr": yfit_corr_rep,
            "BIC_proxy": float(rt.get("BIC_proxy", np.inf)),
            "combo_multiplier": int(rt.get("combo_multiplier", 1)),
        })

        # ===== Build de-duplicated per-role variant lists =====
        rbmap = roles_pack.get("roles") or {}
        if not rbmap:
            # nothing to expand, continue
            continue
        per_role_variants = []
        for j, rk in enumerate(roles):
            alst = rbmap.get(rk, [])
            v_seen = set()
            vlist = []
            for a in alst:
                if not a or not a.get("sel"): continue
                pkv = dict(a["sel"][0])
                # apply separator at solved center
                c_var = float(pkv.get("base_center", 0.0)) + d0_star + float(ms_star[j])
                if not allowed_by_separator(_ph(pkv), c_var):
                    continue
                sig_u = _pk_sig_unit(pkv)
                if sig_u in v_seen: continue
                v_seen.add(sig_u)
                vlist.append(pkv)
            # fallback to representative if nothing survived
            if not vlist:
                vlist = [dict(reps[j])]
            # >>> NEW: canonical ordering for stable Cartesian enumeration
            vlist = sorted(vlist, key=_canon_variant_key)
            per_role_variants.append(vlist)

        # ===== Enumerate Cartesian, de-dup globally, honor cap =====
        combos_emitted = 0
        rep_sig = _combo_sig_role_aware(reps)
        for combo in product(*per_role_variants):
            sig = _combo_sig_role_aware(combo)
            if sig == rep_sig:
                # this exact representative combo already emitted
                continue
            if sig in combo_seen:
                continue
            # Cap guard
            if (cart_cap is not None) and (cart_cap > 0) and (combos_emitted >= cart_cap):
                break
            cols_v, centers_v, widths_v = _cols_from_combo(d0_star, ls_star, ms_star, combo)
            if cols_v is None or not cols_v:
                continue
            a_vec_v, yfit_corr_v = _nnls(cols_v)

            # pack sel for this variant combo
            sel_v = []
            role_scale_v = {}
            role_ms_v = {}
            for j, pkv in enumerate(combo):
                c = centers_v[j]
                sg, gm = widths_v[j]
                pk_out = dict(pkv)
                pk_out["micro_shift"] = float(ms_star[j])
                pk_out["sigma"] = float(sg)
                pk_out["gamma"] = float(gm)
                pk_out["coef"] = float(a_vec_v[j] if j < len(a_vec_v) else 0.0)
                sel_v.append(pk_out)
                rk = roles[j] if j < len(roles) else _role_key_for_center(c)
                if rk is not None:
                    sg0, gm0 = widths_at_tth(c)
                    s_hat = float(max(1e-6, 0.5*((sg/max(sg0,1e-12)) + (gm/max(gm0,1e-12)))))
                    role_scale_v[rk] = s_hat
                    role_ms_v[rk] = float(ms_star[j])

            combo_seen.add(sig)
            refined.append({
                "mode": "ROLE_TILE",
                "roles": list(roles),
                "d0": float(d0_star),
                "sel": sel_v,
                "role_scale": role_scale_v,
                "role_ms": role_ms_v,
                "yfit_corr": yfit_corr_v,
                "BIC_proxy": float(rt.get("BIC_proxy", np.inf)),
                "combo_multiplier": int(rt.get("combo_multiplier", 1)),
            })
            combos_emitted += 1

        print(f"[RoleExpand] roles={len(roles)} | variants per role={[len(v) for v in per_role_variants]} | emitted={combos_emitted} (cap={cart_cap})")
        print(f"[RoleExpand] TOTAL unique variant combos emitted (excluding reps): {len(combo_seen)}")

    return refined

def _tile_to_cols_and_info(x, tile, d0_anchor):
    cols, info = [], []
    # accept 'sel' primarily; fall back to 'sel_rep' if needed
    picks = tile.get("sel") or tile.get("sel_rep", [])
    for pk in picks:
        c = float(pk["base_center"]) + float(d0_anchor) + float(pk.get("micro_shift", 0.0))
        if not allowed_by_separator(_ph(pk), c): continue
        sg, gm = widths_at_tth(c)
        cols.append(float(pk["rel"]) * peak_profile(x - c, sg, gm))
        info.append({
            "phase": _ph(pk),
            "hkl": pk.get("hkl", ""),
            "base_center": float(pk["base_center"]),
            "micro_shift": float(pk.get("micro_shift", 0.0)),
            "rel": float(pk["rel"]),
            "sigma": float(sg),
            "gamma": float(gm),
        })
    return cols, info

def _bic_for_cols(y_corr_wo_al, cols, extra_k=1):
    """ Fit NNLS for given columns and return (BIC, yfit, amps). extra_k counts global degrees like d0 (use 1). """
    a, yfit = solve_nnls_cols(y_corr_wo_al, cols)
    g = goodness_linear(y_corr_wo_al, yfit, n_params=int(extra_k + len(cols)))
    return float(g["BIC"]), yfit, a

def _max_pair_corr(colsA, colsB):
    """Max absolute correlation between any col in A vs any col in B (centered-normed)."""
    if not colsA or not colsB: return 0.0
    m = 0.0
    for u in colsA:
        for v in colsB:
            m = max(m, abs(_corr(np.asarray(u, float), np.asarray(v, float))))
    return float(m)

def _proj_amp(col, target):
    denom = float(np.dot(col, col)) or 1e-12
    return max(0.0, float(np.dot(col, target) / denom))

def refine_al2o3_anchor(x, y_corr, lines_all):
    global AL2O3_SPLIT_CENTER, AL2O3_LOCKED
    # -------- pick strict 0006 only --------
    al = lines_all[lines_all.phase.str.lower() == "al2o3"].copy()
    cand = pd.DataFrame()
    if not al.empty:
        h = (al["hkl"].astype(str).str.lower()
             .str.replace(r"[(),]", " ", regex=True)
             .str.replace(r"\s+", " ", regex=True).str.strip())
        mask = h.isin(["0006", "006", "0 0 6", "0 0 0 6"])
        cand = al[mask].copy()
    if not cand.empty:
        in_win = cand[(cand.two_theta >= 41.5) & (cand.two_theta <= 43.0)]
        row = (in_win if not in_win.empty else cand).sort_values("rel", ascending=False).iloc[0]
        base = float(row["two_theta"]); rel = float(row.get("rel", 1.0)); hkl = str(row.get("hkl","0006"))
    else:
        # fallback: local max 41.5–43
        band = (x >= 41.5) & (x <= 43.0)
        guess = float(x[band][np.argmax(y_corr[band])]) if np.any(band) else 41.7
        base, rel, hkl = guess, 1.0, "0006"

    # -------- tight local window (shape fit) --------
    win = 0.60
    m = (x >= base - win) & (x <= base + win)
    if not np.any(m):
        m = (x >= max(41.5, x.min())) & (x <= min(43.0, x.max()))
    xw = x[m].astype(float); yw = y_corr[m].astype(float)
    xwm = float(xw.mean())

    # seeds
    sg0, gm0 = widths_at_tth(base)
    seeds = []
    for d0s in (-0.02, -0.01, 0.0, 0.01, 0.02):
        for ss in (0.7, 1.0, 1.4):
            for ll in (0.7, 1.0, 1.4):
                sgi = max(SIGMA_BOUNDS[0], min(SIGMA_BOUNDS[1], ss*sg0))
                gmi = max(GAMMA_BOUNDS[0], min(GAMMA_BOUNDS[1], ll*gm0))
                c0 = base + d0s
                col0 = rel * peak_profile(xw - c0, sgi, gmi)
                denom = float(np.dot(col0, col0)) or 1e-12
                a0 = max(0.0, float(np.dot(col0, yw) / denom))
                seeds.append(np.array([d0s, np.log(sgi), np.log(gmi), a0, float(np.median(yw)), 0.0], float))

    # bounds: d0 tiny; fit σ, γ, amp, local baseline
    # bounds: allow Al2O3 anchor to actually reach the peak (wider d0), then fit σ, γ, amp, local baseline
    d0_lo, d0_hi = globals().get("AL2O3_D0_BOUNDS", (-0.35, 0.35))

    # --- aggressively seed across the whole allowed region ---
    # (keeps your existing seeds, just adds a dense d0 grid so it won't "get stuck" in a lazy local basin)
    try:
        N = int(globals().get("AL2O3_D0_GRID_N", 121))  # odd -> includes 0 nicely
        N = max(11, N)
        d0_grid = np.linspace(float(d0_lo), float(d0_hi), N)
        for d0s in d0_grid:
            c0 = base + float(d0s)
            sgi, gmi = widths_at_tth(c0)
            sgi = float(np.clip(sgi, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
            gmi = float(np.clip(gmi, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))
            col0 = rel * peak_profile(xw - c0, sgi, gmi)
            denom = float(np.dot(col0, col0)) or 1e-12
            a0 = max(0.0, float(np.dot(col0, yw) / denom))
            seeds.append(np.array([float(d0s), np.log(sgi), np.log(gmi), a0, float(np.median(yw)), 0.0], float))
    except Exception:
        pass

    lb = np.array([float(d0_lo), np.log(SIGMA_BOUNDS[0]), np.log(GAMMA_BOUNDS[0]), 0.0, -1e6, -1e3], float)
    ub = np.array([float(d0_hi), np.log(SIGMA_BOUNDS[1]), np.log(GAMMA_BOUNDS[1]), 1e12, 1e6, 1e3], float)

    delta = _robust_delta_from_y(yw) if ROBUST_LOSS else 0.0
    def loss(p):
        d0, lsg, lgm, a, b0, b1 = [float(v) for v in p]
        c = base + d0
        sg = float(np.exp(lsg)); gm = float(np.exp(lgm))
        col = rel * peak_profile(xw - c, sg, gm)
        yfit = a * col + (b0 + b1 * (xw - xwm))
        if LOG10_FIT:
            eps = _log_eps_from_y(yw)
            y_t, yf_t = transform_for_loss(yw, yfit, eps)
            r = yf_t - y_t
            rss = float(np.dot(r, r))
        else:
            r = yfit - yw
            rss = _pseudo_huber_sum(r, delta) if ROBUST_LOSS else float(np.dot(r, r))
        return rss

    best = None
    for p0 in seeds:
        res = minimize(loss, x0=p0, bounds=list(zip(lb, ub)), method="L-BFGS-B", options={"maxiter": 1200})
        val = float(res.fun)
        if (best is None) or (val < best[0]):
            best = (val, res.x)

    d0, lsg, lgm, a_star, _, _ = [float(v) for v in best[1]]
    c_star = base + d0
    sg_star = float(np.exp(lsg)); gm_star = float(np.exp(lgm))

    # freeze globally
    AL2O3_SPLIT_CENTER = float(c_star)
    AL2O3_LOCKED = {
        "phase": "al2o3",
        "hkl": hkl,
        "base_center": base,
        "center": c_star,
        "sigma": sg_star,
        "gamma": gm_star,
        "coef": a_star,
        "rel": rel,
        "micro_shift": 0.0,
    }
    # full-length subtraction with this exact shape
    col_full = rel * peak_profile(x - c_star, sg_star, gm_star)
    y_al_fix = a_star * col_full
    return d0, dict(AL2O3_LOCKED), y_al_fix

def nnls_polish_from_comps(x, y_corr, d0, comps):
    cols = []
    for pk in comps:
        c = float(pk["base_center"]) + float(d0) + float(pk.get("micro_shift", 0.0))
        sg = float(pk.get("sigma", widths_at_tth(c)[0]))
        gm = float(pk.get("gamma", widths_at_tth(c)[1]))
        cols.append(float(pk["rel"]) * peak_profile(x - c, sg, gm))
    a, yfit = solve_nnls_cols(y_corr, cols)
    for pk, ai in zip(comps, a):
        pk["coef"] = float(ai)
    return yfit, a

from scipy.optimize import least_squares
import numpy as np

def refine_simpleton_full(x, y_corr, one_sel, d0_anchor):
    """
    Stage-1: center heatmap + width/amp heatmap → roles with attached simpletons.

    Behavior
    --------
    1) Center heatmap over (center, width_scale)
       - For each x[i] and a grid of width scales s:
           * Build a TCH peak using widths_at_tth(x[i]) * s.
           * Define a local FWHM-based window.
           * Fit a single non-negative amplitude (1-param LS).
           * Compute local SSE0, SSE1, frac_expl, SNR, overshoot, ΔBIC.
           * Convert to a scalar "heat" value per (i, s).
       - Collapse over width_scale to a 1D strength curve S[i] and find local maxima
         (candidate role centers). This keeps the existing, trusted center logic.

    2) Width/amp heatmap for *every* center (decoupled stats window)
       - For each x[i] (same grid used for the center heatmap):
           * Build ONE fixed statistical window around x[i] from the data:
               · Find a rough symmetric region.
               · Estimate a data FWHM (fwhm_ref_data) at a chosen fraction of peak height.
               · Define a stats window from this data FWHM (this is the BIC window).
           * Query widths_at_tth(x[i]) once to get a model shape (sigma/gamma ratio)
             and its FWHM (fwhm_model) — used only to set the TCH profile shape.
           * For a grid of width scales s (0.5–2.5 by default):
               · fwhm_try = s * fwhm_ref_data  (trial peak width).
               · scale_ratio = fwhm_try / fwhm_model.
               · sigma_try = scale_ratio * sigma_model,
                 gamma_try = scale_ratio * gamma_model.
               · Fit the best non-negative amplitude in the fixed stats window.
               · Compute frac_expl, SNR, overshoot, ΔBIC in that fixed window.
           * Score each (width, amp) cell, keep the best, and store:
               sigma[i], gamma[i], coef[i], fwhm[i], cost[i].
       - This is the "flipped" heatmap: center fixed, width scanned, amplitude solved,
         stats window independent of the trial width.

    3) Roles from peak centers + per-center shapes
       - Use the same S[i] from the center heatmap to pick peak_indices.
       - For each peak index i_peak:
           * Center = x[i_peak].
           * Width/amp are taken from the per-center table:
                 sigma[i_peak], gamma[i_peak], coef[i_peak], cost[i_peak].
           * That defines one role.
       - Additional global check (added):
           * For each role, evaluate a global one-peak ΔBIC on the full window.
           * Use this global ΔBIC to rank roles and apply HEAT_MAX_ROLES, if > 0.

    4) Simpleton attachment
       - For each simpleton in one_sel:
           * Compute its seed center: base_center + d0_anchor + micro_shift.
           * Attach to the nearest role center (closest wins; ALWAYS attach).
           * micro_shift is reset so base + d0_anchor + micro_shift = role_center.
       - For each role:
           * Sort attached simpletons by (distance to role center, then rel desc).
           * Keep at most ROLE_SIMPLETON_CAP (default 6) closest ones.
           * Export attached simpletons with:
                 sigma/gamma from the role, coef from the role,
                 role_member_rank = 0,1,2,...

    Returns
    -------
    float(d0_anchor), pk_out_list, yfit_full

    pk_out_list:
        list of dicts, one per (role, attached variant), with keys:
            "phase", "hkl", "base_center", "micro_shift", "rel",
            "sigma", "gamma", "coef", "tpl_id", "tpl_r",
            "bic1_local", "role_id", "role_member_rank".
    """
    import numpy as np

    # ---------- EARLY EXIT ----------
    if not one_sel:
        return float(d0_anchor), [], np.zeros_like(y_corr, dtype=float)

    # ---------- COMMON ARRAYS ----------
    x = np.asarray(x, float)
    y_corr = np.asarray(y_corr, float)
    N = int(len(x))
    if y_corr.size != N or N == 0:
        return float(d0_anchor), [], np.zeros_like(y_corr, dtype=float)

    simpletons = list(one_sel)

    # ---------- GLOBALS / HYPERS ----------
    POS_EPS = 1e-12

    # center heatmap controls
    WIDTH_SCALE_MIN = float(globals().get("HEAT_WIDTH_SCALE_MIN", 0.7))
    WIDTH_SCALE_MAX = float(globals().get("HEAT_WIDTH_SCALE_MAX", 1.8))
    WIDTH_SCALE_STEPS = int(globals().get("HEAT_WIDTH_SCALE_STEPS", 20))

    # local window for center-heatmap scoring
    LOCAL_K_WIN = float(globals().get("HEAT_LOCAL_K_WIN", 2.0))
    LOCAL_MIN_HALF = float(globals().get("HEAT_LOCAL_MIN_HALF", 0.08))
    LOCAL_MIN_PTS = int(globals().get("HEAT_LOCAL_MIN_PTS", 8))

    # local guards (both heatmaps)
    FRAC_EXPL_MIN = float(globals().get("HEAT_FRAC_EXPL_MIN", 0.03))   # 3% local variance explained
    SNR_MIN = float(globals().get("HEAT_SNR_MIN", 2.0))
    OVERSHOOT_SIGMA = float(globals().get("HEAT_OVERSHOOT_SIGMA", 3.0))

    # BIC/ΔBIC → heat mapping
    DELTA_BIC_SOFT = float(globals().get("HEAT_DELTA_BIC_SOFT", 10.0))
    WIDTH_WEIGHT_MIN = float(globals().get("HEAT_WIDTH_WEIGHT_MIN", 0.25))  # smallest width weight at max scale

    # width/amp heatmap range (decoupled from center heatmap)
    SHAPE_WIDTH_SCALE_MIN = float(globals().get("SHAPE_WIDTH_SCALE_MIN", 0.5))
    SHAPE_WIDTH_SCALE_MAX = float(globals().get("SHAPE_WIDTH_SCALE_MAX", 2.5))
    SHAPE_WIDTH_SCALE_STEPS = int(globals().get("SHAPE_WIDTH_SCALE_STEPS", 24))

    # role/simpleton attachment
    # how many simpletons survive into the bank per role (Stage-2 sees all of these)
    ROLE_SIMPLETON_CAP = int(globals().get("ROLE_SIMPLETON_CAP", 20))

    # Effective Stage-1.5 limits:
    # - keep up to ROLE_SIMPLETON_CAP variants per role in the bank (for Stage-2)
    # - but Stage-1.5 enumeration treats each role as having at most
    #   ROLESPLIT_MAX_PER_ROLE active splits and at most ROLESPLIT_MAX_ROLES roles.
    ROLESPLIT_MAX_PER_ROLE = int(globals().get("ROLESPLIT_MAX_PER_ROLE", 4))
    ROLESPLIT_MAX_ROLES = int(globals().get("ROLESPLIT_MAX_ROLES", 3))

    HEAT_MAX_ROLES = int(globals().get("HEAT_MAX_ROLES", 9999))
    HEAT_SMOOTH_PASSES = int(globals().get("HEAT_SMOOTH_PASSES", 2))
    SIMPLETON_MAX_ROLES = int(globals().get("SIMPLETON_MAX_ROLES", 5))

    # ---------- HELPERS ----------

    def _robust_scale(vec: np.ndarray) -> float:
        v = np.asarray(vec, float)
        if v.size == 0:
            return 1e-6
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826
        if mad > 0.0:
            return mad
        q1, q3 = np.percentile(v, [25, 75])
        iqr = float(q3 - q1) / 1.349 if (q3 > q1) else 0.0
        return max(mad, iqr, 1e-6)

    # ----- center-heatmap window (width + stats tied, existing behavior) -----
    def _center_window(c_abs: float, sg: float, gm: float):
        """Symmetric FWHM-based window around c_abs, used only for center heatmap."""
        fwhm = float(tch_fwhm(float(sg), float(gm)))
        half = max(LOCAL_K_WIN * fwhm, LOCAL_MIN_HALF)
        mask = np.abs(x - c_abs) <= half
        if int(mask.sum()) < LOCAL_MIN_PTS:
            return None, float(fwhm), float(half)
        return mask, float(fwhm), float(half)

    def _fit_amp_center(c_abs: float, sg: float, gm: float):
        """
        1D non-negative amplitude fit at fixed center/widths in a window
        used for the center heatmap (preserves existing center logic).
        """
        import math

        mask, fwhm, half = _center_window(c_abs, sg, gm)
        if mask is None:
            return False, 0.0, 0.0, False, 0.0, fwhm, np.nan, np.nan, np.nan

        xw = x[mask]
        yw = y_corr[mask]

        baseline = float(np.median(yw))
        y0 = yw - baseline
        Nw = int(len(y0))

        SSE0 = float(np.dot(y0, y0))
        if SSE0 <= POS_EPS or Nw <= 1:
            return False, 0.0, 0.0, False, 0.0, fwhm, np.nan, np.nan, np.nan

        prof = peak_profile(xw - float(c_abs), float(sg), float(gm)).astype(float, copy=False)
        cc = float(np.dot(prof, prof))
        if cc <= POS_EPS:
            return False, 0.0, 0.0, False, 0.0, fwhm, np.nan, np.nan, np.nan

        num = float(np.dot(y0, prof))
        a = float(max(num / cc, 0.0))

        r = y0 - a * prof
        SSE1 = float(np.dot(r, r))
        SSE1 = max(SSE1, POS_EPS)

        frac_expl = max(0.0, min(1.0, (SSE0 - SSE1) / max(SSE0, POS_EPS)))

        noise_sigma = _robust_scale(r)
        peak_height = float(a * np.max(prof))
        snr = float(peak_height / max(noise_sigma, POS_EPS))

        local_max = float(np.max(yw))
        pred = baseline + a * prof
        overshoot = bool(np.any(pred > local_max + OVERSHOOT_SIGMA * noise_sigma))

        try:
            s0 = SSE0 / float(max(Nw, 1))
            s1 = SSE1 / float(max(Nw, 1))
            bic0 = float(Nw * math.log(max(s0, POS_EPS)))  # k=0
            bic1 = float(Nw * math.log(max(s1, POS_EPS)) + math.log(max(Nw, 2)))  # k=1
            delta_bic = float(bic0 - bic1)
        except Exception:
            bic0, bic1, delta_bic = np.nan, np.nan, np.nan

        return True, float(frac_expl), float(snr), bool(overshoot), float(a), fwhm, bic0, bic1, delta_bic

    # ----- fixed statistical window for width/amp heatmap (data-driven, decoupled from width) -----
    def _stat_window_for_center(c_abs: float):
        """
        Build ONE fixed, data-driven statistical window around c_abs for
        width/amp refinement.
        """
        c_abs = float(c_abs)

        # rough window purely from x-span
        if N > 1:
            span = float(x[-1] - x[0])
        else:
            span = 0.0
        rough_half_max = float(globals().get("WIDTH_REF_ROUGH_HALF_MAX", 0.6))
        rough_half_min = float(globals().get("WIDTH_REF_ROUGH_HALF_MIN", 0.10))
        default_half = max(
            rough_half_min,
            min(rough_half_max, 0.25 * span if span > 0.0 else rough_half_min),
        )
        mask_rough = np.abs(x - c_abs) <= default_half
        if int(mask_rough.sum()) < max(LOCAL_MIN_PTS, 5):
            return None

        x_r = x[mask_rough]
        y_r = y_corr[mask_rough]

        baseline_r = float(np.median(y_r))
        y0 = y_r - baseline_r

        if not np.any(y0 > 0.0):
            return None

        idx_center = int(np.argmin(np.abs(x_r - c_abs)))
        idx_peak = int(np.argmax(y0))
        peak_height = float(max(y0[idx_peak], POS_EPS))

        frac_level = float(globals().get("WIDTH_REF_FRACTION", 0.5))
        level = baseline_r + frac_level * peak_height

        j = idx_center
        while j > 0 and y_r[j] >= level:
            j -= 1
        x_left = float(x_r[j])

        j = idx_center
        n_r = len(x_r)
        while j < n_r - 1 and y_r[j] >= level:
            j += 1
        x_right = float(x_r[j])

        width_data = float(max(x_right - x_left, POS_EPS))
        width_data = max(width_data, LOCAL_MIN_HALF)  # floor

        fwhm_ref_data = width_data

        try:
            sg_model, gm_model = widths_at_tth(c_abs)
        except Exception:
            sg_model, gm_model = 0.05, 0.05
        sg_model = float(max(sg_model, POS_EPS))
        gm_model = float(max(gm_model, POS_EPS))
        fwhm_model = float(tch_fwhm(sg_model, gm_model))

        half = max(LOCAL_K_WIN * fwhm_ref_data, LOCAL_MIN_HALF)
        mask = np.abs(x - c_abs) <= half
        if int(mask.sum()) < LOCAL_MIN_PTS:
            return None

        return mask, fwhm_ref_data, half, sg_model, gm_model, fwhm_model

    def _fit_amp_width_fixed_window(c_abs: float, sg: float, gm: float, mask, fwhm_ref: float):
        """
        Same structure as center-fit, but using a *fixed* mask/fwhm_ref for
        all candidate widths. This is the core of the width/amp heatmap.
        """
        import math

        if mask is None:
            return False, 0.0, 0.0, False, 0.0, fwhm_ref, np.nan, np.nan, np.nan

        xw = x[mask]
        yw = y_corr[mask]

        baseline = float(np.median(yw))
        y0 = yw - baseline
        Nw = int(len(y0))

        SSE0 = float(np.dot(y0, y0))
        if SSE0 <= POS_EPS or Nw <= 1:
            return False, 0.0, 0.0, False, 0.0, fwhm_ref, np.nan, np.nan, np.nan

        prof = peak_profile(xw - float(c_abs), float(sg), float(gm)).astype(float, copy=False)
        cc = float(np.dot(prof, prof))
        if cc <= POS_EPS:
            return False, 0.0, 0.0, False, 0.0, fwhm_ref, np.nan, np.nan, np.nan

        num = float(np.dot(y0, prof))
        a = float(max(num / cc, 0.0))

        r = y0 - a * prof
        SSE1 = float(np.dot(r, r))
        SSE1 = max(SSE1, POS_EPS)

        frac_expl = max(0.0, min(1.0, (SSE0 - SSE1) / max(SSE0, POS_EPS)))

        noise_sigma = _robust_scale(r)
        peak_height = float(a * np.max(prof))
        snr = float(peak_height / max(noise_sigma, POS_EPS))

        local_max = float(np.max(yw))
        pred = baseline + a * prof
        overshoot = bool(np.any(pred > local_max + OVERSHOOT_SIGMA * noise_sigma))

        try:
            s0 = SSE0 / float(max(Nw, 1))
            s1 = SSE1 / float(max(Nw, 1))
            bic0 = float(Nw * math.log(max(s0, POS_EPS)))  # k=0
            bic1 = float(Nw * math.log(max(s1, POS_EPS)) + math.log(max(Nw, 2)))  # k=1
            delta_bic = float(bic0 - bic1)
        except Exception:
            bic0, bic1, delta_bic = np.nan, np.nan, np.nan

        return True, float(frac_expl), float(snr), bool(overshoot), float(a), fwhm_ref, bic0, bic1, delta_bic

    # ----- NEW: global single-peak stats (full window ΔBIC) -----
    def _global_single_peak_stats(c_abs: float, sg: float, gm: float):
        """
        Global one-peak test on the full x-range:
          baseline-only vs baseline + one TCH at c_abs.
        Returns (ok, frac_expl_global, delta_bic_global).
        """
        import math

        c_abs = float(c_abs)
        sg = float(max(sg, POS_EPS))
        gm = float(max(gm, POS_EPS))

        baseline = float(np.median(y_corr))
        y0 = y_corr - baseline
        Ntot = int(len(y0))
        if Ntot <= 1:
            return False, 0.0, 0.0

        prof = peak_profile(x - c_abs, sg, gm).astype(float, copy=False)
        cc = float(np.dot(prof, prof))
        if cc <= POS_EPS:
            return False, 0.0, 0.0

        num = float(np.dot(y0, prof))
        a = float(max(num / cc, 0.0))

        r = y0 - a * prof
        SSE0 = float(np.dot(y0, y0))
        SSE1 = float(np.dot(r, r))
        SSE0 = max(SSE0, POS_EPS)
        SSE1 = max(SSE1, POS_EPS)

        frac_expl = max(0.0, min(1.0, (SSE0 - SSE1) / SSE0))
        try:
            s0 = SSE0 / float(Ntot)
            s1 = SSE1 / float(Ntot)
            bic0 = float(Ntot * math.log(max(s0, POS_EPS)))          # k=0
            bic1 = float(Ntot * math.log(max(s1, POS_EPS)) + math.log(max(Ntot, 2)))  # k=1
            delta_bic = float(bic0 - bic1)
        except Exception:
            delta_bic = 0.0

        return True, float(frac_expl), float(delta_bic)

    # ---------- STEP 1: CENTER HEATMAP (center, width_scale) ----------
    if WIDTH_SCALE_STEPS < 2:
        WIDTH_SCALE_STEPS = 2
    width_scales_center = np.linspace(WIDTH_SCALE_MIN, WIDTH_SCALE_MAX, WIDTH_SCALE_STEPS)

    idx_ws = np.arange(WIDTH_SCALE_STEPS, dtype=float)
    if WIDTH_SCALE_STEPS > 1:
        t_ws = idx_ws / float(WIDTH_SCALE_STEPS - 1)
    else:
        t_ws = np.zeros_like(idx_ws)
    width_weights_center = WIDTH_WEIGHT_MIN + (1.0 - WIDTH_WEIGHT_MIN) * (1.0 - t_ws)

    Q_center = np.zeros((N, WIDTH_SCALE_STEPS), float)

    for i in range(N):
        c = float(x[i])
        try:
            sg_base, gm_base = widths_at_tth(c)
        except Exception:
            sg_base, gm_base = 0.05, 0.05
        sg_base = float(max(sg_base, POS_EPS))
        gm_base = float(max(gm_base, POS_EPS))

        for w_idx, s_scale in enumerate(width_scales_center):
            sg = float(max(s_scale * sg_base, POS_EPS))
            gm = float(max(s_scale * gm_base, POS_EPS))

            ok, frac_expl, snr, overshoot, a_loc, _, bic0, bic1, delta_bic = _fit_amp_center(c, sg, gm)
            if not ok:
                continue
            if frac_expl < FRAC_EXPL_MIN:
                continue
            if snr < SNR_MIN:
                continue
            if overshoot:
                continue
            if not np.isfinite(delta_bic) or delta_bic <= 0.0:
                continue

            d_eff = float(max(delta_bic, 0.0))
            d_norm = d_eff / (d_eff + DELTA_BIC_SOFT)

            heat = width_weights_center[w_idx] * d_norm * frac_expl
            if heat <= 0.0:
                continue

            Q_center[i, w_idx] = heat

    # ---------- STEP 1b: STRENGTH CURVE & LOCAL MAXIMA ----------
    S = np.zeros(N, float)
    for i in range(N):
        row = Q_center[i, :]
        m = row > 0.0
        if not np.any(m):
            S[i] = 0.0
        else:
            S[i] = float(np.mean(row[m]))

    for _ in range(max(0, HEAT_SMOOTH_PASSES)):
        if N < 3:
            break
        S_new = S.copy()
        S_new[1:-1] = (S[:-2] + S[1:-1] + S[2:])
        S = S_new

    S_max = float(np.max(S))
    if not np.isfinite(S_max) or S_max <= 0.0:
        yfit_full = np.zeros_like(y_corr, dtype=float)
        pk_out_list = []
        return float(d0_anchor), pk_out_list, yfit_full

    peak_indices = []

    if N == 1:
        if S[0] > 0.0:
            peak_indices.append(0)
    else:
        for i in range(N):
            if S[i] <= 0.0:
                continue
            if i == 0:
                if S[i] >= S[i + 1]:
                    peak_indices.append(i)
            elif i == N - 1:
                if S[i] >= S[i - 1]:
                    peak_indices.append(i)
            else:
                if (S[i] >= S[i - 1]) and (S[i] >= S[i + 1]) and (S[i] > S[i - 1] or S[i] > S[i + 1]):
                    peak_indices.append(i)

    # NOTE: NO S-based HEAT_MAX_ROLES truncation here.
    # We keep all peak_indices found by the center heatmap and let
    # the *global* ΔBIC decide which ones are useful.

    if not peak_indices:
        i_max = int(np.argmax(y_corr))
        peak_indices = [i_max]

    peak_indices = sorted(set(int(i) for i in peak_indices))

    # ---------- STEP 2: WIDTH/AMP HEATMAP FOR *ALL* CENTERS ----------
    if SHAPE_WIDTH_SCALE_STEPS < 2:
        SHAPE_WIDTH_SCALE_STEPS = 2
    width_scales_shape = np.linspace(SHAPE_WIDTH_SCALE_MIN, SHAPE_WIDTH_SCALE_MAX, SHAPE_WIDTH_SCALE_STEPS)

    idx_ws2 = np.arange(SHAPE_WIDTH_SCALE_STEPS, dtype=float)
    if SHAPE_WIDTH_SCALE_STEPS > 1:
        t_ws2 = idx_ws2 / float(SHAPE_WIDTH_SCALE_STEPS - 1)
    else:
        t_ws2 = np.zeros_like(idx_ws2)
    width_weights_shape = WIDTH_WEIGHT_MIN + (1.0 - WIDTH_WEIGHT_MIN) * (1.0 - t_ws2)

    shape_sigma = np.full(N, np.nan, float)
    shape_gamma = np.full(N, np.nan, float)
    shape_coef = np.zeros(N, float)
    shape_fwhm = np.full(N, np.nan, float)
    shape_cost = np.ones(N, float)

    for i in range(N):
        c0 = float(x[i])

        win = _stat_window_for_center(c0)
        if win is None:
            try:
                sg_model, gm_model = widths_at_tth(c0)
            except Exception:
                sg_model, gm_model = 0.05, 0.05
            sg_model = float(max(sg_model, POS_EPS))
            gm_model = float(max(gm_model, POS_EPS))
            ok, frac_expl, snr, overshoot, a0, fwhm0, _, _, _ = _fit_amp_center(c0, sg_model, gm_model)
            if not ok:
                continue
            shape_sigma[i] = sg_model
            shape_gamma[i] = gm_model
            shape_coef[i] = float(max(a0, 0.0))
            shape_fwhm[i] = float(fwhm0)
            shape_cost[i] = float(1.0 - max(0.0, min(1.0, frac_expl)))
            continue

        mask_fixed, fwhm_ref_data, half_ref, sg_model, gm_model, fwhm_model = win
        fwhm_model = max(float(fwhm_model), POS_EPS)

        best_score = None
        best_vals = None

        for w_idx, s_scale in enumerate(width_scales_shape):
            fwhm_try = float(max(s_scale * fwhm_ref_data, POS_EPS))
            scale_ratio = float(fwhm_try / fwhm_model)

            sg_try = float(max(scale_ratio * sg_model, POS_EPS))
            gm_try = float(max(scale_ratio * gm_model, POS_EPS))

            ok, frac_expl, snr, overshoot, a_try, _, bic0, bic1, delta_bic = \
                _fit_amp_width_fixed_window(c0, sg_try, gm_try, mask_fixed, fwhm_ref_data)

            if not ok:
                continue
            if frac_expl < FRAC_EXPL_MIN:
                continue
            if snr < SNR_MIN:
                continue

            d_eff = float(max(delta_bic, 0.0)) if np.isfinite(delta_bic) else 0.0
            d_norm = d_eff / (d_eff + DELTA_BIC_SOFT) if d_eff > 0.0 else 0.0

            score = frac_expl * (1.0 + d_norm)
            score *= width_weights_shape[w_idx]
            if overshoot:
                score *= 0.8

            if (best_score is None) or (score > best_score):
                best_score = score
                best_vals = (sg_try, gm_try, a_try, fwhm_try, frac_expl)

        if best_vals is None:
            fwhm_try = float(fwhm_ref_data)
            scale_ratio = float(fwhm_try / fwhm_model)
            sg_ref = float(max(scale_ratio * sg_model, POS_EPS))
            gm_ref = float(max(scale_ratio * gm_model, POS_EPS))
            ok, frac_expl, snr, overshoot, a0, _, _, _, _ = \
                _fit_amp_width_fixed_window(c0, sg_ref, gm_ref, mask_fixed, fwhm_ref_data)
            if not ok:
                continue
            best_vals = (sg_ref, gm_ref, a0, fwhm_try, frac_expl)

        sg_best, gm_best, a_best, fwhm_best, frac_best = best_vals
        frac_best = float(max(0.0, min(1.0, frac_best)))

        shape_sigma[i] = float(sg_best)
        shape_gamma[i] = float(gm_best)
        shape_coef[i] = float(max(a_best, 0.0))
        shape_fwhm[i] = float(fwhm_best)
        shape_cost[i] = float(1.0 - frac_best)

    # ---------- STEP 3: BUILD ROLES FROM PEAK INDICES USING WIDTH/AMP TABLE ----------
    roles = []
    for rid, idx_peak in enumerate(peak_indices):
        idx = int(idx_peak)
        c0 = float(x[idx])

        sg_best = float(shape_sigma[idx])
        gm_best = float(shape_gamma[idx])
        coef_best = float(shape_coef[idx])
        fwhm_best = float(shape_fwhm[idx])
        local_cost = float(shape_cost[idx])

        if not (np.isfinite(sg_best) and np.isfinite(gm_best)) or sg_best <= 0.0 or gm_best <= 0.0:
            try:
                sg_model, gm_model = widths_at_tth(c0)
            except Exception:
                sg_model, gm_model = 0.05, 0.05
            sg_model = float(max(sg_model, POS_EPS))
            gm_model = float(max(gm_model, POS_EPS))
            ok, frac_expl, snr, overshoot, a0, fwhm0, _, _, _ = _fit_amp_center(c0, sg_model, gm_model)
            if not ok:
                continue
            sg_best = sg_model
            gm_best = gm_model
            coef_best = float(max(a0, 0.0))
            fwhm_best = float(fwhm0)
            local_cost = float(1.0 - max(0.0, min(1.0, frac_expl)))

        # global one-peak ΔBIC score for this role
        ok_g, frac_glob, delta_bic_glob = _global_single_peak_stats(c0, sg_best, gm_best)
        if not ok_g:
            frac_glob = 0.0
            delta_bic_glob = 0.0

        roles.append(
            {
                "role_id": int(rid),
                "center": float(c0),
                "sigma": float(sg_best),
                "gamma": float(gm_best),
                "coef": float(coef_best),
                "fwhm": float(fwhm_best),
                "local_cost": float(local_cost),
                "global_frac_expl": float(frac_glob),
                "global_delta_bic": float(delta_bic_glob),
            }
        )

    if not roles:
        i_max = int(np.argmax(y_corr))
        c0 = float(x[i_max])
        try:
            sg0, gm0 = widths_at_tth(c0)
        except Exception:
            sg0, gm0 = 0.05, 0.05
        sg0 = float(max(sg0, POS_EPS))
        gm0 = float(max(gm0, POS_EPS))
        ok, frac_expl, snr, overshoot, a0, fwhm0, _, _, _ = _fit_amp_center(c0, sg0, gm0)
        if not ok or overshoot:
            fwhm0 = float(tch_fwhm(float(sg0), float(gm0)))
            frac_expl = 0.0
            a0 = 0.0
        ok_g, frac_glob, delta_bic_glob = _global_single_peak_stats(c0, sg0, gm0)
        if not ok_g:
            frac_glob = 0.0
            delta_bic_glob = 0.0
        roles = [
            {
                "role_id": 0,
                "center": float(c0),
                "sigma": float(sg0),
                "gamma": float(gm0),
                "coef": float(a0),
                "fwhm": float(fwhm0),
                "local_cost": float(1.0 - max(0.0, min(1.0, frac_expl))),
                "global_frac_expl": float(frac_glob),
                "global_delta_bic": float(delta_bic_glob),
            }
        ]

    # ---- NEW: BIC-based pruning at the end: keep top-K roles ----
    # K is controlled by ROLE_TOPK_GLOBAL_BIC (default 5), and also
    # bounded above by HEAT_MAX_ROLES if that is set.
    ROLE_TOPK_GLOBAL_BIC = int(globals().get("ROLE_TOPK_GLOBAL_BIC", 5))

    # if ROLE_TOPK_GLOBAL_BIC <= 0, fall back to HEAT_MAX_ROLES only
    if ROLE_TOPK_GLOBAL_BIC <= 0:
        ROLE_TOPK_GLOBAL_BIC = HEAT_MAX_ROLES

    # final cap = min(ROLE_TOPK_GLOBAL_BIC, HEAT_MAX_ROLES) when both are > 0
    if HEAT_MAX_ROLES > 0:
        ROLE_TOPK_GLOBAL_BIC = min(ROLE_TOPK_GLOBAL_BIC, HEAT_MAX_ROLES)

    if ROLE_TOPK_GLOBAL_BIC > 0 and len(roles) > ROLE_TOPK_GLOBAL_BIC:
        roles_sorted = sorted(
            roles,
            key=lambda r: float(r.get("global_delta_bic", 0.0)),  # “how much it helps the fit”
            reverse=True,
        )
        roles = roles_sorted[:ROLE_TOPK_GLOBAL_BIC]

    # ---------- STEP 4: ATTACH SIMPLETONS TO ROLES (WITH PER-ROLE CAP) ----------
    pk_out_list = []
    yfit_full = np.zeros_like(y_corr, dtype=float)

    if not roles:
        return float(d0_anchor), pk_out_list, yfit_full

    # role profile contribution (single peak per role)
    for r in roles:
        c_r = float(r["center"])
        sg_r = float(r["sigma"])
        gm_r = float(r["gamma"])
        coef_r = float(r["coef"])
        col_r = peak_profile(x - c_r, sg_r, gm_r)
        yfit_full += coef_r * col_r

    # per-role simpleton membership (attach all, then cap by distance)
    role_members = {int(r["role_id"]): [] for r in roles}
    centers = np.array([float(r["center"]) for r in roles], float)

    for pk_tpl in simpletons:
        pk0 = dict(pk_tpl)
        base = float(pk0.get("base_center", 0.0))
        ms0 = float(pk0.get("micro_shift", 0.0))
        c_seed = base + float(d0_anchor) + ms0

        dists = np.abs(centers - c_seed)
        j_min = int(np.argmin(dists))
        d_min = float(dists[j_min])

        rid = int(roles[j_min]["role_id"])
        role_members[rid].append((pk0, d_min))

    # emit pk_out_list: per-role, sorted, capped to ROLE_SIMPLETON_CAP
    for r in roles:
        rid = int(r["role_id"])
        center = float(r["center"])
        sg = float(r["sigma"])
        gm = float(r["gamma"])
        coef = float(r["coef"])
        bic_local = float(r["local_cost"])

        members = role_members.get(rid, [])
        if not members:
            continue

        members_sorted = sorted(
            members,
            key=lambda pair: (float(pair[1]), -float(pair[0].get("rel", 1.0))),
        )

        if ROLE_SIMPLETON_CAP > 0 and len(members_sorted) > ROLE_SIMPLETON_CAP:
            members_sorted = members_sorted[:ROLE_SIMPLETON_CAP]

        for rank, (pk0, dist) in enumerate(members_sorted):
            base = float(pk0.get("base_center", 0.0))
            rel = float(pk0.get("rel", 1.0))

            ms_role = float(center - (base + float(d0_anchor)))

            pk_out = {
                "phase": str(pk0.get("phase", "")).lower(),
                "hkl": str(pk0.get("hkl", "")),
                "base_center": base,
                "micro_shift": ms_role,
                "rel": rel,
                "sigma": float(sg),
                "gamma": float(gm),
                "coef": float(coef),
                "tpl_id": pk0.get("tpl_id", ""),
                "tpl_r": float(pk0.get("tpl_r", 1.0)),
                "bic1_local": float(bic_local),
                "role_id": rid,
                "role_member_rank": int(rank),
            }
            pk_out_list.append(pk_out)

    # ---------- ROLES CSV LOG ----------
    try:
        import csv
        import os

        out_prefix = str(globals().get("OUT_PREFIX", "stage1"))
        out_roles_csv = str(
            globals().get(
                "OUT_SIMPLETON_ROLES_CSV",
                f"{out_prefix}_simpleton_roles_allroles.csv",
            )
        )

        write_header = not os.path.exists(out_roles_csv)

        with open(out_roles_csv, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if write_header:
                w.writerow(
                    [
                        "d0_anchor",
                        "role_id",
                        "role_center",
                        "role_sigma",
                        "role_gamma",
                        "role_coef",
                        "role_cost",
                        "role_fwhm",
                        "n_members",
                        "global_frac_expl",
                        "global_delta_bic",
                    ]
                )

            for r in roles:
                try:
                    fwhm_r = float(r.get("fwhm", tch_fwhm(r["sigma"], r["gamma"])))
                except Exception:
                    fwhm_r = float(tch_fwhm(r["sigma"], r["gamma"]))
                n_mem = int(len(role_members.get(int(r["role_id"]), [])))
                w.writerow(
                    [
                        float(d0_anchor),
                        int(r.get("role_id", -1)),
                        float(r.get("center", 0.0)),
                        float(r.get("sigma", 0.0)),
                        float(r.get("gamma", 0.0)),
                        float(r.get("coef", 0.0)),
                        float(r.get("local_cost", 1.0)),
                        fwhm_r,
                        n_mem,
                        float(r.get("global_frac_expl", 0.0)),
                        float(r.get("global_delta_bic", 0.0)),
                    ]
                )
    except Exception:
        pass

    return float(d0_anchor), pk_out_list, yfit_full


# --- ALWAYS-LINEAR goodness for Stage-1 ---
def goodness_linear(y, yfit, n_params):
    """ Linear-space goodness (no log). Returns dict with R2 and BIC. BIC uses k exactly as passed in n_params. """
    r = yfit - y
    rss = float(np.dot(r, r))
    n = len(y); k = int(n_params)
    tss = float(np.dot(y - y.mean(), y - y.mean()))
    r2 = 1.0 - (rss / tss if tss > 0 else 0.0)
    # zero-protect rss/n to avoid log(0) in pathological cases
    bic = n * np.log(max(rss / max(n, 1), 1e-300)) + k * np.log(max(n, 1))
    return {"n": n, "k": k, "RSS": rss, "R2": r2, "BIC": bic}

def _round_to_step(x: float, step: float) -> float:
    """Quantize x to the nearest multiple of step (e.g., step=0.02 → 41.68)."""
    step = float(step)
    if step <= 0.0: return float(x)
    return float(np.round(float(x) / step) * step)

def _split_ref(sel: List[dict], d0: float) -> float:
    """
    Split reference: prefer the globally refined Al2O3 center if available,
    else fall back to the first Al2O3 in sel, else SPLIT_TTH.
    """
    if AL2O3_SPLIT_CENTER is not None:
        return float(AL2O3_SPLIT_CENTER)
    for pk in sel:
        if _ph(pk) == "al2o3":
            return float(pk["base_center"] + d0 + pk.get("micro_shift", 0.0))
    return float(SPLIT_TTH)

# ---- Explorer switch (add once near your SOLBI constants) ----
def find_observed_peaks(x: np.ndarray, y_corr: np.ndarray,
                        tol_deg: float = OBS_MATCH_TOL, sep_deg: float = OBS_MIN_PEAK_SEP) -> np.ndarray:
    """Lightweight peak picker for the window. sep_deg controls *minimum spacing* between detected observed peaks.
    tol_deg is still used elsewhere as the *match window* (compliance/hits). """
    dx = float(np.median(np.diff(x))) if len(x) > 1 else 0.01
    min_distance = max(1, int(round(sep_deg / max(dx, 1e-6))))
    q1, q3 = np.percentile(y_corr, [25, 75])
    iqr = max(q3 - q1, 0.0)
    prom = max(1e-6, 0.05 * iqr)  # pragmatic floor
    idx, _ = find_peaks(y_corr, prominence=prom, distance=min_distance)
    return x[idx]


def stage2_rank_from_linear(candidates, x, y, y_corr_wo_al, baseline=None):
    """
    Stage-2 enumerator (linear, role-aware) with lexicographic scoring.

    Contract:
      • NO refits/NNLS/recomputations. Uses frozen BIC from Stage-1/blueprints.
      • Penalties come ONLY from the global "===== Penalties =====" block.
      • Enumeration exhaustiveness follows RUN_EXHAUSTIVE.
      • 41° wall and K-left band (EXH_K_LEFT_MIN..MAX) apply via BARRIER_LAMBDA.
      • NO BIC gating: winner is chosen by total_score = W_BIC*BIC + W_PEN*penalty.
      • For each blueprint we *enumerate* all labelings but only *store* the best
        fraction (STAGE2_ENUM_TOP_FRAC_PER_BP) to the dense SQLite logs.
    """
    import os, glob, json, sqlite3, ast
    import numpy as np
    import pandas as pd
    from itertools import combinations, product
    from hashlib import sha1
    from math import comb as _comb

    # ---------- required globals: functions ----------
    for fn in ("peak_profile", "allowed_by_separator", "widths_at_tth", "tch_fwhm"):
        if fn not in globals():
            raise RuntimeError(f"[Stage2] Required global '{fn}()' is not defined.")
    peak_profile_fn = globals()["peak_profile"]
    allowed_by_separator_fn = globals()["allowed_by_separator"]
    widths_at_tth_fn = globals()["widths_at_tth"]
    tch_fwhm_fn = globals()["tch_fwhm"]

    # --- Stage2: signature-safe peak profile call ---
    # Your peak_profile() is 3-arg in your codebase (hence the crashes),
    # but Stage2 previously called it with center= sigma= gamma= keywords.
    _PP_MODE = [None]  # cache first working call style

    def _pp(xarr, cen, sig, gam):
        """
        Return peak_profile evaluated without refitting.
        Supports common signatures:
          - peak_profile(x, mu, fwhm)              (3 args)
          - peak_profile(x, mu, (sigma, gamma))   (3 args)
          - peak_profile(x, mu, sigma, gamma)     (4 args)
        """
        mode = _PP_MODE[0]
        if mode == 4:
            return peak_profile_fn(xarr, cen, sig, gam)
        if mode == "sg_tuple":
            return peak_profile_fn(xarr, cen, (sig, gam))
        if mode == "fwhm":
            return peak_profile_fn(xarr, cen, tch_fwhm_fn(sig, gam))

        # autodetect once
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
        # most likely in your codebase: (x, mu, fwhm)
        yv = peak_profile_fn(xarr, cen, tch_fwhm_fn(sig, gam))
        _PP_MODE[0] = "fwhm"
        return yv

    # ---------- required globals: penalties (single source of truth) ----------
    required_penalty_names = [
        "WEAK_PHASE_MIN_FRAC", "BARRIER_LAMBDA", "RUN_EXHAUSTIVE",
        "EXH_K_LEFT_MIN", "EXH_K_LEFT_MAX",
        "WEAK_PHASE_LAMBDA", "PHASE_COUNT_LAMBDA",
        "VOX_FWHM_LAMBDA", "MS_SHIFT_LAMBDA",
        "INSTR_PENALTY_LAMBDA", "WIDTH_SHRINK_LAMBDA",
        "ROLESPLIT_COUNT_LAMBDA",
        "VOX_SIMPLETON_TTH_MAX",
    ]
    missing = [n for n in required_penalty_names if n not in globals()]
    if missing:
        raise RuntimeError(f"[Stage2] Missing globals in Penalties header: {missing}")

    # ---------- policy: read ONLY from penalties header ----------
    ENUM_ALL = bool(globals().get("RUN_EXHAUSTIVE", True))
    BANK_TOP_M_PER_ROLE = int(globals().get("STAGE2_BANK_TOP_M_PER_ROLE", 0))  # 0 = keep all
    ENUM_CAP_PER_BP = int(globals().get("STAGE2_ENUM_CAP_PER_BP", 0))  # 0 = ∞
    INCLUDE_ANCHOR_IN_SUM = bool(globals().get("STAGE2_INCLUDE_ANCHOR_IN_SUM", True))
    STRICT_X_HASH = bool(globals().get("STAGE2_STRICT_X_HASH", False))
    TILE_MIN_COEF = float(globals().get("STAGE2_TILE_MIN_COEF", 0.0))
    FORCE_TILE_LABELING = bool(globals().get("STAGE2_FORCE_TILE_LABELING", False))  # default now False

    # per-blueprint storage throttle (for dense enum logs only)
    ENUM_TOP_FRAC_PER_BP = globals().get("STAGE2_ENUM_TOP_FRAC_PER_BP", 0.01)
    try:
        ENUM_TOP_FRAC_PER_BP = float(ENUM_TOP_FRAC_PER_BP)
    except Exception:
        ENUM_TOP_FRAC_PER_BP = 0.01
    if not (0.0 < ENUM_TOP_FRAC_PER_BP <= 1.0):
        ENUM_TOP_FRAC_PER_BP = 1.0  # fallback → store all

    ENUM_TOP_CAP_PER_BP = int(globals().get("STAGE2_ENUM_TOP_CAP_PER_BP", 0))  # 0 = no extra cap

    # display-only weights (combine method remains additive)
    W_BIC = float(globals().get("STAGE2_W_BIC", 1.0))
    W_PEN = float(globals().get("STAGE2_W_PENALTY", 1.0))

    # ---------- outputs ----------
    OUT_PREFIX = str(globals().get("OUT_PREFIX", "stage2"))
    out_bp = str(globals().get("OUT_STAGE2_BLUEPRINTS", f"{OUT_PREFIX}_blueprints_sorted.csv"))
    out_enums = str(globals().get("OUT_STAGE2_ENUMS_TOPN", f"{OUT_PREFIX}_enumerations_topN.csv"))
    out_enums_lines = str(globals().get("OUT_STAGE2_ENUMS_TOPN_LINES", f"{OUT_PREFIX}_enumerations_topN_lines.csv"))
    out_enums_all_sorted = str(
        globals().get("OUT_STAGE2_ENUMS_ALL_SORTED", f"{OUT_PREFIX}_enumerations_all_sorted.csv"))
    out_scores = str(globals().get("OUT_STAGE2_SCORES", f"{OUT_PREFIX}_candidate_scores.csv"))
    out_scores_sorted = str(globals().get("OUT_STAGE2_SCORES_SORTED", f"{OUT_PREFIX}_candidate_scores_sorted.csv"))
    out_lines_legacy = str(globals().get("OUT_STAGE2_SUM", f"{OUT_PREFIX}_stage2_peaks_summary.csv"))
    out_enums_db = str(globals().get("OUT_STAGE2_ENUMS_DB", f"{OUT_PREFIX}_stage2_enums.sqlite"))

    base_curve = np.zeros_like(y_corr_wo_al) if baseline is None else np.asarray(baseline, float)
    N = len(x)

    # ---------- helpers ----------
    def _is_anchor(pk):
        return str(pk.get("phase", "")).lower() == "al2o3"

    def _bp_key(roles, d0, kvec):
        return (tuple(sorted(map(str, roles))), round(float(d0), 6), tuple(int(k) for k in (kvec or [])))

    def _least_walk_remap(sel_rows, d0_star):
        """
        Least-walk matching between fitted peak centers and CIF predicted centers.

        STRICT policy (per user): we ONLY use
            micro_shift = (final fitted center) - (CIF base_center + d0_star)

        No fallbacks are allowed. If a non-anchor row is missing a finite
        'center' (final fitted peak center) or a finite 'base_center' (CIF
        profile peak center), this raises and stops Stage-2 immediately.
        """
        import numpy as _np

        if (not sel_rows) or (len(sel_rows) <= 1):
            return sel_rows

        # Split anchors vs non-anchors (anchors are NOT part of ms matching)
        non = []
        non_idx = []
        for i, r in enumerate(sel_rows):
            if not _is_anchor(r):
                non.append(r)
                non_idx.append(i)

        if len(non) <= 1:
            return sel_rows

        def _req_finite_float(val, field, r):
            try:
                f = float(val)
            except Exception:
                raise RuntimeError(
                    f"[Stage2/ms_pen] Non-numeric '{field}' for non-anchor peak: "
                    f"role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')} val={val!r}"
                )
            if not _np.isfinite(f):
                raise RuntimeError(
                    f"[Stage2/ms_pen] Non-finite '{field}' for non-anchor peak: "
                    f"role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')} val={val!r}"
                )
            return f

        # Collect fitted centers (absolute) and CIF predicted centers for each non-anchor peak
        fitted = []
        cif = []
        for r in non:
            if r.get("center", None) is None:
                raise RuntimeError(
                    f"[Stage2/ms_pen] Missing fitted 'center' for non-anchor peak "
                    f"(role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')}). "
                    f"Refusing fallback."
                )
            if r.get("base_center", None) is None:
                raise RuntimeError(
                    f"[Stage2/ms_pen] Missing CIF 'base_center' for non-anchor peak "
                    f"(role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')}). "
                    f"Refusing fallback."
                )

            ctr = _req_finite_float(r.get("center"), "center", r)
            base = _req_finite_float(r.get("base_center"), "base_center", r)

            fitted.append(ctr)
            cif.append(base + float(d0_star))

        # Build sorted pairing (optimal for 1D L1 assignment)
        f_order = sorted(range(len(non)), key=lambda k: fitted[k])
        c_order = sorted(range(len(non)), key=lambda k: cif[k])

        # Map: fitted_index -> cif_index
        assign = {f_order[k]: c_order[k] for k in range(len(non))}

        # Build new rows: keep fitted row, swap in CIF metadata from assigned row
        new_sel = list(sel_rows)
        for local_i, global_i in enumerate(non_idx):
            src_fit = dict(non[local_i])  # keeps fitted params (center/sigma/gamma/coef/role/sid/...)
            src_cif = non[assign[local_i]]  # provides CIF identity (phase/hkl/base_center)

            # Require CIF metadata to be finite
            base_new = _req_finite_float(src_cif.get("base_center"), "base_center", src_cif)
            ctr_new = _req_finite_float(src_fit.get("center"), "center", src_fit)

            # Overwrite CIF identity fields ONLY
            src_fit["phase"] = str(src_cif.get("phase", src_fit.get("phase", ""))).lower()
            src_fit["hkl"] = src_cif.get("hkl", src_fit.get("hkl", ""))
            src_fit["base_center"] = float(base_new)

            # Recompute micro_shift strictly from (CIF base + d0_star) to final fitted center
            src_fit["micro_shift"] = float(ctr_new - (float(base_new) + float(d0_star)))

            new_sel[global_i] = src_fit

        return new_sel

    def _parse_list(v):
        if isinstance(v, (list, tuple, np.ndarray)): return list(v)
        if v is None or (isinstance(v, float) and np.isnan(v)): return []
        if isinstance(v, str):
            s = v.strip()
            for parser in (json.loads, ast.literal_eval):
                try:
                    obj = parser(s)
                    if isinstance(obj, (list, tuple)): return list(obj)
                except Exception:
                    pass
            if "|" in s: return [p for p in s.split("|") if p]
            return [s] if s else []
        return [v]

    def _parse_float(v, default=np.nan):
        try:
            if v is None: return float(default)
            if isinstance(v, str) and v.strip() == "": return float(default)
            return float(v)
        except Exception:
            return float(default)

    # ---------- SQLite I/O ----------
    def _default_container_candidates():
        cands = []
        guess = f"{str(globals().get('OUT_PREFIX', 'run'))}_tiles_all.sqlite"
        if os.path.exists(guess):
            cands.append(guess)
        for p in sorted(glob.glob("*_tiles_all.sqlite"), key=os.path.getmtime, reverse=True):
            if p not in cands:
                cands.append(p)
        return cands

    # load cols_matrix, a_vector, active_mask too
    def _load_from_sqlite(container_path: str, uid: str):
        try:
            if not container_path or not os.path.exists(container_path):
                return None
            con = sqlite3.connect(container_path)
            try:
                cur = con.cursor()
                cur.execute("""
                            SELECT x,
                                   x_dtype,
                                   x_shape,
                                   yfit_corr,
                                   y_dtype,
                                   y_shape,
                                   cols_matrix,
                                   c_dtype,
                                   c_shape,
                                   a_vector,
                                   a_dtype,
                                   a_len,
                                   active_mask,
                                   m_dtype,
                                   m_len
                            FROM arr
                            WHERE uid = ? LIMIT 1
                            """, (uid,))
                row = cur.fetchone()
                if row is None:
                    return None
                (x_blob, x_dt, x_sh,
                 y_blob, y_dt, y_sh,
                 c_blob, c_dt, c_sh,
                 a_blob, a_dt, a_len,
                 m_blob, m_dt, m_len) = row

                def _arr(blob, dt, shape_json):
                    if blob is None:
                        return None
                    dt = np.dtype(dt)
                    shape = tuple(json.loads(shape_json)) if shape_json else ()
                    arr = np.frombuffer(blob, dtype=dt)
                    if shape:
                        arr = arr.reshape(shape)
                    return arr

                def _vec(blob, dt, n):
                    if blob is None:
                        return None
                    dt = np.dtype(dt)
                    n = int(n or 0)
                    arr = np.frombuffer(blob, dtype=dt)
                    if n and arr.size != n:
                        arr = arr[:n]
                    return arr

                x_sav = _arr(x_blob, x_dt, x_sh)
                yc = _arr(y_blob, y_dt, y_sh)
                colsM = _arr(c_blob, c_dt, c_sh)
                avec = _vec(a_blob, a_dt, a_len)
                amask = _vec(m_blob, m_dt, m_len)
                if yc is None:
                    return None

                cur.execute("SELECT columns_json, meta_json FROM jsn WHERE uid=? LIMIT 1", (uid,))
                row2 = cur.fetchone()
                if row2 is None:
                    return None
                columns = json.loads(row2[0])
                meta = json.loads(row2[1])

                if STRICT_X_HASH and x_sav is not None:
                    try:
                        hx_saved = str(meta.get("x_hash", ""))
                        hx_now = sha1(np.asarray(x, np.float64).tobytes()).hexdigest()[:12]
                        if hx_saved and hx_saved != hx_now:
                            return None
                    except Exception:
                        return None

                good_cols = []
                for c in (columns or []):
                    try:
                        for need in ("role", "phase", "hkl", "base_center", "rel", "sigma", "gamma"):
                            _ = c[need]
                        c.setdefault("micro_shift", 0.0)
                        c.setdefault("coef", float(c.get("coef", 0.0)))
                        good_cols.append(c)
                    except Exception:
                        continue

                pack = {
                    "yfit_corr": np.asarray(yc, float),
                    "columns": good_cols,
                    "meta": meta,
                    "container": container_path,
                    "uid": uid
                }

                if x_sav is not None:
                    pack["x"] = np.asarray(x_sav, float)

                if colsM is not None and avec is not None:
                    pack["cols_matrix"] = np.asarray(colsM, float)
                    pack["a_vector"] = np.asarray(avec, float)
                if amask is not None:
                    pack["active_mask"] = np.asarray(amask)
                return pack
            finally:
                try:
                    con.close()
                except Exception:
                    pass
        except Exception:
            return None

    def _load_all_bp_headers_from_sqlite(container_path: str):
        out = []
        try:
            con = sqlite3.connect(container_path)
            cur = con.cursor()
            cur.execute("SELECT uid, roles, k_vec, d0_star, BIC FROM idx")
            for uid, roles_s, k_vec_s, d0, bic in cur.fetchall():
                try:
                    roles = [r for r in (roles_s or "").split("|") if r]
                    k_vec = json.loads(k_vec_s) if (k_vec_s and k_vec_s.strip()) else []
                    if not roles or not np.isfinite(float(bic)):
                        continue
                    out.append({
                        "roles": roles,
                        "d0": float(d0),
                        "k_vec": [int(k) for k in k_vec],
                        "BIC": float(bic),
                        "tile_path": container_path,
                        "tile_id": str(uid),
                    })
                except Exception:
                    continue
            con.close()
        except Exception:
            pass
        return out

    # ---------- role banks & enumeration ----------
    def _load_role_banks_for_bp(bp):
        import sqlite3 as _sqlite3, json as _json, numpy as _np

        def _norm_pk(pk_like):
            try:
                return {
                    "phase": str(pk_like.get("phase", "")).lower(),
                    "hkl": str(pk_like.get("hkl", "")),
                    "base_center": float(pk_like.get("base_center", _np.nan)),
                    "center": float(pk_like.get("center", _np.nan)),  # <-- KEEP END (FIT) CENTER
                    "micro_shift": float(pk_like.get("micro_shift", 0.0)),
                    "rel": float(pk_like.get("rel", 1.0)),
                    "sigma": float(pk_like.get("sigma", pk_like.get("sg", _np.nan))),
                    "gamma": float(pk_like.get("gamma", pk_like.get("gm", _np.nan))),
                    "coef": float(pk_like.get("coef", 0.0)),
                    "sid": str(pk_like.get("sid", "")),
                    "bank_idx": int(pk_like.get("bank_idx", 10 ** 9)),
                }
            except Exception:
                return None

        rb = bp.get("role_banks")
        if isinstance(rb, dict) and rb:
            return rb

        path, uid = bp.get("tile_path"), bp.get("tile_id")
        if not (path and uid):
            return {}
        con = None
        try:
            con = _sqlite3.connect(path)
            cur = con.cursor()
            row = cur.execute(
                "SELECT meta_json, columns_json FROM jsn WHERE uid=? LIMIT 1",
                (uid,)
            ).fetchone()
            if not row:
                return {}
            meta_json, columns_json = row

            cols = []
            if columns_json:
                try:
                    cols = _json.loads(columns_json) or []
                except Exception:
                    cols = []
            sid_to_full = {}
            for c in cols:
                try:
                    sid = str(c.get("sid", ""))
                    if sid:
                        sid_to_full[sid] = c
                except Exception:
                    continue

            if meta_json:
                try:
                    meta = _json.loads(meta_json)
                except Exception:
                    meta = None
                if isinstance(meta, dict) and "role_banks" in meta and isinstance(meta["role_banks"], dict):
                    out = {}
                    for r, lst in (meta["role_banks"] or {}).items():
                        buf = []
                        for pk in (lst or []):
                            try:
                                sid = str(pk.get("sid", ""))
                                # IMPORTANT:
                                #   meta['role_banks'] entries carry the CIF/nominal base_center.
                                #   columns_json (sid_to_full) carries the *fitted/end* center (and coef).
                                # If we replace the bank entry with the columns_json row, we lose CIF centers
                                # and MS-pen becomes meaningless. So we MERGE:
                                #   - keep CIF base_center/phase/hkl/bank_idx from pk
                                #   - take fitted center + coef from the Stage-1 column when available
                                col = sid_to_full.get(sid, None)
                                if isinstance(col, dict):
                                    src = dict(col)
                                    try:
                                        src.update(pk)  # keep CIF base_center, phase/hkl, bank_idx, etc.
                                    except Exception:
                                        pass
                                    # Always prefer fitted/end center + coef from the Stage-1 column
                                    if col.get("center", None) is not None:
                                        src["center"] = col.get("center")
                                    if "coef" in col:
                                        src["coef"] = col.get("coef")
                                else:
                                    src = pk
                                n = _norm_pk(src)
                                if not n or n["phase"] == "al2o3":
                                    continue
                                buf.append(n)
                            except Exception:
                                continue
                        buf.sort(key=lambda d: d.get("bank_idx", 10 ** 9))
                        out[str(r)] = buf
                    return out

            out = {}
            for c in cols:
                try:
                    r = str(c.get("role", ""))
                    if not r or r == "__al_stub__":
                        continue
                    n = _norm_pk(c)
                    if not n or n["phase"] == "al2o3":
                        continue
                    out.setdefault(r, []).append(n)
                except Exception:
                    continue
            for r in list(out.keys()):
                out[r].sort(key=lambda d: d.get("bank_idx", 10 ** 9))
            return out
        except Exception:
            return {}
        finally:
            try:
                con and con.close()
            except Exception:
                pass

    def _enumerate_role_assignments(role_banks, roles, k_vec, allow_skip=True):
        if not roles or not k_vec or len(roles) != len(k_vec):
            return
        per_role_choices = []
        for rname, k in zip(roles, k_vec):
            bank = role_banks.get(str(rname), []) or []
            k = int(k)
            if k < 0:
                return
            if k == 0:
                per_role_choices.append([tuple()] if allow_skip else [])
                continue
            if k > len(bank):
                return
            per_role_choices.append([tuple(c) for c in combinations(bank, k)])
        for combo in product(*per_role_choices):
            yield {str(roles[i]): combo[i] for i in range(len(roles))}

    # ---------- penalties ----------

    # ---------- penalties ----------
    def _penalty_terms_for_sel(sel_rows, d0_star):
        import numpy as _np

        empty_terms = {
            "weak": 0.0,
            "phase_count": 0.0,
            "rolesplits": 0.0,
            "ms": 0.0,
            "fwhm_over": 0.0,
            "shrink": 0.0,
            "instr": 0.0,
            "barrier": 0.0,
            "kleft": 0.0,  # COUNT ONLY (logged), NOT a cost term
        }

        if not sel_rows:
            return 0.0, dict(empty_terms)

        # ignore Al2O3 in penalty logic
        peaks = [r for r in sel_rows if str(r.get("phase", "")).lower() != "al2o3"]
        if not peaks:
            return 0.0, dict(empty_terms)

        # -------- helpers (STRICT: no silent defaults) --------
        def _req_finite_float(val, field, r):
            try:
                f = float(val)
            except Exception:
                raise RuntimeError(
                    f"[Stage2/pen] Non-numeric '{field}' for peak: "
                    f"role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')} val={val!r}"
                )
            if not _np.isfinite(f):
                raise RuntimeError(
                    f"[Stage2/pen] Non-finite '{field}' for peak: "
                    f"role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')} val={val!r}"
                )
            return f

        def _req_pos_float(val, field, r):
            f = _req_finite_float(val, field, r)
            if f <= 0.0:
                raise RuntimeError(
                    f"[Stage2/pen] Non-positive '{field}' for peak: "
                    f"role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')} val={val!r}"
                )
            return f

        # Need widths_at_tth to compute width reference (instrument model) — NO FALLBACK
        widths_at_tth_fn = globals().get("widths_at_tth", None) or globals().get("widths_at_tth_fn", None)
        if widths_at_tth_fn is None:
            raise RuntimeError("[Stage2/pen] widths_at_tth is not defined (required for fwhm/shrink/instr penalties).")

        # Need tch_fwhm to convert sigma/gamma -> FWHM
        tch_fwhm_fn = globals().get("tch_fwhm", None) or globals().get("tch_fwhm_fn", None)
        if tch_fwhm_fn is None:
            raise RuntimeError("[Stage2/pen] tch_fwhm is not defined (required for fwhm/shrink/instr penalties).")

        # -------- weights (same intent as your current code, but strict reads) --------
        coef = _np.array([_req_finite_float(r.get("coef", None), "coef", r) for r in peaks], float)
        rel = _np.array([_req_finite_float(r.get("rel", None), "rel", r) for r in peaks], float)

        w_raw = coef * rel
        if not _np.any(w_raw > 0):
            w_raw = _np.clip(rel, 0, None)
        if not _np.any(w_raw > 0):
            w_raw = _np.ones(len(peaks), float)
        W = float(w_raw.sum()) or 1.0
        w_frac = w_raw / W

        VoxMax = float(globals()["VOX_SIMPLETON_TTH_MAX"])

        # -------- k_left + barrier gating (STRICT center_obs) --------
        k_left = 0
        pen_barrier = 0.0
        for r in peaks:
            if r.get("center", None) is None:
                raise RuntimeError(
                    f"[Stage2/pen] Missing fitted 'center' (role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')})."
                )
            center_obs = _req_finite_float(r.get("center"), "center", r)

            if center_obs < VoxMax - 1e-12:
                k_left += 1

            ph = str(r.get("phase", "")).lower()
            if (not allowed_by_separator_fn(ph, float(center_obs))) or (center_obs >= VoxMax - 1e-12):
                pen_barrier += float(globals()["BARRIER_LAMBDA"])

        if (k_left < int(globals()["EXH_K_LEFT_MIN"])) or (k_left > int(globals()["EXH_K_LEFT_MAX"])):
            pen_barrier += float(globals()["BARRIER_LAMBDA"])

        # -------- per-peak penalties (STRICT: no sigma/gamma fallbacks) --------
        MS_SHIFT_LAMBDA = float(globals()["MS_SHIFT_LAMBDA"])
        VOX_FWHM_LAMBDA = float(globals()["VOX_FWHM_LAMBDA"])
        WIDTH_SHRINK_LAMBDA = float(globals()["WIDTH_SHRINK_LAMBDA"])
        INSTR_PENALTY_LAMBDA = float(globals()["INSTR_PENALTY_LAMBDA"])

        pen_ms = 0.0
        pen_over = 0.0
        pen_shrink = 0.0
        pen_instr = 0.0

        # instrument reference at ~41° (same “global” anchor idea you’ve been using)
        sig41_ref, gam41_ref = widths_at_tth_fn(float(41.5) + float(d0_star))
        sig41_ref = _req_pos_float(sig41_ref, "sigma_ref_41", {"role": "INSTR_REF", "phase": "INSTR_REF", "hkl": ""})
        gam41_ref = _req_pos_float(gam41_ref, "gamma_ref_41", {"role": "INSTR_REF", "phase": "INSTR_REF", "hkl": ""})

        for r, wf in zip(peaks, w_frac):
            # STRICT: must have BOTH fitted center and CIF base_center
            if r.get("center", None) is None:
                raise RuntimeError(
                    f"[Stage2/pen] Missing fitted 'center' (role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')})."
                )
            if r.get("base_center", None) is None:
                raise RuntimeError(
                    f"[Stage2/pen] Missing CIF 'base_center' (role={r.get('role')} phase={r.get('phase')} hkl={r.get('hkl')})."
                )

            c_obs = _req_finite_float(r.get("center"), "center", r)
            base = _req_finite_float(r.get("base_center"), "base_center", r)

            # STRICT ms definition: (final fitted peak center) - (CIF center + d0_star)
            micro_eff = float(c_obs) - (float(base) + float(d0_star))
            pen_ms += MS_SHIFT_LAMBDA * abs(micro_eff)

            # STRICT widths: MUST exist and MUST be >0
            sig = _req_pos_float(r.get("sigma", None), "sigma", r)
            gam = _req_pos_float(r.get("gamma", None), "gamma", r)
            fwhm = float(tch_fwhm_fn(sig, gam))

            # reference width at THIS peak center (instrument model)
            sig_ref, gam_ref = widths_at_tth_fn(float(c_obs))
            sig_ref = _req_pos_float(sig_ref, "sigma_ref", r)
            gam_ref = _req_pos_float(gam_ref, "gamma_ref", r)
            fwhm_ref = float(tch_fwhm_fn(sig_ref, gam_ref))

            if fwhm_ref <= 0.0 or (not _np.isfinite(fwhm_ref)):
                raise RuntimeError(
                    f"[Stage2/pen] Bad fwhm_ref at center={c_obs}: fwhm_ref={fwhm_ref}"
                )

            # penalize relative broadening vs instrument width at that 2θ
            over_rel = max(0.0, (fwhm - fwhm_ref) / fwhm_ref)
            pen_over += VOX_FWHM_LAMBDA * float(wf) * float(over_rel)

            # penalize relative shrinking vs instrument width at that 2θ
            shrink_rel = max(0.0, (fwhm_ref - fwhm) / fwhm_ref)
            pen_shrink += WIDTH_SHRINK_LAMBDA * float(wf) * float(shrink_rel)

            # instrument-shape penalty (sigma/gamma ratio vs 41° reference)
            s_sig = float(sig) / float(sig41_ref)
            s_gam = float(gam) / float(gam41_ref)
            dev = 0.5 * ((s_sig - 1.0) ** 2 + (s_gam - 1.0) ** 2)
            pen_instr += INSTR_PENALTY_LAMBDA * float(wf) * float(dev)

        # -------- phase-count + weak-phase penalties (unchanged intent) --------
        phase_w = {}
        for r, wf in zip(peaks, w_frac):
            ph = str(r.get("phase", "")).lower()
            phase_w[ph] = phase_w.get(ph, 0.0) + float(wf)

        pen_phase = float(globals()["PHASE_COUNT_LAMBDA"]) * max(0, (len(phase_w) - 1))

        pen_weak = sum(
            float(globals()["WEAK_PHASE_LAMBDA"]) *
            (float(globals()["WEAK_PHASE_MIN_FRAC"]) - float(frac))
            for frac in phase_w.values()
            if float(frac) < float(globals()["WEAK_PHASE_MIN_FRAC"])
        )

        # rolesplit-count penalty (TOTAL): depends only on number of peaks (excluding anchor)
        npeaks = int(len(peaks))
        rolesplits = int(max(0, npeaks - 1))
        pen_rolesplits = float(globals()["ROLESPLIT_COUNT_LAMBDA"]) * float(rolesplits)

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
        total = float(sum(v for k, v in terms.items() if k != "kleft"))
        return total, terms

    # ---------- ingest blueprints ----------
    BP_REG, BP_KEYS, PACK_BY_KEY = [], set(), {}

    cand_list = []
    if (isinstance(candidates, str)
            and os.path.exists(candidates)
            and candidates.lower().endswith((".csv", ".tsv", ".txt"))):
        sep = "," if candidates.lower().endswith(".csv") else "\t"
        try:
            cand_list = pd.read_csv(candidates, sep=sep).to_dict(orient="records")
        except Exception:
            cand_list = []
    elif isinstance(candidates, pd.DataFrame):
        cand_list = candidates.to_dict(orient="records")
    elif isinstance(candidates, dict):
        cand_list = [candidates]
    elif isinstance(candidates, (list, tuple)):
        cand_list = [
            c if isinstance(c, dict)
            else (c.to_dict() if isinstance(c, pd.Series) else {})
            for c in candidates
        ]

    for cand in (cand_list or []):
        try:
            roles = _parse_list(cand.get("roles"))
            if not roles:
                continue
            d0_star = _parse_float(cand.get("d0_star", cand.get("d0", 0.0)), 0.0)
            k_vec = [int(_parse_float(v, 0)) for v in _parse_list(cand.get("k_vec"))]
            bic_raw = cand.get("BIC", cand.get("BIC_proxy", cand.get("bic")))
            bic = _parse_float(bic_raw, np.nan)
            tpath = cand.get("tile_path", cand.get("container"))
            tuid = cand.get("tile_id", cand.get("uid"))
            if not np.isfinite(bic) or not tpath or not tuid:
                continue
            pack = _load_from_sqlite(str(tpath), str(tuid))
            if pack is None:
                continue
            key = _bp_key(roles, d0_star, k_vec)
            if key in BP_KEYS:
                continue
            BP_REG.append({
                "roles": roles,
                "d0": d0_star,
                "k_vec": k_vec,
                "BIC": float(bic),
                "tile_path": str(tpath),
                "tile_id": str(tuid),
            })
            BP_KEYS.add(key)
            PACK_BY_KEY[key] = pack
        except Exception:
            continue

    if not BP_REG:
        for cpath in _default_container_candidates():
            headers = _load_all_bp_headers_from_sqlite(cpath)
            for h in headers:
                try:
                    key = _bp_key(h["roles"], h["d0"], h["k_vec"])
                    if key in BP_KEYS:
                        continue
                    pack = _load_from_sqlite(h["tile_path"], h["tile_id"])
                    if pack is None:
                        continue
                    BP_REG.append(h)
                    BP_KEYS.add(key)
                    PACK_BY_KEY[key] = pack
                except Exception:
                    continue
            if BP_REG:
                break

    if not BP_REG:
        print("[Stage-2] No valid blueprints found in SQLite — returning None.")
        globals()["LAST_STAGE2_OUTS"] = []
        return None

    # ---------- snapshot by BIC (for debugging only) ----------
    df_bp = pd.DataFrame(BP_REG).sort_values(["BIC"]).reset_index(drop=True)
    df_bp.index = df_bp.index + 1
    df_bp.index.name = "bp_rank"
    try:
        df_bp.to_csv(out_bp, index=True)
    except Exception:
        pass

    # ---------- blueprint set for enumeration: NO BIC GATING ----------
    df_bp_enum = df_bp.copy()

    packs_by_rank = {}

    # ---------- dense SQLite container for enumeration logs ----------
    if os.path.exists(out_enums_db):
        try:
            os.remove(out_enums_db)
        except Exception:
            pass
    enum_con = sqlite3.connect(out_enums_db)
    enum_cur = enum_con.cursor()
    try:
        enum_cur.execute("PRAGMA journal_mode=MEMORY;")
        enum_cur.execute("PRAGMA synchronous=OFF;")
    except Exception:
        pass
    enum_cur.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    enum_cur.execute("""
                     CREATE TABLE IF NOT EXISTS enum
                     (
                         bp_rank
                         INTEGER,
                         roles
                         TEXT,
                         d0
                         REAL,
                         k_vec
                         TEXT,
                         labeling_idx
                         INTEGER,
                         BIC
                         REAL,
                         penalty
                         REAL,
                         pen_weak
                         REAL,
                         pen_phases
                         REAL,
                         pen_rolesplits
                         REAL,
                         pen_ms
                         REAL,
                         pen_fwhm
                         REAL,
                         pen_shrink
                         REAL,
                         pen_instr
                         REAL,
                         pen_barrier
                         REAL,
                         k_left
                         REAL,
                         priority
                         REAL,
                         npeaks
                         INTEGER
                     )
                     """)

    # --- ADD THIS (required because you INSERT into enum_line later) ---
    enum_cur.execute("""
                     CREATE TABLE IF NOT EXISTS enum_line
                     (
                         bp_rank
                         INTEGER,
                         labeling_idx
                         INTEGER,
                         role
                         TEXT,
                         variant_index
                         INTEGER,
                         source
                         TEXT,
                         phase
                         TEXT,
                         hkl
                         TEXT,
                         base_center
                         REAL,
                         center
                         REAL,
                         micro_shift
                         REAL,
                         rel
                         REAL,
                         sigma
                         REAL,
                         gamma
                         REAL,
                         coef
                         REAL,
                         raw_coef
                         REAL,
                         tile_coef
                         REAL,
                         weight_proxy
                         REAL,
                         d0
                         REAL,
                         sid
                         TEXT
                     )
                     """)
    meta_rows = [
        ("stage2_enums_schema", "v1_dense_sqlite"),
        ("out_prefix", OUT_PREFIX),
        ("W_BIC", str(W_BIC)),
        ("W_PEN", str(W_PEN)),
        ("STAGE2_ENUM_TOP_FRAC_PER_BP", str(ENUM_TOP_FRAC_PER_BP)),
        ("STAGE2_ENUM_TOP_CAP_PER_BP", str(ENUM_TOP_CAP_PER_BP)),
    ]
    enum_cur.execute("DELETE FROM meta")
    enum_cur.executemany("INSERT INTO meta(key,value) VALUES (?,?)", meta_rows)
    enum_con.commit()

    # ---------- streaming enumeration buffers ----------
    enum_rows_buffer = []
    enum_lines_buffer = []
    enum_rows_total = 0
    enum_lines_total = 0
    ENUM_CHUNK_ROWS = int(globals().get("STAGE2_ENUM_CHUNK_ROWS", 200000)) or 200000

    best_by_bp = {}

    # ---------- helpers for chunked DB writing ----------
    def _flush_enum_buffers():
        nonlocal enum_rows_total, enum_lines_total
        if enum_rows_buffer:
            rows = [
                (
                    r["bp_rank"], r["roles"], r["d0"], r["k_vec"],
                    r["labeling_idx"], r["BIC"], r["penalty"],
                    r["pen_weak"], r["pen_phases"], r["pen_rolesplits"], r["pen_ms"],
                    r["pen_fwhm"], r["pen_shrink"], r["pen_instr"],
                    r["pen_barrier"], r["k_left"], r["priority"],
                    r["npeaks"],
                )
                for r in enum_rows_buffer
            ]
            enum_cur.executemany("""
                                 INSERT INTO enum (bp_rank, roles, d0, k_vec,
                                                   labeling_idx, BIC, penalty,
                                                   pen_weak, pen_phases, pen_rolesplits, pen_ms,
                                                   pen_fwhm, pen_shrink, pen_instr,
                                                   pen_barrier, k_left, priority, npeaks)
                                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                 """, rows)

            enum_rows_total += len(enum_rows_buffer)
            enum_rows_buffer.clear()

        if enum_lines_buffer:
            rows_l = [
                (
                    r["bp_rank"], r["labeling_idx"], r["role"], r["variant_index"],
                    r["source"], r["phase"], r["hkl"],
                    r["base_center"], r["center"], r["micro_shift"], r["rel"],
                    r["sigma"], r["gamma"], r["coef"],
                    r["raw_coef"], r["tile_coef"],
                    r["weight_proxy"], r["d0"], r["sid"],
                )
                for r in enum_lines_buffer
            ]
            enum_cur.executemany("""
                                 INSERT INTO enum_line (bp_rank, labeling_idx, role, variant_index,
                                                        source, phase, hkl,
                                                        base_center, center, micro_shift, rel,
                                                        sigma, gamma, coef,
                                                        raw_coef, tile_coef,
                                                        weight_proxy, d0, sid)
                                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                 """, rows_l)
            enum_lines_total += len(enum_lines_buffer)
            enum_lines_buffer.clear()
        enum_con.commit()

    # ---------- emit helpers ----------
    def _emit_rows(bp_rank, d0_star, roles, k_vec, labeling_idx, BIC_val, sel_rows,
                   per_role_idx, source_tag):
        roles_key = "|".join(map(str, roles))
        # Enforce least-walk CIF↔fit matching (see user contract) BEFORE scoring/logging
        sel_rows = _least_walk_remap(sel_rows, d0_star)

        phases_sig = "|".join(str(r.get("phase", "")) for r in sel_rows)
        hkls_sig = "|".join(str(r.get("hkl", "")) for r in sel_rows)

        penalty_val, pen_terms = _penalty_terms_for_sel(sel_rows, d0_star)
        npeaks_val = int(sum(k_vec))

        score_bic_component = W_BIC * float(BIC_val)
        score_penalty_component = W_PEN * float(penalty_val)
        total_score = float(score_bic_component + score_penalty_component)

        row = {
            "bp_rank": int(bp_rank),
            "roles": "|".join(map(str, roles)),
            "d0": float(d0_star),
            "k_vec": json.dumps(list(map(int, k_vec))),
            "labeling_idx": int(labeling_idx),
            "BIC": float(BIC_val),

            "penalty": float(penalty_val),
            "pen_weak": float(pen_terms.get("weak", 0.0)),
            "pen_phases": float(pen_terms.get("phase_count", 0.0)),
            "pen_rolesplits": float(pen_terms.get("rolesplits", 0.0)),
            "pen_ms": float(pen_terms.get("ms", 0.0)),
            "pen_fwhm": float(pen_terms.get("fwhm_over", 0.0)),
            "pen_shrink": float(pen_terms.get("shrink", 0.0)),
            "pen_instr": float(pen_terms.get("instr", 0.0)),
            "pen_barrier": float(pen_terms.get("barrier", 0.0)),
            "k_left": float(pen_terms.get("kleft", 0.0)),

            "priority": 0.0,
            "npeaks": int(npeaks_val),
            "choice_idx_per_role": json.dumps(per_role_idx),
            "simpleton_ids_per_role": json.dumps([source_tag] * len(roles)),
            "sel_phases": phases_sig,
            "sel_hkls": hkls_sig,
        }

        enum_rows_buffer.append(row)
        for ln in sel_rows:
            enum_lines_buffer.append(ln)
        if ENUM_CHUNK_ROWS > 0 and len(enum_rows_buffer) >= ENUM_CHUNK_ROWS:
            _flush_enum_buffers()

        bp_rank_int = int(bp_rank)
        prev = best_by_bp.get(bp_rank_int)
        if (prev is None) or (total_score < prev["total_score"]):
            best_by_bp[bp_rank_int] = {
                "bp_rank": bp_rank_int,
                "roles": row["roles"],
                "d0": row["d0"],
                "k_vec": row["k_vec"],
                "labeling_idx": int(labeling_idx),
                "BIC": row["BIC"],
                "penalty": row["penalty"],
                "npeaks": row["npeaks"],
                "score_bic_component": float(score_bic_component),
                "score_penalty_component": float(score_penalty_component),
                "total_score": float(total_score),
            }

    def _push_tile_first(variants, tile_sids):
        if not tile_sids:
            return variants
        sid_set = set(tile_sids)
        hit = [v for v in variants if str(v.get("sid", "")) in sid_set]
        miss = [v for v in variants if str(v.get("sid", "")) not in sid_set]
        return hit + miss

    # ---------- FIT + TILE path ----------
    def _enum_tile_exact(bp_rank, bp_row, pack):
        if not pack:
            return 0
        roles = list(bp_row["roles"])
        d0_star = float(bp_row["d0"])
        k_vec = list(bp_row["k_vec"])
        all_cols = pack.get("columns", []) or []

        per_role_lines = {str(rk): [] for rk in roles}
        for c in all_cols:
            try:
                if float(c.get("coef", 0.0)) < TILE_MIN_COEF:
                    continue
                if str(c.get("phase", "")).lower() == "al2o3":
                    continue
                per_role_lines[str(c.get("role", ""))].append(c)
            except Exception:
                continue
        for rk in list(per_role_lines.keys()):
            per_role_lines[rk].sort(key=lambda c: float(c.get("coef", 0.0)), reverse=True)

        sel_rows, per_role_idx, ok = [], [], True
        for rk, k in zip(roles, k_vec):
            pool = per_role_lines.get(str(rk), [])
            if int(k) > len(pool):
                ok = False
                break
            chosen = pool[:int(k)]
            role_choice_idxs = []
            for c in chosen:
                try:
                    base = float(c["base_center"])
                    rel = float(c.get("rel", 1.0))
                    sigma = float(c["sigma"])
                    gamma = float(c["gamma"])

                    # STRICT: the blueprint must provide the final fitted absolute center.
                    # No reconstruction from (base_center + d0 + micro_shift) is allowed.
                    ctr_val = c.get("center", None)
                    if ctr_val is None:
                        raise RuntimeError(
                            f"[Stage2/ms_pen] Missing fitted 'center' in tile peak row: "
                            f"role={c.get('role')} phase={c.get('phase')} hkl={c.get('hkl')} base_center={base}"
                        )
                    try:
                        c_t = float(ctr_val)
                    except Exception:
                        raise RuntimeError(
                            f"[Stage2/ms_pen] Non-numeric fitted 'center' in tile peak row: "
                            f"role={c.get('role')} phase={c.get('phase')} hkl={c.get('hkl')} center={ctr_val!r}"
                        )
                    if not np.isfinite(c_t):
                        raise RuntimeError(
                            f"[Stage2/ms_pen] Non-finite fitted 'center' in tile peak row: "
                            f"role={c.get('role')} phase={c.get('phase')} hkl={c.get('hkl')} center={ctr_val!r}"
                        )
                    micro = float(c_t - (base + d0_star))

                    if not allowed_by_separator_fn(str(c.get("phase", "")).lower(), c_t):
                        continue
                    row_l = {
                        "bp_rank": int(bp_rank),
                        "labeling_idx": 0,
                        "role": str(rk),
                        "variant_index": -1,
                        "source": "tile",
                        "phase": str(c.get("phase", "")).lower(),
                        "hkl": str(c.get("hkl", "")),
                        "base_center": base,
                        "center": c_t,
                        "micro_shift": micro,
                        "rel": rel,
                        "sigma": sigma,
                        "gamma": gamma,
                        "coef": float(c.get("coef", 0.0)),
                        "raw_coef": float(c.get("coef", 0.0)),
                        "tile_coef": float(c.get("coef", 0.0)),
                        "weight_proxy": float(c.get("coef", 0.0)),
                        "d0": float(d0_star),
                        "sid": str(c.get("sid", "")),
                    }
                    sel_rows.append(row_l)
                    role_choice_idxs.append(-1)
                except Exception:
                    continue
            per_role_idx.append(role_choice_idxs)

        if not ok or not sel_rows:
            return 0

        BIC_val = float(bp_row["BIC"])
        _emit_rows(bp_rank, d0_star, roles, k_vec, 0, BIC_val, sel_rows, per_role_idx, "tile")
        return 1

    # ---------- FIT + BANK enumeration ----------
    def _enum_from_sqlite_banks(bp_rank, bp_row, pack,
                                start_labeling_idx=1,
                                cap_for_this_bp=10 ** 12,
                                full_emit=False):
        if not pack:
            return 0

        roles = list(bp_row["roles"])
        d0_star = float(bp_row["d0"])
        k_vec = list(bp_row["k_vec"])

        role_banks = _load_role_banks_for_bp(
            {"tile_path": pack["container"], "tile_id": pack["uid"]}
        )

        tile_sids_by_role = {}
        for c in (pack.get("columns", []) or []):
            try:
                if str(c.get("phase", "")).lower() == "al2o3":
                    continue
                rk = str(c.get("role", ""))
                sid = str(c.get("sid", ""))
                if rk and sid:
                    tile_sids_by_role.setdefault(rk, []).append(sid)
            except Exception:
                continue

        for rk in list(role_banks.keys()):
            role_banks[rk] = _push_tile_first(
                role_banks[rk],
                tile_sids_by_role.get(rk, [])
            )
            if (not full_emit) and BANK_TOP_M_PER_ROLE > 0:
                role_banks[rk] = role_banks[rk][:BANK_TOP_M_PER_ROLE]

        # Pre-filter impossible variants by separator
        # Pre-filter impossible variants by separator
        # Pre-filter impossible variants by separator
        for rk in list(role_banks.keys()):
            bank = role_banks.get(rk, [])
            filtered = []
            for pk in bank:
                try:
                    base = float(pk["base_center"])
                    micro0 = float(pk.get("micro_shift", 0.0))

                    c_center = pk.get("center", None)
                    try:
                        c_t = float(c_center) if c_center is not None else float("nan")
                    except Exception:
                        c_t = float("nan")

                    if not np.isfinite(c_t):
                        c_t = base + d0_star + micro0

                    ph = str(pk.get("phase", "")).lower()
                    if not allowed_by_separator_fn(ph, c_t):
                        continue
                    filtered.append(pk)
                except Exception:
                    continue
            role_banks[rk] = filtered

        for rk, k in zip(roles, k_vec):
            if int(k) > len(role_banks.get(str(rk), [])):
                return 0

        # Count total combinations for this blueprint
        total_combos = 1
        for rk, k in zip(roles, k_vec):
            k_i = int(k)
            if k_i <= 0:
                continue
            bank = role_banks.get(str(rk), [])
            n_bank = len(bank)
            if k_i > n_bank:
                total_combos = 0
                break
            total_combos *= _comb(n_bank, k_i)

        if total_combos <= 0:
            return 0

        effective_total = total_combos
        if cap_for_this_bp > 0 and cap_for_this_bp < effective_total:
            effective_total = cap_for_this_bp

        BIC_val_const = float(bp_row["BIC"])
        labeling_idx = int(start_labeling_idx)

        # ============================================================
        # DEFAULT MODE (unchanged intent): enumerate all labelings,
        # but only STORE the best fraction per blueprint.
        # ============================================================
        top_frac = ENUM_TOP_FRAC_PER_BP
        if not (0.0 < top_frac <= 1.0):
            top_frac = 1.0

        max_keep = int(max(1, round(effective_total * top_frac)))
        if ENUM_TOP_CAP_PER_BP > 0 and max_keep > ENUM_TOP_CAP_PER_BP:
            max_keep = ENUM_TOP_CAP_PER_BP
        if ENUM_CAP_PER_BP > 0 and max_keep > ENUM_CAP_PER_BP:
            max_keep = ENUM_CAP_PER_BP

        def _roundf(v, nd=8):
            try:
                return round(float(v), nd)
            except Exception:
                return 0.0

        seen_penalty_sigs = set()
        kept_enums = []
        total_for_bp = 0

        def _assignment_to_sel_rows(assignment, bp_rank, labeling_idx, d0_star):
            sel_rows, illegal = [], False
            for rk in roles:
                for pk0 in assignment.get(rk, ()):
                    try:
                        base = float(pk0["base_center"])
                        rel = float(pk0.get("rel", 0.0))
                        sigma = float(pk0["sigma"])
                        gamma = float(pk0["gamma"])

                        ctr_val = pk0.get("center", None)
                        try:
                            c_t = float(ctr_val) if ctr_val is not None else float("nan")
                        except Exception:
                            c_t = float("nan")

                        # IMPORTANT: many bank variants are not the selected Stage-1 sid, so they have no fitted center.
                        # In Stage-2 we still must enumerate them. Use the bank’s own (base_center + d0 + micro_shift).
                        if not np.isfinite(c_t):
                            c_t = float(base) + float(d0_star) + float(pk0.get("micro_shift", 0.0))

                        micro = float(c_t - (float(base) + float(d0_star)))

                        ph = str(pk0.get("phase", "")).lower()

                        if not allowed_by_separator_fn(ph, c_t):
                            illegal = True
                            break

                        row_l = {
                            "bp_rank": int(bp_rank),
                            "labeling_idx": int(labeling_idx),
                            "role": str(rk),
                            "variant_index": -1,
                            "source": "sqlite_bank",
                            "phase": ph,
                            "hkl": str(pk0.get("hkl", "")),
                            "base_center": base,
                            "center": c_t,
                            "micro_shift": micro,
                            "rel": rel,
                            "sigma": sigma,
                            "gamma": gamma,
                            "coef": float(pk0.get("coef", 0.0)),
                            "raw_coef": float(pk0.get("coef", 0.0)),
                            "tile_coef": 0.0,
                            "weight_proxy": float(pk0.get("coef", 0.0)),
                            "d0": float(d0_star),
                            "sid": str(pk0.get("sid", "")),
                        }
                        sel_rows.append(row_l)
                    except Exception:
                        illegal = True
                        break
                if illegal:
                    break

            if illegal or not sel_rows:
                return None
            return sel_rows

        for assignment in _enumerate_role_assignments(role_banks, roles, k_vec, allow_skip=True):
            if cap_for_this_bp > 0 and total_for_bp >= cap_for_this_bp:
                break

            sel_rows = _assignment_to_sel_rows(assignment, bp_rank, labeling_idx, d0_star)
            if not sel_rows:
                labeling_idx += 1
                continue

            sel_rows = _least_walk_remap(sel_rows, d0_star)
            penalty_val, pen_terms = _penalty_terms_for_sel(sel_rows, d0_star)
            pen_sig = (
                _roundf(BIC_val_const),
                _roundf(penalty_val),
                _roundf(pen_terms.get("weak", 0.0)),
                _roundf(pen_terms.get("phase_count", 0.0)),
                _roundf(pen_terms.get("ms", 0.0)),
                _roundf(pen_terms.get("fwhm_over", 0.0)),
                _roundf(pen_terms.get("shrink", 0.0)),
                _roundf(pen_terms.get("instr", 0.0)),
                _roundf(pen_terms.get("barrier", 0.0)),
                int(pen_terms.get("kleft", 0)),
            )
            if pen_sig in seen_penalty_sigs:
                labeling_idx += 1
                continue
            seen_penalty_sigs.add(pen_sig)

            total_for_bp += 1

            score_bic_component = W_BIC * float(BIC_val_const)
            score_penalty_component = W_PEN * float(penalty_val)
            total_score = float(score_bic_component + score_penalty_component)

            npeaks_val = int(sum(k_vec))
            per_role_idx = [[-1 for _ in assignment.get(rk, ())] for rk in roles]

            enum_data = {
                "roles": roles,
                "d0": d0_star,
                "k_vec": k_vec,
                "labeling_idx": int(labeling_idx),
                "BIC": float(BIC_val_const),
                "npeaks": npeaks_val,
                "per_role_idx": per_role_idx,
                "total_score": total_score,
                "assignment": assignment,
            }

            if len(kept_enums) < max_keep:
                kept_enums.append(enum_data)
            else:
                worst_idx = max(
                    range(len(kept_enums)),
                    key=lambda i: kept_enums[i]["total_score"],
                )
                if total_score < kept_enums[worst_idx]["total_score"]:
                    kept_enums[worst_idx] = enum_data

            labeling_idx += 1

        for ed in kept_enums:
            sel_rows = _assignment_to_sel_rows(ed["assignment"], bp_rank, ed["labeling_idx"], ed["d0"])
            if not sel_rows:
                continue
            sel_rows = _least_walk_remap(sel_rows, ed["d0"])
            _emit_rows(
                bp_rank,
                ed["d0"],
                ed["roles"],
                ed["k_vec"],
                ed["labeling_idx"],
                ed["BIC"],
                sel_rows,
                ed["per_role_idx"],
                "sqlite_bank",
            )

        return len(kept_enums)

    # ---------- enumerate ----------
    bp_row_by_rank = {}

    # PASS 1:
    # - Enumerate ALL blueprints (so you truly get "top 1% of EACH blueprint")
    # - Store only the normal per-blueprint subset (full_emit=False always)
    iterator = df_bp_enum.itertuples(index=True)

    for row in iterator:
        bp_rank = int(row.Index)
        bp_row = row._asdict()
        bp_row_by_rank[bp_rank] = bp_row

        roles, d0, k_vec = list(row.roles), float(row.d0), list(row.k_vec)
        key = _bp_key(roles, d0, k_vec)
        pack = PACK_BY_KEY.get(key, None)
        if pack is None:
            pack = _load_from_sqlite(row.tile_path, row.tile_id)
            if pack:
                PACK_BY_KEY[key] = pack
        if pack:
            packs_by_rank[bp_rank] = pack

        _ = _enum_tile_exact(bp_rank, bp_row, pack)

        cap_for_this_bp = (10 ** 12) if (ENUM_CAP_PER_BP <= 0) else ENUM_CAP_PER_BP
        _ = _enum_from_sqlite_banks(
            bp_rank, bp_row, pack,
            start_labeling_idx=1,
            cap_for_this_bp=cap_for_this_bp,
            full_emit=False,
        )

    _flush_enum_buffers()

    # PASS 2:
    # - Rank blueprints by best TOTAL SCORE from pass-1 (best_by_bp)
    # - Take top X% and FULLY enumerate + store them (full_emit=True)

    total_enums = enum_rows_total
    total_lines = enum_lines_total

    if total_enums == 0 or total_lines == 0 or not best_by_bp:
        print("[Stage-2] No valid enumerations produced — returning None.")
        try:
            enum_con.close()
        except Exception:
            pass
        globals()["LAST_STAGE2_OUTS"] = []
        return None

    # ---------- winner selection using per-blueprint best (NO BIC GATING) ----------
    df_bp_best = pd.DataFrame(best_by_bp.values())
    if df_bp_best.empty:
        print("[Stage-2] best_by_bp is empty — returning None.")
        try:
            enum_con.close()
        except Exception:
            pass
        globals()["LAST_STAGE2_OUTS"] = []
        return None

    df_enum_bp = (
        df_bp_best
        .sort_values(["total_score", "npeaks", "BIC", "bp_rank"])
        .reset_index(drop=True)
    )

    # df_enum_bp.iloc[0] is the winner blueprint / k_vec combo
    # IMPORTANT: use the *actual* winning labeling_idx for reconstruction.
    # Do NOT force 0 here, or you always drop back to the tile labeling.
    win_bp = int(df_enum_bp.iloc[0]["bp_rank"])
    win_lbl = int(df_enum_bp.iloc[0]["labeling_idx"])

    # ---------- export top-N combos + lines to compact CSVs ----------
    try:
        ENUM_TOPN = int(globals().get("STAGE2_ENUM_TOPN", 200))
        if ENUM_TOPN > 0:
            q_enum = """
                     SELECT bp_rank, \
                            roles, \
                            d0, \
                            k_vec, \
                            labeling_idx, \
                            BIC, \
                            penalty, \
                            pen_weak, \
                            pen_phases, \
                            pen_rolesplits, \
                            pen_ms, \
                            pen_fwhm, \
                            pen_shrink, \
                            pen_instr, \
                            pen_barrier, \
                            k_left, \
                            priority, \
                            npeaks
                     FROM enum
                     ORDER BY npeaks ASC, \
                              (BIC * ? + penalty * ?) ASC, \
                              BIC ASC, \
                              bp_rank ASC, \
                              labeling_idx ASC LIMIT ? \
                     """
            df_top = pd.read_sql_query(q_enum, enum_con, params=(W_BIC, W_PEN, ENUM_TOPN))

            if not df_top.empty:
                df_top["score_bic_component"] = W_BIC * df_top["BIC"].astype(float)
                df_top["score_penalty_component"] = W_PEN * df_top["penalty"].astype(float)
                df_top["total_score"] = df_top["score_bic_component"] + df_top["score_penalty_component"]
                df_top.to_csv(out_enums, index=False)

                pairs = {(int(r.bp_rank), int(r.labeling_idx)) for r in df_top.itertuples(index=False)}
                lines_list = []
                for bp_i, lbl_i in pairs:
                    q_lines = """
                              SELECT bp_rank, \
                                     labeling_idx, \
                                     role, \
                                     variant_index,
                                     source, \
                                     phase, \
                                     hkl,
                                     base_center, \
                                     center, \
                                     micro_shift, \
                                     rel,
                                     sigma, \
                                     gamma, \
                                     coef,
                                     raw_coef, \
                                     tile_coef,
                                     weight_proxy, \
                                     d0, \
                                     sid
                              FROM enum_line
                              WHERE bp_rank = ? \
                                AND labeling_idx = ? \
                              """
                    df_li = pd.read_sql_query(q_lines, enum_con, params=(bp_i, lbl_i))
                    if not df_li.empty:
                        lines_list.append(df_li)
                if lines_list:
                    df_lines_top = pd.concat(lines_list, ignore_index=True)
                    df_lines_top.to_csv(out_enums_lines, index=False)
    except Exception:
        pass

    # ---------- reconstruct winner EXACTLY from SQLite (no recomputation) ----------
    # At this point df_enum_bp has already been sorted so that row 0 is the
    # global Stage-2 winner. We also decided which labeling index to export
    # via FORCE_TILE_LABELING, stored in win_bp / win_lbl.
    best_d0 = float(df_enum_bp.iloc[0]["d0"])

    # Load the Stage-1 pack (from *_tiles_all.sqlite) corresponding to this blueprint.
    pack = packs_by_rank[win_bp]
    x_local = np.asarray(x, float)
    cols_full = pack.get("columns", [])
    colsM = pack.get("cols_matrix")
    avec = pack.get("a_vector")

    # Build SID → column index lookup (only used as an optional fast-path)
    sid_to_j = {}
    for j, c in enumerate(cols_full):
        sid = str(c.get("sid", ""))
        if sid:
            sid_to_j[sid] = j

    # Pull the winner's enum_line rows from the Stage-2 sqlite
    rows_df = pd.read_sql_query(
        """
        SELECT *
        FROM enum_line
        WHERE bp_rank = ?
          AND labeling_idx = ?
        """
        , enum_con, params=(win_bp, win_lbl)
    )
    if rows_df.empty:
        raise RuntimeError("Stage-2: winner labeling has no enum_line rows.")

    used_lines = [dict(r) for _, r in rows_df.iterrows()]

    exact_pack_available = (
            colsM is not None
            and avec is not None
            and colsM.shape[1] == avec.size
    )

    # Rebuild yfit_corr_exact with REAL amplitudes:
    #  - Prefer exact Stage-1 pack only when SID matches
    #  - Otherwise use enum_line (center/sigma/gamma/coef) directly
    # --- Stage-2 plot MUST use the frozen Stage-1 fit (labeling does not change the fit) ---
    yfit_corr_exact = np.asarray(pack.get("yfit_corr"), float)
    if yfit_corr_exact.size == 0:
        # fallback for weird/old packs
        if colsM is not None and avec is not None and colsM.shape[1] == np.asarray(avec).size:
            yfit_corr_exact = np.asarray(colsM, float) @ np.asarray(avec, float)
        else:
            yfit_corr_exact = np.zeros_like(y_corr_wo_al, dtype=float)

    # --- Build sel so per-phase sums have real amplitudes (from Stage-1 columns) ---
    # Map enum_line rows -> Stage-1 columns by (role, slot order). This is display-only.
    role_to_cols = {}
    for j, c in enumerate(cols_full):
        role = str(c.get("role", ""))
        if not role:
            continue
        slot = int(c.get("slot", 0))
        ctr = float(c.get("center", 0.0))
        role_to_cols.setdefault(role, []).append((slot, ctr, j))
    for role, lst in role_to_cols.items():
        lst.sort(key=lambda t: (t[0], t[1], t[2]))  # stable: slot, center, j

    lines_by_role = {}
    for ln in used_lines:
        role = str(ln.get("role", ""))
        lines_by_role.setdefault(role, []).append(ln)
    for role, lst in lines_by_role.items():
        lst.sort(key=lambda d: (
            int(d.get("variant_index", -1)),
            float(d.get("center", d.get("base_center", 0.0))),
            str(d.get("phase", "")),
            str(d.get("hkl", "")),
        ))

    # Assign each winner line a Stage-1 column index (if available)
    avec_arr = None
    if avec is not None:
        avec_arr = np.asarray(avec, float)

    for role, ln_list in lines_by_role.items():
        col_list = role_to_cols.get(role, [])
        for i, ln in enumerate(ln_list):
            if i < len(col_list):
                _, _, j = col_list[i]
                ln["__j_assign__"] = j
                if avec_arr is not None and 0 <= j < avec_arr.size:
                    ln["__amp_used__"] = float(avec_arr[j])
                else:
                    ln["__amp_used__"] = float(cols_full[j].get("coef", 0.0))
            else:
                ln["__j_assign__"] = None
                ln["__amp_used__"] = float(ln.get("raw_coef", ln.get("coef", 0.0)))

    # Build final per-peak selection list:
    # - phase/hkl from enum_line (winner labeling)
    # - shape params from Stage-1 column (so the phase sums match the frozen fit)
    sel = []
    for ln in used_lines:
        j = ln.get("__j_assign__", None)
        src = cols_full[j] if (j is not None and 0 <= j < len(cols_full)) else ln
        amp = float(ln.get("__amp_used__", 0.0))

        # --- MS-PEN DEFINITIVE CONTRACT (winner reporting) ---
        # Each selected peak MUST carry:
        #   base_center = CIF center (unshifted)
        #   center      = fitted/end absolute center used by this labeling
        #   micro_shift = center - (base_center + best_d0)
        base_cif = float(ln.get("base_center", src.get("base_center", 0.0)))
        c_fit = ln.get("center", None)
        try:
            c_fit = float(c_fit) if c_fit is not None else np.nan
        except Exception:
            c_fit = np.nan
        if not np.isfinite(float(c_fit)):
            c_fit = float(base_cif) + float(best_d0) + float(ln.get("micro_shift", 0.0))
        micro_eff = float(c_fit) - (float(base_cif) + float(best_d0))

        sel.append({
            "role": str(ln.get("role", src.get("role", ""))),
            "phase": str(ln.get("phase", src.get("phase", ""))).lower(),
            "hkl": ln.get("hkl", src.get("hkl", "")),
            "base_center": float(base_cif),
            "center": float(c_fit),
            "micro_shift": float(micro_eff),
            "rel": float(ln.get("rel", src.get("rel", 1.0))),
            "sigma": float(src.get("sigma", ln.get("sigma", 0.0))),
            "gamma": float(src.get("gamma", ln.get("gamma", 0.0))),
            "coef": float(amp),
            "sid": str(ln.get("sid", src.get("sid", ""))),
        })

    # Add locked Al2O3 anchor peak (unchanged logic)
    # Make sure these names exist BEFORE the anchor block.
    # dict.get(key, default) evaluates 'default' immediately, so missing names
    # would trip NameError and the anchor would be silently skipped.
    template_sig_at_41 = globals().get("template_sig_at_41", None)
    template_gam_at_41 = globals().get("template_gam_at_41", None)
    if template_sig_at_41 is None or template_gam_at_41 is None:
        try:
            w41 = widths_at_tth_fn(41.5 + float(best_d0))
            if isinstance(w41, dict):
                if template_sig_at_41 is None:
                    template_sig_at_41 = w41.get("sigma", None)
                if template_gam_at_41 is None:
                    template_gam_at_41 = w41.get("gamma", None)
            else:
                if template_sig_at_41 is None:
                    template_sig_at_41 = w41[0]
                if template_gam_at_41 is None:
                    template_gam_at_41 = w41[1]
        except Exception:
            pass
    if template_sig_at_41 is None:
        template_sig_at_41 = 0.05
    if template_gam_at_41 is None:
        template_gam_at_41 = 0.05

    # Add locked Al2O3 anchor peak (unchanged logic)
    if AL2O3_LOCKED is not None and best_d0 is not None:
        try:
            L = dict(AL2O3_LOCKED)
            L["phase"] = "al2o3"

            # Anchor also follows the same center bookkeeping:
            #   base_center = CIF/nominal anchor center (~41 deg, unshifted)
            #   center      = base_center + best_d0 + micro_shift
            base_cif = float(L.get("base_center", 41.5))
            micro0 = float(L.get("micro_shift", 0.0))
            c_fit = float(L.get("center", base_cif + float(best_d0) + micro0))

            L["base_center"] = base_cif
            L["center"] = c_fit
            L["micro_shift"] = float(c_fit) - (float(base_cif) + float(best_d0))

            L["sigma"] = float(L.get("sigma", template_sig_at_41))
            L["gamma"] = float(L.get("gamma", template_gam_at_41))

            sel.append({
                "role": str(L.get("role", "ANCR")),
                "phase": "al2o3",
                "hkl": L.get("hkl", ""),
                "base_center": float(L["base_center"]),
                "center": float(L["center"]),
                "micro_shift": float(L["micro_shift"]),
                "rel": float(L.get("rel", 1.0)),
                "sigma": float(L["sigma"]),
                "gamma": float(L["gamma"]),
                "coef": float(L.get("coef", 0.0)),
                "sid": "al_stub",
            })
        except Exception:
            pass

    # Recompute the corrected SSE using this exact yfit_corr
    yfit = base_curve + yfit_corr_exact
    r = np.asarray(y_corr_wo_al, float) - np.asarray(yfit_corr_exact, float)
    sse_corr = float(np.dot(r, r))

    winner = {
        "mode": "ROLE_LABELING",
        "d0": best_d0,
        "sel": sel,
        "yfit": yfit,
        "yfit_corr": yfit - base_curve,
        "BIC": float(df_enum_bp.iloc[0]["BIC"]),
        "penalty": float(df_enum_bp.iloc[0]["penalty"]),
        "priority": 0.0,
        "combo_score": float(df_enum_bp.iloc[0]["total_score"]),
        "veto": None,
        "g": {
            "BIC": float(df_enum_bp.iloc[0]["BIC"]),
            "n_params": int(1 + int(df_enum_bp.iloc[0]["npeaks"]))
        },
        "metrics": {
            "npeaks": int(df_enum_bp.iloc[0]["npeaks"]),
            "npeaks_with_anchor": int(
                df_enum_bp.iloc[0]["npeaks"]
                + (1 if INCLUDE_ANCHOR_IN_SUM and globals().get("AL2O3_LOCKED") else 0)
            ),
            "sse_corr": sse_corr
        }
    }

    # ---------- winner CSVs ----------
    def _compact(dct):
        return "|".join(f"{k}={v}" for k, v in sorted(dct.items()))

    def _compact_hkls(dct):
        return "|".join(f"{k}:[{','.join(v)}]" for k, v in sorted(dct.items()))

    try:
        phase_counts, phase_areas, phase_hkls, roles_list = {}, {}, {}, []
        for pk in [p for p in sel if (INCLUDE_ANCHOR_IN_SUM or not _is_anchor(p))]:
            ph = str(pk.get("phase", "")).lower()
            phase_counts[ph] = phase_counts.get(ph, 0) + 1
            phase_areas[ph] = phase_areas.get(ph, 0.0) + float(pk.get("coef", 0.0))
            hk = str(pk.get("hkl", "")).replace("(", "").replace(")", "").replace(",", " ")
            phase_hkls.setdefault(ph, []).append(hk)
            roles_list.append(str(pk.get("role", "")))
        roles_sig = "|".join(sorted(set(roles_list)))

        score_bic_component = W_BIC * float(winner["BIC"])
        score_pen_component = W_PEN * float(winner["penalty"])

        rows_scores = [{
            "combo_idx": 0,
            "roles": roles_sig,
            "d0": float(winner["d0"]),
            "BIC": float(winner["BIC"]),
            "penalty": float(winner["penalty"]),
            "score_bic_component": float(score_bic_component),
            "score_penalty_component": float(score_pen_component),
            "priority_score": 0.0,
            "penalized_BIC": float(winner["combo_score"]),
            "combo_score": float(winner["combo_score"]),
            "bic_norm_weight": 0.50,
            "penalty_norm_weight": 0.50,
            "combine_method": f"sum_no_norm:BIC*{W_BIC} + penalty*{W_PEN}",
            "veto": "",
            "npeaks": int(winner["metrics"]["npeaks"]),
            "npeaks_with_anchor": int(winner["metrics"]["npeaks_with_anchor"]),
            "nphases": int(sum(1 for c in phase_counts.values() if c > 0)),
            "phase_counts": _compact(phase_counts),
            "phase_areas": _compact(phase_areas),
            "phase_hkls": _compact_hkls(phase_hkls),
        }]
        pd.DataFrame(rows_scores).to_csv(out_scores, index=False)
        pd.DataFrame(rows_scores).to_csv(out_scores_sorted, index=False)

        rows_lines_legacy = []
        for j, pk in enumerate(sel):
            base = float(pk["base_center"])
            d0w = float(winner["d0"])

            c = None
            try:
                if pk.get("center", None) is not None:
                    c = float(pk.get("center"))
            except Exception:
                c = None
            if c is None or (not np.isfinite(c)):
                c = base + d0w + float(pk.get("micro_shift", 0.0))

            micro = float(c) - (float(base) + float(d0w))

            rows_lines_legacy.append({
                "combo_idx": 0,
                "line_idx": j,
                "role": str(pk.get("role", "")),
                "phase": str(pk.get("phase", "")).lower(),
                "hkl": pk.get("hkl", ""),
                "base_center": float(pk["base_center"]),
                "center": float(c),
                "micro_shift": float(micro),
                "rel": float(pk.get("rel", 1.0)),
                "sigma": float(pk["sigma"]),
                "gamma": float(pk["gamma"]),
                "fwhm": float(tch_fwhm_fn(float(pk["sigma"]), float(pk["gamma"]))),
                "coef": float(pk.get("coef", 0.0)),
                "sid": str(pk.get("sid", "")),
            })
        pd.DataFrame(rows_lines_legacy).to_csv(out_lines_legacy, index=False)

    except Exception:
        pass

    globals()["LAST_STAGE2_OUTS"] = [winner]
    return winner

# Route all Stage-2 calls through the new, role-aware linear enumerator
def stage2_rank(*args, **kwargs):
    print("[Stage2] USING linear role-aware enumerator")
    return stage2_rank_from_linear(*args, **kwargs)

def stage1_roles_explore(
    x: np.ndarray,
    y_corr_wo_al: np.ndarray,
    simpletons: List[dict],
    d0_anchor: float
) -> dict:
    """
    Stage-1 roles by observed anchor; uses a composite role score:
        role_score = ROLE_W_DBIC * max(0, baseline_BIC - bic1) + ROLE_W_AMP * (amp / median_amp)

    • baseline_BIC is the null-model BIC on y_corr_wo_al (yfit=0, k=1).
    • 'bic1' comes from robust 1-peak refine of each simpleton over the full trace.
    • amp is the refined amplitude; normalized by the median over all atoms for stability.

    Role keeping (AUTO mode):
      - Inside-role ordering uses role_score (desc), then bic1 (asc), then amp (desc).
      - ROLES_MAX_ROLES keeps the roles with the best per-role *max role_score*.
      - Cartesian-cap pruning drops roles with the *lowest* per-role max role_score
        within the current smallest-size band (falls back to worst BIC if scores missing).

    MANUAL mode (your requirement):
      - Interactive console prompt: choose AUTO vs MANUAL anchors.
      - MANUAL: user inputs ABSOLUTE 2θ role centers.
          * Every manual center becomes a role (forced).
          * NO pruning may delete a manual role.
          * Assignment in MANUAL mode is ALWAYS to the nearest manual anchor
            using the *UNREFINED* predicted absolute center (pred_tth + d0_anchor),
            NOT the refined c_abs (which can collapse everything to the dominant peak).
    """
    import numpy as np

    # ---- knobs / guards ----
    eps = _log_eps_from_y(y_corr_wo_al) if LOG10_FIT else None
    match_tol = float(globals().get("OBS_MATCH_TOL", 0.2))
    hard_wall = float(globals().get("VOX_SIMPLETON_TTH_MAX", 41.5))
    allow_skip = bool(globals().get("ROLES_ALLOW_OPTIONAL_SKIP", True))
    cap = int(globals().get("ROLES_CARTESIAN_CAP", 50_000))
    max_roles = int(globals().get("ROLES_MAX_ROLES", 0))
    step = float(globals().get("TEMPLATE_SIG_ROUND", 0.01))

    ROLE_W_DBIC = float(globals().get("ROLE_W_DBIC", 1.0))
    ROLE_W_AMP  = float(globals().get("ROLE_W_AMP", 0.35))

    # ==========================================================
    # Interactive anchor mode selection (AUTO vs MANUAL)
    # ==========================================================
    def _prompt_role_mode() -> str:
        while True:
            s = input(
                "\n[Stage-1] Role anchor mode?  (A)uto from data  |  (M)anual centers\n"
                "Enter A or M: "
            ).strip().lower()
            if s in ("a", "auto", ""):
                return "auto"
            if s in ("m", "manual"):
                return "manual"
            print("[Stage-1] Invalid input. Type 'A' for auto or 'M' for manual.")

    def _prompt_manual_centers() -> np.ndarray:
        print(
            "\n[Stage-1 MANUAL] Enter role centers as ABSOLUTE 2θ values.\n"
            "Examples:\n"
            "  37.8, 39.7\n"
            "  37.8  39.7\n"
            "Rules:\n"
            "  - numbers only (comma and/or space separated)\n"
            "  - these anchors are FORCED into Stage-1/Stage-1.5 (no pruning)\n"
            "  - NO auto-detection will be used\n"
        )
        s = input("Manual role centers (ABS 2θ): ").strip()
        if not s:
            raise RuntimeError("[Stage-1 MANUAL] Empty manual role centers input (strict).")

        s2 = s.replace(",", " ").replace(";", " ")
        parts = [p for p in s2.split() if p]

        vals = []
        for p in parts:
            try:
                vals.append(float(p))
            except Exception:
                raise RuntimeError(f"[Stage-1 MANUAL] Non-numeric token in manual centers: '{p}'")

        if len(vals) == 0:
            raise RuntimeError("[Stage-1 MANUAL] No valid numeric centers parsed (strict).")

        arr = np.sort(np.asarray(vals, float))
        if not np.all(np.isfinite(arr)):
            raise RuntimeError("[Stage-1 MANUAL] Non-finite manual centers parsed (strict).")

        # de-dup exact/near-exact
        uniq = []
        for v in arr.tolist():
            if (not uniq) or abs(v - uniq[-1]) > 1e-9:
                uniq.append(v)
        arr = np.asarray(uniq, float)

        print(f"[Stage-1 MANUAL] Using {len(arr)} anchors: {arr.tolist()}")
        return arr

    mode = _prompt_role_mode()

    # ---- anchors used for role keys ----
    if mode == "auto":
        obs = find_observed_peaks(x, y_corr_wo_al, tol_deg=match_tol)
        obs = np.sort(np.asarray(obs, float))
        print(f"[Stage-1 AUTO] Found {int(obs.size)} anchors (tol={match_tol}°): {obs.tolist()}")
        manual_role_keys = []
    else:
        obs = _prompt_manual_centers()
        manual_role_keys = [("MAN", _round_to_step(float(c), step)) for c in obs.tolist()]

    def _nearest_manual_role_key(c_abs: float):
        """MANUAL: always map to nearest manual anchor (no tolerance gating)."""
        if obs.size == 0:
            return ("MAN", _round_to_step(float(c_abs), step))
        j = int(np.argmin(np.abs(obs - float(c_abs))))
        return ("MAN", _round_to_step(float(obs[j]), step))

    def _role_key_for_center(c_abs: float):
        """
        AUTO:
          - assign to nearest observed anchor only if within match_tol; else FREE.
        MANUAL:
          - ALWAYS assign to nearest manual anchor (no match_tol gating).
        """
        if obs.size == 0:
            return ("FREE", _round_to_step(float(c_abs), step))
        j = int(np.argmin(np.abs(obs - float(c_abs))))
        if mode == "manual":
            return ("MAN", _round_to_step(float(obs[j]), step))
        if abs(float(c_abs) - float(obs[j])) <= match_tol:
            return ("OBS", _round_to_step(float(obs[j]), step))
        return ("FREE", _round_to_step(float(c_abs), step))

    def _variant_sig(pk: dict) -> tuple:
        ph = str(_ph(pk))
        hkl = str(pk.get("hkl", "")).strip().lower()
        base = round(float(pk.get("base_center", 0.0)), 5)
        return (ph, hkl, base)

    # ---- baseline BIC (null model) ----
    g0 = goodness(y_corr_wo_al, np.zeros_like(y_corr_wo_al), n_params=1, eps=eps)
    baseline_BIC = float(g0["BIC"])

    # ==========================================================
    # Refine each incoming simpleton (robust 1-peak)
    #
    # CRITICAL FIX:
    #   In MANUAL mode, role assignment is done using the UNREFINED
    #   predicted absolute location: (pred_tth + d0_anchor).
    #   We still refine for amp/bic, but refinement must NOT decide the role.
    # ==========================================================
    atoms = []
    for t in (simpletons or []):
        try:
            if len(t.get("pred_tth", [])) != 1:
                continue
            ph = str(t.get("phase", "")).lower()
            tt = float(t["pred_tth"][0])      # predicted (relative) 2θ
            rr = float(t["pred_rel"][0])
            hkl = str((t.get("pred_hkl", [""]) or [""])[0])

            # predicted ABS center (used for MANUAL role assignment)
            assign_abs = float(tt + float(d0_anchor))

            if ph != "al2o3" and assign_abs >= hard_wall - 1e-12:
                continue
            if not allowed_by_separator(ph, assign_abs):
                continue

            one = [{
                "phase": ph,
                "hkl": hkl,
                "base_center": tt,
                "micro_shift": 0.0,
                "rel": rr,
                "tpl_id": t.get("id", ""),
                "tpl_r": float(t.get("r", 1.0))
            }]

            d0r, selr, yfr = refine_simpleton_full(
                x=x,
                y_corr=y_corr_wo_al,
                one_sel=one,
                d0_anchor=d0_anchor
            )
            if not selr:
                continue

            pk = dict(selr[0])

            # refined absolute center (kept for micro_shift + scoring)
            c_abs = float(pk["base_center"]) + float(d0r) + float(pk.get("micro_shift", 0.0))

            if _ph(pk) != "al2o3" and c_abs >= hard_wall - 1e-12:
                continue
            if not allowed_by_separator(_ph(pk), c_abs):
                continue

            # Rebase micro_shift to the global anchor reference (your existing convention)
            pk["micro_shift"] = c_abs - (float(pk["base_center"]) + float(d0_anchor))

            # ROLE ASSIGNMENT:
            #   - AUTO: based on refined c_abs (your existing behavior)
            #   - MANUAL: based on unrefined assign_abs (prevents collapse to dominant peak)
            if mode == "manual":
                rk = _nearest_manual_role_key(assign_abs)
            else:
                rk = _role_key_for_center(c_abs)

            pk["role"] = rk

            g1 = goodness(y_corr_wo_al, yfr, n_params=2, eps=eps)  # 1 peak + amp
            bic1 = float(g1["BIC"])
            amp  = float(pk.get("coef", 0.0))
            dbic = max(0.0, baseline_BIC - bic1)

            atoms.append({
                "sel": [pk],
                "d0": float(d0_anchor),
                "center": float(c_abs),
                "assign_center": float(assign_abs),  # diagnostic
                "amp": amp,
                "bic1": bic1,
                "dbic1": dbic,
                "phase": _ph(pk),
                "role": rk,
                "tpl_ids": frozenset([("id", pk.get("tpl_id", ""))]),
                "_sig": _variant_sig(pk),
            })
        except Exception:
            continue

    # ==========================================================
    # Roles map construction
    #   - MANUAL: pre-create ALL roles (forced) even if empty
    #   - AUTO: roles come purely from atoms
    # ==========================================================
    roles_all = {}
    if mode == "manual":
        for rk in manual_role_keys:
            roles_all[rk] = []

    if not atoms:
        if mode != "manual":
            export = {
                "roles_all": {}, "roles_pruned": {}, "roles": {}, "roles_kept": {},
                "roles_all_raw": {}, "d0_anchor": float(d0_anchor), "obs_anchors": obs.tolist()
            }
            globals()["LAST_ROLE_EXPORT"] = export
            return export
        # manual: return forced roles (empty banks)
        roles_all_grouped = {rk: [] for rk in manual_role_keys}
        roles_pruned_clean = {rk: [] for rk in manual_role_keys}
        export = {
            "roles_all": roles_all_grouped,
            "roles_pruned": roles_pruned_clean,
            "roles": roles_pruned_clean,
            "roles_kept": roles_pruned_clean,
            "roles_all_raw": roles_all_grouped,
            "d0_anchor": float(d0_anchor),
            "obs_anchors": obs.tolist(),
            "mode": mode,
            "sid_to_role": {},
            "role_banks": { _role_to_str(rk): [] for rk in manual_role_keys },
        }
        globals()["LAST_ROLE_EXPORT"] = export
        return export

    # ---- normalize amplitude & compute role_score ----
    med_amp = float(np.median([a["amp"] for a in atoms])) if atoms else 1.0
    med_amp = med_amp if med_amp > 1e-12 else 1.0
    for a in atoms:
        a["_amp_norm"] = float(a["amp"] / med_amp)
        a["role_score"] = float(ROLE_W_DBIC * a["dbic1"] + ROLE_W_AMP * a["_amp_norm"])

    # ---- group into roles with per-role dedup ----
    for a in atoms:
        rk = a["role"]
        bucket = roles_all.setdefault(rk, [])
        sig = a["_sig"]

        if any(sig == b.get("_sig") for b in bucket):
            j = next(i for i, b in enumerate(bucket) if b.get("_sig") == sig)
            old = bucket[j]
            better = a
            if (a["role_score"] < old.get("role_score", -1e18) - 1e-12) or \
               (abs(a["role_score"] - old.get("role_score", -1e18)) <= 1e-12 and
                (a["bic1"] > old.get("bic1", np.inf) + 1e-12 or
                 (abs(a["bic1"] - old.get("bic1", np.inf)) <= 1e-12 and a["amp"] < old.get("amp", 0.0)))):
                better = old
            bucket[j] = better
        else:
            bucket.append(a)

    # stable order inside role
    for rk, lst in roles_all.items():
        lst.sort(key=lambda z: (-float(z.get("role_score", 0.0)),
                                float(z.get("bic1", np.inf)),
                                -float(z.get("amp", 0.0))))

    # ==========================================================
    # Pruning
    #   - MANUAL: NO pruning that can delete roles
    #   - AUTO: keep your existing pruning logic
    # ==========================================================
    roles_pruned = dict(roles_all)

    if mode != "manual":
        # optional cap on number of roles
        if max_roles > 0 and len(roles_pruned) > max_roles:
            stats = []
            for rk, lst in roles_pruned.items():
                best_score = max(float(a.get("role_score", 0.0)) for a in lst) if lst else -1e18
                stats.append((rk, best_score, len(lst)))
            stats.sort(key=lambda t: (-t[1], -t[2], str(t[0])))
            keep = {rk for rk, _, _ in stats[:max_roles]}
            roles_pruned = {rk: roles_pruned[rk] for rk in keep}

        # cartesian cap pruning
        sizes = [len(v) for v in roles_pruned.values()]
        est = _estimate_combo_count_from_sizes(sizes, allow_skip=True)
        if est > cap and len(roles_pruned) >= 1:
            best_score_by_role = {}
            best_bic_by_role   = {}
            for rk, lst in roles_pruned.items():
                if lst:
                    best_score_by_role[rk] = max(float(a.get("role_score", 0.0)) for a in lst)
                    finite_bics = [float(a.get("bic1", np.inf)) for a in lst if np.isfinite(float(a.get("bic1", np.inf)))]
                    best_bic_by_role[rk] = min(finite_bics) if finite_bics else np.inf

            roles_pruned, _ = _prune_roles_by_cap_roles_only(
                roles_map=roles_pruned,
                cap=cap,
                allow_skip=True,
                band_width=int(globals().get("ROLE_SMALL_BAND", 2)),
                min_roles_keep=1,
                best_bic_by_role=best_bic_by_role,
                best_score_by_role=best_score_by_role,
            )

    # ---- strip helper keys; freeze export ----
    roles_all_grouped = {}
    for rk, lst in roles_all.items():
        roles_all_grouped[rk] = [{k: v for k, v in a.items() if k not in {"_sig", "_amp_norm"}} for a in (lst or [])]

    roles_pruned_clean = {}
    for rk, lst in roles_pruned.items():
        roles_pruned_clean[rk] = [{k: v for k, v in a.items() if k not in {"_sig", "_amp_norm"}} for a in (lst or [])]

    # ==========================================================
    # Build SID→role + role_banks (manual roles may be empty, but must exist)
    # ==========================================================
    sid_to_role = {}
    role_banks = {}  # { role_str: [pk_norm, ...] }

    for rk, atoms2 in roles_pruned_clean.items():
        rks = _role_to_str(rk)
        role_banks.setdefault(rks, [])

        for a in (atoms2 or []):
            if not a or not a.get("sel"):
                continue
            pk = dict(a["sel"][0])
            if str(pk.get("phase", "")).lower() == "al2o3":
                continue

            pk["sid"] = pk.get("sid") or _simpleton_sid(pk)
            n = _norm_simpleton_pk(pk)
            if not n:
                continue
            if n.get("phase", "").lower() == "al2o3":
                continue

            # first-owner wins for a SID (same as your current convention)
            if n["sid"] not in sid_to_role:
                sid_to_role[n["sid"]] = rks
                role_banks[rks].append(n)

    # stable in-role order
    for rks in list(role_banks.keys()):
        role_banks[rks].sort(key=lambda d: d.get("bank_idx", 10 ** 9))

    # ---- write SIDMAP CSV (optional; do not fail if it breaks) ----
    try:
        OUT_STAGE1_SIDMAP  # noqa: F401
        import pandas as _pd
        _rows = []
        for rks, lst in role_banks.items():
            for n in lst:
                _rows.append({
                    "role": rks, "sid": n["sid"],
                    "phase": n.get("phase", ""), "hkl": n.get("hkl", ""),
                    "base_center": n.get("base_center", np.nan), "rel": n.get("rel", np.nan),
                    "sigma": n.get("sigma", np.nan), "gamma": n.get("gamma", np.nan),
                    "bank_idx": n.get("bank_idx", 10 ** 9),
                })
        sidmap_df = _pd.DataFrame(_rows)
        sidmap_df.to_csv(OUT_STAGE1_SIDMAP, index=False)
        print(f"[SIDMAP] wrote {len(sidmap_df)} rows → {OUT_STAGE1_SIDMAP}")
    except Exception as _e:
        try:
            print(f"[SIDMAP] write skipped/failed: {str(_e)}")
        except Exception:
            pass

    export = {
        "roles_all": roles_all_grouped,
        "roles_pruned": roles_pruned_clean,
        "roles": roles_pruned_clean,
        "roles_kept": roles_pruned_clean,
        "roles_all_raw": roles_all_grouped,
        "d0_anchor": float(d0_anchor),
        "obs_anchors": obs.tolist(),

        "mode": mode,
        "sid_to_role": sid_to_role,
        "role_banks": role_banks,
    }

    globals()["LAST_ROLE_EXPORT"] = export
    return export




def debug_roles_variants():
    pack = globals().get("LAST_ROLE_EXPORT") or {}
    rolesm = (pack.get("roles_all_raw") or pack.get("roles_all") or pack.get("roles_kept") or pack.get("roles") or {})
    if not rolesm:
        print("[DEBUG] No roles found.")
        return {}
    counts = {rk: sum(1 for a in atoms if (a.get("sel") and len(a["sel"]) > 0)) for rk, atoms in rolesm.items()}
    total_roles = len(counts)
    nontrivial = sum(1 for v in counts.values() if v > 1)
    print(f"[DEBUG] roles={total_roles} | roles with >1 variant={nontrivial}")
    if counts:
        vals = sorted(counts.values())
        print(f"[DEBUG] per-role variant counts | min={vals[0]} median={vals[len(vals)//2]} max={vals[-1]}")
    return counts

def _compliance_score(pred_tth: np.ndarray, obs_tth: np.ndarray, rel: np.ndarray,
                      tol_deg: float = OBS_MATCH_TOL, alpha: float = COMPLIANCE_ALPHA) -> float:
    """hits - alpha*misses, with optional sqrt(rel) weight on hits."""
    pred = np.asarray(pred_tth, float)
    obs = np.asarray(obs_tth, float)
    relw = np.sqrt(np.clip(np.asarray(rel, float), 0.0, 1.0))
    hits = 0.0; misses = 0.0
    for i, t in enumerate(pred):
        if obs.size and np.min(np.abs(obs - t)) <= tol_deg:
            hits += relw[i]
        else:
            misses += 1.0
    return float(hits - alpha * misses)

def _score_roleset_with_reps(x, y_corr_wo_al, d0_anchor, roles, reps):
    """ LIGHT proxy for forward-selection gating:
        build instrument-width columns at (d0_anchor + ms_rep),
        NNLS in linear space → BIC proxy. NO nonlinear refine here.
        Returns (BIC_proxy, d0_anchor, sel_rep).
    """
    eps = _log_eps_from_y(y_corr_wo_al) if LOG10_FIT else None
    cols, sel0 = [], []
    for rk in roles:
        rep = reps[rk]
        for pk in rep["sel"]:
            c = float(pk["base_center"]) + float(d0_anchor) + float(pk.get("micro_shift", 0.0))
            sg, gm = widths_at_tth(c)
            cols.append(float(pk["rel"]) * peak_profile(x - c, sg, gm))
            sel0.append(dict(pk))
    _, yfit = solve_nnls_cols(y_corr_wo_al, cols)
    g = goodness(y_corr_wo_al, yfit, n_params=1+len(cols), eps=eps)
    return float(g["BIC"]), float(d0_anchor), sel0

def solbi_roletiles_explore(
    x: np.ndarray,
    y_corr_wo_al: np.ndarray,
    roles_bundle: dict = None,
    max_rank: int = None,
    drop_frac: float = 0.20,
) -> List[dict]:
    """
    Stage-1 (counts-only, BIC fit) — streamed in uniform bundles

    Persistence: a SINGLE SQLite container file holds *all* blueprints.
      File: f"{OUT_PREFIX}_tiles_all.sqlite" (one file per run). No temp files.
      For each blueprint (UID) we store:
        - arrays: x, yfit_corr, cols_matrix, a_vector, active_mask
        - json:  columns_json, meta_json
        - index row with summary/BIC/etc.

    With just (tile_path, tile_id) you can reproduce yfit_corr in Stage-2:
      - read yfit_corr directly; if absent, compute cols_matrix @ a_vector.
      No fits/refinements required.
    """
    import numpy as _np
    import pandas as _pd
    from itertools import combinations, product
    from math import ceil
    import time as _time
    import os as _os, json as _json, gc as _gc, hashlib as _hashlib
    from datetime import datetime as _dt
    import sqlite3 as _sqlite

    # ---------- tiny utils ----------
    def _print(msg: str):
        try: print(msg, flush=True)
        except Exception: pass

    def _json_load(path: str, default=None):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return _json.load(fh)
        except Exception:
            return default

    # ---------- ONE-FILE container (SQLite, no temps) ----------
    def _container_path():
        base = str(globals().get("OUT_PREFIX", "run"))
        return f"{base}_tiles_all.sqlite"

    def _db():
        p = _container_path()
        con = _sqlite.connect(p)
        cur = con.cursor()
        # single-file, no -journal/-wal/-tmp
        cur.execute("PRAGMA journal_mode=OFF")
        cur.execute("PRAGMA synchronous=OFF")
        cur.execute("PRAGMA temp_store=MEMORY")
        # schema
        cur.execute("""
            CREATE TABLE IF NOT EXISTS idx(
              uid TEXT PRIMARY KEY,
              roles TEXT,                -- pipe-joined roles
              k_vec TEXT,                -- json list
              d0_star REAL,
              BIC REAL, SSE REAL, N INT,
              ncols INT,
              include_anchor INT,
              yfit_hash TEXT, x_hash TEXT,
              cols_shape TEXT,           -- json shape
              saved_at TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS arr(
              uid TEXT PRIMARY KEY,
              x BLOB,            x_dtype TEXT, x_shape TEXT,
              yfit_corr BLOB,    y_dtype TEXT, y_shape TEXT,
              cols_matrix BLOB,  c_dtype TEXT, c_shape TEXT,
              a_vector BLOB,     a_dtype TEXT, a_len INT,
              active_mask BLOB,  m_dtype TEXT, m_len INT,
              FOREIGN KEY(uid) REFERENCES idx(uid) ON DELETE CASCADE
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS jsn(
              uid TEXT PRIMARY KEY,
              columns_json TEXT,
              meta_json TEXT,
              FOREIGN KEY(uid) REFERENCES idx(uid) ON DELETE CASCADE
            )
        """)
        con.commit()
        return con, cur

    def _dump_arr(a: _np.ndarray):
        a = _np.asarray(a)
        return a.tobytes(), a.dtype.str, _json.dumps(list(a.shape))

    def _dump_vec(a: _np.ndarray):
        a = _np.asarray(a)
        return a.tobytes(), a.dtype.str, int(a.size)

    def _stable_uid(payload_dict: dict) -> str:
        blob = _json.dumps(payload_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return _hashlib.sha1(blob).hexdigest()[:12]

    def _simpleton_sid(role: str, pk: dict) -> str:
        # include micro_shift and finer rounding so distinct variants don’t collapse
        key = {
            "role": str(role),
            "phase": str(pk.get("phase", "")).lower(),
            "hkl": str(pk.get("hkl", "")),
            "base_center": round(float(pk.get("base_center", _np.nan)), 7),
            "rel": round(float(pk.get("rel", 1.0)), 7),
            "micro_shift": round(float(pk.get("micro_shift", 0.0)), 7),
        }
        blob = _json.dumps(key, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return _hashlib.sha1(blob).hexdigest()[:12]

    def _append_to_container(uid: str, payload: dict):
        """
        Insert/replace this UID payload into the single SQLite container (no temp files).
        payload keys (arrays): x, yfit_corr, cols_matrix, a_vector, active_mask
        payload keys (json buffers): columns_json(bytes), meta_json(bytes)
        Also maintain the idx table.
        """
        con, cur = _db()
        try:
            # arrays → blobs
            x_blob, x_dt, x_sh = _dump_arr(payload["x"])
            y_blob, y_dt, y_sh = _dump_arr(payload["yfit_corr"])
            c_blob, c_dt, c_sh = _dump_arr(payload["cols_matrix"])
            a_blob, a_dt, a_len= _dump_vec(payload["a_vector"])
            m_blob, m_dt, m_len= _dump_vec(payload["active_mask"])

            # json (store as TEXT)
            columns_json_txt = payload["columns_json"].decode("utf-8")
            meta_json_txt    = payload["meta_json"].decode("utf-8")

            # index row
            idx = dict(payload["index_entry"])
            idx["roles"] = str(idx.get("roles",""))
            idx["k_vec"] = _json.dumps(idx.get("k_vec", []))
            idx["cols_shape"] = _json.dumps(idx.get("cols_shape", []))
            idx["saved_at"] = _dt.utcnow().isoformat(timespec="seconds") + "Z"

            cur.execute("""
                INSERT INTO idx(uid, roles, k_vec, d0_star, BIC, SSE, N, ncols, include_anchor,
                                yfit_hash, x_hash, cols_shape, saved_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(uid) DO UPDATE SET
                  roles=excluded.roles, k_vec=excluded.k_vec, d0_star=excluded.d0_star,
                  BIC=excluded.BIC, SSE=excluded.SSE, N=excluded.N, ncols=excluded.ncols,
                  include_anchor=excluded.include_anchor, yfit_hash=excluded.yfit_hash,
                  x_hash=excluded.x_hash, cols_shape=excluded.cols_shape, saved_at=excluded.saved_at
            """, (uid, idx["roles"], idx["k_vec"], float(idx["d0_star"]), float(idx["BIC"]), float(idx["SSE"]),
                  int(idx["N"]), int(idx["ncols"]), int(idx["include_anchor"]), idx["yfit_hash"], idx["x_hash"],
                  idx["cols_shape"], idx["saved_at"]))

            cur.execute("""
                INSERT INTO arr(uid, x, x_dtype, x_shape,
                                     yfit_corr, y_dtype, y_shape,
                                     cols_matrix, c_dtype, c_shape,
                                     a_vector, a_dtype, a_len,
                                     active_mask, m_dtype, m_len)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(uid) DO UPDATE SET
                  x=excluded.x, x_dtype=excluded.x_dtype, x_shape=excluded.x_shape,
                  yfit_corr=excluded.yfit_corr, y_dtype=excluded.y_dtype, y_shape=excluded.y_shape,
                  cols_matrix=excluded.cols_matrix, c_dtype=excluded.c_dtype, c_shape=excluded.c_shape,
                  a_vector=excluded.a_vector, a_dtype=excluded.a_dtype, a_len=excluded.a_len,
                  active_mask=excluded.active_mask, m_dtype=excluded.m_dtype, m_len=excluded.m_len
            """, (uid, x_blob, x_dt, x_sh,
                  y_blob, y_dt, y_sh,
                  c_blob, c_dt, c_sh,
                  a_blob, a_dt, a_len,
                  m_blob, m_dt, m_len))

            cur.execute("""
                INSERT INTO jsn(uid, columns_json, meta_json)
                VALUES(?,?,?)
                ON CONFLICT(uid) DO UPDATE SET
                  columns_json=excluded.columns_json, meta_json=excluded.meta_json
            """, (uid, columns_json_txt, meta_json_txt))

            con.commit()
        finally:
            try: con.close()
            except Exception: pass
        return _container_path()

    # ---------- knobs / constants ----------
    allow_skip = bool(globals().get("ROLES_ALLOW_OPTIONAL_SKIP", True))
    MAX_PEAKS = int(globals().get("ROLESPLIT_MAX_PEAKS", 20))
    ROLESPLIT_K_PER_ROLE_MAX = int(globals().get("ROLESPLIT_K_PER_ROLE_MAX", 4))
    out_snap_csv = str(
        globals().get("OUT_STAGE1_CSV", f"{globals().get('OUT_PREFIX', 'stage1')}_stage1_candidates.csv"))
    out_cands_csv = str(globals().get("OUT_STAGE1_TO_STAGE2_CSV",
                                      f"{globals().get('OUT_PREFIX', 'stage1')}_stage1_to_stage2_blueprints.csv"))

    # Single master effort knob for Stage-1.5 search
    #   SOLBI_EFFORT ∈ [1, ∞)
    #   - EFFORT = 1.0 → baseline iteration budgets
    #   - EFFORT > 1.0 → proportionally more time/credits per enumeration
    EFFORT = float(globals().get("SOLBI_EFFORT", 10.0))
    try:
        EFFORT = float(EFFORT)
    except Exception:
        EFFORT = 1.0
    # clamp to [1, ∞) so it behaves sensibly for any user input
    if not _np.isfinite(EFFORT) or EFFORT < 1.0:
        EFFORT = 1.0

    def _scale_i(v):
        # v is a "base" iteration count; EFFORT linearly scales it.
        # Only affects how long we search, not WHICH combos we try.
        return max(1, int(round(float(v) * EFFORT)))

    # how many simpletons survive into the bank per role (Stage-2 sees all of these)
    ROLE_SIMPLETON_CAP = int(globals().get("ROLE_SIMPLETON_CAP", 20))

    # Effective Stage-1.5 limits:
    # - keep up to ROLE_SIMPLETON_CAP variants per role in the bank (for Stage-2)
    # - but Stage-1.5 enumeration treats each role as having at most
    #   ROLESPLIT_MAX_PER_ROLE active splits and at most ROLESPLIT_MAX_ROLES roles.
    ROLESPLIT_MAX_PER_ROLE = int(globals().get("ROLESPLIT_MAX_PER_ROLE", 4))
    ROLESPLIT_MAX_ROLES = int(globals().get("ROLESPLIT_MAX_ROLES", 3))

    ROLE_BANK_CAP = int(globals().get("ROLE_BANK_CAP", 6))

    split_ref = float(globals().get("AL2O3_SPLIT_CENTER", None) or globals().get("SPLIT_TTH", 41.5))
    couple_win = float(globals().get("AL_COUPLE_WINDOW", 0.15))

    # --- micro-shift bounds scaled by SOLBI_EFFORT ---
    ms_lo_raw, ms_hi_raw = globals().get("PRETUNE_BOUNDS_MS", (-0.10, 0.10))

    _eff_ms = globals().get("SOLBI_EFFORT", 10.0)
    try:
        _eff_ms = float(_eff_ms)
    except Exception:
        _eff_ms = 1.0
    if not _np.isfinite(_eff_ms) or _eff_ms < 1.0:
        _eff_ms = 1.0

    # map effort → [1, 3] scale:
    #   EFFORT = 1    → scale = 1.0  (original window)
    #   EFFORT = 10   → scale ≈ 1.5
    #   EFFORT = 100  → scale ≈ 2.0
    #   EFFORT ≥ 1000 → scale ≈ 3.0 (cap)
    _scale_ms = 1.0 + 0.5 * _np.log10(_eff_ms)
    _scale_ms = float(_np.clip(_scale_ms, 1.0, 3.0))

    ms_lo = float(ms_lo_raw * _scale_ms)
    ms_hi = float(ms_hi_raw * _scale_ms)

    SIGMA_BOUNDS = tuple(globals().get("SIGMA_BOUNDS", (1e-4, 1.0)))
    GAMMA_BOUNDS = tuple(globals().get("GAMMA_BOUNDS", (1e-4, 2.0)))
    N = int(len(x))

    # trust-region defaults (scaled)
    TRUST_C0_CB = _scale_i(int(globals().get("TRUST_C0_COMBO", 800)))
    TRUST_R0_C  = float(globals().get("TRUST_R0_C", 0.008))
    TRUST_R0_S  = float(globals().get("TRUST_R0_S", _np.log(1.10)))
    TRUST_RMIN_C= float(globals().get("TRUST_RMIN_C", 0.0015))
    TRUST_RMIN_S= float(globals().get("TRUST_RMIN_S", _np.log(1.02)))
    TRUST_RMAX_C= float(globals().get("TRUST_RMAX_C", 0.05))
    TRUST_RMAX_S= float(globals().get("TRUST_RMAX_S", _np.log(1.8)))
    TRUST_GROW  = float(globals().get("TRUST_GROW", 1.2))
    TRUST_SHRINK= float(globals().get("TRUST_SHRINK", 0.6))
    PATIENCE0_CB= _scale_i(int(globals().get("PATIENCE0_CB", 60)))
    ALPHA_IMPROVE=float(globals().get("ALPHA_IMPROVE", 5.0))
    BETA0       = float(globals().get("BETA0", 1.0))
    BETA_DRAG   = float(globals().get("BETA_DRAG", 0.3))
    TUNNEL_T0_CB= _scale_i(int(globals().get("TUNNEL_T0_CB", 20)))
    TAU0        = float(globals().get("TAU0", 0.02))
    EPS_GOOD    = float(globals().get("EPS_GOOD", 1e-5))

    _TRUST_BLOCK = {
        "TRUST_C0_CB": TRUST_C0_CB, "TRUST_R0_C": TRUST_R0_C, "TRUST_R0_S": TRUST_R0_S,
        "TRUST_RMIN_C": TRUST_RMIN_C, "TRUST_RMIN_S": TRUST_RMIN_S,
        "TRUST_RMAX_C": TRUST_RMAX_C, "TRUST_RMAX_S": TRUST_RMAX_S,
        "TRUST_GROW": TRUST_GROW, "TRUST_SHRINK": TRUST_SHRINK,
        "PATIENCE0_CB": PATIENCE0_CB, "ALPHA_IMPROVE": ALPHA_IMPROVE,
        "BETA0": BETA0, "BETA_DRAG": BETA_DRAG, "TUNNEL_T0_CB": TUNNEL_T0_CB,
        "TAU0": TAU0, "EPS_GOOD": EPS_GOOD
    }
    _BOUNDS_BLOCK = {
        "MS_BOUNDS": [float(ms_lo), float(ms_hi)],
        "SIGMA_BOUNDS": [float(SIGMA_BOUNDS[0]), float(SIGMA_BOUNDS[1])],
        "GAMMA_BOUNDS": [float(GAMMA_BOUNDS[0]), float(GAMMA_BOUNDS[1])],
    }
    _SPLIT_BLOCK = {"split_ref": float(split_ref), "couple_win": float(couple_win), "SPLIT_TTH": float(globals().get("SPLIT_TTH", 41.5))}
    _GLOBAL_KNOBS = {"EFFORT": EFFORT, "ROLESPLIT_MAX_PEAKS": MAX_PEAKS, "ALLOW_SKIP": bool(allow_skip)}

    # ---------- roles bundle ----------
    if roles_bundle is None:
        roles_bundle = globals().get("LAST_ROLE_EXPORT", None)
    if not roles_bundle:
        globals()["LAST_STAGE1_CANDIDATES"] = []
        try:
            _pd.DataFrame([]).to_csv(out_snap_csv, index=False)
        except Exception:
            pass
        try:
            _pd.DataFrame([]).to_csv(out_cands_csv, index=False)
        except Exception:
            pass
        return []

    # always use ALL roles from Stage-1 if available (no extra pruning here)
    if roles_bundle.get("roles_all"):
        roles_map = dict(roles_bundle["roles_all"])
    else:
        roles_map = dict(roles_bundle.get("roles", {}))

    if not roles_map:
        globals()["LAST_STAGE1_CANDIDATES"] = []
        try:
            _pd.DataFrame([]).to_csv(out_snap_csv, index=False)
        except Exception:
            pass
        try:
            _pd.DataFrame([]).to_csv(out_cands_csv, index=False)
        except Exception:
            pass
        return []

    d0_anchor = float(roles_bundle.get("d0_anchor", 0.0))

    # ---------- helpers ----------
    def _bic_from_sse(sse: float, k_extra: int) -> float:
        sse = float(max(sse, 1e-30))
        return float(N * _np.log(sse / max(N, 1)) + k_extra * _np.log(max(N, 1)))

    def _include_al_for(base_list):
        for pk in base_list:
            c = float(pk["base_center"]) + float(d0_anchor) + float(pk.get("micro_shift", 0.0))
            if abs(c - split_ref) <= couple_win:
                return True
        return False

    def _collect_variants_for_role(rk):
        lst = roles_map.get(rk, []) or []

        # 1) gather raw from sel + alts
        raw_pk = []
        raw_sel = sum(len(a.get("sel", []) or []) for a in lst)
        raw_alts = sum(len(a.get("alts", []) or []) for a in lst)
        for a in lst:
            for pk0 in (a.get("sel") or []):
                raw_pk.append(dict(pk0))
            for pk0 in (a.get("alts") or []):
                raw_pk.append(dict(pk0))

        # 2) normalize and count missing center
        norm = []
        drop_missing_center = 0
        for pk in raw_pk:
            if "base_center" not in pk:
                found = False
                for k_alt in ("center", "tth", "pos", "mu", "loc", "c"):
                    if k_alt in pk:
                        pk["base_center"] = float(pk[k_alt])
                        found = True
                        break
                if not found:
                    drop_missing_center += 1
                    continue
            pk.setdefault("rel", float(pk.get("scale", 1.0)))
            pk.setdefault("micro_shift", float(pk.get("micro_shift", 0.0)))
            pk["phase"] = str(pk.get("phase", "")).lower()
            pk["hkl"] = str(pk.get("hkl", ""))
            norm.append(pk)

        # 3) dedupe by SID
        seen, bank, group_idx = set(), [], 0
        sid_counts = {}
        for pk in norm:
            sid = _simpleton_sid(str(rk), pk)
            sid_counts[sid] = sid_counts.get(sid, 0) + 1
            if sid in seen:
                continue
            seen.add(sid)
            pk = dict(pk)
            pk["__bank_idx"] = int(group_idx)
            pk["sid"] = sid
            bank.append(pk)
            group_idx += 1

        # 4) “would fail separator” count (diagnostic only)
        fail_sep = 0
        for pk in norm:
            try:
                c = float(pk["base_center"]) + float(d0_anchor) + float(pk.get("micro_shift", 0.0))
                if not allowed_by_separator(str(pk.get("phase", "")).lower(), c):
                    fail_sep += 1
            except Exception:
                pass

        # 5) per-role cap: keep closest ROLE_SIMPLETON_CAP by |micro_shift|
        # 5) per-role cap: keep closest ROLE_BANK_CAP by |micro_shift|
        nbank_before_cap = len(bank)
        drop_cap = 0
        cap = int(ROLE_BANK_CAP)
        if cap > 0 and nbank_before_cap > cap:
            def _dist_pk(pk):
                try:
                    return abs(float(pk.get("micro_shift", 0.0)))
                except Exception:
                    return 1e9

            bank_sorted = sorted(bank, key=_dist_pk)
            keep = bank_sorted[:cap]

            # reindex __bank_idx for stability
            bank = []
            for idx, pk in enumerate(keep):
                pk = dict(pk)
                pk["__bank_idx"] = int(idx)
                bank.append(pk)

            drop_cap = nbank_before_cap - len(bank)

        # 6) shrink accounting + dup info
        raw_total = raw_sel + raw_alts
        drop_dedupe = len(norm) - nbank_before_cap
        max_dup_class = max(sid_counts.values()) if sid_counts else 0
        _print(
            f"[Shrink] role {rk}: raw={raw_total}  "
            f"-missing_center={drop_missing_center}  -dedupe={drop_dedupe}  "
            f"-cap={drop_cap} -> bank={len(bank)}  "
            f"| would_fail_separator={fail_sep}  "
            f"| max_dup_count={max_dup_class}"
        )

        dups = sorted(((cnt, sid) for sid, cnt in sid_counts.items() if cnt > 1),
                      reverse=True)[:5]
        if dups:
            _print("[Shrink]   top-dup SIDs (count,sid): " +
                   ", ".join(f"({c},{s})" for c, s in dups))

        return bank

    _col_cache = {}
    def _col_key(center, sg, gm, rel):
        return (round(float(center), 4), round(float(sg), 5), round(float(gm), 5), round(float(rel), 6))
    def _build_col(center, sg, gm, rel):
        key = _col_key(center, sg, gm, rel)
        v = _col_cache.get(key)
        if v is not None: return v
        col = float(rel) * peak_profile(x - float(center), float(sg), float(gm))
        cc = float(_np.dot(col, col))
        _col_cache[key] = (col, cc)
        return (col, cc)

    def _solve_nnls_cols_safe(y, cols):
        y = _np.asarray(y, float)
        if not cols:
            return _np.zeros(0, float), _np.zeros_like(y)
        M = _np.column_stack([_np.asarray(c, float) for c in cols])
        n = M.shape[1]
        try:
            from scipy.optimize import nnls
            try:
                a, _ = nnls(M, y, maxiter=max(5*n, 200*_scale_i(1)))
            except TypeError:
                a, _ = nnls(M, y)
            yfit = M @ a
            return a, yfit
        except Exception:
            try: a = _np.linalg.lstsq(M, y, rcond=None)[0]
            except Exception: a = _np.zeros(n, float)
            a = _np.maximum(a, 0.0)
            yfit = M @ a
            return a, yfit

    def _widths_at_center(c):
        sg0, gm0 = widths_at_tth(float(c))
        sg0 = float(_np.clip(sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
        gm0 = float(_np.clip(gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))
        return sg0, gm0

    # ---------- rolesets ----------
    all_roles = sorted(roles_map.keys(), key=str)
    if not all_roles:
        globals()["LAST_STAGE1_CANDIDATES"] = []
        try: _pd.DataFrame([]).to_csv(out_snap_csv, index=False)
        except Exception: pass
        try: _pd.DataFrame([]).to_csv(out_cands_csv, index=False)
        except Exception: pass
        return []

    _print(f"[Stage1] simpletons/roles prepared: {len(all_roles)} roles")

    # per-role simpleton counts (no new helpers, uses _collect_variants_for_role)
    try:
        _role_counts = {}
        _total_simpletons = 0
        for _rk in all_roles:
            _bank = _collect_variants_for_role(_rk)
            _n = len(_bank)
            _role_counts[str(_rk)] = int(_n)
            _total_simpletons += int(_n)

        _print("[Stage1] per-role simpletons: " + ", ".join(
            f"{k}={_role_counts[k]}" for k in sorted(_role_counts, key=str)
        ))
        _print(f"[Stage1] total simpletons across selected roles: {_total_simpletons}")
    except Exception as _e:
        _print(f"[Stage1] per-role simpletons: <error {type(_e).__name__}: {_e}>")

    max_roles_global = int(globals().get("SOLBI_MAX_RANK", 3))
    if max_roles_global <= 0:
        max_roles_global = 3
    R_cap = int(globals().get("SOLBI_MAX_RANK", len(all_roles))) or len(all_roles)
    if max_rank is not None:
        R_cap = min(R_cap, int(max_rank))

    max_roles_used = int(globals().get("ROLESPLIT_MAX_ROLES", ROLESPLIT_MAX_ROLES))
    R_cap = max(1, min(R_cap, max_roles_used, len(all_roles)))

    ranks = list(range(1, R_cap + 1))

    # ---------- core refinement (joint with per-role TOP-K) ----------
    def _refine_roleset_kvec_joint_topk(d0_star, roleset, shelves, k_vec):
        """
        PURE rolesplit sandbox for Stage-1.5.

        Inputs
        ------
        d0_star : float
            Global 2θ offset for this roleset.
        roleset : sequence
            List/tuple of role keys, e.g. ('OBS', 37.94), ('OBS', 39.01), ...
        shelves : list of lists
            shelves[i] = bank of simpletons for role i.  We ONLY use the FIRST
            simpleton in each shelf to define a prototype geometry for that role
            (center + widths + rough amplitude).  All Stage-1.5 peaks in that role
            are clones of this prototype that are then refit jointly.
        k_vec : sequence of ints
            Rolesplit vector.  k_vec[i] is the number of peaks for role i.
            This function assumes that Stage-1 has already enumerated all valid
            rolesplits/rolesplit combos; we do *no* additional combinatorics here.

        Behavior
        --------
        • Build one prototype per role from shelves[i][0].
        • Instantiate exactly k_vec[i] peaks for each role i (rolesplits).
        • Seed each peak with:
              - center = prototype base_center + d0_star + ms0 + small offset
              - widths = prototype sigma/gamma (with log-width scale = 0)
              - amp    = prototype amplitude / k_vec[i]
        • Jointly refit ALL peaks with coordinate-descent to minimize BIC:
              - small micro_shift moves
              - small log-width moves
              - 1D optimal amplitude for each trial (no NNLS, no global solve)
        • Effort is controlled by a *single* knob: SOLBI_EFFORT (>=1).

        Output
        ------
        A ROLE_BLUEPRINT dict with:
            - roles, k_vec, npeaks = sum(k_vec)
            - yfit_corr, BIC, SSE
            - tile_id, tile_path, tile_container=True
        """

        import numpy as _np
        import hashlib as _hashlib
        import json as _json

        # ---------- basic sanity on k_vec ----------
        k_vec_tuple = tuple(int(max(0, int(k))) for k in k_vec)
        npeaks_target = int(sum(k_vec_tuple))
        if npeaks_target <= 0:
            # Zero-peak blueprint is useless to Stage-2.
            return None

        R = len(roleset)
        if len(k_vec_tuple) != R:
            raise ValueError(f"k_vec length {len(k_vec_tuple)} does not match roleset length {R}")

        # ---------- single master effort knob (SOLBI_EFFORT) ----------
        #   SOLBI_EFFORT ∈ [1, ∞)
        #   - 1    → baseline search
        #   - 10   → ~1 order more effort
        #   - 100  → ~2 orders, etc.
        EFFORT = float(globals().get("SOLBI_EFFORT", 10.0))
        try:
            EFFORT = float(EFFORT)
        except Exception:
            EFFORT = 1.0
        if not _np.isfinite(EFFORT) or EFFORT < 1.0:
            EFFORT = 1.0

        # search_power = log10(EFFORT):
        #   EFFORT=1   → 0
        #   EFFORT=10  → 1
        #   EFFORT=100 → 2  ...
        search_power = float(_np.log10(EFFORT))
        if not _np.isfinite(search_power):
            search_power = 0.0
        if search_power < 0.0:
            search_power = 0.0

        # scale step sizes and iteration budget with effort
        base_Rc = float(TRUST_R0_C)
        base_Rs = float(TRUST_R0_S)

        # step_scale multiplies TRUST_R0_*:
        #   search_power = 0  → 1.0 (baseline)
        #   search_power = 1  → 1.5
        #   search_power = 2  → 2.0
        #   search_power ≥ 4  → 3.0
        step_scale = 1.0 + 0.5 * search_power
        step_scale = float(_np.clip(step_scale, 1.0, 3.0))
        Rc = base_Rc * step_scale
        Rs = base_Rs * step_scale

        # credits ~ how many coordinate updates we get per path
        # At EFFORT=1 we keep baseline TRUST_C0_CB;
        # at larger EFFORTs we roughly scale linearly.
        credit_scale = max(1.0, search_power if search_power > 0 else 1.0)
        C0 = int(max(1, credit_scale * int(TRUST_C0_CB)))
        P0 = int(PATIENCE0_CB)

        # map search_power → number of tunnels
        if search_power <= 0.5:
            n_tunnel = 1
        else:
            n_tunnel = 1 + min(4, int(search_power))

        n_tunnel_override = int(globals().get("SOLBI_TUNNELS", 0))
        if n_tunnel_override > 0:
            n_tunnel = int(n_tunnel_override)

        # ---------- build per-role prototype from first simpleton in each shelf ----------
        # We ONLY use shelves[i][0] to define a prototype geometry for role i.
        # All Stage-1.5 peaks in that role are clones of this prototype that are
        # then refit jointly.
        role_proto = []  # list of dicts with base_center, ms0, sigma0, gamma0, phase, hkl, rel, amp0

        EPS_AMP = float(globals().get("ROLESPLIT_MIN_AMP", 1e-3))
        if not _np.isfinite(EPS_AMP) or EPS_AMP <= 0.0:
            EPS_AMP = 1e-3

        for i, rk in enumerate(roleset):
            shelf = shelves[i]
            if not shelf:
                # If there is no prototype for a role that demands peaks, bail.
                if k_vec_tuple[i] > 0:
                    return None
                # else dummy prototype
                role_proto.append(
                    {
                        "base_center": float(getattr(rk, "center", 0.0)),
                        "ms0": 0.0,
                        "sigma0": float(SIGMA_BOUNDS[0]),
                        "gamma0": float(GAMMA_BOUNDS[0]),
                        "phase": "",
                        "hkl": "",
                        "rel": 1.0,
                        "amp0": EPS_AMP,
                    }
                )
                continue

            PROTO_TOPN = int(globals().get("SOLBI_PROTO_TOPN", 1))
            if PROTO_TOPN < 1:
                PROTO_TOPN = 1
            cand = list(shelf[:min(len(shelf), PROTO_TOPN)])
            pk0 = dict(cand[0])

            if len(cand) > 1:
                best_pk = cand[0]
                best_sse = _np.inf
                for pk_try in cand:
                    try:
                        pk_try = dict(pk_try)
                        if "base_center" not in pk_try:
                            continue
                        base_try = float(pk_try["base_center"])
                        ms_try = float(pk_try.get("micro_shift", 0.0))
                        c_try = base_try + float(d0_star) + ms_try
                        phase_try = str(pk_try.get("phase", "")).lower()
                        if not allowed_by_separator(phase_try, c_try):
                            continue

                        if "sigma" in pk_try and "gamma" in pk_try:
                            try:
                                sg_try = float(pk_try["sigma"])
                                gm_try = float(pk_try["gamma"])
                            except Exception:
                                sg_try, gm_try = _widths_at_center(c_try)
                        else:
                            sg_try, gm_try = _widths_at_center(c_try)

                        sg_try = float(_np.clip(sg_try, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
                        gm_try = float(_np.clip(gm_try, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))

                        try:
                            rel_try = float(pk_try.get("rel", pk_try.get("scale", 1.0) or 1.0))
                        except Exception:
                            rel_try = 1.0
                        if not _np.isfinite(rel_try) or rel_try <= 0.0:
                            rel_try = 1.0

                        col_try, cc_try = _build_col(c_try, sg_try, gm_try, rel_try)
                        if cc_try <= 0.0:
                            continue

                        a_try = float(_np.dot(col_try, _np.asarray(y_corr_wo_al, float)) / float(cc_try))
                        if not _np.isfinite(a_try) or a_try < EPS_AMP:
                            a_try = EPS_AMP

                        r_try = _np.asarray(y_corr_wo_al, float) - a_try * _np.asarray(col_try, float)
                        sse_try = float(_np.dot(r_try, r_try))

                        if sse_try < best_sse:
                            best_sse = sse_try
                            best_pk = pk_try
                    except Exception:
                        continue

                pk0 = dict(best_pk)

            if "base_center" not in pk0:
                # Try to fall back to role numeric component if present
                try:
                    base_guess = float(pk0.get("center", 0.0))
                except Exception:
                    base_guess = 0.0
                pk0["base_center"] = base_guess

            base = float(pk0["base_center"])
            ms0 = float(pk0.get("micro_shift", 0.0))
            c0 = base + float(d0_star) + ms0

            # prefer Stage-1 widths if present; else width-model
            if "sigma" in pk0 and "gamma" in pk0:
                try:
                    sg0 = float(pk0["sigma"])
                    gm0 = float(pk0["gamma"])
                except Exception:
                    sg0, gm0 = _widths_at_center(c0)
            else:
                sg0, gm0 = _widths_at_center(c0)

            sg0 = float(_np.clip(sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
            gm0 = float(_np.clip(gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))

            phase = str(pk0.get("phase", "")).lower()
            hkl = str(pk0.get("hkl", ""))

            try:
                rel = float(pk0.get("rel", pk0.get("scale", 1.0) or 1.0))
            except Exception:
                rel = 1.0
            if not _np.isfinite(rel) or rel <= 0.0:
                rel = 1.0

            # rough amplitude guess
            amp0 = None
            for key in ("coef", "coef_ref", "amp", "amplitude", "A", "I"):
                if key in pk0:
                    try:
                        v = float(pk0[key])
                        if _np.isfinite(v):
                            amp0 = v
                            break
                    except Exception:
                        pass
            if amp0 is None:
                amp0 = rel
            if not _np.isfinite(amp0) or amp0 <= 0.0:
                amp0 = 1.0
            amp0 = max(float(amp0), EPS_AMP)

            role_proto.append(
                {
                    "base_center": base,
                    "ms0": ms0,
                    "sigma0": sg0,
                    "gamma0": gm0,
                    "phase": phase,
                    "hkl": hkl,
                    "rel": rel,
                    "amp0": amp0,
                }
            )

        # ---------- expand prototypes into actual peak slots for this rolesplit ----------
        # We now create exactly sum(k_vec) peaks: each one has a role index + slot index
        role_of_peak = []  # length M
        slot_of_peak = []  # local slot within role
        base_center_vec = []  # Stage-1 base_center per peak
        sigma0_vec = []
        gamma0_vec = []
        phase_vec = []
        hkl_vec = []
        rel_vec = []

        ms_init = []
        lns_init = []
        a_init = []

        base_step_ms = float(TRUST_R0_C)

        for ri in range(R):
            k_i = int(k_vec_tuple[ri])
            if k_i <= 0:
                continue

            proto = role_proto[ri]
            base = proto["base_center"]
            ms0 = proto["ms0"]
            sg0 = proto["sigma0"]
            gm0 = proto["gamma0"]
            phase = proto["phase"]
            hkl = proto["hkl"]
            rel = proto["rel"]
            amp0 = proto["amp0"]

            # divide prototype amplitude across k_i peaks
            amp_each = max(amp0 / max(1, k_i), EPS_AMP)

            # small spread of initial micro_shifts around ms0 so clones don't all
            # start perfectly on top of each other
            if k_i == 1:
                offsets = [0.0]
            else:
                # full span ~ ±base_step_ms around ms0
                offsets = _np.linspace(-0.5 * base_step_ms, 0.5 * base_step_ms, k_i)

            for slot_idx in range(k_i):
                role_of_peak.append(ri)
                slot_of_peak.append(slot_idx)
                base_center_vec.append(base)
                sigma0_vec.append(sg0)
                gamma0_vec.append(gm0)
                phase_vec.append(phase)
                hkl_vec.append(hkl)
                rel_vec.append(rel)

                ms_init.append(ms0 + float(offsets[slot_idx]))
                lns_init.append(0.0)
                a_init.append(amp_each)

        M = len(role_of_peak)
        if M != npeaks_target:
            # Inconsistency; better to bail than silently mis-specify
            return None

        ms_init = _np.asarray(ms_init, float)
        lns_init = _np.asarray(lns_init, float)
        a_init = _np.asarray(a_init, float)

        # ---------- include-anchor flag (no Al stub built here, just metadata) ----------
        # We keep this behavior the same as before so Stage-2 logic stays unchanged.
        use_al_flag = _include_al_for([])

        # ---------- geometry helpers ----------
        def _col_for_peak(j, ms_val, ln_val):
            """
            Build a TCH column for peak j at micro_shift ms_val and log-width ln_val.
            Returns None if separator veto kills this peak position.
            """
            base = float(base_center_vec[j])
            phase = phase_vec[j]
            c = base + float(d0_star) + float(ms_val)
            if not allowed_by_separator(phase, c):
                return None

            sg0 = float(sigma0_vec[j])
            gm0 = float(gamma0_vec[j])
            s = float(_np.exp(ln_val))
            sg = float(_np.clip(s * sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
            gm = float(_np.clip(s * gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))

            col_j, _ = _build_col(c, sg, gm, float(rel_vec[j]))
            return col_j

        def _yfit_from_cols(cols, a_vec):
            yfit0 = _np.zeros_like(y_corr_wo_al, dtype=float)
            for jj in range(M):
                if a_vec[jj] > 0.0 and cols[jj] is not None:
                    yfit0 += float(a_vec[jj]) * cols[jj]
            return yfit0

        # ---------- inner: single-path local descent on ALL peaks ----------
        def _run_local_descent(ms_start, lns_start, a_start, Rc_here, Rs_here, C_budget, P_budget):
            """
            Joint coordinate-descent over all peaks.
            No freezing: every peak is allowed to move and change amplitude.

            Fitting logic upgrades (only):
              (1) Variable projection: for every geometry trial (centers + widths), solve
                  global NNLS amplitudes and score BIC on the full residual.
              (2) Ordered split parameterization: for each role with k>1 peaks, represent
                  centers as an ordered chain (mu + positive spacings) to avoid label-swaps.
            """
            ms = _np.asarray(ms_start, float).copy()
            lns = _np.asarray(lns_start, float).copy()

            # ---------- ordered split parameterization (per role) ----------
            # We keep per-peak ms[] as the "real" micro_shift vector used everywhere else,
            # but internally we update per-role parameters (mu + log-spacings) and decode.
            peaks_by_role = [[] for _ in range(R)]
            for j in range(M):
                peaks_by_role[int(role_of_peak[j])].append(int(j))
            for ri in range(R):
                peaks_by_role[ri].sort(key=lambda jj: int(slot_of_peak[jj]))

            SPACING_EPS = float(globals().get("ROLESPLIT_SPACING_EPS", 1e-12))
            if not _np.isfinite(SPACING_EPS) or SPACING_EPS < 0.0:
                SPACING_EPS = 1e-12

            role_mu = [0.0] * R
            role_logd = [None] * R  # role_logd[ri] is length (k_i-1) array

            for ri in range(R):
                idxs = peaks_by_role[ri]
                if not idxs:
                    role_mu[ri] = 0.0
                    role_logd[ri] = _np.zeros(0, float)
                    continue
                ms_vals = [float(ms[jj]) for jj in idxs]
                ms_vals.sort()
                k_i = len(ms_vals)
                role_mu[ri] = float(_np.mean(ms_vals))
                if k_i <= 1:
                    role_logd[ri] = _np.zeros(0, float)
                else:
                    d = _np.diff(_np.asarray(ms_vals, float))
                    d = _np.maximum(d, SPACING_EPS)
                    role_logd[ri] = _np.log(d)

            def _decode_role_ms(ri):
                idxs = peaks_by_role[ri]
                k_i = len(idxs)
                if k_i <= 0:
                    return []
                if k_i == 1:
                    return [float(role_mu[ri])]
                d = _np.exp(_np.asarray(role_logd[ri], float))
                span = float(_np.sum(d))
                start = float(role_mu[ri]) - 0.5 * span
                out = [start]
                for di in d:
                    out.append(out[-1] + float(di))
                return out  # length k_i

            def _refresh_role_cols(ri, cols_current):
                """
                Decode role params -> update ms[j] and cols_current[j] for peaks in role ri.
                Returns True if valid, False if separator veto kills any peak.
                """
                idxs = peaks_by_role[ri]
                if not idxs:
                    return True
                ms_role = _decode_role_ms(ri)
                for t, j in enumerate(idxs):
                    ms[j] = float(ms_role[t])
                    col_j = _col_for_peak(j, ms[j], lns[j])
                    if col_j is None:
                        return False
                    cols_current[j] = col_j
                return True

            # ---------- variable projection amplitude solve (global NNLS with amp floor) ----------
            k_extra = 1 + int(M)

            def _solve_nnls_with_floor(y_vec, cols_list):
                """
                Solve min ||y - A a||^2 with a >= EPS_AMP (elementwise), via:
                    y = A*(EPS_AMP*1) + A*b
                    a = EPS_AMP*1 + b,  b >= 0
                """
                y_vec = _np.asarray(y_vec, float)
                if EPS_AMP <= 0.0:
                    a0, yfit0 = solve_nnls_cols(y_vec, cols_list)
                    if a0 is None:
                        return None, None
                    a0 = _np.asarray(a0, float)
                    if yfit0 is None:
                        yfit0 = _yfit_from_cols(cols_list, a0)
                    return a0, _np.asarray(yfit0, float)

                # y_eps = A*(EPS_AMP*1)
                y_eps = _np.zeros_like(y_vec, dtype=float)
                for jj in range(M):
                    col = cols_list[jj]
                    if col is None:
                        return None, None
                    y_eps += float(EPS_AMP) * col

                y_adj = y_vec - y_eps
                b, yfit_b = solve_nnls_cols(y_adj, cols_list)
                if b is None:
                    return None, None
                b = _np.asarray(b, float)
                if len(b) != M:
                    return None, None
                b = _np.maximum(b, 0.0)
                a = b + float(EPS_AMP)
                if yfit_b is None:
                    yfit = _yfit_from_cols(cols_list, b) + y_eps
                else:
                    yfit = _np.asarray(yfit_b, float) + y_eps
                return a, yfit

            def _score(cols_list):
                a_try, yfit_try = _solve_nnls_with_floor(y_corr_wo_al, cols_list)
                if a_try is None:
                    return None
                r_try = _np.asarray(y_corr_wo_al, float) - _np.asarray(yfit_try, float)
                sse_try = float(_np.dot(r_try, r_try))
                bic_try = _bic_from_sse(sse_try, k_extra)
                return bic_try, sse_try, _np.asarray(a_try, float), r_try

            # ---------- initial columns ----------
            cols_current = [None] * M
            for j in range(M):
                col_j = _col_for_peak(j, ms[j], lns[j])
                if col_j is None:
                    return None
                cols_current[j] = col_j

            sc0 = _score(cols_current)
            if sc0 is None:
                return None
            bic_best, sse_best, a_pk, r = sc0

            # stronger search (same logic, more budget)
            CREDIT_MULT = float(globals().get("SOLBI_CREDIT_MULT", 4.0))
            PATIENCE_MULT = float(globals().get("SOLBI_PATIENCE_MULT", 4.0))
            if not _np.isfinite(CREDIT_MULT) or CREDIT_MULT <= 0.0:
                CREDIT_MULT = 4.0
            if not _np.isfinite(PATIENCE_MULT) or PATIENCE_MULT <= 0.0:
                PATIENCE_MULT = 4.0

            credits = int(max(1, round(CREDIT_MULT * float(C_budget))))
            patience = int(max(1, round(PATIENCE_MULT * float(P_budget))))
            improved_any = True

            # deterministic candidate grids (stronger: finer + wider escape)
            STEP_MS = float(Rc_here)
            STEP_LN = float(Rs_here)

            # Dense + wide escape grid (multiples of STEP_MS)
            # - lots of "in-between" steps near 0
            # - plus many larger jumps to escape basins
            MS_MAX = float(globals().get("SOLBI_MS_MAX_STEP_MULT", 16.0))
            MS_FINE = float(globals().get("SOLBI_MS_FINE_STEP", 0.1))  # spacing in step-multiples 0.25 default
            if not _np.isfinite(MS_MAX) or MS_MAX < 3.0:
                MS_MAX = 16.0
            if not _np.isfinite(MS_FINE) or MS_FINE <= 0.0:
                MS_FINE = 0.25

            # Build symmetric grid: [-MS_MAX..MS_MAX] with fine spacing
            _ms = _np.arange(-MS_MAX, MS_MAX + 1e-12, MS_FINE, dtype=float)

            # Ensure exact 0 and exact integers exist (helps reproducibility)
            _ms = _np.unique(_np.r_[0.0, _ms, _np.arange(-MS_MAX, MS_MAX + 1e-12, 1.0)])

            # Sort and make tuple
            MS_STEPS = tuple(float(v) for v in _np.sort(_ms))
            # Dense + wide width-scale grid (multiples of STEP_LN)
            LN_MAX = float(globals().get("SOLBI_LN_MAX_STEP_MULT", 10.0))
            LN_FINE = float(globals().get("SOLBI_LN_FINE_STEP", 0.25))
            if not _np.isfinite(LN_MAX) or LN_MAX < 3.0:
                LN_MAX = 10.0
            if not _np.isfinite(LN_FINE) or LN_FINE <= 0.0:
                LN_FINE = 0.25

            _ln = _np.arange(-LN_MAX, LN_MAX + 1e-12, LN_FINE, dtype=float)
            _ln = _np.unique(_np.r_[0.0, _ln, _np.arange(-LN_MAX, LN_MAX + 1e-12, 1.0)])
            LN_STEPS = tuple(float(v) for v in _np.sort(_ln))

            while credits > 0 and patience > 0 and improved_any:
                improved_any = False

                # --------- (A) role-level center updates: mu and spacings ---------
                for ri in range(R):
                    idxs = peaks_by_role[ri]
                    if not idxs:
                        continue

                    # ---- update mu[ri] ----
                    mu0 = float(role_mu[ri])
                    best_mu = mu0
                    best_bic = bic_best
                    best_sse = sse_best
                    best_a = a_pk
                    best_r = r

                    # save current peak cols/ms for this role to restore during trials
                    saved = [(j, float(ms[j]), cols_current[j]) for j in idxs]

                    for s in MS_STEPS:
                        mu_try = float(mu0 + s * STEP_MS)
                        role_mu[ri] = mu_try

                        ok = _refresh_role_cols(ri, cols_current)
                        if ok:
                            sc = _score(cols_current)
                            if sc is not None:
                                bic_try, sse_try, a_try, r_try = sc
                                if bic_try < best_bic - EPS_GOOD:
                                    best_bic = bic_try
                                    best_sse = sse_try
                                    best_mu = mu_try
                                    best_a = a_try
                                    best_r = r_try

                        # restore
                        role_mu[ri] = mu0
                        for j, ms_old, col_old in saved:
                            ms[j] = ms_old
                            cols_current[j] = col_old

                    credits -= 1
                    if credits <= 0:
                        break

                    if best_bic < bic_best - EPS_GOOD:
                        # commit best mu
                        role_mu[ri] = best_mu
                        if not _refresh_role_cols(ri, cols_current):
                            # should not happen (it passed in trial), but be safe
                            role_mu[ri] = mu0
                            _refresh_role_cols(ri, cols_current)
                            patience -= 1
                        else:
                            bic_best = float(best_bic)
                            sse_best = float(best_sse)
                            a_pk = _np.asarray(best_a, float)
                            r = _np.asarray(best_r, float)
                            improved_any = True
                    else:
                        patience -= 1

                    if credits <= 0 or patience <= 0:
                        break

                    # ---- update spacings (logd) for k_i>1 ----
                    logd = role_logd[ri]
                    if logd is None or len(logd) <= 0:
                        continue

                    for zi in range(len(logd)):
                        if credits <= 0 or patience <= 0:
                            break

                        z0 = float(logd[zi])
                        best_z = z0
                        best_bic = bic_best
                        best_sse = sse_best
                        best_a = a_pk
                        best_r = r

                        saved = [(j, float(ms[j]), cols_current[j]) for j in idxs]

                        for s in LN_STEPS:
                            z_try = float(z0 + s * STEP_LN)
                            logd[zi] = z_try

                            ok = _refresh_role_cols(ri, cols_current)
                            if ok:
                                sc = _score(cols_current)
                                if sc is not None:
                                    bic_try, sse_try, a_try, r_try = sc
                                    if bic_try < best_bic - EPS_GOOD:
                                        best_bic = bic_try
                                        best_sse = sse_try
                                        best_z = z_try
                                        best_a = a_try
                                        best_r = r_try

                            # restore spacing and role state
                            logd[zi] = z0
                            for j, ms_old, col_old in saved:
                                ms[j] = ms_old
                                cols_current[j] = col_old

                        credits -= 1
                        if credits <= 0:
                            break

                        if best_bic < bic_best - EPS_GOOD:
                            logd[zi] = best_z
                            if not _refresh_role_cols(ri, cols_current):
                                logd[zi] = z0
                                _refresh_role_cols(ri, cols_current)
                                patience -= 1
                            else:
                                bic_best = float(best_bic)
                                sse_best = float(best_sse)
                                a_pk = _np.asarray(best_a, float)
                                r = _np.asarray(best_r, float)
                                improved_any = True
                        else:
                            patience -= 1

                if credits <= 0 or patience <= 0:
                    break

                # --------- (B) per-peak width updates (lns[j]) ---------
                for j in range(M):
                    if credits <= 0 or patience <= 0:
                        break

                    ln0 = float(lns[j])
                    best_ln = ln0
                    best_bic = bic_best
                    best_sse = sse_best
                    best_a = a_pk
                    best_r = r

                    old_col = cols_current[j]

                    for s in LN_STEPS:
                        ln_try = float(ln0 + s * STEP_LN)
                        col_try = _col_for_peak(j, ms[j], ln_try)
                        if col_try is None:
                            continue
                        cols_current[j] = col_try
                        sc = _score(cols_current)
                        if sc is None:
                            continue
                        bic_try, sse_try, a_try, r_try = sc
                        if bic_try < best_bic - EPS_GOOD:
                            best_bic = bic_try
                            best_sse = sse_try
                            best_ln = ln_try
                            best_a = a_try
                            best_r = r_try

                    # restore
                    cols_current[j] = old_col

                    credits -= 1
                    if credits <= 0:
                        break

                    if best_bic < bic_best - EPS_GOOD:
                        lns[j] = float(best_ln)
                        col_j = _col_for_peak(j, ms[j], lns[j])
                        if col_j is None:
                            # should not happen; revert
                            lns[j] = ln0
                            cols_current[j] = old_col
                            patience -= 1
                        else:
                            cols_current[j] = col_j
                            bic_best = float(best_bic)
                            sse_best = float(best_sse)
                            a_pk = _np.asarray(best_a, float)
                            r = _np.asarray(best_r, float)
                            improved_any = True
                    else:
                        patience -= 1

            # ---------- final global solve (keeps export consistent) ----------
            scf = _score(cols_current)
            if scf is None:
                return None
            bic_best, sse_best, a_pk, r = scf

            # build full columns & yfit (unchanged output contract)
            columns = []
            cols_vectors = []
            a_full = []

            for j in range(M):
                ri = int(role_of_peak[j])
                role = str(roleset[ri])
                base = float(base_center_vec[j])
                ms_j = float(ms[j])
                c = base + float(d0_star) + ms_j

                sg0 = float(sigma0_vec[j])
                gm0 = float(gamma0_vec[j])
                s = float(_np.exp(lns[j]))
                sg = float(_np.clip(s * sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
                gm = float(_np.clip(s * gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))
                rel = float(rel_vec[j])

                col = cols_current[j].astype(_np.float32, copy=False)
                col_norm2 = float(_np.dot(col, col))

                # keep your export rule: force amp>0
                amp = max(float(a_pk[j]), EPS_AMP)

                # slot index gives a stable "bank_idx" within the role
                bank_idx = int(slot_of_peak[j])
                sid = f"{role}|slot{bank_idx}"

                columns.append(
                    {
                        "role": role,
                        "role_idx": ri,
                        "bank_idx": bank_idx,
                        "sid": sid,
                        "phase": phase_vec[j],
                        "hkl": hkl_vec[j],
                        "base_center": base,
                        "micro_shift": ms_j,
                        "center": float(c),
                        "sigma": float(sg),
                        "gamma": float(gm),
                        "rel": rel,
                        "coef": amp,
                        "active": bool(amp > 0.0),
                        "col_norm2": col_norm2,
                    }
                )
                cols_vectors.append(col)
                a_full.append(amp)

            cols_matrix = _np.column_stack(cols_vectors).astype(_np.float32, copy=False)
            a_vector = _np.asarray(a_full, dtype=_np.float32)

            yfit_final = cols_matrix @ a_vector
            r_fin = _np.asarray(y_corr_wo_al, _np.float32) - yfit_final
            sse_corr = float(_np.dot(r_fin, r_fin))
            bic_final = _bic_from_sse(sse_corr, k_extra)

            return {
                "ms": ms,
                "lns": lns,
                "a_pk": a_pk,
                "columns": columns,
                "cols_matrix": cols_matrix,
                "a_vector": a_vector,
                "yfit_final": yfit_final,
                "BIC": bic_final,
                "SSE": sse_corr,
            }

        # ---------- outer: multiple tunnels (same rolesplit, different shakes) ----------
        best_result = None
        best_bic = _np.inf

        # deterministic shake pattern per tunnel
        MS_FACTORS = (-2.0, -1.0, 1.0, 2.0)

        for t in range(n_tunnel):
            if t == 0:
                ms_seed = ms_init
                lns_seed = lns_init
            else:
                # role-wise shake in micro_shift: each tunnel nudges all peaks in
                # a role by the same signed offset (keeps roles internally coherent).
                ms_seed = _np.asarray(ms_init, float).copy()
                lns_seed = _np.asarray(lns_init, float).copy()
                for ri in range(R):
                    factor = MS_FACTORS[(t + ri) % len(MS_FACTORS)]
                    delta = factor * Rc
                    for j in range(M):
                        if role_of_peak[j] == ri:
                            ms_seed[j] = float(ms_seed[j] + delta)

            res_t = _run_local_descent(ms_seed, lns_seed, a_init, Rc, Rs, C0, P0)
            if res_t is None:
                continue
            bic_t = float(res_t["BIC"])
            if bic_t < best_bic - EPS_GOOD:
                best_bic = bic_t
                best_result = res_t

        if best_result is None:
            return None

        # ---------- pack container for Stage-2 (canonicalize away k=0 roles) ----------
        columns = best_result["columns"]
        cols_matrix = best_result["cols_matrix"]
        a_vector = best_result["a_vector"]
        yfit_final = best_result["yfit_final"]
        sse_corr = float(best_result["SSE"])
        bic_best = float(best_result["BIC"])

        # Canonical (active-only) roles/k_vec so Stage-2/3 never see phantom roles.
        active_idxs = [i for i, k in enumerate(k_vec_tuple) if int(k) > 0]
        if not active_idxs:
            return None  # should not happen because npeaks_target>0, but be safe

        roleset_canon = [roleset[i] for i in active_idxs]
        k_vec_canon = [int(k_vec_tuple[i]) for i in active_idxs]
        shelves_canon = [shelves[i] for i in active_idxs]

        # Remap role_idx in exported columns to match canonical roles order (0..R_active-1)
        _role_idx_map = {int(old_i): int(new_i) for new_i, old_i in enumerate(active_idxs)}
        try:
            for c in columns:
                oi = int(c.get("role_idx", 0))
                if oi in _role_idx_map:
                    c["role_idx"] = int(_role_idx_map[oi])
        except Exception:
            pass

        # ---------- build role_banks from shelves for Stage-2 (ACTIVE roles only) ----------
        role_banks_meta = {}
        for i, rk in enumerate(roleset_canon):
            shelf = shelves_canon[i]
            bank_list = []
            if shelf:
                for bank_idx, pk in enumerate(shelf):
                    try:
                        pk0 = dict(pk)

                        # absolute center of this simpleton
                        try:
                            c_abs = float(
                                pk0.get(
                                    "center",
                                    pk0.get("base_center", 0.0)
                                    + float(d0_star)
                                    + float(pk0.get("micro_shift", 0.0)),
                                )
                            )
                        except Exception:
                            c_abs = 0.0

                        # base_center / micro_shift consistent with Stage-2 convention:
                        # center_obs = base_center + d0_star + micro_shift
                        try:
                            base = float(pk0.get("base_center", c_abs - float(d0_star)))
                        except Exception:
                            base = float(c_abs - float(d0_star))

                        try:
                            micro = float(pk0.get("micro_shift", c_abs - (base + float(d0_star))))
                        except Exception:
                            micro = float(c_abs - (base + float(d0_star)))

                        # widths: prefer stored, else instrument model at c_abs
                        if "sigma" in pk0 and "gamma" in pk0:
                            try:
                                sg = float(pk0["sigma"])
                                gm = float(pk0["gamma"])
                            except Exception:
                                sg, gm = _widths_at_center(c_abs)
                        else:
                            sg, gm = _widths_at_center(c_abs)

                        sg = float(_np.clip(sg, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
                        gm = float(_np.clip(gm, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))

                        phase = str(pk0.get("phase", "")).lower()
                        hkl = str(pk0.get("hkl", ""))

                        try:
                            rel = float(pk0.get("rel", pk0.get("scale", 1.0) or 1.0))
                        except Exception:
                            rel = 1.0
                        if not _np.isfinite(rel) or rel <= 0.0:
                            rel = 1.0

                        coef = None
                        for key in ("coef", "coef_ref", "amp", "amplitude", "A", "I"):
                            if key in pk0:
                                try:
                                    v = float(pk0[key])
                                    if _np.isfinite(v):
                                        coef = v
                                        break
                                except Exception:
                                    continue
                        if coef is None:
                            coef = rel
                        if not _np.isfinite(coef) or coef <= 0.0:
                            coef = 1.0

                        sid = str(pk0.get("sid", f"{rk}|simpleton{bank_idx}"))

                        bank_list.append(
                            {
                                "phase": phase,
                                "hkl": hkl,
                                "base_center": float(base),
                                "micro_shift": float(micro),
                                "rel": float(rel),
                                "sigma": float(sg),
                                "gamma": float(gm),
                                "coef": float(coef),
                                "sid": sid,
                                "bank_idx": int(bank_idx),
                            }
                        )
                    except Exception:
                        continue
            role_banks_meta[str(rk)] = bank_list

        # meta block (CANONICAL)
        meta = {
            "roles": list(map(str, roleset_canon)),
            "k_vec": [int(k) for k in k_vec_canon],
            "npeaks": int(npeaks_target),
            "d0_star": float(d0_star),
            "BIC": float(bic_best),
            "SSE": float(sse_corr),
            "N": int(N),
            "k_extra": int(1 + int(npeaks_target)),
            "include_anchor": bool(use_al_flag),
            "cm": "rel*profile",
            "wvl": float(globals().get("WAVELENGTH", 1.5406)),
            "widths_model_id": str(globals().get("WIDTHS_MODEL_ID", "default")),
            "x_hash": _hashlib.sha1(_np.asarray(x, _np.float64).tobytes()).hexdigest()[:12],
            "yfit_hash": _hashlib.sha1(_np.asarray(yfit_final, _np.float32).tobytes()).hexdigest()[:12],
            "cols_shape": list(cols_matrix.shape),
            "dtype_cols": "float32",
            "dtype_yfit": "float32",
            "dtype_x": "float32",
            "trust": _TRUST_BLOCK,
            "bounds": _BOUNDS_BLOCK,
            "split_guard": _SPLIT_BLOCK,
            "knobs": _GLOBAL_KNOBS,
            "role_banks": role_banks_meta,
        }

        columns_json = _json.dumps(columns, separators=(",", ":")).encode("utf-8")
        meta_json = _json.dumps(meta, separators=(",", ":")).encode("utf-8")

        uid = _stable_uid(
            {
                "roles": meta["roles"],
                "k_vec": meta["k_vec"],
                "d0": meta["d0_star"],
                "ncols": int(cols_matrix.shape[1]),
                "N": meta["N"],
                "yh": meta["yfit_hash"],
            }
        )

        index_entry = {
            "roles": "|".join(meta["roles"]),
            "k_vec": meta["k_vec"],
            "npeaks": int(npeaks_target),
            "d0_star": meta["d0_star"],
            "BIC": meta["BIC"],
            "SSE": meta["SSE"],
            "N": meta["N"],
            "ncols": int(cols_matrix.shape[1]),
            "include_anchor": int(meta["include_anchor"]),
            "yfit_hash": meta["yfit_hash"],
            "x_hash": meta["x_hash"],
            "cols_shape": meta["cols_shape"],
        }

        container_path = _append_to_container(
            uid,
            {
                "x": x,
                "yfit_corr": yfit_final,
                "cols_matrix": cols_matrix,
                "a_vector": a_vector,
                "active_mask": _np.ones(cols_matrix.shape[1], dtype=_np.uint8),
                "columns_json": columns_json,
                "meta_json": meta_json,
                "index_entry": index_entry,
            },
        )

        res = {
            "mode": "ROLE_BLUEPRINT",
            "roles": list(roleset_canon),  # <- canonical roles only
            "k_vec": [int(k) for k in k_vec_canon],  # <- canonical k_vec only
            "npeaks": int(npeaks_target),
            "d0_star": float(d0_star),
            "yfit_corr": yfit_final,
            "BIC": float(bic_best),
            "tile_id": uid,
            "tile_path": container_path,
            "tile_container": True,
        }
        return res

    # ---------- deterministic roleset order ----------
    rolesets_order = []
    for r in ranks:
        for roleset in combinations(all_roles, r):
            rolesets_order.append(tuple(sorted(roleset, key=str)))
    rolesets_labels = ["|".join(map(str, rs)) for rs in rolesets_order]
    total_rolesets = len(rolesets_order)

    # ---------- progress in roles bundle ----------
    _BUNDLE_PATH = None
    for k in ("__json_path", "json_path", "path", "source_path", "_path", "file", "filepath"):
        v = roles_bundle.get(k)
        if v: _BUNDLE_PATH = str(v); break
    if not _BUNDLE_PATH:
        _BUNDLE_PATH = str(globals().get("ROLES_BUNDLE_JSON", globals().get("LAST_ROLE_EXPORT_PATH", "")) or "")

    def _save_state(p: int, cpos: int):
        st = dict(roles_bundle.get("stage1_state", {}) or {})
        st["rolesets"] = rolesets_labels
        st["pos"] = int(p); st["combo_pos"] = int(cpos)
        roles_bundle["stage1_state"] = st
        pack = dict(globals().get("LAST_ROLE_EXPORT", {}) or {})
        for k in ("roles", "d0_anchor"):
            if k in roles_bundle: pack[k] = roles_bundle[k]
        pack["stage1_state"] = st
        globals()["LAST_ROLE_EXPORT"] = pack
        if _BUNDLE_PATH:
            try:
                data = _json_load(_BUNDLE_PATH, default=None)
                if isinstance(data, dict):
                    data["stage1_state"] = st
                    with open(_BUNDLE_PATH, "w", encoding="utf-8") as fh:
                        _json.dump(data, fh, separators=(",", ":"))
            except Exception: pass

    st0 = roles_bundle.get("stage1_state") or {}
    if list(st0.get("rolesets", [])) == rolesets_labels:
        pos = int(st0.get("pos", 0)); combo_pos = int(st0.get("combo_pos", 0))
    else:
        pos, combo_pos = 0, 0
        _save_state(pos, combo_pos)

    # ---------- pre-count (estimate) ----------
    def _kvecs_count(m_list, K, allow_zero=True):
        from itertools import product as _prod
        ranges = []
        for m in m_list:
            k_hi = min(int(m), ROLESPLIT_K_PER_ROLE_MAX)
            if allow_zero:
                ranges.append(range(0, k_hi + 1))
            else:
                ranges.append(range(1, k_hi + 1))
        total = 0
        for k_vec in _prod(*ranges):
            s = sum(k_vec)
            if s == 0:
                continue  # no “all-skip” blueprints
            if s <= K:
                total += 1
        return total

    _print(f"[Stage1] rolesplitting start: {total_rolesets} rolesets; resume idx {pos} (k-offset={combo_pos})")

    _total_survivors = 0
    _role_m_raw = {rk: len(_collect_variants_for_role(rk)) for rk in all_roles}
    # Stage-1.5 only cares up to ROLESPLIT_MAX_PER_ROLE splits per role;
    # the larger bank is kept for Stage-2 enumeration.
    _role_m = {rk: min(cnt, ROLESPLIT_MAX_PER_ROLE) for rk, cnt in _role_m_raw.items()}

    for _roleset in rolesets_order:
        m_list = [_role_m[rk] for rk in _roleset]
        _total_survivors += _kvecs_count(m_list, MAX_PEAKS, allow_zero=allow_skip)

    bundle_size = int(globals().get("STAGE1_COMBO_BATCH", 50))
    _expected_bundles = int(ceil(_total_survivors / max(1, bundle_size))) if _total_survivors else 0
    _print(f"[Stage1] survivors={_total_survivors} | bundle_size={bundle_size} | expected_bundles={_expected_bundles}")

    # ---------- enumerate & stream ----------
    snapshots, candidates, out_batch = [], [], []
    global_sent = 0; bundle_idx = 0

    def _send_batch(batch_list, total_so_far):
        if not batch_list: return 0.0
        t0 = _time.time()
        try:
            _ = stage2_rank_from_linear(batch_list, x, None, y_corr_wo_al, baseline=None)
        except Exception:
            pass
        dt = _time.time() - t0
        try: _col_cache.clear()
        except Exception: pass
        _gc.collect()
        return dt

    def _flush_full_bundles(force_tail=False):
        nonlocal out_batch, global_sent, bundle_idx
        while len(out_batch) >= bundle_size:
            batch = out_batch[:bundle_size]
            try: _max_np = max(int(b.get("npeaks", 0)) for b in batch) if batch else 0
            except Exception: _max_np = 0
            try:
                _ranks = [int(len(b.get("roles", []))) for b in batch]
                _rmin, _rmax = (min(_ranks) if _ranks else -1), (max(_ranks) if _ranks else -1)
                _rank_str = f"{_rmin}–{_rmax}" if _rmin != _rmax else f"{_rmin}"
            except Exception:
                _rank_str = "n/a"
            dt = _send_batch(batch, total_so_far=(global_sent + len(batch)))
            bundle_idx += 1; global_sent += len(batch)
            out_batch = out_batch[bundle_size:]
            remaining_est = max(0, _total_survivors - global_sent)
            pct = (100.0 * global_sent / max(1, _total_survivors)) if _total_survivors else 0.0
            _print(f"[Stage1] bundle {bundle_idx}/{_expected_bundles} | size={len(batch)} | time={dt:.2f}s | rank={_rank_str} | max_npeaks={_max_np} | sent={global_sent} | remaining≈{remaining_est} ({pct:.1f}%)")
        if force_tail and out_batch:
            batch = out_batch
            try: _max_np = max(int(b.get("npeaks", 0)) for b in batch) if batch else 0
            except Exception: _max_np = 0
            try:
                _ranks = [int(len(b.get("roles", []))) for b in batch]
                _rmin, _rmax = (min(_ranks) if _ranks else -1), (max(_ranks) if _ranks else -1)
                _rank_str = f"{_rmin}–{_rmax}" if _rmin != _rmax else f"{_rmin}"
            except Exception:
                _rank_str = "n/a"
            dt = _send_batch(batch, total_so_far=(global_sent + len(batch)))
            bundle_idx += 1; global_sent += len(batch)
            out_batch = []
            remaining_est = max(0, _total_survivors - global_sent)
            pct = (100.0 * global_sent / max(1, _total_survivors)) if _total_survivors else 0.0
            _print(f"[Stage1] bundle {bundle_idx}/{_expected_bundles} | size={len(batch)} | time={dt:.2f}s | rank={_rank_str} | max_npeaks={_max_np} | sent={global_sent} | remaining≈{remaining_est} ({pct:.1f}%)")

    try:
        for idx in range(pos, total_rolesets):
            roleset = rolesets_order[idx]
            r = len(roleset)
            _print(f"[Stage1] roleset {idx+1}/{total_rolesets} (rank={r}): {','.join(map(str, roleset))}")

            shelves = [_collect_variants_for_role(rk) for rk in roleset]
            m_list = [len(sh) for sh in shelves]

            K_sets = []
            for m in m_list:
                m_eff = min(m, ROLESPLIT_MAX_PER_ROLE)
                K_sets.append(
                    range(0, m_eff + 1) if allow_skip else range(1, m_eff + 1)
                )

            start_valid_offset = int(combo_pos) if idx == pos else 0
            valid_count_total = 0

            for k_vec in product(*K_sets):
                total_peaks = sum(k_vec)
                if total_peaks <= 0:
                    # Don’t build or store zero-peak blueprints:
                    # Stage-2 can’t enumerate them and they’re physically meaningless.
                    continue
                if total_peaks > MAX_PEAKS:
                    continue

                if valid_count_total < start_valid_offset:
                    valid_count_total += 1
                    continue

                try:
                    res_bp = _refine_roleset_kvec_joint_topk(d0_anchor, roleset, shelves, k_vec)
                except Exception as _e_ref:
                    _print(f"[Stage1] WARN refine failed (idx={idx} roleset={roleset} k_vec={k_vec}) → skip: {_e_ref}")
                    res_bp = None

                if res_bp is None:
                    continue

                try:
                    res_bp["meta_rank"] = int(len(res_bp.get("roles", [])))
                except Exception:
                    pass

                out_batch.append(res_bp)
                valid_count_total += 1
                _flush_full_bundles(force_tail=False)

            _save_state(idx, valid_count_total)
            _save_state(idx + 1, 0)

            try: _col_cache.clear()
            except Exception: pass
            _gc.collect()
            _print("[Stage1] scrub: post Stage-1 roleset")

            snapshots.append({"eval_id": len(snapshots)+1, "rank": r,
                              "roles": "|".join(map(str, roleset)), "nroles": r,
                              "BIC_proxy": _np.nan, "accepted": 1, "reason": "counts/topk",
                              "parent_BIC": None, "delta_BIC": None, "collinearity_rho": None,
                              "gate_used": 0.0, "d0_star": d0_anchor,
                              "combo_multiplier": int(valid_count_total)})
            candidates.append({"mode":"ROLE_BLUEPRINT","roles":list(roleset),"d0_star":float(d0_anchor),
                               "proxy_sel": [], "BIC_proxy": _np.nan,
                               "combo_multiplier": int(valid_count_total)})

        _flush_full_bundles(force_tail=True)

    except Exception as _e:
        _print(f"[Stage1] ERROR at roleset index {idx} → {roleset}: {_e}")
        return []

    globals()["LAST_STAGE1_CANDIDATES"] = candidates
    try:
        _pd.DataFrame(snapshots).to_csv(out_snap_csv, index=False)
        rows = []
        for bp in candidates:
            roles = list(bp.get("roles", []))
            rows.append({"rank": len(roles), "nroles": len(roles),
                         "roles": "|".join(map(str, roles)),
                         "d0_star": float(bp.get("d0_star", _np.nan)),
                         "proxy_sel_npeaks": 0,
                         "BIC_proxy": float(bp.get("BIC_proxy", _np.nan)),
                         "combo_multiplier": int(bp.get("combo_multiplier", 0))})
        _pd.DataFrame(rows).sort_values(["rank","roles"]).to_csv(out_cands_csv, index=False)
        _print(f"[Stage1] wrote snapshots to '{out_snap_csv}' and roleset list to '{out_cands_csv}'")
        _print(f"[Stage1] embedded snapshots + roleset list into single SQLITE container")
    except Exception as e:
        _print(f"[Stage1] CSV write failed: {e}")

    _print(f"[Stage-1] COMPLETE: sent={global_sent} blueprints in {bundle_idx} bundles (bundle_size={bundle_size})")
    return candidates

def refine_combo_hardcore(
    x: np.ndarray,
    y_corr_wo_al: np.ndarray,
    base_info: list,
    d0_init: float,
):
    """
    Stage-1 heavy refine (balanced, Al2O3-frozen, deconvolution-robust):

    PHASE 0 (Al2O3 first & frozen):
      - Detect Al2O3 lines from base_info, pre-refine ONLY Al2O3 with (d0 + ms + log s) + NNLS amps
      - Build y_al and subtract: y_work = y_corr_wo_al - y_al
      - Build an Al mask; all later solves are blind to those points
      - Freeze d0 for remaining peaks to d0_fix = d0_al (or d0_init if no Al2O3)

    PHASE 1 (Non-Al2O3, fixed-d0):
      - Variables: per-peak micro_shift + log width scale (NO global d0 here)
      - Inside objective: augmented NNLS with tiny ridge + light decorrelation
      - Robust residuals preserved; anchor magnet preserved (but Al region masked)
      - 3-pass continuation (strong → medium → light)
      - A few mini multistarts around the current best
      - 41° barrier enforced

    Returns (d0_star, comps, yfit_corr, bic_fin) where d0_star == d0_al (frozen) or d0_init if no Al2O3.
    """
    import numpy as _np
    from scipy.optimize import minimize, nnls
    from functools import lru_cache

    if not base_info:
        return float(d0_init), [], _np.zeros_like(y_corr_wo_al), float("inf")

    # ------------- globals / knobs -------------
    LOG10 = bool(globals().get("LOG10_FIT", False))
    eps_log = _log_eps_from_y(y_corr_wo_al) if LOG10 else None
    match_tol = float(globals().get("OBS_MATCH_TOL", 0.07))
    split_fixed = float(globals().get("AL2O3_SPLIT_CENTER", None) or globals().get("SPLIT_TTH", 41.5))
    SIG_B = tuple(globals().get("SIGMA_BOUNDS", (1e-4, 0.8)))
    GAM_B = tuple(globals().get("GAMMA_BOUNDS", (1e-4, 0.8)))
    S_B   = tuple(globals().get("SCALE_BOUNDS", (0.02, 20.0)))
    S_B = (float(max(S_B[0], 1e-6)), float(max(S_B[1], max(S_B[0]*(1+1e-12), 1e-6))))
    MS_B = tuple(globals().get("PRETUNE_BOUNDS_MS", (-0.10, 0.10)))
    MAX_ITERS = int(globals().get("MAX_NFEV_REFINE", 3500))  # give each pass a fair budget but keep it bounded
    ITERS1 = max(300, min(1200, MAX_ITERS // 3))
    ITERS2 = max(200, min(1000, MAX_ITERS // 4))
    ITERS3 = max(150, min(800, MAX_ITERS // 5))
    FTOL = float(globals().get("FTOL", 1e-9))
    GTOL = float(globals().get("GTOL", 1e-6))
    ROBUST = bool(globals().get("ROBUST_LOSS", True))
    delta_r = _robust_delta_from_y(y_corr_wo_al) if ROBUST else 0.0
    anchors = _obs_anchors_for(x, y_corr_wo_al)
    wmag = _magnet_weight(y_corr_wo_al, match_tol)
    MIN_GLOBAL_FRAC = 0.005  # tiny-component pruning (global explained power)

    # ------------- helpers -------------
    def _safe_x0_and_bounds(p0, bnds, eps=1e-9):
        """Clamp x0 strictly inside valid bounds and normalize bounds."""
        q = _np.asarray(p0, float).copy()
        bb = []
        for i, (l, h) in enumerate(bnds):
            l = -_np.inf if (l is None or not _np.isfinite(l)) else float(l)
            h = _np.inf if (h is None or not _np.isfinite(h)) else float(h)
            if h < l: l, h = h, l
            if h == l: h = l + 1e-12
            bb.append((l, h))
            # ensure strictly inside to keep approx_derivative happy
            if q[i] <= l: q[i] = l + eps
            if q[i] >= h: q[i] = h - eps
        return q, bb

    def _rss_like(y_true, yfit):
        if LOG10:
            y_t, yf_t = transform_for_loss(y_true, yfit, eps_log)
            r = yf_t - y_t
            return float(_np.dot(r, r))
        if ROBUST:
            r = yfit - y_true
            return _pseudo_huber_sum(r, delta_r)
        r = yfit - y_true
        return float(_np.dot(r, r))

    def _corr(u, v):
        u = _np.asarray(u, float); v = _np.asarray(v, float)
        u = u - float(u.mean()); v = v - float(v.mean())
        du = float(_np.sqrt(_np.dot(u, u))) or 1e-12
        dv = float(_np.sqrt(_np.dot(v, v))) or 1e-12
        return float(_np.dot(u, v) / (du * dv))

    @lru_cache(maxsize=4096)
    def _w_at(c_rounded: float):
        return widths_at_tth(c_rounded)

    def _w_base(c_abs: float):
        return _w_at(round(float(c_abs), 4))

    # local windowing (like simpleton refine)
    k_win = float(globals().get("SIMPLETON_BIC_FWHM_MULT", 3.0))
    min_half = float(globals().get("SIMPLETON_BIC_MIN_WIN", 0.20))
    min_pts = int(globals().get("SIMPLETON_MIN_WINDOW_PTS", 12))
    huber_k = float(globals().get("SIMPLETON_HUBER_K", 1.5))
    taper_alpha = float(globals().get("SIMPLETON_TAPER_ALPHA", 1.6))
    MAX_HALF_WIN = float(globals().get("SIMPLETON_MAX_HALF_WIN", 0.6))

    def _mask_for_center(c_abs, sg, gm):
        fwhm = tch_fwhm(float(sg), float(gm))
        half = max(k_win * fwhm, min_half)
        half = min(half, MAX_HALF_WIN)
        mask = (_np.abs(x - c_abs) <= half)
        if int(mask.sum()) < min_pts:
            half = min(MAX_HALF_WIN, half * 1.35)
            mask = (_np.abs(x - c_abs) <= half)
        return mask, half, fwhm

    def _build_cols(d0_now, comps, ms_vec=None, ls_vec=None, mask_phase=None):
        cols, centers, widths = [], [], []
        for i, cp in enumerate(comps):
            ph = str(cp.get("phase", "")).lower()
            if (mask_phase is not None) and (ph != mask_phase):
                continue
            ms = float(cp.get("micro_shift", 0.0)) if ms_vec is None else float(ms_vec[i])
            s  = 1.0 if ls_vec is None else float(_np.exp(ls_vec[i]))
            c = float(cp["base_center"]) + float(d0_now) + ms
            if not allowed_by_separator(ph, c):
                return None, None, None
            sg0, gm0 = _w_base(c)
            sg = float(_np.clip(s * sg0, SIG_B[0], SIG_B[1]))
            gm = float(_np.clip(s * gm0, GAM_B[0], GAM_B[1]))
            cols.append(float(cp.get("rel", 1.0)) * peak_profile(x - c, sg, gm))
            centers.append(c)
            widths.append((sg, gm))
        return cols, _np.asarray(centers, float), widths

    def _aug_nnls(y_true, cols, lam_ridge=0.0, ridge_w=None, lam_overlap=0.0, w_row=None, iters=2):
        """Augmented NNLS with row weights + tiny ridge + overlap discourager."""
        if not cols:
            return _np.zeros(0, float), _np.zeros_like(y_true), 0.0, None
        M = _np.vstack(cols).T.astype(float, copy=False)  # [N x k]
        y0 = _np.asarray(y_true, float)
        if w_row is not None:
            rw = _np.sqrt(_np.asarray(w_row, float))
            M = (M.T * rw).T
            y0 = rw * y0

        k = M.shape[1]
        # correlation matrix for overlap term
        R = _np.zeros((k, k), float)
        for i in range(k):
            vi = M[:, i]
            for j in range(i+1, k):
                R[i, j] = R[j, i] = abs(_corr(vi, M[:, j]))

        a = nnls(M, y0)[0]
        for _ in range(max(1, int(iters))):
            rwv = _np.ones(k, float)
            if ridge_w is not None:
                rwv *= _np.asarray(ridge_w, float)
            if lam_overlap > 0.0 and a.size == k:
                rwv = rwv + lam_overlap * _np.maximum(0.0, R @ a)
            if lam_ridge > 0.0:
                D = _np.sqrt(_np.clip(lam_ridge * rwv, 0.0, 1e12))
                A_aug = _np.vstack([M, _np.diag(D)])
                b_aug = _np.concatenate([y0, _np.zeros(k, float)])
                a = nnls(A_aug, b_aug)[0]
            else:
                a = nnls(M, y0)[0]
        yfit = (M @ a)
        overlap_val = 0.0
        if lam_overlap > 0.0 and a.size == k:
            overlap_val = lam_overlap * float(_np.sum(_np.triu(R * (a[:, None] @ a[None, :]), 1)))
        return a, yfit, overlap_val, R

    def _nearest_anchor(c: float):
        if anchors.size == 0:
            return float(c)
        j = int(_np.argmin(_np.abs(anchors - c)))
        return float(anchors[j])

    # ------------- split input into Al vs non-Al and sanitize ms -------------
    al_sel, non_al_sel = [], []
    for p in base_info:
        ph = str(p.get("phase", "")).lower()
        ms = float(p.get("micro_shift", 0.0))
        ms = float(_np.clip(ms, MS_B[0], MS_B[1]))  # clamp incoming micro-shift to bounds
        rec = {
            "phase": ph,
            "hkl": p.get("hkl", ""),
            "base_center": float(p["base_center"]),
            "micro_shift": ms,
            "rel": float(p.get("rel", 1.0)),
            "sigma": float(p.get("sigma", _w_base(float(p["base_center"]) + d0_init)[0])),
            "gamma": float(p.get("gamma", _w_base(float(p["base_center"]) + d0_init)[1])),
            "coef": float(p.get("coef", 0.0)),
        }
        if ph == "al2o3":
            al_sel.append(rec)
        else:
            non_al_sel.append(rec)

    # ---- ENFORCE: exactly one Al2O3 peak ----
    if len(al_sel) > 1:
        keep = max(al_sel, key=lambda r: abs(float(r.get("coef", 0.0))))
        al_sel = [keep]

    # ------------- PHASE 0: refine Al2O3 (d0 + per-line ms, log s) -------------
    def _refine_al2o3(d0_seed):
        if not al_sel:
            return float(d0_seed), _np.zeros_like(y_corr_wo_al), _np.zeros_like(y_corr_wo_al, dtype=bool)

        m = len(al_sel)
        # prefit ms to get decent local shapes
        ms0 = _np.zeros(m, float)
        ls0 = _np.zeros(m, float)

        # tiny seeding around each Al line
        ms_grid_al = list(globals().get("AL_MS_GRID", [-0.02,-0.01,0.0,0.01,0.02]))
        if 0.0 not in ms_grid_al:
            ms_grid_al.append(0.0)

        for i, cp in enumerate(al_sel):
            base = float(cp["base_center"])
            best = None
            for ms_try in ms_grid_al:
                c_abs = base + d0_seed + (float(cp.get("micro_shift",0.0)) + float(ms_try))
                if not allowed_by_separator("al2o3", c_abs) or c_abs >= split_fixed - 1e-12:
                    continue
                sg0, gm0 = _w_base(c_abs)
                for s_try in (0.85, 1.00, 1.25):
                    sg = float(_np.clip(s_try * sg0, SIG_B[0], SIG_B[1]))
                    gm = float(_np.clip(s_try * gm0, GAM_B[0], GAM_B[1]))
                    col = float(cp.get("rel",1.0)) * peak_profile(x - c_abs, sg, gm)

                    mask, half, fwhm = _mask_for_center(c_abs, sg, gm)
                    if int(mask.sum()) < max(3, min_pts // 2):
                        continue

                    # simple NNLS amp on window with robust+taper weights
                    yw = y_corr_wo_al[mask].astype(float, copy=False)
                    xw = x[mask].astype(float, copy=False)
                    v = yw
                    med = float(_np.median(v))
                    mad = float(_np.median(_np.abs(v - med))) * 1.4826
                    if mad <= 0:
                        q1, q3 = _np.percentile(v, [25, 75])
                        mad = float(q3 - q1) / 1.349 if q3 > q1 else 1.0
                    z = (v - med) / max(mad, 1e-6)
                    az = _np.abs(z)
                    w_h = _np.ones_like(az)
                    bad = az > huber_k
                    w_h[bad] = huber_k / (az[bad] + 1e-12)
                    tau = max(min(taper_alpha * fwhm, 0.6 * half), 1e-6)
                    dx = _np.abs(xw - c_abs)
                    w_t = 1.0 / (1.0 + (dx / tau)**2)
                    w = (w_h * w_t) / (float(_np.mean(w_h * w_t)) or 1.0)
                    rw = _np.sqrt(w)
                    cw = col[mask]
                    a = max(0.0, float(_np.dot(rw*(yw-med), rw*cw) / (float(_np.dot(rw*cw, rw*cw)) or 1e-12)))
                    rss = float(_np.dot((a*cw - (yw-med)), (a*cw - (yw-med))))
                    cand = (rss, ms_try, sg, gm)
                    if (best is None) or (rss < best[0]):
                        best = cand
            if best is None:
                sg0, gm0 = _w_base(base + d0_seed + float(cp.get("micro_shift",0.0)))
                al_sel[i]["sigma"] = float(_np.clip(sg0, SIG_B[0], SIG_B[1]))
                al_sel[i]["gamma"] = float(_np.clip(gm0, GAM_B[0], GAM_B[1]))
                ms0[i] = float(_np.clip(cp.get("micro_shift",0.0), MS_B[0], MS_B[1]))
            else:
                _, ms_try, sg, gm = best
                al_sel[i]["sigma"] = float(sg)
                al_sel[i]["gamma"] = float(gm)
                ms0[i] = float(_np.clip(float(cp.get("micro_shift",0.0)) + ms_try, MS_B[0], MS_B[1]))
        ls0 = _np.zeros(m, float)  # start with s=1.0

        def _al_cols(d0_now, ms, ls):
            return _build_cols(d0_now, al_sel, ms_vec=ms, ls_vec=ls, mask_phase="al2o3")

        # objective: Al-only fit with row weights around Al peaks (union of windows)
        def _objective(p):
            d0_now = float(p[0])
            ms = _np.asarray(p[1:1+m], float)
            ls = _np.asarray(p[1+m:1+2*m], float)
            built = _al_cols(d0_now, ms, ls)
            if built[0] is None:
                return 1e30
            cols, centers, _ = built
            w_row = _np.zeros_like(y_corr_wo_al, float)
            for ci, cp in zip(centers, al_sel):
                _, half, _ = _mask_for_center(ci, float(cp["sigma"]), float(cp["gamma"]))
                w_row = _np.maximum(w_row, (_np.abs(x - ci) <= (half + 0.02)).astype(float))
            a, yfit, _, _ = _aug_nnls(y_corr_wo_al, cols, lam_ridge=1e-4, ridge_w=None, lam_overlap=0.0, w_row=w_row, iters=2)
            return _rss_like(y_corr_wo_al, yfit)

        # seeds for d0
        seeds = []
        d0_lo, d0_hi = d0_seed - 0.20, d0_seed + 0.20
        for d0s in (-0.03, -0.015, 0.0, 0.015, 0.03):
            p0 = _np.concatenate([[float(_np.clip(d0_seed + d0s, d0_lo, d0_hi))], ms0.copy(), ls0.copy()])
            seeds.append(p0)

        bnds = [(d0_lo, d0_hi)] + [MS_B]*m + [(_np.log(S_B[0]), _np.log(S_B[1]))]*m
        best = None
        OPTS = dict(maxiter=ITERS1, ftol=FTOL, gtol=GTOL)
        for p0 in seeds:
            p0, bndN = _safe_x0_and_bounds(p0, bnds)
            res = minimize(_objective, x0=_np.asarray(p0, float), method="L-BFGS-B", bounds=bndN, options=OPTS)
            val = float(res.fun)
            if (best is None) or (val < best[0]):
                best = (val, res.x)

        pstar = _np.asarray(best[1], float)
        d0_star = float(pstar[0]); ms_star = pstar[1:1+m]; ls_star = pstar[1+m:1+2*m]
        cols, centers, widths = _al_cols(d0_star, ms_star, ls_star)
        a, y_al, _, _ = _aug_nnls(y_corr_wo_al, cols, lam_ridge=1e-4, ridge_w=None, lam_overlap=0.0, w_row=None, iters=2)

        # build Al "mask" (downweight region in phase-1)
        al_mask = _np.zeros_like(y_corr_wo_al, dtype=bool)
        for ci, (sg, gm) in zip(centers, widths):
            mask, half, _ = _mask_for_center(ci, sg, gm)
            al_mask |= mask

        # stamp solved al into comps (not returned, but kept for bookkeeping if needed)
        for i, cp in enumerate(al_sel):
            cp["micro_shift"] = float(ms_star[i])
            sg0, gm0 = _w_base(centers[i])
            s = float(_np.exp(ls_star[i]))
            cp["sigma"] = float(_np.clip(s*sg0, SIG_B[0], SIG_B[1]))
            cp["gamma"] = float(_np.clip(s*gm0, GAM_B[0], GAM_B[1]))
            cp["coef"] = float(a[i] if i < a.size else 0.0)

        return d0_star, y_al, al_mask

    d0_al, y_al, al_mask = _refine_al2o3(d0_init)
    if not _np.isfinite(d0_al):
        d0_al = float(d0_init)
    y_work = y_corr_wo_al - y_al
    d0_fix = float(d0_al if len(al_sel) else d0_init)

    # ------------- PHASE 1: refine non-Al at frozen d0 -------------
    if not non_al_sel:
        # no VOx to refine; return Al-only result
        cols_fin = _np.zeros((len(y_corr_wo_al), 0), float)
        yfit_corr = _np.zeros_like(y_corr_wo_al)
        g = goodness(y_corr_wo_al, yfit_corr, n_params=1)
        return float(d0_fix), [], yfit_corr, float(g["BIC"])

    m = len(non_al_sel)
    # pre-seed non-Al (ms ~ grid, s ~ 1.0)
    ms0 = _np.array([_np.clip(float(p.get("micro_shift",0.0)), MS_B[0], MS_B[1]) for p in non_al_sel], float)
    ls0 = _np.zeros(m, float)

    # weights: zero in Al regions, one elsewhere (smoothen a bit)
    w_row0 = _np.ones_like(y_work, float)
    if _np.any(al_mask):
        w_row0[al_mask] = 0.0

    def _nonal_cols(d0_now, ms, ls):
        return _build_cols(d0_now, non_al_sel, ms_vec=ms, ls_vec=ls, mask_phase=None)

    # magnet penalty to nearest observed anchors (keeps peaks near anchors)
    def _magnet_penalty(centers):
        if anchors.size == 0:
            return 0.0
        pen = 0.0
        for c in centers:
            a = _nearest_anchor(c)
            pen += (c - a)**2
        return wmag * float(pen)

    # objective with augmented NNLS and decorrelation term
    def _objective_non_al(p, lam_ridge, lam_overlap, w_row):
        ms = _np.asarray(p[:m], float)
        ls = _np.asarray(p[m:], float)
        built = _nonal_cols(d0_fix, ms, ls)
        if built[0] is None:
            return 1e30
        cols, centers, _ = built
        # tiny ridge + decorrelation + row weights
        a, yfit, overlap_val, _ = _aug_nnls(y_work, cols, lam_ridge=lam_ridge, ridge_w=None, lam_overlap=lam_overlap, w_row=w_row, iters=2)
        # robust/log residual
        rss = _rss_like(y_work, yfit)
        # magnet term
        mag = _magnet_penalty(centers)
        return rss + mag + overlap_val

    # bounds for p = [ms_1..ms_m, ls_1..ls_m]
    bnds_nonal = [MS_B]*m + [(_np.log(S_B[0]), _np.log(S_B[1]))]*m

    # 3-pass continuation (strong → medium → light)
    passes = [
        {"lam_ridge": 1e-3, "lam_overlap": 1e-3, "iters": ITERS1, "w_row": w_row0},
        {"lam_ridge": 6e-4, "lam_overlap": 6e-4, "iters": ITERS2, "w_row": w_row0},
        {"lam_ridge": 2e-4, "lam_overlap": 2e-4, "iters": ITERS3, "w_row": w_row0},
    ]

    # a couple of mini multistarts around ms0/ls0
    seeds = []
    seeds.append(_np.concatenate([ms0.copy(), ls0.copy()]))
    jitter = [0.0, 0.004, -0.004]
    for j in jitter:
        seeds.append(_np.concatenate([_np.clip(ms0 + j, MS_B[0], MS_B[1]), _np.clip(ls0 + j, _np.log(S_B[0]), _np.log(S_B[1]))]))

    best = None
    for p0 in seeds:
        p, bndN = _safe_x0_and_bounds(p0, bnds_nonal)
        cur = p
        for step in passes:
            lam_r = step["lam_ridge"]; lam_o = step["lam_overlap"]; iters = step["iters"]; w_row = step["w_row"]
            def fun(q):
                return _objective_non_al(q, lam_r, lam_o, w_row)
            res = minimize(fun, x0=_np.asarray(cur, float), method="L-BFGS-B", bounds=bndN,
                           options={"maxiter": iters, "ftol": FTOL, "gtol": GTOL})
            cur = _np.asarray(res.x, float)
        val = float(_objective_non_al(cur, passes[-1]["lam_ridge"], passes[-1]["lam_overlap"], passes[-1]["w_row"]))
        if (best is None) or (val < best[0]):
            best = (val, cur)

    pstar = _np.asarray(best[1], float)
    ms_star = pstar[:m]; ls_star = pstar[m:]
    cols_fin, centers_fin, widths_fin = _nonal_cols(d0_fix, ms_star, ls_star)
    a_fin, yfit_work, _, _ = _aug_nnls(y_work, cols_fin, lam_ridge=1e-4, ridge_w=None, lam_overlap=0.0, w_row=w_row0, iters=2)

    # prune globally tiny components (explained power threshold)
    keep = _np.ones(m, dtype=bool)
    if m > 0:
        M = _np.vstack(cols_fin).T
        yhat = M @ a_fin
        tot = float(_np.dot(y_work, y_work)) or 1.0
        # contribution of each column (orthogonalized via leave-one-out NNLS approx)
        # simpler proxy: a_i * ||c_i|| / ||y_work||
        norms = _np.array([float(_np.sqrt(_np.dot(c, c))) for c in cols_fin], float)
        contrib = a_fin * norms / max(_np.sqrt(tot), 1e-12)
        keep = contrib >= MIN_GLOBAL_FRAC

    # rebuild with survivors
    comps = []
    cols_surv = []
    for i, ok in enumerate(keep):
        if not ok:
            continue
        c = float(non_al_sel[i]["base_center"]) + d0_fix + float(ms_star[i])
        sg0, gm0 = _w_base(c)
        s = float(_np.exp(ls_star[i]))
        sg = float(_np.clip(s*sg0, SIG_B[0], SIG_B[1]))
        gm = float(_np.clip(s*gm0, GAM_B[0], GAM_B[1]))
        col = float(non_al_sel[i].get("rel",1.0)) * peak_profile(x - c, sg, gm)
        cols_surv.append(col)
        comps.append({
            "phase": str(non_al_sel[i]["phase"]).lower(),
            "hkl": non_al_sel[i].get("hkl",""),
            "base_center": float(non_al_sel[i]["base_center"]),
            "micro_shift": float(ms_star[i]),
            "rel": float(non_al_sel[i].get("rel",1.0)),
            "sigma": float(sg),
            "gamma": float(gm),
            "coef": 0.0,
        })

    if cols_surv:
        a_surv, yfit_work = _aug_nnls(y_work, cols_surv, lam_ridge=1e-4, ridge_w=None, lam_overlap=0.0, w_row=w_row0, iters=2)[:2]
        for pk, ai in zip(comps, a_surv):
            pk["coef"] = float(ai)

    # add back the Al contribution we subtracted earlier
    yfit_corr = yfit_work
    if _np.any(y_al):
        yfit_corr = yfit_work + y_al

    # final BIC (count parameters = d0 (1 if Al present) + len(cols_surv))
    k_extra = 1 if len(al_sel) else 1  # we still count a global d0 in the linear proxy
    g = goodness(y_corr_wo_al, yfit_corr, n_params=int(k_extra + len(cols_surv)))
    return float(d0_fix), comps, yfit_corr, float(g["BIC"])

def stage1_tile_competition(
    x, y_corr_wo_al, tiles=None, d0_anchor_override=None, **kwargs,
):
    """
    Backward-compatible: route to unified heavy-refine explorer so both codepaths behave identically.
    'tiles' are ignored; role reps come from LAST_ROLE_EXPORT (created by stage1_roles_explore).
    """
    roles_bundle = globals().get("LAST_ROLE_EXPORT", None)
    # If a d0 override is passed, transiently swap into the bundle copy
    if roles_bundle and (d0_anchor_override is not None):
        roles_bundle = dict(roles_bundle)
        roles_bundle["d0_anchor"] = float(d0_anchor_override)
    return solbi_roletiles_explore(x, y_corr_wo_al, roles_bundle=roles_bundle)

def build_singleton_templates(lines: pd.DataFrame, x: np.ndarray, y_corr: np.ndarray,
                              sig_round: float = TEMPLATE_SIG_ROUND) -> List[dict]:
    """
    Make a 1-peak template for every CIF line that passes the window/split.
    FIX: signature now includes (phase, hkl_clean, rounded 2θ) so we do NOT collapse different phases/hkls that land at the same 2θ.
    Each template has:
      - id, phase
      - pred_tth: [two_theta]
      - pred_rel: [relative_intensity]
      - pred_hkl: [hkl_string]
      - r: template weight (keep at 1.0 unless you purposefully bias)
    """
    if lines.empty:
        return []
    out: List[dict] = []
    seen = set()
    per_phase_cap = globals().get("SINGLETON_PER_PHASE_CAP", None)
    per_phase_count: Dict[str, int] = {}

    for _, r in lines.iterrows():
        try:
            ph = str(r["phase"]).lower()
            tth = float(r["two_theta"])
            rel = float(r["rel"])
            hkl_raw = str(r.get("hkl", ""))

            # Hard 41° guard for non-Al2O3
            if not allowed_by_separator(ph, tth):
                continue

            # Optional per-phase cap
            if per_phase_cap is not None:
                c = per_phase_count.get(ph, 0)
                if c >= int(per_phase_cap):
                    continue

            # Clean hkl for stable identity
            hkl_clean = (hkl_raw.replace("(", "")
                                 .replace(")", "")
                                 .replace(",", " ")
                                 .strip()
                                 .lower())
            t_round = _round_to_step(tth, sig_round)

            # >>> FIXED signature: keep phase + hkl + rounded 2θ
            sig = (ph, hkl_clean, t_round)
            if sig in seen:
                continue
            seen.add(sig)

            tpl_id = f"sing_{ph}_{hkl_clean}_t{t_round:.4f}"
            out.append({
                "id": tpl_id,
                "phase": ph,
                "pred_tth": [tth],
                "pred_rel": [rel],
                "pred_hkl": [hkl_raw],
                "r": 1.0,
            })
            per_phase_count[ph] = per_phase_count.get(ph, 0) + 1
        except Exception:
            # Defensive skip if any malformed line slips through
            continue
    return out

def _tile_groups(sel):
    """Group selected peaks by their template id (tpl_id)."""
    out = {}
    for pk in sel:
        tid = pk.get("tpl_id", f"noid:{_ph(pk)}:{_tth(pk):.5f}")
        out.setdefault(tid, []).append(pk)
    return out

def _build_cols_for_tile(x, d0, tile_peaks, ms):
    cols = []
    for pk in tile_peaks:
        c = float(pk["base_center"]) + float(d0) + float(ms)
        if not allowed_by_separator(_ph(pk), c):
            continue  # skip only offending sub-peak; keep the tile
        sg, gm = widths_at_tth(c)
        cols.append(float(pk["rel"]) * peak_profile(x - c, sg, gm))
    return cols

def _nnls_fit(y, cols):
    if not cols:
        return np.array([], float), np.zeros_like(y)
    M = np.vstack(cols).T
    a, _ = nnls(M, y)
    return a, M @ a

def _combo_signature(d0: float, sel: List[dict], sig_round: float):
    return tuple(sorted(
        (
            _ph(pk),
            _round_to_step(
                float(pk["base_center"]) + float(d0) + float(pk.get("micro_shift", 0.0)),
                sig_round
            ),
            pk.get("tpl_id", "")
        ) for pk in sel
    ))

def _corr(u: np.ndarray, v: np.ndarray) -> float:
    uu = u - np.mean(u); vv = v - np.mean(v)
    nu = float(np.linalg.norm(uu)) or 1.0
    nv = float(np.linalg.norm(vv)) or 1.0
    return float(np.dot(uu, vv) / (nu * nv))

# =================== Columns & linear solves ===================
def build_peak_column(x,center,rel,d0=0.0,micro_shift=0.0):
    loc=center+d0+micro_shift
    sg,gm=widths_at_tth(loc)
    return rel*peak_profile(x-loc,sg,gm)

def solve_nnls_cols(y_corr, cols):
    if len(cols)==0:
        return np.array([],float), np.zeros_like(y_corr)
    M=np.vstack(cols).T
    a,_=nnls(M,y_corr)
    return a, M@a

# =================== Priority scoring helpers =================
def _ph(pk): return str(pk.get("phase","")).lower()
def _tth(pk): return float(pk["base_center"]) if "base_center" in pk else float(pk.get("two_theta", np.nan))

def _counts(sel):
    c={}
    for pk in sel:
        ph=_ph(pk)
        if ph=="al2o3": continue
        c[ph]=c.get(ph,0)+1
    return c

def _higher_present(sel, ph):
    if ph not in PRIORITY_ORDER: return True
    idx=PRIORITY_ORDER.index(ph); higher=set(PRIORITY_ORDER[:idx])
    present={_ph(pk) for pk in sel if _ph(pk)!="al2o3"}
    return len(present & higher)>0

def priority_score(sel):
    c=_counts(sel); s=0.0
    for ph,n in c.items():
        s += PHASE_START.get(ph,0.0)
        s += PHASE_PERPEAK.get(ph,0.0)*n
        if n>0 and not _higher_present(sel,ph):
            s += MISSING_HIGHER.get(ph,0.0)
        s += DR_ALPHA.get(ph,1.0)*max(0,n-1)*max(0,n-1)
    return float(s)

def coherence_score(sel):
    return len(set([_ph(pk) for pk in sel if _ph(pk)!="al2o3"]))

def prefit_single_peak(x, y_corr, yfit_now, base, rel, d0):
    """
    Quick local fit for ONE candidate on the current model:
      params: micro_shift (ms), log(width_scale)
      amplitude 'a' solved by projection on the residual each trial.
    Returns: column_at_opt, ms_opt, scale_opt, a_opt
    """
    # ---- safe bounds (prefer PRETUNE_*, else fall back to SCALE_BOUNDS, else defaults) ----
    ms_lo, ms_hi = globals().get("PRETUNE_BOUNDS_MS", (-0.05, 0.05))
    scale_lo, scale_hi = globals().get("PRETUNE_BOUNDS_S", globals().get("SCALE_BOUNDS", (0.02, 20.0)))
    max_nfev = int(globals().get("PRETUNE_MAX_NFEV", 300))

    def one_col(ms, log_s):
        c = base + d0 + ms
        sg0, gm0 = widths_at_tth(c)
        s = float(np.exp(log_s))
        sg = float(np.clip(s * sg0, 1e-6, SIGMA_BOUNDS[1]))
        gm = float(np.clip(s * gm0, 1e-6, GAMMA_BOUNDS[1]))
        return rel * peak_profile(x - c, sg, gm), c

    resid_now = y_corr - yfit_now
    eps = _log_eps_from_y(y_corr) if LOG10_FIT else None

    def resid_fun(p):
        ms, log_s = float(p[0]), float(p[1])
        col, _ = one_col(ms, log_s)
        denom = float(np.dot(col, col)) or 1e-12
        a = max(0.0, float(np.dot(col, resid_now) / denom))
        yfit_try = yfit_now + a * col
        if LOG10_FIT:
            y_t, yf_t = transform_for_loss(y_corr, yfit_try, eps)
            return yf_t - y_t
        else:
            return yfit_try - y_corr

    lb = np.array([ms_lo, np.log(scale_lo)], float)
    ub = np.array([ms_hi, np.log(scale_hi)], float)
    res = least_squares(resid_fun, x0=np.array([0.0, 0.0], float), bounds=(lb, ub),
                        method="trf", max_nfev=max_nfev)
    ms_opt, log_s_opt = float(res.x[0]), float(res.x[1])
    col_opt, _ = one_col(ms_opt, log_s_opt)
    denom = float(np.dot(col_opt, col_opt)) or 1e-12
    a_opt = max(0.0, float(np.dot(col_opt, resid_now) / denom))
    return col_opt, ms_opt, float(np.exp(log_s_opt)), a_opt

# ============== Final refine: widths + 41° barrier + (new) phase-scale =======
def refine_with_widths(x, y_corr, sel, d0_init=INIT_D0, penalty_weight: float = 0.0):
    """
    Refine d0, micro-shifts, amplitudes, and widths.

    HARD GUARD: VOx peaks must remain strictly left of the Al2O3 split reference,
                even when penalty_weight == 0 (Stage 1).
    SOFT BARRIER: Additional penalty when penalties are enabled.
    """
    if not sel:
        return 0.0, [], np.zeros_like(y_corr), None, {}

    k = len(sel)
    eps = _log_eps_from_y(y_corr) if LOG10_FIT else None

    # Fixed split reference: once anchored, never moves
    split_fixed = float(AL2O3_SPLIT_CENTER) if (AL2O3_SPLIT_CENTER is not None) else float(SPLIT_TTH)

    # -------- Global/micro-shift bounds --------
    mss0 = [float(pk.get("micro_shift", 0.0)) for pk in sel]
    ms_bounds = []
    d0_lo = d0_init - 2.0
    d0_hi = d0_init + 2.0
    # use global micro-shift bounds everywhere (±0.25° from PRETUNE_BOUNDS_MS)
    ms_lo, ms_hi = globals().get("PRETUNE_BOUNDS_MS", (-0.25, 0.25))
    for pk in sel:
        if _ph(pk) == "al2o3":
            # Never let Al2O3 carry any micro-shift; keep d0 free for VOx.
            ms_bounds.append((0.0, 0.0))
        else:
            ms_bounds.append((ms_lo, ms_hi))

    # -------- Amplitude parameterization --------
    phase_list = sorted(set([_ph(pk) for pk in sel]))
    phase_index = {ph: i for i, ph in enumerate(phase_list)}
    if PHASE_SCALE_MODE:
        a0_phase = [0.0 for _ in phase_list]
        a0_dev = [0.0 for _ in sel]
    else:
        a0_peak = [np.log(max(pk.get("coef", 1.0), 1e-6)) for pk in sel]

    # -------- Width parameterization --------
    if FREE_WIDTH_MODE == "scale":  # one log-scale per peak (0 → instrument widths)
        w0 = [0.0 for _ in sel]
        lb = [d0_lo] + [lo for lo, hi in ms_bounds]
        ub = [d0_hi] + [hi for lo, hi in ms_bounds]
        if PHASE_SCALE_MODE:
            lb += [-30.0] * len(phase_list) + [PHASE_DEV_BOUNDS[0]] * k
            ub += [30.0]  * len(phase_list) + [PHASE_DEV_BOUNDS[1]] * k
        else:
            lb += [-30.0] * k
            ub += [30.0]  * k
        s_lo, s_hi = globals().get("SCALE_BOUNDS", (0.02, 20.0))
        lb += [np.log(s_lo)] * k
        ub += [np.log(s_hi)] * k
    else:  # independent log(sigma), log(gamma) per peak (seeded from instrument widths at initial centers)
        sig0, gam0 = [], []
        for i, pk in enumerate(sel):
            c0 = float(pk["base_center"]) + float(d0_init) + float(mss0[i])
            sg, gm = widths_at_tth(c0)
            sig0.append(np.log(np.clip(sg, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1])))
            gam0.append(np.log(np.clip(gm, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1])))
        w0 = sig0 + gam0
        lb = [d0_lo] + [lo for lo, hi in ms_bounds]
        ub = [d0_hi] + [hi for lo, hi in ms_bounds]
        if PHASE_SCALE_MODE:
            lb += [-30.0] * len(phase_list) + [PHASE_DEV_BOUNDS[0]] * k
            ub += [30.0]  * len(phase_list) + [PHASE_DEV_BOUNDS[1]] * k
        else:
            lb += [-30.0] * k
            ub += [30.0]  * k
        lb += [np.log(SIGMA_BOUNDS[0])] * k + [np.log(GAMMA_BOUNDS[0])] * k
        ub += [np.log(SIGMA_BOUNDS[1])] * k + [np.log(GAMMA_BOUNDS[1])] * k

    # -------- Assemble p0/index map --------
    p0 = [float(d0_init)] + [np.clip(v, lo, hi) for v, (lo, hi) in zip(mss0, ms_bounds)]
    idx = {"d0": 0, "ms": list(range(1, 1 + k))}
    if PHASE_SCALE_MODE:
        idx["a_phase"] = list(range(1 + k, 1 + k + len(phase_list)))
        idx["a_dev"]   = list(range(1 + k + len(phase_list), 1 + k + len(phase_list) + k))
        p0 += a0_phase + a0_dev
    else:
        idx["a_peak"] = list(range(1 + k, 1 + k + k))
        p0 += a0_peak
    off = len(p0)
    if FREE_WIDTH_MODE == "scale":
        idx["w_scale"] = list(range(off, off + k))
    else:
        idx["w_sig"]   = list(range(off, off + k))
        idx["w_gam"]   = list(range(off + k, off + 2 * k))
    p0 += w0

    p0 = np.array(p0, float)
    lb = np.array(lb, float)
    ub = np.array(ub, float)
    eps_box = 1e-9
    tight = (ub - lb) < (2 * eps_box)
    ub[tight] = lb[tight] + (2 * eps_box)
    p0 = np.minimum(np.maximum(p0, lb + eps_box), ub - eps_box)

    # -------- Loss with hard guard + (optional) penalties --------
    vo_phases = {"v2o3","v3o5","v4o7","v5o9","v6o11","v7o13"}
    base_barrier = 1e4

    def loss_fun(p):
        d0 = float(p[idx["d0"]])
        mss = np.asarray(p[idx["ms"]], float)

        centers, cols = [], []
        fwhm_by_phase = {ph: [] for ph in vo_phases}

        # widths + columns
        if FREE_WIDTH_MODE == "scale":
            s = np.exp(np.asarray(p[idx["w_scale"]], float))
            for i, pk in enumerate(sel):
                if _ph(pk) == "al2o3":
                    c = split_fixed  # ← FORCE Al2O3 center to the anchored split
                    ms_eff = 0.0     # keep for symmetry; not used further
                else:
                    c = float(pk["base_center"]) + d0 + mss[i]
                centers.append(c)
                sg0, gm0 = widths_at_tth(c)
                sg = np.clip(s[i] * sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1])
                gm = np.clip(s[i] * gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1])
                if _ph(pk) in fwhm_by_phase:
                    fwhm_by_phase[_ph(pk)].append(tch_fwhm(sg, gm))
                cols.append(pk["rel"] * peak_profile(x - c, sg, gm))
        else:
            sig = np.exp(np.asarray(p[idx["w_sig"]], float))
            gam = np.exp(np.asarray(p[idx["w_gam"]], float))
            for i, pk in enumerate(sel):
                if _ph(pk) == "al2o3":
                    c = split_fixed  # ← FORCE Al2O3 center
                else:
                    c = float(pk["base_center"]) + d0 + mss[i]
                centers.append(c)
                sg = np.clip(sig[i], SIGMA_BOUNDS[0], SIGMA_BOUNDS[1])
                gm = np.clip(gam[i], GAMMA_BOUNDS[0], GAMMA_BOUNDS[1])
                if _ph(pk) in fwhm_by_phase:
                    fwhm_by_phase[_ph(pk)].append(tch_fwhm(sg, gm))
                cols.append(pk["rel"] * peak_profile(x - c, sg, gm))

        # ---- HARD GUARD: keep VOx strictly left of the Al2O3 split, always ----
        split_ref = split_fixed
        for c, pk in zip(centers, sel):
            if _ph(pk) != "al2o3" and c >= split_ref - 1e-6:
                return 1.0e30

        # amplitudes → yfit (on corrected signal)
        if PHASE_SCALE_MODE:
            logA = np.zeros(k, float)
            for i, pk in enumerate(sel):
                ph = phase_index[_ph(pk)]
                logA[i] = p[idx["a_phase"][ph]] + p[idx["a_dev"][i]]
            a = np.exp(logA)
        else:
            a = np.exp(np.asarray(p[idx["a_peak"]], float))

        M = np.vstack(cols).T if cols else np.zeros((len(x), 0))
        yfit_corr = M @ a if cols else np.zeros_like(y_corr)

        # fit residual (log/linear)
        if LOG10_FIT:
            y_t, yf_t = transform_for_loss(y_corr, yfit_corr, eps)
            resid_fit = yf_t - y_t
        else:
            resid_fit = yfit_corr - y_corr
        rss = float(np.dot(resid_fit, resid_fit))

        # penalties (only when enabled)
        if penalty_weight <= 0.0:
            return rss

        penalty = 0.0
        # weak phase penalty
        phase_intensity = {}
        totA = float(np.sum(a))
        for pk, ai in zip(sel, a):
            ph = _ph(pk)
            if ph == "al2o3": continue
            phase_intensity[ph] = phase_intensity.get(ph, 0.0) + ai
        if totA > 0:
            for ph, val in phase_intensity.items():
                frac = val / totA
                if frac < WEAK_PHASE_MIN_FRAC:
                    penalty += WEAK_PHASE_LAMBDA * (WEAK_PHASE_MIN_FRAC - frac) ** 2

        # micro-shifts
        for ms in mss:
            penalty += MS_SHIFT_LAMBDA * (ms / 0.01) ** 2

        # FWHM scatter + shrink
        fwhm_ref = float(globals().get("INSTR_REF_FWHM", 0.1) or 0.1)
        for ph, vals in fwhm_by_phase.items():
            if len(vals) > 1:
                m = np.mean(vals)
                for v in vals:
                    penalty += VOX_FWHM_LAMBDA * ((v - m) / m) ** 2
            for v in vals:
                penalty += WIDTH_SHRINK_LAMBDA * (v / fwhm_ref) ** 2

        # phase count
        phases_present = len(set(_ph(pk) for pk in sel if _ph(pk) != "al2o3"))
        penalty += PHASE_COUNT_LAMBDA * ((phases_present - 1) / 5.0) ** 2

        # SOFT BARRIER: nudge VOx left of Al2O3 when penalties are ON
        for c, pk in zip(centers, sel):
            if _ph(pk) != "al2o3" and c >= split_ref:
                penalty += base_barrier * (c - split_ref) ** 2

        return rss + (0.003 * penalty)

    from scipy.optimize import minimize
    res = minimize(loss_fun, p0, bounds=list(zip(lb, ub)), method="L-BFGS-B",
                   options={"maxiter": MAX_NFEV_REFINE})
    p = res.x
    d0 = float(p[idx["d0"]])
    mss = [float(v) for v in p[idx["ms"]]]

    # reconstruct refined components
    comps, cols = [], []
    if FREE_WIDTH_MODE == "scale":
        s = np.exp(p[idx["w_scale"]])
        for i, pk in enumerate(sel):
            if _ph(pk) == "al2o3":
                c = split_fixed
                ms_use = 0.0
            else:
                c = float(pk["base_center"]) + d0 + mss[i]
                ms_use = mss[i]
            sg0, gm0 = widths_at_tth(c)
            sg = np.clip(s[i] * sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1])
            gm = np.clip(s[i] * gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1])
            fwhm_obs = tch_fwhm(sg, gm)
            fwhm_sample = (max(0.0, np.sqrt(max(fwhm_obs**2 - globals().get("INSTR_REF_FWHM", 0.0)**2, 0.0)))
                           if "INSTR_REF_FWHM" in globals() else fwhm_obs)
            col = pk["rel"] * peak_profile(x - c, sg, gm)
            cols.append(col)
            cp = dict(pk); cp.update({"micro_shift": ms_use, "sigma": sg, "gamma": gm,
                                      "FWHM_obs": fwhm_obs, "FWHM_sample": fwhm_sample})
            comps.append(cp)
    else:
        sig = np.exp(p[idx["w_sig"]]); gam = np.exp(p[idx["w_gam"]])
        for i, pk in enumerate(sel):
            if _ph(pk) == "al2o3":
                c = split_fixed
                ms_use = 0.0
            else:
                c = float(pk["base_center"]) + d0 + mss[i]
                ms_use = mss[i]
            sg, gm = float(sig[i]), float(gam[i])
            fwhm_obs = tch_fwhm(sg, gm)
            fwhm_sample = (max(0.0, np.sqrt(max(fwhm_obs**2 - globals().get("INSTR_REF_FWHM", 0.0)**2, 0.0)))
                           if "INSTR_REF_FWHM" in globals() else fwhm_obs)
            col = pk["rel"] * peak_profile(x - c, sg, gm)
            cols.append(col)
            cp = dict(pk); cp.update({"micro_shift": ms_use, "sigma": sg, "gamma": gm,
                                      "FWHM_obs": fwhm_obs, "FWHM_sample": fwhm_sample})
            comps.append(cp)

    if PHASE_SCALE_MODE:
        logA = np.zeros(k, float)
        for i, pk in enumerate(sel):
            ph = phase_index[_ph(pk)]
            logA[i] = p[idx["a_phase"][ph]] + p[idx["a_dev"][i]]
        a = np.exp(logA)
    else:
        a = np.exp(p[idx["a_peak"]])
    for i in range(k):
        comps[i]["coef"] = float(a[i])

    M = np.vstack(cols).T if cols else np.zeros((len(x), 0))
    yfit_corr = M @ a if cols else np.zeros_like(y_corr)

    mapinfo = {"idx": idx, "phase_index": phase_index, "k": k, "bounds_lb": lb, "bounds_ub": ub,
               "p0": p0, "FREE_WIDTH_MODE": FREE_WIDTH_MODE, "PHASE_SCALE_MODE": PHASE_SCALE_MODE}
    return d0, comps, yfit_corr, res, mapinfo

def _bic_for_one_refined_peak(x, y_corr_wo_al, d0, pk):
    """ Score ONE already-refined simpleton peak (dict pk from selr[0]) on y_corr_wo_al.
        We rebuild a single column at the refined center/widths and NNLS-fit its amplitude.
        BIC uses k = 1 (amp only); shift/widths are treated as fixed for ranking reps.
    """
    c = float(pk["base_center"]) + float(d0) + float(pk.get("micro_shift", 0.0))
    if not allowed_by_separator(_ph(pk), c):
        return np.inf  # barred by the 41° guard
    # use refined widths if present; else instrument widths at current center
    sg = float(pk.get("sigma", widths_at_tth(c)[0]))
    gm = float(pk.get("gamma", widths_at_tth(c)[1]))
    col = float(pk["rel"]) * peak_profile(x - c, sg, gm)
    a, yfit = solve_nnls_cols(y_corr_wo_al, [col])
    g = goodness_linear(y_corr_wo_al, yfit, n_params=1)  # amps only
    return float(g["BIC"])

def solbi_prepare_reps_by_BIC(roles_bundle, x, y_corr_wo_al):
    """
    Select the representative simpleton in EACH role by **best 1-peak BIC** on y_corr_wo_al.
    Input: roles_bundle from LAST_ROLE_EXPORT (after stage1_roles_explore).
    Returns: {role_key: best_atom_dict} with the original 'sel' & 'd0' preserved.
    """
    if not roles_bundle or "roles" not in roles_bundle:
        return {}
    roles_map = roles_bundle["roles"]
    d0_default = float(roles_bundle.get("d0_anchor", 0.0))

    def _ensure_bic1(a):
        # If bic1 already present & finite, keep it; otherwise compute it now.
        if np.isfinite(float(a.get("bic1", np.inf))):
            return
        if not a.get("sel"):
            a["bic1"] = float("inf")
            return
        pk = a["sel"][0]
        d0 = float(a.get("d0", d0_default))
        tt = float(pk.get("base_center", 0.0))
        ms = float(pk.get("micro_shift", 0.0))
        rel = float(pk.get("rel", 1.0))
        c = tt + d0 + ms

        # widths: use refined sigma/gamma when available, else instrument widths
        sg = float(pk["sigma"]) if "sigma" in pk else widths_at_tth(c)[0]
        gm = float(pk["gamma"]) if "gamma" in pk else widths_at_tth(c)[1]
        col = rel * peak_profile(x - c, sg, gm)
        if float(np.dot(col, col)) <= 1e-18:
            a["bic1"] = float("inf")
            return

        # single free parameter = amplitude
        a1, yfit = solve_nnls_cols(y_corr_wo_al, [col])
        g = goodness_linear(y_corr_wo_al, yfit, n_params=1)
        a["bic1"] = float(g["BIC"])
        # also ensure we carry an absolute center for tie-breaking
        a["center"] = float(c)

    reps = {}
    for rk, lst in roles_map.items():
        # compute/refresh bic1 for every atom in this role
        for a in lst:
            _ensure_bic1(a)

        # tie-breaker anchor = rounded obs center embedded in the role key
        anchor = float(rk[1]) if (isinstance(rk, tuple) and len(rk) == 2 and rk[0] == "OBS" and rk[1] is not None) else None

        lst_sorted = sorted(
            lst,
            key=lambda z: (
                float(z.get("bic1", np.inf)),                # prefer lower BIC
                abs(float(z.get("center", 0.0)) - anchor) if anchor is not None else 0.0  # tie-breaker
            )
        )
        if lst_sorted:
            reps[rk] = lst_sorted[0]
    return reps

def apply_barrier_to_refined_simpletons(refined_atoms, split_center=None):
    """
    Kill refined simpletons whose absolute center violates the 41° (or Al2O3) split.
    Input: refined_atoms = list of dicts produced in stage1_roles_explore (each has 'sel', 'd0', 'center').
    Returns filtered list.
    """
    split = float(split_center if split_center is not None else (AL2O3_SPLIT_CENTER if AL2O3_SPLIT_CENTER is not None else SPLIT_TTH))
    keep = []
    for a in refined_atoms:
        # keep Al2O3 by definition; enforce barrier for VOx only
        pk = a["sel"][0]
        ph = _ph(pk)
        c_abs = float(a.get("center", pk["base_center"] + a.get("d0", 0.0) + pk.get("micro_shift", 0.0)))
        if ph == "al2o3" or (c_abs < split - 1e-9):
            keep.append(a)
    return keep

def expand_refined_roletile_to_simpleton_combos_mslock(refined_tile, roles_bundle, x, y_corr_wo_al,
                                                       keep_top=None, write_csv=None):
    """
    Like expand_refined_roletile_to_simpleton_combos, but **locks absolute centers**:
    ms_eff = ms_simpleton + ms_role + (d0_anchor - d0_star) so that
      tt + d0_star + ms_eff == tt + d0_anchor + ms_simpleton + ms_role.
    Scoring is NNLS (linear) on y_corr_wo_al with fixed d0_star and per-role scale from the tile refine.
    """
    import itertools as it

    if not roles_bundle or "roles" not in roles_bundle:
        return []

    roles_map = roles_bundle["roles"]  # {role_key: [simpleton dicts]}
    d0_anchor = float(roles_bundle.get("d0_anchor", 0.0))

    d0_star = float(refined_tile.get("d0", 0.0))
    role_scale = dict(refined_tile.get("role_scale", {}))  # role_key -> width scale
    role_ms    = dict(refined_tile.get("role_ms", {}))     # role_key -> ms nudge (optional)
    roles = list(refined_tile.get("roles", []))

    cols_by_role = []
    ids_by_role = []
    info_by_role = []

    for rk in roles:
        simps = roles_map.get(rk, [])
        s = float(role_scale.get(rk, 1.0))
        ms0 = float(role_ms.get(rk, 0.0))
        role_cols, role_ids, role_info = [], [], []
        for a in simps:
            if not a.get("sel"):
                continue
            pk = a["sel"][0]  # refined 1-peak simpleton
            ph = _ph(pk)
            tt = float(pk["base_center"])
            ms = float(pk.get("micro_shift", 0.0)) + ms0
            # recenter so absolute position equals the anchor-frame location
            ms_eff = ms + (d0_anchor - d0_star)
            c_abs = tt + d0_star + ms_eff
            if not allowed_by_separator(ph, c_abs):
                continue
            # widths using role scale s
            sg0, gm0 = widths_at_tth(c_abs)
            sg = float(np.clip(s * sg0, SIGMA_BOUNDS[0], SIGMA_BOUNDS[1]))
            gm = float(np.clip(s * gm0, GAMMA_BOUNDS[0], GAMMA_BOUNDS[1]))
            col = float(pk["rel"]) * peak_profile(x - c_abs, sg, gm)
            role_cols.append(col)
            role_ids.append(pk.get("tpl_id", ""))
            role_info.append({
                "phase": ph,
                "hkl": pk.get("hkl", ""),
                "base_center": tt,
                "micro_shift": ms_eff,  # carry adjusted shift (anchor-locked)
                "sigma": sg,
                "gamma": gm,
                "rel": float(pk["rel"]),
            })
        # MUST have at least one choice per role or this tile yields 0 combos
        if not role_cols:
            return []
        cols_by_role.append(role_cols)
        ids_by_role.append(role_ids)
        info_by_role.append(role_info)

    results = []

    def _score_linear(cols):
        a, yfit = solve_nnls_cols(y_corr_wo_al, cols)
        g = goodness_linear(y_corr_wo_al, yfit, n_params=len(cols))  # amps only
        return float(g["BIC"]), a, yfit

    for choice_idxs in it.product(*[range(len(lst)) for lst in cols_by_role]):
        cols = [cols_by_role[i][j] for i, j in enumerate(choice_idxs)]
        bic, a, _ = _score_linear(cols)
        tpl_ids = [ids_by_role[i][j] for i, j in enumerate(choice_idxs)]
        info = [info_by_role[i][j] for i, j in enumerate(choice_idxs)]
        results.append({
            "roles": list(roles),
            "tpl_ids": tpl_ids,
            "BIC": bic,
            "npeaks": len(cols),
            "peaks_info": info,
            "amps": [float(v) for v in a],
            "d0_star": d0_star,
        })

    results.sort(key=lambda r: r["BIC"])
    if isinstance(keep_top, int) and keep_top > 0:
        results = results[:keep_top]

    if write_csv:
        import csv, os
        header = ["BIC", "npeaks", "roles", "tpl_ids"]
        mode = "a" if os.path.exists(write_csv) else "w"
        with open(write_csv, mode, newline="") as f:
            w = csv.writer(f)
            if mode == "w":
                w.writerow(header)
            for r in results:
                w.writerow([r["BIC"], r["npeaks"], ";".join(map(str, r["roles"])), ";".join(r["tpl_ids"])])

    return results

# ===================== Uncertainty helpers =====================
def _cov_from_lsq(res):
    """
    Approximate covariance from optimizer result.
    - For least_squares: use Jacobian (Gauss-Newton).
    - For minimize: build Hessian via finite differences of gradient.
    """
    if res is None:
        return None, None

    # --- Case 1: least_squares (res.jac is matrix) ---
    if hasattr(res, "jac") and res.jac is not None:
        J = res.jac
        if J is not None and getattr(J, "ndim", 1) == 2:
            n, k = J.shape
            dof = max(1, n - k)
            r = res.fun
            s2 = float(np.dot(r, r)) / dof
            JTJ_inv = pinv(J.T @ J)
            return s2 * JTJ_inv, s2

    # --- Case 2: minimize (res.jac is gradient vector) ---
    if hasattr(res, "x") and res.x is not None:
        try:
            from scipy.optimize import approx_fprime
            eps = np.sqrt(np.finfo(float).eps)
            # Define scalar objective function
            def f(p):
                return float(res.fun) if np.isscalar(res.fun) else float(res.fun(p))
            # Gradient function
            def grad(p):
                return approx_fprime(p, f, eps)
            x0 = np.array(res.x, float)
            k = len(x0)
            H = np.zeros((k, k), float)
            # Finite-difference Hessian (symmetric)
            g0 = grad(x0)
            for i in range(k):
                step = eps * max(1.0, abs(x0[i]))
                x_fwd = x0.copy(); x_fwd[i] += step
                g1 = grad(x_fwd)
                H[:, i] = (g1 - g0) / step
            # Symmetrize
            H = 0.5 * (H + H.T)
            cov = pinv(H)
            return cov, None
        except Exception:
            return None, None

    return None, None

def seed_tiles_from_roles_export(x: np.ndarray, y_corr_wo_al: np.ndarray, max_seeds: int | None = None) -> List[dict]:
    """
    Build rank-1 seed tiles from the exported roles bundle.
    One seed per surviving role:
      • pick the role's representative simpleton (best 'bic1'; fallback to proxy)
      • score it with _score_roleset_with_reps (NNLS+BIC proxy)
      • return tiles sorted by BIC_proxy (ascending)

    Returns: list of tiles like:
      {
        "mode":"ROLE_TILE",
        "roles":[rk],
        "d0": d0_anchor,
        "BIC_proxy": <float>,
        "sel": <rep sel>,
        "combo_multiplier": |role|,
      }
    """
    roles_pack = globals().get("LAST_ROLE_EXPORT") or {}
    roles_map = roles_pack.get("roles", {})
    if not roles_map:
        return []
    d0_anchor = float(roles_pack.get("d0_anchor", 0.0))

    # --- choose a representative simpleton per role (min bic1)
    reps: dict = {}
    for rk, lst in roles_map.items():
        if not lst:
            continue
        # find best by existing 'bic1'; compute a cheap fallback if missing
        best = None
        best_bic = float("inf")
        for a in lst:
            bic1 = a.get("bic1", None)
            if bic1 is None or not np.isfinite(float(bic1)):
                # compute a tiny BIC proxy from this atom's current 'sel' using instrument widths
                sel = list(a.get("sel", []))
                cols = []
                for pk in sel:
                    c = float(pk["base_center"]) + d0_anchor + float(pk.get("micro_shift", 0.0))
                    sg, gm = widths_at_tth(c)
                    cols.append(float(pk["rel"]) * peak_profile(x - c, sg, gm))
                # extra_k=1 to account for the conceptual global d0
                bic1, _, _ = _bic_for_cols(y_corr_wo_al, cols, extra_k=1)
                a["bic1"] = float(bic1)
            if float(a["bic1"]) < best_bic:
                best_bic = float(a["bic1"])
                best = a
        if best is not None:
            # reps[rk] must contain a dict with a 'sel' list of one refined peak
            reps[rk] = {"sel": list(best.get("sel", []))}
    if not reps:
        return []

    # --- score each single-role seed with the same light proxy
    seeds = []
    for rk in reps.keys():
        bic, d0r, selr = _score_roleset_with_reps(x, y_corr_wo_al, d0_anchor, [rk], reps)
        seeds.append({
            "mode": "ROLE_TILE",
            "roles": [rk],
            "d0": float(d0_anchor),
            "BIC_proxy": float(bic),
            "sel": selr,     # representative 'sel' for that role
            "combo_multiplier": int(len(roles_map.get(rk, []))),  # size of the role
        })

    # order by BIC proxy (best first) and optionally cap
    seeds.sort(key=lambda t: t["BIC_proxy"])
    if max_seeds is not None and len(seeds) > int(max_seeds):
        seeds = seeds[: int(max_seeds)]
    return seeds

def _extract_peak_uncertainties(comps, d0, res, mapinfo):
    """ Approximate 1-sigma for: center (2θ), sigma, gamma, area(coef) """
    cov, s2 = _cov_from_lsq(res)
    if cov is None:
        # fallback zeros
        for c in comps:
            c["center_se"]=0.0; c["sigma_se"]=0.0; c["gamma_se"]=0.0; c["area_se"]=0.0
        return comps
    idx = mapinfo["idx"]; k = mapinfo["k"]
    for i,pk in enumerate(comps):
        # center variance: Var(d0 + ms_i) = v00 + vii + 2*cov0i
        i_ms = idx["ms"][i]
        v00 = cov[idx["d0"], idx["d0"]]; vii = cov[i_ms, i_ms]; cov0i = cov[idx["d0"], i_ms]
        var_c = max(0.0, v00 + vii + 2.0*cov0i)
        pk["center_se"] = float(np.sqrt(var_c))
        # widths
        if FREE_WIDTH_MODE=="scale":
            i_w = idx["w_scale"][i]     # sigma = s * sigma0 ; gamma = s * gamma0 → Var(sigma) ≈ sigma^2 Var(log s)
            vlogs = max(0.0, cov[i_w, i_w])
            pk["sigma_se"] = float(abs(pk["sigma"]) * np.sqrt(vlogs))
            pk["gamma_se"] = float(abs(pk["gamma"]) * np.sqrt(vlogs))
        else:
            i_sig = idx["w_sig"][i]; i_gam = idx["w_gam"][i]
            vlsig = max(0.0, cov[i_sig, i_sig]); vlgam = max(0.0, cov[i_gam, i_gam])
            pk["sigma_se"] = float(abs(pk["sigma"]) * np.sqrt(vlsig))
            pk["gamma_se"] = float(abs(pk["gamma"]) * np.sqrt(vlgam))
        # area (coef)
        if PHASE_SCALE_MODE:
            # logA = s_phase + dev_i
            ph = _ph(pk)
            i_s = idx["a_phase"][mapinfo["phase_index"][ph]]
            i_d = idx["a_dev"][i]
            var_logA = max(0.0, cov[i_s,i_s] + cov[i_d,i_d] + 2.0*cov[i_s,i_d])
        else:
            i_a = idx["a_peak"][i]
            var_logA = max(0.0, cov[i_a,i_a])
        pk["area_se"] = float(abs(pk["coef"]) * np.sqrt(var_logA))
    return comps

from pymatgen.core.composition import Composition

# =============================== MAIN =========================
# =============================== MAIN =========================
def main():
    import os, warnings, time, sqlite3, json, itertools
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    t0 = time.time()

    # ================== XRD ==================
    exp = load_ras(DAT_FILE, TTH_MIN, TTH_MAX)
    x = exp.two_theta.values.astype(float)
    y = exp.intensity.values.astype(float)

    baseline = baseline_from_edges(x, y, 10)
    y_corr = y - baseline
    if np.min(y_corr) < 0:
        y_corr = y_corr - np.min(y_corr) + 10.0

    # ================== CIF lines ==================
    all_lines = []
    for cif in CIF_FILES:
        if not os.path.exists(cif):
            warnings.warn(f"Missing CIF: {cif}")
            continue
        all_lines.append(cif_lines(cif, WAVELENGTH, TTH_MIN, TTH_MAX, INTENSITY_CUTOFF))
    lines_all = (pd.concat(all_lines, ignore_index=True)
                 if all_lines else pd.DataFrame(columns=["phase", "two_theta", "rel", "hkl"]))
    if lines_all.empty:
        raise RuntimeError("No candidate lines in window.")
    lines_all["phase"] = lines_all["phase"].str.lower()

    # ================== Fix Al2O3 anchor, subtract ==================
    global LOG10_FIT, AL2O3_SPLIT_CENTER
    LOG10_FIT_BAK = LOG10_FIT
    LOG10_FIT = False

    d0_al2o3, locked_al2o3, y_al_fix = refine_al2o3_anchor(x, y_corr, lines_all)

    globals()["AL2O3_Y_LOCKED"] = y_al_fix
    globals()["AL2O3_LOCKED_COMPS"] = locked_al2o3

    # This is the “analysis residual” used for Stage-1/Stage-2 (Al removed)
    y_corr_wo_al = np.clip(y_corr - y_al_fix, 0.0, None)

    LOG10_FIT = LOG10_FIT_BAK

    # ================== Hard 41° split guard ==================
    def _kept_after_split_guard(row):
        ph = str(row["phase"]).lower()
        t_abs = float(row["two_theta"]) + float(d0_al2o3)
        return allowed_by_separator(ph, t_abs)

    lines = lines_all[lines_all.apply(_kept_after_split_guard, axis=1)].reset_index(drop=True)
    if lines.empty:
        raise RuntimeError("No candidate lines remain after split guard.")
    print(f"[Pipeline] after split-guard: {lines.groupby('phase').size().to_dict()}")

    # Al2O3 is already handled by the locked anchor (y_al_fix) and removed from y_corr_wo_al.
    # Do not allow Al2O3 lines into Stage-1/Stage-2 enumeration, otherwise duplicates appear.
    lines = lines[lines["phase"].astype(str).str.lower() != "al2o3"].reset_index(drop=True)

    # ================== Simpletons ==================
    simpletons = build_simpletons(lines, x, y_corr_wo_al)
    print(f"[Pipeline] simpletons built: n={len(simpletons)}")

    # ================== ROLE_BLUEPRINTS ==================
    _ = stage1_roles_explore(
        x=x,
        y_corr_wo_al=y_corr_wo_al,
        simpletons=simpletons,
        d0_anchor=d0_al2o3
    )
    debug_roles_variants()

    roles_bundle = globals().get("LAST_ROLE_EXPORT") or {}
    roles_all = roles_bundle.get("roles_all", {}) or {}
    roles_pruned = roles_bundle.get("roles", {}) or {}

    if not roles_all and not roles_pruned:
        raise RuntimeError("No roles exported for SOLBI.")

    role_mode = str(roles_bundle.get("mode", "auto")).strip().lower()
    if role_mode == "manual":
        # MANUAL: do not let legacy ROLE_BLUEPRINT seed pruning block Stage-1.5.
        # stage1_tile_competition() ignores 'tiles' and pulls from LAST_ROLE_EXPORT.
        d0_anchor_for_score = float(roles_bundle.get("d0_anchor", d0_al2o3))
        source_roles = roles_all if roles_all else roles_pruned

        roles_map = dict(source_roles)
        all_seeds = [{
            "mode": "ROLE_TILE",
            "roles": [],  # ignored by stage1_tile_competition
            "d0": float(d0_al2o3),
            "BIC_proxy": 0.0,
            "sel": [{"phase": "__manual_seed__"}],  # sentinel to pass main() seed guard
            "combo_multiplier": 1,
        }]
        print(f"[Pipeline] ROLE_BLUEPRINT seeds: {len(all_seeds)} (roles={len(roles_map)})")
    else:
        d0_anchor_for_score = float(roles_bundle.get("d0_anchor", d0_al2o3))
        source_roles = roles_all if roles_all else roles_pruned

        reps_all = {}
        for rk, lst in source_roles.items():
            if lst:
                reps_all[rk] = min(lst, key=lambda a: float(a.get("bic1", float("inf"))))
        if not reps_all:
            raise RuntimeError("No role representatives with bic1 found.")

        role_scores = []
        for rk in source_roles.keys():
            bic_proxy, _d0r, sel_rep = _score_roleset_with_reps(
                x, y_corr_wo_al, d0_anchor_for_score, [rk], reps_all
            )
            if sel_rep:
                role_scores.append((rk, float(bic_proxy)))

        if not role_scores:
            raise RuntimeError("No roles had a valid global 1-peak BIC score.")
        role_scores.sort(key=lambda t: t[1])

        STAGE1_TILE_MAX_ROLES = int(globals().get("STAGE1_TILE_MAX_ROLES", 5))
        if STAGE1_TILE_MAX_ROLES <= 0:
            STAGE1_TILE_MAX_ROLES = 5

        keep_keys = [rk for rk, _bic in role_scores[:STAGE1_TILE_MAX_ROLES]]
        roles_map = {rk: source_roles[rk] for rk in keep_keys}
        if not roles_map:
            raise RuntimeError("No roles survived BIC-based top-K filtering.")

        reps = {rk: reps_all[rk] for rk in roles_map.keys() if rk in reps_all}

        seed_tiles = []
        for rk in roles_map.keys():
            bic_proxy, _d0r, sel_rep = _score_roleset_with_reps(
                x, y_corr_wo_al, d0_anchor_for_score, [rk], reps
            )
            if sel_rep:
                seed_tiles.append({
                    "mode": "ROLE_TILE",
                    "roles": [rk],
                    "d0": float(d0_al2o3),
                    "BIC_proxy": float(bic_proxy),
                    "sel": sel_rep,
                    "combo_multiplier": int(len(roles_map.get(rk, []))),
                })

        def _maybe_get_helper_seeds():
            fn = globals().get("seed_tiles_from_roles_export", None)
            if callable(fn):
                try:
                    out = fn(x, y_corr_wo_al)
                    return out if isinstance(out, list) else []
                except Exception as e:
                    warnings.warn(f"seed_tiles_from_roles_export failed: {e}")
            return []

        helper_seeds = _maybe_get_helper_seeds()

        def _dedupe_tiles(tiles):
            bestm = {}
            for t in tiles:
                key = tuple(sorted(map(str, t.get("roles", []))))
                cur = bestm.get(key)
                if (cur is None) or (float(t.get("BIC_proxy", np.inf)) < float(cur.get("BIC_proxy", np.inf)) - 1e-12):
                    bestm[key] = t
            return list(bestm.values())

        all_seeds = _dedupe_tiles(seed_tiles + helper_seeds)
        all_seeds = [t for t in all_seeds if t.get("sel")]
        if not all_seeds:
            raise RuntimeError("No Stage-1 seed tiles to compete after merge/dedup.")
        print(f"[Pipeline] ROLE_BLUEPRINT seeds: {len(all_seeds)} (roles={len(roles_map)})")

    # ================== SOLBI / forward selection ==================
    candidates = stage1_tile_competition(
        x=x,
        y_corr_wo_al=y_corr_wo_al,
        tiles=all_seeds,
        d0_anchor_override=d0_al2o3,
        multi_seed=True,
    )
    if not candidates:
        raise RuntimeError("Stage-1 forward selection produced no candidates.")
    print(f"[Pipeline] Stage-1 → candidates for Stage-2: {len(candidates)}")

    # ================== Stage-2 (linear) ==================
    candidates = globals().get("LAST_STAGE1_CANDIDATES", candidates)
    base_curve = baseline + y_al_fix  # IMPORTANT: Stage-2 fit baseline includes Al2O3 re-added
    best = stage2_rank_from_linear(candidates, x, y, y_corr_wo_al, base_curve)

    if not isinstance(best, dict):
        outs = globals().get("LAST_STAGE2_OUTS", [])
        if outs:
            best = outs[0]
        else:
            raise RuntimeError("Stage 2 failed to produce a winner.")

    print(f"[Pipeline] Stage-2 done: mode={best['mode']} BIC={best['BIC']:.3f} "
          f"npeaks={best['metrics']['npeaks']} veto={best.get('veto','')}")

    # ================== Outputs ==================
    pd.DataFrame([{**best["g"], **best["metrics"], "mode": best["mode"]}]).to_csv(
        f"{OUT_PREFIX}_goodness.csv", index=False
    )

    # ======================================================================
    # TRUE winner VOx peaks:
    #   - DO NOT use best["sel"] for VOx geometry
    #   - Use Stage-1.5 pack (tiles DB) for true centers/widths/columns
    #   - Use Stage-2 enums DB only for labels (phase/hkl/base_center/rel)
    #   - Export exact discrete peak curves: peak_j(x) = cols_matrix[:,j] * a_vector[j]
    # ======================================================================

    def _canon(s: str) -> str:
        return "".join(str(s).split())

    def _pick_stage2_winner_from_db(out_prefix: str):
        out_enums_db = str(globals().get("OUT_STAGE2_ENUMS_DB", f"{out_prefix}_stage2_enums.sqlite"))
        con = sqlite3.connect(out_enums_db)
        try:
            # weights used by stage2
            try:
                meta = pd.read_sql_query("SELECT key, value FROM meta", con)
                meta_map = {str(k): str(v) for k, v in meta.values} if not meta.empty else {}
                W_BIC = float(meta_map.get("W_BIC", 1.0))
                W_PEN = float(meta_map.get("W_PEN", 1.0))
            except Exception:
                W_BIC, W_PEN = 1.0, 1.0

            df = pd.read_sql_query(
                "SELECT bp_rank, labeling_idx, roles, k_vec, d0, BIC, penalty, npeaks FROM enum",
                con
            )
            if df.empty:
                raise RuntimeError("Stage-2 enums DB exists but enum table is empty.")

            df["total_score"] = W_BIC * df["BIC"].astype(float) + W_PEN * df["penalty"].astype(float)
            df = df.sort_values(["total_score", "npeaks", "BIC", "bp_rank"],
                                ascending=[True, True, True, True])
            w = df.iloc[0].to_dict()
            return {
                "out_enums_db": out_enums_db,
                "bp_rank": int(w["bp_rank"]),
                "labeling_idx": int(w["labeling_idx"]),
                "roles": str(w["roles"]),
                "k_vec": str(w["k_vec"]),
                "d0": float(w["d0"]),
                "BIC": float(w["BIC"]),
                "penalty": float(w["penalty"]),
                "npeaks": int(w["npeaks"]),
                "total_score": float(w["total_score"]),
            }
        finally:
            con.close()

    def _find_uid_in_tiles(tiles_db: str, roles: str, k_vec: str, d0: float):
        con = sqlite3.connect(tiles_db)
        try:
            # first try strict
            df = pd.read_sql_query(
                "SELECT uid, roles, k_vec, d0_star, BIC FROM idx WHERE roles=? AND k_vec=?",
                con, params=(roles, k_vec)
            )
            if df.empty:
                # fallback: scan and compare canonical strings (covers whitespace / repr drift)
                df = pd.read_sql_query("SELECT uid, roles, k_vec, d0_star, BIC FROM idx", con)
                df = df[df["roles"].astype(str).map(_canon) == _canon(roles)]
                df = df[df["k_vec"].astype(str).map(_canon) == _canon(k_vec)]

            if df.empty:
                raise RuntimeError(f"No blueprint in tiles DB matches roles/k_vec from stage2 winner.\n"
                                   f"roles={roles}\n"
                                   f"k_vec={k_vec}")

            df["d0_star"] = df["d0_star"].astype(float)
            df["dd0"] = (df["d0_star"] - float(d0)).abs()
            df = df.sort_values(["dd0", "BIC"], ascending=[True, True])

            # warn if mismatch is big (still pick closest)
            if float(df.iloc[0]["dd0"]) > 2e-6:
                print(f"[WARN] tiles uid match d0 differs by {float(df.iloc[0]['dd0']):.3e} (still using closest).")

            return str(df.iloc[0]["uid"])
        finally:
            con.close()

    def _load_pack_from_tiles(tiles_db: str, uid: str):
        con = sqlite3.connect(tiles_db)
        try:
            cur = con.cursor()
            cur.execute(
                "SELECT x, x_dtype, x_shape, "
                "       yfit_corr, y_dtype, y_shape, "
                "       cols_matrix, c_dtype, c_shape, "
                "       a_vector, a_dtype, a_len "
                "FROM arr WHERE uid=?",
                (uid,)
            )
            row = cur.fetchone()
            if row is None:
                raise RuntimeError(f"tiles DB missing uid={uid} in arr table")

            (x_blob, x_dt, x_sh,
             y_blob, y_dt, y_sh,
             c_blob, c_dt, c_sh,
             a_blob, a_dt, a_len) = row

            def _blob_to_arr(blob, dt, sh_json):
                arr = np.frombuffer(blob, dtype=np.dtype(dt))
                sh = json.loads(sh_json)
                return arr.reshape(sh)

            x_pack = _blob_to_arr(x_blob, x_dt, x_sh)
            yfit_corr = _blob_to_arr(y_blob, y_dt, y_sh)
            cols_matrix = _blob_to_arr(c_blob, c_dt, c_sh)
            a_vector = np.frombuffer(a_blob, dtype=np.dtype(a_dt))
            # a_len may be redundant; tolerate

            cur.execute("SELECT columns_json, meta_json FROM jsn WHERE uid=?", (uid,))
            jr = cur.fetchone()
            if jr is None:
                raise RuntimeError(f"tiles DB missing uid={uid} in jsn table")
            columns_json_txt, meta_json_txt = jr
            cols_meta = json.loads(columns_json_txt)
            meta = json.loads(meta_json_txt) if meta_json_txt else {}

            return {
                "uid": uid,
                "x": x_pack,
                "yfit_corr": yfit_corr,
                "cols_matrix": cols_matrix,
                "a_vector": a_vector,
                "columns": cols_meta,
                "meta": meta,
            }
        finally:
            con.close()

    def _load_label_lines(enums_db: str, bp_rank: int, labeling_idx: int) -> pd.DataFrame:
        con = sqlite3.connect(enums_db)
        try:
            df = pd.read_sql_query(
                "SELECT role, variant_index, phase, hkl, base_center, rel "
                "FROM enum_line WHERE bp_rank=? AND labeling_idx=?",
                con, params=(bp_rank, labeling_idx)
            )
            if df.empty:
                raise RuntimeError(f"No enum_line rows for bp_rank={bp_rank} labeling_idx={labeling_idx}")
            df["role"] = df["role"].astype(str)
            df["phase"] = df["phase"].astype(str).str.lower()
            df["hkl"] = df["hkl"].astype(str)
            df["base_center"] = df["base_center"].astype(float)
            df["rel"] = df["rel"].astype(float)
            df["variant_index"] = df["variant_index"].astype(int)
            return df
        finally:
            con.close()

    def _min_cost_assignment(cost):
        # brute force: roles are small (k peaks per role)
        n = len(cost)
        best_sum = None
        best_perm = None
        for perm in itertools.permutations(range(n)):
            s = 0.0
            for i in range(n):
                s += cost[i][perm[i]]
            if (best_sum is None) or (s < best_sum):
                best_sum = s
                best_perm = perm
        return list(best_perm)

    def _build_true_sel_and_pack(out_prefix: str, best_d0: float, x_ref: np.ndarray):
        # winner from stage2 db (most reliable for bp_rank/labeling_idx)
        w = _pick_stage2_winner_from_db(out_prefix)

        # use best["d0"] as primary (it is what your current run is using)
        d0_use = float(best_d0)
        if abs(float(w["d0"]) - d0_use) > 5e-6:
            print(f"[WARN] stage2_db d0={w['d0']:.6g} differs from best['d0']={d0_use:.6g}; using best['d0'].")

        # load winning Stage-1.5 pack (true geometry)
        tiles_db = str(globals().get("OUT_STAGE1_TILES_DB", f"{out_prefix}_tiles_all.sqlite"))
        uid = _find_uid_in_tiles(tiles_db, w["roles"], w["k_vec"], d0_use)
        pack = _load_pack_from_tiles(tiles_db, uid)

        # sanity: x grid must match
        if pack["x"].shape != x_ref.shape or np.max(np.abs(pack["x"] - x_ref)) > 1e-9:
            raise RuntimeError("Winner pack x-grid does not match current x. "
                               "This fix assumes identical x grids (same window/resolution).")

        # load labeling lines (phase/hkl/base_center/rel per role)
        lab = _load_label_lines(w["out_enums_db"], w["bp_rank"], w["labeling_idx"])

        # assign label lines -> pack columns per role using center proximity to (base_center + d0)
        cols_meta = pack["columns"]
        assign = {}  # col_index -> label_row dict

        cols_by_role = {}
        for j, c in enumerate(cols_meta):
            role = str(c.get("role", ""))
            if not bool(c.get("active", True)):
                continue
            cols_by_role.setdefault(role, []).append((j, c))

        for role, df_lab in lab.groupby("role", sort=False):
            if role not in cols_by_role:
                continue

            col_items = cols_by_role[role]
            labs = df_lab.to_dict("records")
            if not col_items or not labs:
                continue

            k = min(len(col_items), len(labs))
            col_items = col_items[:k]
            labs = labs[:k]

            centers = [float(c.get("center")) for (_, c) in col_items]
            preds = [float(r["base_center"]) + float(d0_use) for r in labs]

            cost = [[abs(centers[i] - preds[j]) for j in range(k)] for i in range(k)]
            perm = _min_cost_assignment(cost)

            for i in range(k):
                j_col, _c = col_items[i]
                assign[j_col] = labs[perm[i]]

        # build sel_true (true geometry + stage2 label fields)
        C = pack["cols_matrix"]
        a = pack["a_vector"]
        sel_true = []

        # HARD LABEL WALL: any column at/after the split belongs to Al2O3 for labeling.
        # This prevents VOx labels from being assigned to Al2O3-side geometry when using a saved pack.
        split_wall = float(SPLIT_TTH)
        split_eps = 1e-6

        for j, c in enumerate(cols_meta):
            if not bool(c.get("active", True)):
                continue

            labj = assign.get(j, {})
            # Default: use stage2 label if present, else pack metadata
            phase = str(labj.get("phase", c.get("phase", ""))).lower()
            hkl = str(labj.get("hkl", c.get("hkl", "")))
            base_center = float(labj.get("base_center", c.get("base_center", np.nan)))
            rel_line = float(labj.get("rel", c.get("rel", 1.0)))

            # Leak fix: never allow a non-Al2O3 label on Al2O3-side geometry.
            # If the saved pack column is Al2O3 OR its center is at/after the split wall,
            # force the label to Al2O3 and use the pack metadata (not the stage2 VOx label).
            pack_phase = str(c.get("phase", "")).lower()
            pack_center = float(c.get("center"))
            if (pack_phase == "al2o3") or (pack_center >= (split_wall - split_eps)):
                phase = "al2o3"
                hkl = str(c.get("hkl", ""))
                base_center = float(c.get("base_center", np.nan))
                rel_line = float(c.get("rel", 1.0))

            center = float(c.get("center"))
            sigma = float(c.get("sigma"))
            gamma = float(c.get("gamma"))

            raw_coef = float(a[j])
            rel_pack = float(c.get("rel", 1.0))
            coef_equiv = raw_coef * (rel_pack / rel_line) if rel_line != 0 else np.nan

            micro_shift_label = center - (base_center + float(d0_use))

            comp = np.array(C[:, j], float) * raw_coef
            peak_height = float(np.max(comp))

            sel_true.append({
                "_col_index": int(j),
                "phase": phase,
                "hkl": hkl,
                "role": str(c.get("role", "")),

                "center": float(center),
                "base_center": float(base_center),
                "micro_shift": float(micro_shift_label),
                "global_shift_d0": float(d0_use),

                "sigma": float(sigma),
                "gamma": float(gamma),

                "rel_line": float(rel_line),
                "peak_area": float(coef_equiv),
                "raw_coef": float(raw_coef),
                "peak_height": float(peak_height),
            })

        return sel_true, pack

    # Build true selection + pack for exact winner VOx peaks
    sel_true, pack_true = _build_true_sel_and_pack(OUT_PREFIX, float(best["d0"]), x)

    # Force best fit arrays to be consistent with the true pack (so sums match exactly)
    best["yfit_corr"] = np.array(pack_true["yfit_corr"], float)
    best["yfit"] = np.array(base_curve, float) + best["yfit_corr"]

    # ================== Selected peaks CSV (TRUE VOx geometry) ==================
    sel_df = pd.DataFrame(sel_true)
    # add derived FWHM
    if not sel_df.empty:
        sel_df["FWHM_est"] = sel_df.apply(lambda r: float(tch_fwhm(float(r["sigma"]), float(r["gamma"]))), axis=1)
    sel_df.to_csv(f"{OUT_PREFIX}_selected_peaks.csv", index=False)

    if not sel_df.empty:
        frac_df = compute_phase_fractions(sel_df.rename(columns={"rel_line": "rel_line"}), CIF_FILES)
        frac_df.to_csv(f"{OUT_PREFIX}_fractions.csv", index=False)

    # ================== Plot exp, baseline, fit, per-phase sums ==================
    plt.figure(figsize=(9, 5))
    plt.plot(x, y, label="Experimental")
    plt.plot(x, baseline, label="Baseline")
    plt.plot(x, best["yfit"], label=f"Fit ({best['mode']})")

    per_phase = {"al2o3": np.array(y_al_fix, float)}

    C = np.array(pack_true["cols_matrix"], float)
    a = np.array(pack_true["a_vector"], float)

    for pk in sel_true:
        ph = str(pk.get("phase", "")).lower()
        j = int(pk.get("_col_index", -1))
        if j < 0:
            continue
        comp = C[:, j] * float(a[j])  # EXACT discrete component that sums to yfit_corr
        per_phase.setdefault(ph, np.zeros_like(x))
        per_phase[ph] += comp

    for ph_name, comp in per_phase.items():
        plt.plot(x, baseline + comp, label=f"{ph_name} sum")

    plt.xlabel(r"2$\theta$ (deg)")
    plt.ylabel("Intensity (counts)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_PREFIX}_plot.png", dpi=200)
    plt.close()

    # ================== Origin-style components export (EXACT discrete peaks) ==================
    origin_df = pd.DataFrame({
        "two_theta": x,
        "y_exp": y,
        "y_fit": best["yfit"],
        "error": y - best["yfit"],
    })
    origin_df["al2o3_anchor"] = np.array(y_al_fix, float)

    # export peak columns as exact components
    for idxp, pk in enumerate(sel_true, 1):
        ph = str(pk.get("phase", "")).lower()
        c0 = float(pk.get("center", np.nan))
        j = int(pk.get("_col_index", -1))
        if j < 0:
            continue
        comp = C[:, j] * float(a[j])
        hkl = str(pk.get("hkl", "")).replace("(", "").replace(")", "").replace(",", "_").replace(" ", "")
        name = f"peak{idxp:02d}_{ph}_{hkl}_tth{c0:.4f}"
        origin_df[name] = comp

    origin_df.to_csv(f"{OUT_PREFIX}_origin_components.csv", index=False)

    # ================== Fit curve export ==================
    out_curve = pd.DataFrame({
        "two_theta": x,
        "y_exp": y,
        "baseline": baseline,
        "y_al2o3_anchor": y_al_fix,
        "y_corr": y_corr,
        "y_corr_wo_al": y_corr_wo_al,
        "y_fit": best["yfit"],
        "y_fit_corr": best["yfit_corr"],
        "residual_linear": y - best["yfit"]
    })
    out_curve.to_csv(f"{OUT_PREFIX}_fit_curve.csv", index=False)

    print("Done in {:.1f}s | mode={} | BIC={:.3f} | npeaks={}".format(
        time.time() - t0, best["mode"], best["BIC"], best["metrics"]["npeaks"]
    ))



if __name__ == "__main__":
    main()