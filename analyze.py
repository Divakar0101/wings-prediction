#!/usr/bin/env python3
"""Multi-model adaptive analyzer for WinGo_1M.

Runs 3 independent prediction models side-by-side, each tracking its own live
hit/miss rate and dynamically adjusting from recent history + live feedback:
  1. `adaptive` — 6-strategy online adaptive ensemble (existing model)
  2. `stats`    — Probability & statistics (Bayesian Beta-Binomial, z-score
                  balance, lag-1 autocorrelation, gap/overdue & Dirichlet digits)
  3. `patterns` — Full sequence & trend engine (longest suffix match up to len 6,
                  run-length rhythm, alternation/zig-zag, block/streak & digit delta)
"""

import concurrent.futures
import csv
import datetime
import json
import math
import os
import subprocess
import sys
import threading
from collections import Counter

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)

import db  # noqa: E402

STATE_PATH = os.path.join(DIR, "state.json")
LOG_PATH = os.path.join(DIR, "history.csv")
DRAWS_CSV_PATH = os.path.join(DIR, "draws.csv")
BACKUP_DIR = os.path.join(DIR, "backups")

LIVE_URL = "https://draw.ar-lottery01.com/WinGo/WinGo_1M.json"
HIST_URL = "https://draw.ar-lottery01.com/WinGo/WinGo_1M/GetHistoryIssuePage.json"
SB_URL = (
    "https://pgebtrwitpxqbthijgni.supabase.co/rest/v1/wingo_draws"
    "?select=*&game_code=eq.WinGo_1M&order=issue_number.desc&limit=1000"
)
SB_KEY = "sb_publishable_v9ZPhXbi1FWcDdIi2JSH_A_Amr6Yeun"

TZ = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
MODEL_KEYS = ["adaptive", "stats", "patterns"]
MODEL_LABELS = {
    "adaptive": "Adaptive Ensemble",
    "stats": "Probability & Statistics",
    "patterns": "Patterns & Trends",
}
STRATEGIES = [
    "markov1",
    "ngram2",
    "ngram3",
    "joint_sc",
    "digit_ctx",
    "streak_ct",
    "ema_fast",
    "ema_slow",
    "null_50",
]
META_ALPHAS = (0.01, 0.04, 0.12, 0.25)
REGIMES = ("flip", "neutral", "sticky")
PATTERN_SUBS = [
    "ctw_d2",
    "ctw_d4",
    "ctw_d6",
    "hazard_rl",
    "joint_suffix",
    "alternation_kt",
    "block_trend_kt",
    "null_50",
]
PATTERN_WINDOW = 200

_STATE_LOCK = threading.Lock()


def fetch_json(url, headers=None, timeout=12):
    cmd = [
        "curl", "-fsSL",
        "--connect-timeout", "6",
        "--max-time", str(timeout),
        "--retry", "1",
        "--retry-delay", "1",
    ]
    for k, v in (headers or {"User-Agent": "Mozilla/5.0"}).items():
        cmd.extend(["-H", f"{k}: {v}"])
    cmd.append(url)
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        return json.loads(out)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 28:
            raise RuntimeError("Upstream feed timed out — retrying automatically") from None
        if exc.returncode == 6:
            raise RuntimeError("Could not resolve upstream host — check internet connection") from None
        raise RuntimeError(f"Upstream feed error (code {exc.returncode})") from None
    except json.JSONDecodeError:
        raise RuntimeError("Upstream feed returned invalid JSON") from None


def fmt_ts(ms):
    if not ms:
        return "N/A"
    return datetime.datetime.fromtimestamp(ms / 1000, TZ).strftime("%H:%M:%S IST")


def normalize(x):
    n = int(x["number"])
    c = x.get("color") or ""
    if "violet" in c and "red" in c:
        ec = "VR"
    elif "violet" in c and "green" in c:
        ec = "VG"
    elif "green" in c:
        ec = "G"
    else:
        ec = "R"
    return {
        "issue": str(x.get("issueNumber") or x.get("issue_number")),
        "n": n,
        "bs": "Big" if n >= 5 else "Small",
        "col": "Green" if "green" in c else "Red",
        "ec": ec,
        "raw_color": c,
    }


def compute_streak(seq):
    if not seq:
        return {"value": None, "count": 0}
    cnt = 1
    for i in range(len(seq) - 2, -1, -1):
        if seq[i] == seq[-1]:
            cnt += 1
        else:
            break
    return {"value": seq[-1], "count": cnt}


def run_lengths(seq):
    out = []
    for x in seq:
        if out and out[-1][0] == x:
            out[-1] = (x, out[-1][1] + 1)
        else:
            out.append((x, 1))
    return out


# ============================================================
# Model 1 (v3): AdaHedge + Multi-Speed Meta-Fixed-Share +
#   Exp4 Contextual Regimes + Cross-Target Factors +
#   Online Temperature Scaling + Anytime-Valid Test Martingale
# ============================================================
def _logit(p):
    p = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p / (1.0 - p))


def _sigmoid(x):
    if x >= 0:
        z = math.exp(-min(x, 35.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -35.0))
    return z / (1.0 + z)


def _detect_regime(seq, window=10):
    if len(seq) < 5:
        return "neutral"
    tail = seq[-(window + 1) :]
    flips = sum(1 for a, b in zip(tail[:-1], tail[1:]) if a != b)
    rate = flips / (len(tail) - 1)
    if rate >= 0.6:
        return "flip"
    if rate <= 0.4:
        return "sticky"
    return "neutral"


def _hier_ngram_prob(seq, c0, k, prior_p, prior_strength=3.0, recency_decay=0.972):
    """Recency-decayed Hierarchical Empirical-Bayes n-gram shrinking sparse matches."""
    if len(seq) <= k:
        return prior_p
    pat = tuple(seq[-k:])
    n = len(seq)
    n0 = n1 = 0.0
    for i in range(n - k):
        if tuple(seq[i : i + k]) == pat:
            # Exponentially decay older matches (half-life ~24 draws at 0.972)
            wt = recency_decay ** (n - k - 1 - i) if recency_decay < 1.0 else 1.0
            if seq[i + k] == c0:
                n0 += wt
            else:
                n1 += wt
    return (n0 + prior_strength * prior_p) / (n0 + n1 + prior_strength)


def strategy_prob(name, seq, choices, extra_ctx=None, recency_decay=0.972):
    """Return recency-decayed hierarchically shrunk P(next == choices[0])."""
    c0 = choices[0]
    if name == "null_50" or not seq:
        return 0.5
    if name == "markov1":
        return _hier_ngram_prob(seq, c0, 1, 0.5, prior_strength=2.0, recency_decay=recency_decay)
    if name == "ngram2":
        p1 = _hier_ngram_prob(seq, c0, 1, 0.5, prior_strength=2.0, recency_decay=recency_decay)
        return _hier_ngram_prob(seq, c0, 2, p1, prior_strength=3.0, recency_decay=recency_decay)
    if name == "ngram3":
        p1 = _hier_ngram_prob(seq, c0, 1, 0.5, prior_strength=2.0, recency_decay=recency_decay)
        p2 = _hier_ngram_prob(seq, c0, 2, p1, prior_strength=3.0, recency_decay=recency_decay)
        return _hier_ngram_prob(seq, c0, 3, p2, prior_strength=4.0, recency_decay=recency_decay)
    if name == "joint_sc":
        joint = (extra_ctx or {}).get("joint")
        if not joint or len(joint) < 4:
            return 0.5
        last_j = joint[-1]
        n = min(len(joint), len(seq))
        n0 = n1 = 0.0
        for i in range(n - 1):
            if joint[i] == last_j:
                wt = recency_decay ** (n - 2 - i) if recency_decay < 1.0 else 1.0
                if seq[i + 1] == c0:
                    n0 += wt
                else:
                    n1 += wt
        return (n0 + 3.0) / (n0 + n1 + 6.0)
    if name == "digit_ctx":
        nums = (extra_ctx or {}).get("nums")
        if not nums or len(nums) < 5:
            return 0.5
        last_d = nums[-1]
        n = min(len(nums), len(seq))
        n0 = n1 = 0.0
        for i in range(n - 1):
            if nums[i] == last_d:
                wt = recency_decay ** (n - 2 - i) if recency_decay < 1.0 else 1.0
                if seq[i + 1] == c0:
                    n0 += wt
                else:
                    n1 += wt
        return (n0 + 3.0) / (n0 + n1 + 6.0)
    if name == "streak_ct":
        n = len(seq)
        stay = flip = 0.0
        for i in range(n - 1):
            wt = recency_decay ** (n - 2 - i) if recency_decay < 1.0 else 1.0
            if seq[i] == seq[i + 1]:
                stay += wt
            else:
                flip += wt
        p_stay = (stay + 3.0) / (stay + flip + 6.0)
        return p_stay if seq[-1] == c0 else (1.0 - p_stay)
    if name in ("ema_fast", "ema_slow"):
        alpha = 0.28 if name == "ema_fast" else 0.06
        prior_w = 2.5 if name == "ema_fast" else 5.0
        num = prior_w * 0.5
        den = prior_w
        for x in seq[-80:]:
            num = (1.0 - alpha) * num + alpha * (1.0 if x == c0 else 0.0)
            den = (1.0 - alpha) * den + alpha
        return num / den if den > 0 else 0.5
    return 0.5


def strategy_vote(name, seq, choices, extra_ctx=None):
    p0 = strategy_prob(name, seq, choices, extra_ctx=extra_ctx)
    if abs(p0 - 0.5) < 1e-6:
        return None
    return choices[0] if p0 > 0.5 else choices[1]


def compute_live_feedback(settled, model_key, votes_key, actual_key, sub_names, decay=0.82):
    scores = {s: 0.0 for s in sub_names}
    hits = {s: [0, 0] for s in sub_names}
    recent = settled[-30:]
    n = len(recent)
    for i, rec in enumerate(recent):
        if model_key == "adaptive":
            strat_votes = rec.get(votes_key) or (rec.get("models", {}).get("adaptive", {}).get(votes_key)) or {}
        else:
            strat_votes = rec.get("models", {}).get(model_key, {}).get(votes_key) or {}
        if not strat_votes:
            continue
        age = n - 1 - i
        w_time = decay ** age
        actual = rec.get(actual_key)
        for s in sub_names:
            v = strat_votes.get(s)
            if v is not None:
                hits[s][1] += 1
                if v == actual:
                    hits[s][0] += 1
                    scores[s] += w_time
                else:
                    scores[s] -= 0.75 * w_time
    return scores, hits


def _adahedge_step(weights, losses, delta_sum, ln_k, mix_alpha=0.0, delta_decay=1.0):
    """One parameter-free AdaHedge update step with optional discounting & Fixed-Share."""
    K = len(weights)
    eta = ln_k / max(delta_sum, 1e-6)
    eta = max(0.05, min(2.0, eta))

    # Mix loss & expected loss for mixability gap
    h_loss = sum(weights[i] * losses[i] for i in range(K))
    min_l = min(losses)
    exps = [weights[i] * math.exp(-eta * (losses[i] - min_l)) for i in range(K)]
    z = sum(exps) or 1e-12
    m_loss = min_l - (1.0 / eta) * math.log(z)
    gap = max(0.0, h_loss - m_loss)
    delta_sum = max(0.5, delta_decay * delta_sum + gap)

    # Normalized weights + optional Fixed-Share floor
    norm = [e / z for e in exps]
    if mix_alpha > 0.0:
        norm = [(1.0 - mix_alpha) * w + (mix_alpha / K) for w in norm]
    return norm, delta_sum, eta


def adaptive_ensemble(seq, choices, live_scores=None, draws=None, return_meta=False):
    """v4 Fast-Adapting Ensemble:
    - 9 recency-decayed hierarchical-Bayes experts (half-life ~24 draws)
    - Discounted AdaHedge (delta_decay=0.94 => learning rate never freezes)
    - 4-speed Fixed-Share meta-loop (0.01, 0.04, 0.12, 0.25)
    - Faster Exp4 contextual regime ramp (flip / neutral / sticky)
    - Page-Hinkley / CUSUM changepoint soft-reset on abrupt loss spikes
    - Local decayed evidence gate (fast recovery) + global audit martingale
    """
    K = len(STRATEGIES)
    M = len(META_ALPHAS)
    ln_k = math.log(K)
    ln_m = math.log(M)

    # Multi-speed inner Discounted AdaHedge trackers
    sub_w = [[1.0 / K] * K for _ in range(M)]
    sub_delta = [0.5] * M

    # Outer meta-Hedge over speeds
    meta_w = [1.0 / M] * M
    meta_delta = 0.5

    # Contextual per-regime AdaHedge trackers
    reg_w = {r: [1.0 / K] * K for r in REGIMES}
    reg_delta = {r: 0.5 for r in REGIMES}
    reg_cnt = {r: 0 for r in REGIMES}

    # Online temperature scaling (T >= 1.0) & dual martingales (global audit + local gate)
    temp = 1.15
    log_martingale = 0.0
    log_m_local = 0.0

    # CUSUM changepoint detector on log-loss surprise relative to ln(2)
    cusum = 0.0
    cusum_resets = 0
    ln2 = math.log(2.0)

    hits = {s: [0, 0] for s in STRATEGIES}

    joint_full = [f"{d['bs'][0]}{d['col'][0]}" for d in draws] if draws and len(draws) == len(seq) else None
    nums_full = [d["n"] for d in draws] if draws and len(draws) == len(seq) else None

    start = max(6, len(seq) - 250)
    last_eta = 0.5

    for idx in range(start, len(seq)):
        hist = seq[:idx]
        ctx = None
        if joint_full is not None:
            ctx = {"joint": joint_full[:idx], "nums": nums_full[:idx]}
        regime = _detect_regime(hist)
        actual = seq[idx]
        y = 1.0 if actual == choices[0] else 0.0

        probs = [max(1e-6, min(1.0 - 1e-6, strategy_prob(s, hist, choices, extra_ctx=ctx))) for s in STRATEGIES]
        losses = [-math.log(p if y == 1.0 else (1.0 - p)) for p in probs]

        for j, s in enumerate(STRATEGIES):
            if abs(probs[j] - 0.5) >= 1e-6:
                hits[s][1] += 1
                if (probs[j] > 0.5) == (y == 1.0):
                    hits[s][0] += 1

        # Inner 4-speed Discounted Fixed-Share AdaHedge
        speed_preds = []
        speed_losses = []
        for a_idx, ma in enumerate(META_ALPHAS):
            pa = sum(sub_w[a_idx][j] * probs[j] for j in range(K))
            speed_preds.append(pa)
            pa_true = max(1e-6, min(1.0 - 1e-6, pa if y == 1.0 else (1.0 - pa)))
            speed_losses.append(-math.log(pa_true))
            sub_w[a_idx], sub_delta[a_idx], last_eta = _adahedge_step(
                sub_w[a_idx], losses, sub_delta[a_idx], ln_k, mix_alpha=ma, delta_decay=0.94
            )

        p_global = sum(meta_w[a_idx] * speed_preds[a_idx] for a_idx in range(M))
        meta_w, meta_delta, _ = _adahedge_step(
            meta_w, speed_losses, meta_delta, ln_m, mix_alpha=0.04, delta_decay=0.94
        )

        # Faster Exp4 regime blend
        p_reg = sum(reg_w[regime][j] * probs[j] for j in range(K))
        reg_w[regime], reg_delta[regime], _ = _adahedge_step(
            reg_w[regime], losses, reg_delta[regime], ln_k, mix_alpha=0.05, delta_decay=0.94
        )
        reg_cnt[regime] += 1
        r_blend = min(0.5, reg_cnt[regime] / 20.0)
        p_raw = (1.0 - r_blend) * p_global + r_blend * p_reg

        # Online temperature scaling (faster step 0.12)
        raw_logit = _logit(p_raw)
        p_cal = _sigmoid(raw_logit / temp)
        grad_inv_t = (p_cal - y) * raw_logit
        inv_t = max(0.16, min(1.0, (1.0 / temp) - 0.12 * grad_inv_t))
        temp = 1.0 / inv_t

        # Update global audit martingale & decayed local evidence gate
        p_true_cal = max(1e-6, min(1.0 - 1e-6, p_cal if y == 1.0 else (1.0 - p_cal)))
        ll_step = -math.log(p_true_cal)
        log_gain = ln2 - ll_step
        log_martingale += log_gain
        log_m_local = 0.93 * log_m_local + log_gain

        # CUSUM changepoint soft-reset when cumulative loss surprise > threshold
        cusum = max(0.0, cusum + (ll_step - ln2 - 0.02))
        if cusum > 1.25:
            cusum = 0.0
            cusum_resets += 1
            for a_idx in range(M):
                sub_w[a_idx] = [0.5 * w + 0.5 / K for w in sub_w[a_idx]]
                sub_delta[a_idx] = 0.5
            meta_w = [0.5 * w + 0.5 / M for w in meta_w]
            meta_delta = 0.5
            temp = max(1.0, 0.5 * temp + 0.5 * 1.15)
            log_m_local *= 0.5

    # Final next-step prediction
    cur_ctx = {"joint": joint_full, "nums": nums_full} if joint_full is not None else None
    cur_regime = _detect_regime(seq)
    cur_probs_list = [strategy_prob(s, seq, choices, extra_ctx=cur_ctx) for s in STRATEGIES]
    probs_map = {STRATEGIES[j]: round(cur_probs_list[j], 4) for j in range(K)}
    votes = {
        STRATEGIES[j]: (
            None if abs(cur_probs_list[j] - 0.5) < 1e-6
            else (choices[0] if cur_probs_list[j] > 0.5 else choices[1])
        )
        for j in range(K)
    }

    eff_global = [sum(meta_w[a_idx] * sub_w[a_idx][j] for a_idx in range(M)) for j in range(K)]
    r_blend = min(0.5, reg_cnt[cur_regime] / 20.0)
    eff_w = [(1.0 - r_blend) * eff_global[j] + r_blend * reg_w[cur_regime][j] for j in range(K)]

    # Use decayed local evidence gate for fast recovery after cold patches
    mart_val = math.exp(max(-30.0, min(30.0, log_martingale)))
    local_m_val = math.exp(max(-15.0, min(15.0, log_m_local)))
    null_idx = STRATEGIES.index("null_50")
    evidence_gate = max(0.30, min(1.0, local_m_val))
    if evidence_gate < 1.0:
        for j in range(K):
            if j == null_idx:
                continue
            reclaimed = eff_w[j] * (1.0 - evidence_gate)
            eff_w[j] -= reclaimed
            eff_w[null_idx] += reclaimed
    wt_sum = sum(eff_w) or 1.0
    eff_w = [w / wt_sum for w in eff_w]
    weights = {STRATEGIES[j]: eff_w[j] for j in range(K)}

    p_raw = sum(eff_w[j] * cur_probs_list[j] for j in range(K))
    p_mix = _sigmoid(_logit(p_raw) / temp)

    if p_mix > 0.5 + 1e-9:
        pick, conf = choices[0], p_mix
    elif p_mix < 0.5 - 1e-9:
        pick, conf = choices[1], 1.0 - p_mix
    else:
        pick, conf = choices[0], 0.5

    if return_meta:
        meta = {
            "regime": cur_regime,
            "temp": round(temp, 2),
            "eta": round(last_eta, 3),
            "martingale": round(mart_val, 3),
            "local_m": round(local_m_val, 3),
            "resets": cusum_resets,
            "log_m": round(log_martingale, 3),
            "meta_weights": {f"a={META_ALPHAS[i]}": round(meta_w[i] * 100, 1) for i in range(M)},
            "probs": probs_map,
        }
        return pick, conf, weights, votes, hits, meta
    return pick, conf, weights, votes, hits


def pick_numbers_adaptive(draws, size_pick, col_pick):
    nums = [d["n"] for d in draws]
    scores = Counter()
    if len(nums) >= 2:
        lp = (nums[-2], nums[-1])
        for i in range(len(nums) - 2):
            if (nums[i], nums[i + 1]) == lp:
                scores[nums[i + 2]] += 3.0
    last = nums[-1]
    for i in range(len(nums) - 1):
        if nums[i] == last:
            scores[nums[i + 1]] += 1.5
    for n, c in Counter(nums[-25:]).items():
        scores[n] += c * 0.4
    for n in range(10):
        n_bs = "Big" if n >= 5 else "Small"
        n_col = "Red" if n % 2 == 0 else "Green"
        if n_bs == size_pick:
            scores[n] += 1.0
        if n_col == col_pick:
            scores[n] += 1.0
    return [n for n, _ in scores.most_common(3)]


# ============================================================
# Model 2 (v2): Bayesian Multi-Horizon + Kalman Log-Odds +
#   Ljung-Box Q(6) Shrinkage AR(1) + G-Test Dirichlet Digits
# ============================================================
def _ljung_box_q(enc, max_lag=6):
    """Return (Q_stat, acf1, james_stein_shrink) for a +/-1 binary series."""
    n = len(enc)
    if n < 12:
        return 0.0, 0.0, 0.0
    m = sum(enc) / n
    var = sum((e - m) ** 2 for e in enc) or 1.0
    lags = min(max_lag, n // 4)
    q = 0.0
    acf1 = 0.0
    for k in range(1, lags + 1):
        cov = sum((enc[i] - m) * (enc[i + k] - m) for i in range(n - k))
        rk = cov / var
        if k == 1:
            acf1 = rk
        q += (rk * rk) / max(n - k, 1)
    q *= n * (n + 2)
    # James-Stein shrinkage: collapses AR(1) to 0.0 when Q <= df (white noise)
    shrink = max(0.0, 1.0 - (lags / max(q, float(lags))))
    return q, acf1, shrink


def _kalman_log_odds(seq, c0, q_var=0.012, prior_var=0.25):
    """1D Laplace/Kalman recursive state-space filter for latent log-odds theta_t."""
    mean = 0.0
    var = prior_var
    for x in seq[-200:]:
        # Random-walk predict step
        var += q_var
        p = _sigmoid(mean)
        y = 1.0 if x == c0 else 0.0
        # Laplace Gaussian approximation to Bernoulli likelihood
        hess = max(1e-4, p * (1.0 - p))
        new_var = 1.0 / (1.0 / var + hess)
        mean = mean + new_var * (y - p)
        var = new_var
    # Predictive prob integrating over latent variance (probit/MacKay approx)
    scale = math.sqrt(1.0 + (math.pi / 8.0) * var)
    return _sigmoid(mean / scale), mean


def _beta_bma_prob(seq, c0, windows=(25, 50, 100, 250)):
    """Bayesian Model Averaging over Beta-Binomial run-length windows via log-likelihood."""
    # Evaluate exact Beta-Binomial marginal predictive log-likelihood over recent tail
    n_total = len(seq)
    eval_n = min(40, max(10, n_total - 10))
    cands = [w for w in windows if n_total >= min(w, 20)]
    if not cands:
        cands = [n_total]
    log_ml = []
    win_probs = []
    for w in cands:
        # Walk-forward marginal predictive probability across last eval_n draws
        ll = 0.0
        start = max(1, n_total - eval_n)
        for i in range(start, n_total):
            sub = seq[max(0, i - w) : i]
            k = sum(1 for x in sub if x == c0)
            # Jeffreys Beta(4, 4) stabilized prior (prevents wild swings on small windows)
            p_i = (k + 4.0) / (len(sub) + 8.0)
            ll += math.log(p_i if seq[i] == c0 else (1.0 - p_i))
        log_ml.append(ll)
        full_sub = seq[-w:]
        kf = sum(1 for x in full_sub if x == c0)
        win_probs.append((kf + 4.0) / (len(full_sub) + 8.0))

    # Include explicit null H0: p = 0.50 with equal prior (Bayesian shrinkage to chance!)
    ll_null = eval_n * math.log(0.5)
    all_ll = log_ml + [ll_null]
    all_p = win_probs + [0.5]
    mx = max(all_ll)
    exps = [math.exp(x - mx) for x in all_ll]
    z = sum(exps) or 1.0
    weights = [e / z for e in exps]
    p_bma = sum(wt * pr for wt, pr in zip(weights, all_p))
    null_w = weights[-1]
    best_i = max(range(len(cands)), key=lambda idx: log_ml[idx])
    return p_bma, cands[best_i], null_w


def _stats_binary_predict(seq, choices, decay=0.92, lookback=None, live_bias=0.0):
    """Rigorous Bayesian binary predictor (BMA + Kalman log-odds + Ljung-Box AR1)."""
    c0, c1 = choices[0], choices[1]
    n = len(seq)
    if n < 10:
        return c0, 0.5, {"p_bma": 0.5, "p_kal": 0.5, "q": 0.0, "acf1": 0.0, "shrink": 0.0, "best_w": n, "null_w": 1.0, "z": 0.0, "theta": 0.0}

    p_bma, best_w, null_w = _beta_bma_prob(seq, c0)
    p_kal, theta = _kalman_log_odds(seq, c0)

    enc = [1.0 if x == c0 else -1.0 for x in seq[-min(n, 200) :]]
    q_stat, acf1, shrink = _ljung_box_q(enc, max_lag=6)
    # Only apply AR(1) when Ljung-Box Q exceeds df (James-Stein shrinkage)
    p_ar = 0.5 + 0.35 * shrink * acf1 * enc[-1]
    p_ar = max(0.10, min(0.90, p_ar))

    # Blend BMA (45%), Kalman state-space (35%), shrunk AR(1) (20%)
    p_final = 0.45 * p_bma + 0.35 * p_kal + 0.20 * p_ar
    p_final = max(0.05, min(0.95, p_final))

    cnt0 = sum(1 for x in seq[-100:] if x == c0)
    nw = min(n, 100)
    z = (cnt0 - nw * 0.5) / math.sqrt(max(nw * 0.25, 1.0))

    meta = {
        "p_bma": round(p_bma, 4),
        "p_kal": round(p_kal, 4),
        "q": round(q_stat, 2),
        "acf1": round(acf1, 3),
        "shrink": round(shrink, 2),
        "best_w": best_w,
        "null_w": round(null_w, 2),
        "z": round(z, 2),
        "theta": round(theta, 3),
    }
    if p_final > 0.5 + 1e-9:
        return c0, p_final, meta
    if p_final < 0.5 - 1e-9:
        return c1, 1.0 - p_final, meta
    return c0, 0.5, meta


def run_stats_model(draws, settled):
    """Bayesian stats model: BMA horizons + Kalman log-odds + Ljung-Box + G-test digits."""
    bs_seq = [d["bs"] for d in draws]
    col_seq = [d["col"] for d in draws]
    nums = [d["n"] for d in draws]

    bs_pick, bs_prob, bs_meta = _stats_binary_predict(bs_seq, ["Big", "Small"])
    col_pick, col_prob, col_meta = _stats_binary_predict(col_seq, ["Red", "Green"])

    # Exact log-likelihood ratio G-test on digits 0-9 (replaces Pearson chi2)
    N = len(nums)
    cnt = Counter(nums)
    exp = N / 10.0
    gtest = 2.0 * sum(cnt[d] * math.log(cnt[d] / exp) for d in range(10) if cnt[d] > 0)
    # James-Stein shrinkage on digits toward uniform 0.10 based on G-test vs df=9
    g_shrink = max(0.0, 1.0 - (9.0 / max(gtest, 9.0)))

    # Posterior digit probs (Dirichlet prior strength 10 => strong shrinkage against noise)
    num_scores = {}
    for d in range(10):
        p_emp = (cnt.get(d, 0) + 10.0) / (N + 100.0)
        p_shrunk = g_shrink * p_emp + (1.0 - g_shrink) * 0.10
        # Gentle coherent alignment with calibrated Size & Color posteriors
        p_sz = bs_prob if (("Big" if d >= 5 else "Small") == bs_pick) else (1.0 - bs_prob)
        p_cl = col_prob if (("Red" if d % 2 == 0 else "Green") == col_pick) else (1.0 - col_prob)
        num_scores[d] = p_shrunk * (0.5 + p_sz) * (0.5 + p_cl)
    top_nums = [d for d, _ in sorted(num_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]]

    mean_n = sum(nums) / N
    detail = (
        f"BMA(w={bs_meta['best_w']}/{col_meta['best_w']}, null={bs_meta['null_w']:.2f}) · "
        f"Q6={bs_meta['q']:.1f}/{col_meta['q']:.1f} · sh={bs_meta['shrink']:.2f}/{col_meta['shrink']:.2f} · "
        f"G={gtest:.1f} · n={N}"
    )
    return {
        "bs": bs_pick,
        "bs_conf": round(bs_prob * 100, 1),
        "col": col_pick,
        "col_conf": round(col_prob * 100, 1),
        "nums": top_nums,
        "detail": detail,
        "meta": {
            "bs_window": bs_meta["best_w"],
            "col_window": col_meta["best_w"],
            "null_w_bs": bs_meta["null_w"],
            "null_w_col": col_meta["null_w"],
            "q6_bs": bs_meta["q"],
            "q6_col": col_meta["q"],
            "shrink_bs": bs_meta["shrink"],
            "shrink_col": col_meta["shrink"],
            "theta_bs": bs_meta["theta"],
            "theta_col": col_meta["theta"],
            "g_test": round(gtest, 2),
            "g_shrink": round(g_shrink, 2),
            "mean": round(mean_n, 2),
        },
    }


# ============================================================
# Model 3 (v3): Forgetting Multi-Depth CTW (d=2,4,6) +
#   Hazard-Rate Run-Length + Cross-Target Joint Suffix +
#   Multi-Speed Meta-AdaHedge + Exp4 Regimes + Temp Cal +
#   Martingale Gate + Adaptive Digit-Cue Feedback
# ============================================================
def _log_add_exp(a, b):
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class _CTWNode:
    __slots__ = ("c0", "c1", "log_kt", "log_w", "child0", "child1")

    def __init__(self):
        self.c0 = 0.0
        self.c1 = 0.0
        self.log_kt = 0.0
        self.log_w = 0.0
        self.child0 = None
        self.child1 = None


class _BinaryCTW:
    """Forgetting Context Tree Weighting over binary suffix trees of depth 0..D."""

    def __init__(self, depth=6, forget=1.0):
        self.depth = depth
        self.forget = forget
        self.root = _CTWNode()

    def _update_node(self, node, bit, ctx, d):
        # Update KT log-probability sequentially with optional forgetting factor
        cnt = node.c1 if bit else node.c0
        tot = node.c0 + node.c1
        node.log_kt += math.log((cnt + 0.5) / (tot + 1.0))
        if self.forget < 1.0:
            node.c0 *= self.forget
            node.c1 *= self.forget
        if bit:
            node.c1 += 1.0
        else:
            node.c0 += 1.0

        if d == self.depth:
            node.log_w = node.log_kt
            return

        c_bit = ctx[d]
        if c_bit == 0:
            if node.child0 is None:
                node.child0 = _CTWNode()
            self._update_node(node.child0, bit, ctx, d + 1)
        else:
            if node.child1 is None:
                node.child1 = _CTWNode()
            self._update_node(node.child1, bit, ctx, d + 1)

        lw0 = node.child0.log_w if node.child0 is not None else 0.0
        lw1 = node.child1.log_w if node.child1 is not None else 0.0
        node.log_w = _log_add_exp(node.log_kt, lw0 + lw1) - math.log(2.0)

    def _predict_ratio(self, node, bit, ctx, d):
        cnt = node.c1 if bit else node.c0
        tot = node.c0 + node.c1
        new_log_kt = node.log_kt + math.log((cnt + 0.5) / (tot + 1.0))
        if d == self.depth:
            return new_log_kt
        c_bit = ctx[d]
        if c_bit == 0:
            lw0 = self._predict_ratio(node.child0, bit, ctx, d + 1) if node.child0 is not None else math.log(0.5)
            lw1 = node.child1.log_w if node.child1 is not None else 0.0
        else:
            lw0 = node.child0.log_w if node.child0 is not None else 0.0
            lw1 = self._predict_ratio(node.child1, bit, ctx, d + 1) if node.child1 is not None else math.log(0.5)
        return _log_add_exp(new_log_kt, lw0 + lw1) - math.log(2.0)

    def update(self, bit, hist_bits):
        ctx = [hist_bits[-1 - i] for i in range(self.depth)]
        self._update_node(self.root, bit, ctx, 0)

    def predict_p1(self, hist_bits):
        if len(hist_bits) < self.depth:
            return 0.5
        ctx = [hist_bits[-1 - i] for i in range(self.depth)]
        lw_before = self.root.log_w
        lw1 = self._predict_ratio(self.root, 1, ctx, 0)
        return max(1e-6, min(1.0 - 1e-6, math.exp(lw1 - lw_before)))

    def bits_per_symbol(self, n_symbols):
        if n_symbols <= 0:
            return 1.0
        return -self.root.log_w / (n_symbols * math.log(2.0))


def _hazard_run_length_prob(seq, c0):
    """Empirical run-length hazard h(len) = P(flip | streak len = L), shrunk to global flip rate."""
    if len(seq) < 10:
        return 0.5
    rl = run_lengths(seq[-PATTERN_WINDOW:])
    # Global flip rate across all transitions
    flips_tot = sum(1 for a, b in zip(seq[:-1], seq[1:]) if a != b)
    global_flip = (flips_tot + 3.0) / (max(len(seq) - 1, 0) + 6.0)

    cur_sym, cur_len = rl[-1]
    bucket = min(cur_len, 4)  # cap at 4+ for statistical support
    survive = end = 0
    for _, rlen in rl[:-1]:
        if rlen >= bucket:
            if rlen == bucket:
                end += 1
            else:
                survive += 1
    # Hierarchical shrinkage toward global flip rate
    prior_s = 6.0
    p_flip = (end + prior_s * global_flip) / (end + survive + prior_s)
    return (1.0 - p_flip) if cur_sym == c0 else p_flip


def _joint_suffix_prob(seq, joint_seq, c0):
    """Hierarchical cross-target suffix expert using Size x Color (+ Violet) states."""
    if not joint_seq or len(joint_seq) < 6:
        return 0.5
    n = min(len(seq), len(joint_seq))
    # Order-1 joint -> target prior
    last1 = joint_seq[n - 1]
    n0 = n1 = 0
    for i in range(n - 1):
        if joint_seq[i] == last1:
            if seq[i + 1] == c0:
                n0 += 1
            else:
                n1 += 1
    p1 = (n0 + 3.0) / (n0 + n1 + 6.0)
    # Order-2 joint shrunk toward order-1
    last2 = (joint_seq[n - 2], joint_seq[n - 1])
    m0 = m1 = 0
    for i in range(n - 2):
        if (joint_seq[i], joint_seq[i + 1]) == last2:
            if seq[i + 2] == c0:
                m0 += 1
            else:
                m1 += 1
    return (m0 + 4.0 * p1) / (m0 + m1 + 4.0)


def _pattern_sub_prob(name, seq, choices, ctw_map=None, joint_seq=None):
    c0 = choices[0]
    if name == "null_50" or len(seq) < 8:
        return 0.5
    if name in ("ctw_d2", "ctw_d4", "ctw_d6"):
        if ctw_map and name in ctw_map:
            return ctw_map[name]
        return 0.5
    if name == "hazard_rl":
        return _hazard_run_length_prob(seq, c0)
    if name == "joint_suffix":
        return _joint_suffix_prob(seq, joint_seq, c0)
    if name == "alternation_kt":
        tail = seq[-13:]
        flips = sum(1 for a, b in zip(tail[:-1], tail[1:]) if a != b)
        p_flip = (flips + 3.0) / (max(len(tail) - 1, 0) + 6.0)
        return (1.0 - p_flip) if seq[-1] == c0 else p_flip
    if name == "block_trend_kt":
        tail = seq[-20:]
        cnt0 = sum(1 for x in tail if x == c0)
        return (cnt0 + 4.0) / (len(tail) + 8.0)
    return 0.5


def _run_pattern_binary(seq, choices, joint_seq=None, live_scores=None):
    """v3 Patterns: Forgetting CTW (d=2,4,6) + hazard + joint + Meta-AdaHedge + Exp4 + Temp + M."""
    c0, c1 = choices[0], choices[1]
    bits = [1 if x == c0 else 0 for x in seq]
    K = len(PATTERN_SUBS)
    M = len(META_ALPHAS)
    ln_k = math.log(K)
    ln_m = math.log(M)

    # 3 forgetting CTW trees (shallow/medium/deep)
    ctw2 = _BinaryCTW(depth=2, forget=0.988)
    ctw4 = _BinaryCTW(depth=4, forget=0.992)
    ctw6 = _BinaryCTW(depth=6, forget=0.995)

    # Multi-speed Fixed-Share AdaHedge trackers
    sub_w = [[1.0 / K] * K for _ in range(M)]
    sub_delta = [0.5] * M
    meta_w = [1.0 / M] * M
    meta_delta = 0.5

    # Contextual Exp4 regime weights
    reg_w = {r: [1.0 / K] * K for r in REGIMES}
    reg_delta = {r: 0.5 for r in REGIMES}
    reg_cnt = {r: 0 for r in REGIMES}

    # Online temperature scaling & anytime-valid test martingale
    temp = 1.15
    log_martingale = 0.0
    ctw_symbols = 0

    start = 6
    # Warm trees cleanly from full archive (forgetting weights recent 200 draws heaviest)
    for idx in range(start, len(seq)):
        hist = seq[:idx]
        hist_b = bits[:idx]
        j_hist = joint_seq[:idx] if joint_seq is not None else None
        y_bit = bits[idx]
        y = float(y_bit)

        ctw_map = {
            "ctw_d2": ctw2.predict_p1(hist_b),
            "ctw_d4": ctw4.predict_p1(hist_b),
            "ctw_d6": ctw6.predict_p1(hist_b),
        }
        probs = [
            max(1e-6, min(1.0 - 1e-6, _pattern_sub_prob(s, hist, choices, ctw_map=ctw_map, joint_seq=j_hist)))
            for s in PATTERN_SUBS
        ]
        losses = [-math.log(p if y == 1.0 else (1.0 - p)) for p in probs]

        # Only run Meta-AdaHedge / calibration updates on the recent evaluation span
        if idx >= max(start, len(seq) - PATTERN_WINDOW):
            regime = _detect_regime(hist)
            speed_preds = []
            speed_losses = []
            for a_idx, ma in enumerate(META_ALPHAS):
                pa = sum(sub_w[a_idx][j] * probs[j] for j in range(K))
                speed_preds.append(pa)
                pa_true = max(1e-6, min(1.0 - 1e-6, pa if y == 1.0 else (1.0 - pa)))
                speed_losses.append(-math.log(pa_true))
                sub_w[a_idx], sub_delta[a_idx], _ = _adahedge_step(
                    sub_w[a_idx], losses, sub_delta[a_idx], ln_k, mix_alpha=ma
                )
            p_global = sum(meta_w[a_idx] * speed_preds[a_idx] for a_idx in range(M))
            meta_w, meta_delta, _ = _adahedge_step(meta_w, speed_losses, meta_delta, ln_m, mix_alpha=0.02)

            p_reg = sum(reg_w[regime][j] * probs[j] for j in range(K))
            reg_w[regime], reg_delta[regime], _ = _adahedge_step(
                reg_w[regime], losses, reg_delta[regime], ln_k, mix_alpha=0.04
            )
            reg_cnt[regime] += 1
            r_blend = min(0.4, reg_cnt[regime] / 40.0)
            p_raw = (1.0 - r_blend) * p_global + r_blend * p_reg

            raw_logit = _logit(p_raw)
            p_cal = _sigmoid(raw_logit / temp)
            grad_inv_t = (p_cal - y) * raw_logit
            inv_t = max(0.16, min(1.0, (1.0 / temp) - 0.08 * grad_inv_t))
            temp = 1.0 / inv_t

            p_true_cal = max(1e-6, min(1.0 - 1e-6, p_cal if y == 1.0 else (1.0 - p_cal)))
            log_martingale += math.log(p_true_cal / 0.5)

        ctw2.update(y_bit, hist_b)
        ctw4.update(y_bit, hist_b)
        ctw6.update(y_bit, hist_b)
        ctw_symbols += 1

    # Next-step predictions
    cur_regime = _detect_regime(seq)
    next_ctw = {
        "ctw_d2": ctw2.predict_p1(bits),
        "ctw_d4": ctw4.predict_p1(bits),
        "ctw_d6": ctw6.predict_p1(bits),
    }
    cur_probs = [
        _pattern_sub_prob(s, seq, choices, ctw_map=next_ctw, joint_seq=joint_seq)
        for s in PATTERN_SUBS
    ]
    eff_global = [sum(meta_w[a_idx] * sub_w[a_idx][j] for a_idx in range(M)) for j in range(K)]
    r_blend = min(0.4, reg_cnt[cur_regime] / 40.0)
    eff_w = [(1.0 - r_blend) * eff_global[j] + r_blend * reg_w[cur_regime][j] for j in range(K)]

    # Anytime-valid evidence gate shrinking toward null_50 when M_t <= 1
    mart_val = math.exp(max(-30.0, min(30.0, log_martingale)))
    null_idx = PATTERN_SUBS.index("null_50")
    evidence_gate = max(0.25, min(1.0, mart_val))
    if evidence_gate < 1.0:
        for j in range(K):
            if j == null_idx:
                continue
            reclaimed = eff_w[j] * (1.0 - evidence_gate)
            eff_w[j] -= reclaimed
            eff_w[null_idx] += reclaimed
    wt_sum = sum(eff_w) or 1.0
    eff_w = [w / wt_sum for w in eff_w]

    p_raw = sum(eff_w[j] * cur_probs[j] for j in range(K))
    p_mix = _sigmoid(_logit(p_raw) / temp)
    bpd = ctw6.bits_per_symbol(ctw_symbols)

    votes = {
        PATTERN_SUBS[j]: (
            None if abs(cur_probs[j] - 0.5) < 1e-6
            else (c0 if cur_probs[j] > 0.5 else c1)
        )
        for j in range(K)
    }
    probs_map = {PATTERN_SUBS[j]: round(cur_probs[j], 4) for j in range(K)}
    w_map = {PATTERN_SUBS[j]: eff_w[j] for j in range(K)}
    meta = {
        "regime": cur_regime,
        "temp": round(temp, 2),
        "martingale": round(mart_val, 3),
        "bpd": round(bpd, 4),
        "probs": probs_map,
    }

    if p_mix > 0.5 + 1e-9:
        return c0, p_mix, votes, w_map, meta
    if p_mix < 0.5 - 1e-9:
        return c1, 1.0 - p_mix, votes, w_map, meta
    return c0, 0.5, votes, w_map, meta


def _adaptive_digit_pattern_scores(nums):
    """Score digits 0-9 using 4 pattern cues re-weighted online by log-loss feedback."""
    cues = ("triple", "pair", "single", "delta10")
    K = len(cues)
    w = [1.0 / K] * K
    delta = 0.5
    ln_k = math.log(K)
    N = len(nums)

    def cue_dist(name, hist):
        dist = [0.1] * 10
        nh = len(hist)
        if name in ("triple", "pair", "single"):
            k = {"triple": 3, "pair": 2, "single": 1}[name]
            if nh > k:
                pat = tuple(hist[-k:])
                for i in range(nh - k):
                    if tuple(hist[i : i + k]) == pat:
                        dist[hist[i + k]] += 1.0
        elif name == "delta10" and nh >= 3:
            last_d = (hist[-1] - hist[-2]) % 10
            for i in range(1, nh - 1):
                if (hist[i] - hist[i - 1]) % 10 == last_d:
                    dist[hist[i + 1]] += 1.0
        s = sum(dist) or 1.0
        # Strong Dirichlet smoothing (prior=1.0 per digit => shrunk toward uniform 0.10)
        return [(c + 0.9) / (s + 9.0) for c in dist]

    start = max(10, N - 120)
    for idx in range(start, N):
        hist = nums[:idx]
        y = nums[idx]
        dists = [cue_dist(c, hist) for c in cues]
        losses = [-math.log(max(1e-6, d[y])) for d in dists]
        w, delta, _ = _adahedge_step(w, losses, delta, ln_k, mix_alpha=0.04)

    final_dists = [cue_dist(c, nums) for c in cues]
    blended = [sum(w[j] * final_dists[j][d] for j in range(K)) for d in range(10)]
    return blended


def run_patterns_model(draws, settled):
    """v3 Patterns & Trends: forgetting multi-depth CTW + hazard + joint + feedback."""
    bs_seq = [d["bs"] for d in draws]
    col_seq = [d["col"] for d in draws]
    # Joint cross-target state includes Violet flag (0/5)
    joint_seq = [
        f"{d['bs'][0]}{d['col'][0]}{'V' if d['n'] in (0, 5) else ''}"
        for d in draws
    ]
    nums = [d["n"] for d in draws[-PATTERN_WINDOW:]]

    bs_pick, bs_conf, bs_v, bs_w, bs_meta = _run_pattern_binary(bs_seq, ["Big", "Small"], joint_seq=joint_seq)
    col_pick, col_conf, col_v, col_w, col_meta = _run_pattern_binary(col_seq, ["Red", "Green"], joint_seq=joint_seq)

    def find_suffix(seq):
        sub = seq[-PATTERN_WINDOW:]
        for k in range(min(6, len(sub) - 2), 1, -1):
            pat = tuple(sub[-k:])
            nxt = Counter(sub[i + k] for i in range(len(sub) - k) if tuple(sub[i : i + k]) == pat)
            if sum(nxt.values()) >= 3:
                top_val, top_c = nxt.most_common(1)[0]
                return f"{''.join(x[0] for x in pat)}→{top_val[0]} ({top_c}/{sum(nxt.values())})"
        return "none (n<3)"

    digit_probs = _adaptive_digit_pattern_scores(nums)
    num_scores = {}
    for d in range(10):
        p_sz = bs_conf if (("Big" if d >= 5 else "Small") == bs_pick) else (1.0 - bs_conf)
        p_cl = col_conf if (("Red" if d % 2 == 0 else "Green") == col_pick) else (1.0 - col_conf)
        num_scores[d] = digit_probs[d] * (0.5 + p_sz) * (0.5 + p_cl)
    top_nums = [d for d, _ in sorted(num_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]]

    detail = (
        f"v3 CTW(2/4/6)={bs_meta['bpd']:.3f}/{col_meta['bpd']:.3f} b/d · "
        f"reg={bs_meta['regime']}/{col_meta['regime']} · T={bs_meta['temp']:.2f}/{col_meta['temp']:.2f} · "
        f"M={bs_meta['martingale']:.2f}/{col_meta['martingale']:.2f} · n={len(draws)}"
    )
    return {
        "bs": bs_pick,
        "bs_conf": round(bs_conf * 100, 1),
        "col": col_pick,
        "col_conf": round(col_conf * 100, 1),
        "nums": top_nums,
        "detail": detail,
        "bs_votes": bs_v,
        "col_votes": col_v,
        "bs_probs": bs_meta["probs"],
        "col_probs": col_meta["probs"],
        "bs_weights": {k: round(v * 100, 1) for k, v in bs_w.items()},
        "col_weights": {k: round(v * 100, 1) for k, v in col_w.items()},
        "meta": {"bs": bs_meta, "col": col_meta, "window": len(draws), "bs_suffix": find_suffix(bs_seq), "col_suffix": find_suffix(col_seq)},
    }


# ============================================================
# Persistence (SQLite via db.py — unlimited history) & Stats
# ============================================================
def reset_state():
    with _STATE_LOCK:
        now_iso = datetime.datetime.now(TZ).isoformat()
        if os.path.exists(LOG_PATH):
            os.makedirs(BACKUP_DIR, exist_ok=True)
            stamp = datetime.datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
            os.replace(LOG_PATH, os.path.join(BACKUP_DIR, f"history_{stamp}.csv"))
        db.reset_predictions(archived_at=now_iso)
        return {"pending": {}, "settled": []}


def _compact_settled_history(settled):
    """Return full settled history (newest first) without bulky per-strategy vote maps."""
    out = []
    for rec in reversed(settled):
        compact_models = {}
        for mk, mv in (rec.get("models") or {}).items():
            if not mv:
                continue
            compact_models[mk] = {
                "pred_bs": mv["pred_bs"],
                "pred_col": mv["pred_col"],
                "pred_nums": mv.get("pred_nums") or [],
                "bs_conf": mv.get("bs_conf"),
                "col_conf": mv.get("col_conf"),
                "bs_hit": mv["bs_hit"],
                "col_hit": mv["col_hit"],
                "num_hit": mv["num_hit"],
            }
        out.append({
            "issue": rec["issue"],
            "pred_bs": rec["pred_bs"],
            "actual_bs": rec["actual_bs"],
            "bs_hit": rec["bs_hit"],
            "pred_col": rec["pred_col"],
            "actual_col": rec["actual_col"],
            "col_hit": rec["col_hit"],
            "pred_nums": rec.get("pred_nums") or [],
            "actual_num": rec["actual_num"],
            "num_hit": rec["num_hit"],
            "models": compact_models,
            "settled_at": rec.get("settled_at"),
        })
    return out


def sync_csv_exports(force=False):
    """Ensure draws.csv and history.csv reflect the complete SQLite history."""
    if force or not os.path.exists(DRAWS_CSV_PATH):
        db.export_draws_csv(DRAWS_CSV_PATH)
    if force or not os.path.exists(LOG_PATH):
        db.export_history_csv(LOG_PATH)


def append_csv(row):
    exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow([
                "issue", "model", "pred_bs", "actual_bs", "bs_hit",
                "pred_col", "actual_col", "col_hit",
                "pred_nums", "actual_num", "num_hit",
            ])
        w.writerow(row)


def _metric_eval(hits, n, p0):
    """Return z-score, two-sided p-value, and 95% Wilson CI (%) vs baseline p0."""
    if n <= 0:
        return {"z": 0.0, "p": 1.0, "ci_low": 0.0, "ci_high": 0.0, "sig": "none"}
    p_hat = hits / n
    se = math.sqrt(p0 * (1.0 - p0) / n)
    z = (p_hat - p0) / se if se > 0 else 0.0
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    # 95% Wilson score interval
    z95 = 1.959963984540054
    denom = 1.0 + (z95 * z95) / n
    center = (p_hat + (z95 * z95) / (2.0 * n)) / denom
    half = (z95 * math.sqrt((p_hat * (1.0 - p_hat) + (z95 * z95) / (4.0 * n)) / n)) / denom
    if n < 30:
        sig = "small"
    elif p_val < 0.05 and p_hat > p0:
        sig = "up"
    elif p_val < 0.05 and p_hat < p0:
        sig = "down"
    else:
        sig = "noise"
    return {
        "z": round(z, 2),
        "p": round(p_val, 4),
        "ci_low": round(max(0.0, center - half) * 100, 1),
        "ci_high": round(min(1.0, center + half) * 100, 1),
        "sig": sig,
    }


def _calc_brier(rows, conf_key, hit_key):
    vals = []
    for r in rows:
        conf = r.get(conf_key)
        if conf is None:
            continue
        p = max(0.0, min(1.0, float(conf) / 100.0))
        y = float(r[hit_key])
        vals.append((p - y) ** 2)
    if len(vals) < 10:
        return None
    return round(sum(vals) / len(vals), 3)


def _empty_stats():
    empty_ev = {"z": 0.0, "p": 1.0, "ci_low": 0.0, "ci_high": 0.0, "sig": "none"}
    return {
        "total": 0,
        "bs_hits": 0, "bs_misses": 0, "bs_hit_rate": 0.0, "bs_miss_rate": 0.0,
        "col_hits": 0, "col_misses": 0, "col_hit_rate": 0.0, "col_miss_rate": 0.0,
        "num_hits": 0, "num_misses": 0, "num_hit_rate": 0.0, "num_miss_rate": 0.0,
        "recent_window": 0, "recent_bs_rate": 0.0, "recent_col_rate": 0.0,
        "bs_eval": empty_ev, "col_eval": empty_ev, "num_eval": empty_ev,
        "bs_brier": None, "col_brier": None,
    }


def _calc_stats(rows):
    tot = len(rows)
    if not tot:
        return _empty_stats()
    bs_h = sum(r["bs_hit"] for r in rows)
    col_h = sum(r["col_hit"] for r in rows)
    num_h = sum(r["num_hit"] for r in rows)
    recent = rows[-20:]
    rw = len(recent)
    return {
        "total": tot,
        "bs_hits": bs_h,
        "bs_misses": tot - bs_h,
        "bs_hit_rate": round(bs_h / tot * 100, 1),
        "bs_miss_rate": round((tot - bs_h) / tot * 100, 1),
        "col_hits": col_h,
        "col_misses": tot - col_h,
        "col_hit_rate": round(col_h / tot * 100, 1),
        "col_miss_rate": round((tot - col_h) / tot * 100, 1),
        "num_hits": num_h,
        "num_misses": tot - num_h,
        "num_hit_rate": round(num_h / tot * 100, 1),
        "num_miss_rate": round((tot - num_h) / tot * 100, 1),
        "recent_window": rw,
        "recent_bs_rate": round(sum(r["bs_hit"] for r in recent) / rw * 100, 1),
        "recent_col_rate": round(sum(r["col_hit"] for r in recent) / rw * 100, 1),
        "bs_eval": _metric_eval(bs_h, tot, 0.5),
        "col_eval": _metric_eval(col_h, tot, 0.5),
        "num_eval": _metric_eval(num_h, tot, 0.3),
        "bs_brier": _calc_brier(rows, "bs_conf", "bs_hit"),
        "col_brier": _calc_brier(rows, "col_conf", "col_hit"),
    }


def summarize_stats(settled):
    rows = []
    for rec in settled:
        ad = (rec.get("models") or {}).get("adaptive") or {}
        if rec.get("bs_conf") is not None or rec.get("col_conf") is not None or not ad:
            rows.append(rec)
        else:
            rows.append({
                **rec,
                "bs_conf": ad.get("bs_conf"),
                "col_conf": ad.get("col_conf"),
            })
    return _calc_stats(rows)


def summarize_model_stats(settled):
    out = {}
    for mk in MODEL_KEYS:
        rows = []
        for rec in settled:
            mr = (rec.get("models") or {}).get(mk)
            if mr:
                rows.append(mr)
            elif mk == "adaptive":
                rows.append({
                    "bs_hit": rec["bs_hit"],
                    "col_hit": rec["col_hit"],
                    "num_hit": rec["num_hit"],
                })
        out[mk] = _calc_stats(rows)
    return out


def get_cached_state():
    with _STATE_LOCK:
        settled = db.load_all_settled()
        pending = db.load_pending()
        return {
            "db_draws": db.count_draws(),
            "archived_settled": db.count_archived(),
            "stats": summarize_stats(settled),
            "model_stats": summarize_model_stats(settled),
            "settled_history": _compact_settled_history(settled),
            "pending": pending,
        }


def get_full_history():
    with _STATE_LOCK:
        settled = db.load_all_settled()
        draws = db.get_all_draws()
        return {
            "db_draws": len(draws),
            "draws_from": draws[0]["issue"] if draws else None,
            "draws_to": draws[-1]["issue"] if draws else None,
            "settled_count": len(settled),
            "archived_settled": db.count_archived(),
            "stats": summarize_stats(settled),
            "model_stats": summarize_model_stats(settled),
            "settled_history": _compact_settled_history(settled),
        }


def fetch_all_sources():
    ts_tag = int(datetime.datetime.now().timestamp() * 1000)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f_live = pool.submit(fetch_json, f"{LIVE_URL}?t={ts_tag}", None, 10)
        f_hist = pool.submit(fetch_json, f"{HIST_URL}?t={ts_tag}", None, 10)
        f_sb = pool.submit(fetch_json, SB_URL, {"apikey": SB_KEY, "User-Agent": "Mozilla/5.0"}, 12)
        errors = []
        try:
            live = f_live.result()
        except Exception as exc:
            live = None
            errors.append(str(exc))
        try:
            hist = f_hist.result()
        except Exception as exc:
            hist = {}
            errors.append(str(exc))
        try:
            sb = f_sb.result()
        except Exception as exc:
            sb = []
            errors.append(str(exc))

    has_hist = bool((hist.get("data") or {}).get("list") or hist.get("list"))
    has_sb = isinstance(sb, list) and len(sb) > 0
    if not has_hist and not has_sb:
        raise RuntimeError(errors[0] if errors else "Live feeds temporarily unreachable")

    # Fallback if WinGo_1M.json blips while history is still reachable
    if not live or not (live.get("current") or {}).get("issueNumber"):
        candidates = []
        for d in (hist.get("data") or {}).get("list") or hist.get("list") or []:
            val = d.get("issueNumber")
            if val is not None and str(val).isdigit():
                candidates.append(str(val))
        if has_sb:
            for d in sb:
                val = d.get("issue_number")
                if val is not None and str(val).isdigit():
                    candidates.append(str(val))
        if not candidates:
            raise RuntimeError("Upstream feed returned no valid issue numbers")
        latest_iss = max(candidates, key=int)
        now_ms = int(datetime.datetime.now().timestamp() * 1000)
        start_ms = (now_ms // 60000) * 60000
        live = {
            "current": {
                "issueNumber": str(int(latest_iss) + 1),
                "startTime": start_ms,
                "endTime": start_ms + 60000,
            }
        }
    return live, hist, sb


def run_analysis(save_pending=True):
    live, hist, sb = fetch_all_sources()

    merged = {}
    # Seed with full archived SQLite draws (up to 500) so n-grams & Hedge learn deeper
    for d in db.get_recent_draws(limit=500):
        merged[d["issue"]] = d
    if isinstance(sb, list):
        for d in sb:
            nd = normalize(d)
            merged[nd["issue"]] = nd
    for d in (hist.get("data") or {}).get("list") or hist.get("list") or []:
        nd = normalize(d)
        merged[nd["issue"]] = nd

    now_iso = datetime.datetime.now(TZ).isoformat()
    draws_before = db.count_draws()
    db.save_draws(list(merged.values()), now_iso)
    draws_after = db.count_draws()
    if draws_after > draws_before or not os.path.exists(DRAWS_CSV_PATH):
        db.export_draws_csv(DRAWS_CSV_PATH)

    all_draws_sorted = sorted(merged.values(), key=lambda d: d["issue"])
    draws = all_draws_sorted[-100:]
    if len(draws) < 10:
        raise RuntimeError(f"Too few draws fetched: {len(draws)}")

    cur = live.get("current") or {}
    cur_issue = str(cur.get("issueNumber"))
    latest = draws[-1]

    with _STATE_LOCK:
        all_settled = db.load_all_settled()
        pending_map = db.load_pending()
        settled_now = []
        already_settled = {r["issue"] for r in all_settled}
        for iss, pred in list(pending_map.items()):
            if iss in merged:
                if iss in already_settled:
                    db.delete_pending(iss)
                    del pending_map[iss]
                    continue
                actual = merged[iss]
                models_settled = {}
                pm = pred.get("models") or {}
                ad_p = pm.get("adaptive") or pred
                for mk in MODEL_KEYS:
                    mp = ad_p if mk == "adaptive" else pm.get(mk)
                    if not mp:
                        continue
                    bh = int(mp["bs"] == actual["bs"])
                    ch = int(mp["col"] == actual["col"])
                    nh = int(actual["n"] in mp["nums"])
                    models_settled[mk] = {
                        "pred_bs": mp["bs"],
                        "pred_col": mp["col"],
                        "pred_nums": mp["nums"],
                        "bs_conf": mp.get("bs_conf"),
                        "col_conf": mp.get("col_conf"),
                        "bs_hit": bh,
                        "col_hit": ch,
                        "num_hit": nh,
                        "bs_votes": mp.get("bs_votes") or {},
                        "col_votes": mp.get("col_votes") or {},
                        "bs_probs": mp.get("bs_probs") or {},
                        "col_probs": mp.get("col_probs") or {},
                    }
                    append_csv([
                        iss, mk, mp["bs"], actual["bs"], bh,
                        mp["col"], actual["col"], ch,
                        "-".join(map(str, mp["nums"])), actual["n"], nh,
                    ])

                ad_s = models_settled["adaptive"]
                rec = {
                    "issue": iss,
                    "pred_bs": ad_s["pred_bs"],
                    "actual_bs": actual["bs"],
                    "bs_hit": ad_s["bs_hit"],
                    "pred_col": ad_s["pred_col"],
                    "actual_col": actual["col"],
                    "col_hit": ad_s["col_hit"],
                    "pred_nums": ad_s["pred_nums"],
                    "actual_num": actual["n"],
                    "num_hit": ad_s["num_hit"],
                    "bs_votes": ad_s.get("bs_votes") or {},
                    "col_votes": ad_s.get("col_votes") or {},
                    "models": models_settled,
                    "settled_at": now_iso,
                }
                if db.insert_settled(rec, now_iso):
                    all_settled.append(rec)
                    already_settled.add(iss)
                    settled_now.append(rec)
                db.delete_pending(iss)
                del pending_map[iss]

        # ---- Run Model 1 (v3): AdaHedge + Meta-Fixed-Share + Exp4 + Temp Cal ----
        live_bs_scores, live_bs_hits = compute_live_feedback(
            all_settled, "adaptive", "bs_votes", "actual_bs", STRATEGIES
        )
        live_col_scores, live_col_hits = compute_live_feedback(
            all_settled, "adaptive", "col_votes", "actual_col", STRATEGIES
        )
        ad_bs_seq = [d["bs"] for d in all_draws_sorted]
        ad_col_seq = [d["col"] for d in all_draws_sorted]
        bs_seq = [d["bs"] for d in draws]
        col_seq = [d["col"] for d in draws]
        bs_pick, bs_conf, bs_w, bs_v, bs_hits, bs_meta = adaptive_ensemble(
            ad_bs_seq, ["Big", "Small"], draws=all_draws_sorted, return_meta=True
        )
        col_pick, col_conf, col_w, col_v, col_hits, col_meta = adaptive_ensemble(
            ad_col_seq, ["Red", "Green"], draws=all_draws_sorted, return_meta=True
        )
        top_nums = pick_numbers_adaptive(draws, bs_pick, col_pick)

        # ---- Run Model 2 (v2): Bayesian BMA + Kalman + Ljung-Box + G-test ----
        stats_pred = run_stats_model(all_draws_sorted, all_settled)

        # ---- Run Model 3 (v2): CTW (depth 6) + KT Patterns (last 200 draws) ----
        patterns_pred = run_patterns_model(all_draws_sorted, all_settled)

        # Lock ONLY the FIRST prediction per period across all 3 models
        if save_pending and cur_issue and cur_issue not in pending_map and cur_issue not in already_settled:
            new_pending = {
                "bs": bs_pick,
                "col": col_pick,
                "nums": top_nums,
                "bs_votes": dict(bs_v),
                "col_votes": dict(col_v),
                "created_at": now_iso,
                "models": {
                    "adaptive": {
                        "bs": bs_pick,
                        "bs_conf": round(bs_conf * 100, 1),
                        "col": col_pick,
                        "col_conf": round(col_conf * 100, 1),
                        "nums": top_nums,
                        "bs_votes": dict(bs_v),
                        "col_votes": dict(col_v),
                        "bs_probs": bs_meta["probs"],
                        "col_probs": col_meta["probs"],
                    },
                    "stats": {
                        "bs": stats_pred["bs"],
                        "bs_conf": stats_pred["bs_conf"],
                        "col": stats_pred["col"],
                        "col_conf": stats_pred["col_conf"],
                        "nums": stats_pred["nums"],
                        "detail": stats_pred["detail"],
                    },
                    "patterns": {
                        "bs": patterns_pred["bs"],
                        "bs_conf": patterns_pred["bs_conf"],
                        "col": patterns_pred["col"],
                        "col_conf": patterns_pred["col_conf"],
                        "nums": patterns_pred["nums"],
                        "detail": patterns_pred["detail"],
                        "bs_votes": patterns_pred["bs_votes"],
                        "col_votes": patterns_pred["col_votes"],
                        "bs_probs": patterns_pred["bs_probs"],
                        "col_probs": patterns_pred["col_probs"],
                    },
                },
            }
            db.save_pending_if_absent(cur_issue, new_pending)
            pending_map[cur_issue] = new_pending

        settled_snapshot = _compact_settled_history(all_settled)
        stats = summarize_stats(all_settled)
        model_stats = summarize_model_stats(all_settled)
        pending_pred = pending_map.get(cur_issue)
        db_draws_count = draws_after
        if not os.path.exists(LOG_PATH):
            db.export_history_csv(LOG_PATH)

    strategies = []
    for s in STRATEGIES:
        bh, bt = bs_hits[s]
        ch, ct = col_hits[s]
        lbh, lbt = live_bs_hits[s]
        lch, lct = live_col_hits[s]
        strategies.append({
            "name": s,
            "bs_vote": bs_v[s],
            "bs_weight": round(bs_w[s] * 100, 1),
            "bs_hit_rate": round(bh / bt * 100) if bt else None,
            "bs_miss_rate": round((bt - bh) / bt * 100) if bt else None,
            "bs_hits": bh,
            "bs_total": bt,
            "bs_live_hits": lbh,
            "bs_live_total": lbt,
            "col_vote": col_v[s],
            "col_weight": round(col_w[s] * 100, 1),
            "col_hit_rate": round(ch / ct * 100) if ct else None,
            "col_miss_rate": round((ct - ch) / ct * 100) if ct else None,
            "col_hits": ch,
            "col_total": ct,
            "col_live_hits": lch,
            "col_live_total": lct,
        })

    # Build locked-for-period model predictions payload
    pm_locked = (pending_pred or {}).get("models") or {}
    models_out = {
        "adaptive": {
            "label": MODEL_LABELS["adaptive"],
            "bs": (pm_locked.get("adaptive") or {}).get("bs", bs_pick),
            "col": (pm_locked.get("adaptive") or {}).get("col", col_pick),
            "nums": (pm_locked.get("adaptive") or {}).get("nums", top_nums),
            "bs_conf": (pm_locked.get("adaptive") or {}).get("bs_conf", round(bs_conf * 100, 1)),
            "col_conf": (pm_locked.get("adaptive") or {}).get("col_conf", round(col_conf * 100, 1)),
            "detail": (
                f"v4 Fast-AdaHedge · reg={bs_meta['regime']}/{col_meta['regime']} · "
                f"η={bs_meta['eta']:.2f}/{col_meta['eta']:.2f} · rst={bs_meta['resets']}/{col_meta['resets']} · "
                f"mLoc={bs_meta['local_m']:.2f}/{col_meta['local_m']:.2f} · n={len(all_draws_sorted)}"
            ),
            "meta": {"bs": bs_meta, "col": col_meta},
            "stats": model_stats["adaptive"],
            "locked": "adaptive" in pm_locked,
        },
        "stats": {
            "label": MODEL_LABELS["stats"],
            "bs": (pm_locked.get("stats") or {}).get("bs", stats_pred["bs"]),
            "col": (pm_locked.get("stats") or {}).get("col", stats_pred["col"]),
            "nums": (pm_locked.get("stats") or {}).get("nums", stats_pred["nums"]),
            "bs_conf": (pm_locked.get("stats") or {}).get("bs_conf", stats_pred["bs_conf"]),
            "col_conf": (pm_locked.get("stats") or {}).get("col_conf", stats_pred["col_conf"]),
            "detail": stats_pred["detail"],
            "meta": stats_pred["meta"],
            "stats": model_stats["stats"],
            "locked": "stats" in pm_locked,
        },
        "patterns": {
            "label": MODEL_LABELS["patterns"],
            "bs": (pm_locked.get("patterns") or {}).get("bs", patterns_pred["bs"]),
            "col": (pm_locked.get("patterns") or {}).get("col", patterns_pred["col"]),
            "nums": (pm_locked.get("patterns") or {}).get("nums", patterns_pred["nums"]),
            "bs_conf": (pm_locked.get("patterns") or {}).get("bs_conf", patterns_pred["bs_conf"]),
            "col_conf": (pm_locked.get("patterns") or {}).get("col_conf", patterns_pred["col_conf"]),
            "detail": patterns_pred["detail"],
            "bs_votes": patterns_pred["bs_votes"],
            "col_votes": patterns_pred["col_votes"],
            "bs_weights": patterns_pred["bs_weights"],
            "col_weights": patterns_pred["col_weights"],
            "stats": model_stats["patterns"],
            "locked": "patterns" in pm_locked,
        },
    }

    w_big = sum(1 for d in draws if d["bs"] == "Big")
    w_red = sum(1 for d in draws if d["col"] == "Red")
    w_violet = sum(1 for d in draws if "violet" in d["raw_color"])

    return {
        "generated_at": datetime.datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S IST"),
        "db_draws": db_draws_count,
        "open_issue": cur_issue,
        "open_start_ms": cur.get("startTime"),
        "open_end_ms": cur.get("endTime"),
        "open_window": f"{fmt_ts(cur.get('startTime'))} – {fmt_ts(cur.get('endTime'))}",
        "window_from": draws[0]["issue"],
        "window_to": latest["issue"],
        "window_size": len(draws),
        "window_summary": {
            "big": w_big,
            "small": len(draws) - w_big,
            "red": w_red,
            "green": len(draws) - w_red,
            "violet": w_violet,
        },
        "latest_settled": latest,
        "prediction": {
            "issue": cur_issue,
            "bs": models_out["adaptive"]["bs"],
            "col": models_out["adaptive"]["col"],
            "nums": models_out["adaptive"]["nums"],
            "bs_conf": models_out["adaptive"]["bs_conf"],
            "col_conf": models_out["adaptive"]["col_conf"],
            "locked": bool(pending_pred),
        },
        "models": models_out,
        "model_stats": model_stats,
        "streaks": {
            "bs": compute_streak(bs_seq),
            "col": compute_streak(col_seq),
        },
        "strategies": strategies,
        "recent_draws": list(reversed(draws[-30:])),
        "newly_settled": settled_now,
        "stats": stats,
        "settled_history": settled_snapshot,
    }


def main():
    r = run_analysis(save_pending=True)
    lat = r["latest_settled"]
    print(f"## WinGo_1M Multi-Model Report ({r['generated_at']})")
    print(f"- **Open period:** `{r['open_issue']}` ({r['open_window']})")
    print(f"- **Latest settled:** `{lat['issue']}` → **`{lat['n']}`** · **{lat['bs']}** · **{lat['col']}** (`{lat['ec']}`)")
    print(f"- **Window analyzed:** `{r['window_from']}` → `{r['window_to']}` ({r['window_size']} draws)")
    print()

    print("### 3 Prediction Models Side-by-Side")
    print("| Model | Next Call | Top Digits | Live Size Hit/Miss | Live Color Hit/Miss |")
    print("| --- | --- | --- | --- | --- |")
    for mk in MODEL_KEYS:
        m = r["models"][mk]
        ms = m["stats"]
        sz = f"{ms['bs_hit_rate']}% / {ms['bs_miss_rate']}% ({ms['total']})" if ms["total"] else "—"
        cl = f"{ms['col_hit_rate']}% / {ms['col_miss_rate']}% ({ms['total']})" if ms["total"] else "—"
        print(f"| **{m['label']}** | **{m['bs']}** ({m['bs_conf']}%) / **{m['col']}** ({m['col_conf']}%) | {m['nums']} | {sz} | {cl} |")
    print()
    print("> *Note: All 3 models auto-adjust from recent history and live hit/miss feedback, but WinGo draws are independent — monitor real hit/miss rates above and do not rely on this for betting.*")


if __name__ == "__main__":
    main()
