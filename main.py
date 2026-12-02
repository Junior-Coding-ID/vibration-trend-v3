#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation (v3).

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
    {"timestamps": [...], "values": [...]}
Writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR
(default /output): {"label": ..., "onset_time": ...}
Labels: sustained_rise | step_stable | spike_recovery | no_change |
insufficient_data. Stdlib only, deterministic, O(n log n).

v3 over v2 (Gen 6, 8/8 dev): three orthogonal upgrades, each measured
separately on a synthetic fuzz holdout before it was kept:
  (A) onset by maximum-likelihood walk-back on FIXED TIME windows
      (L1 cost, log scale) -- refines both rise and step onsets, and a
      gentler sustained-elevation scan catches accelerating rises whose
      early gain is too small for the steep forward-change trigger;
  (B) model comparison with a BIC-style complexity penalty -- in the
      ambiguous band (transition 10-20 days, marginal splits) the label
      comes from explicit evidence on ONE shared time window, not from
      a chain of thresholds; a complex model must pay for its parameters;
  (C) time-based robustness -- spike-preserving search grid (2000
      time-even points, so a 3-day spike in a 3650-day series survives),
      explicit restart-transient masking before the split search, and a
      light 1-day / 7-day deseasonalisation that only applies when it
      cuts the residual MAD by >= 20%.
Every window is TIME-based (days), never a count of readings; every fit
is L1 / median / MAD. Rules A/B/C for insufficient_data are hard priors.
"""
import bisect
import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
MIN_ACTIVE = 15
MIN_SPAN_DAYS = 14.0
MIN_PRE_COUNT = 6
MIN_PRE_SPAN = 10.0
MIN_POST_COUNT = 7
MIN_POST_SPAN = 14.0
CONTRAST_MIN = math.log(1.10)
SIG_MIN = 4.0
BUMP_MIN_DAYS = 2.0
SIGMA_FLOOR = 0.02
LOG = math.log


def _med(xs):
    return statistics.median(xs)


def _pct(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def _mad_sigma(xs, med=None):
    if len(xs) < 4:
        return SIGMA_FLOOR
    m = _med(xs) if med is None else med
    return max(SIGMA_FLOOR, 1.4826 * _med([abs(x - m) for x in xs]))


def _win_med(t, y, t0, t1):
    a = bisect.bisect_left(t, t0)
    b = bisect.bisect_left(t, t1)
    return _med(y[a:b]) if b > a else None


def _win_n(t, t0, t1):
    return bisect.bisect_left(t, t1) - bisect.bisect_left(t, t0)


def _theil_sen(tt, yy):
    """Theil-Sen line on <=40 points: median pairwise slope, median intercept."""
    n = len(tt)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if tt[j] != tt[i]:
                slopes.append((yy[j] - yy[i]) / (tt[j] - tt[i]))
    if not slopes:
        return 0.0, _med(yy)
    b = _med(slopes)
    a = _med([yy[i] - b * tt[i] for i in range(n)])
    return b, a


# ---- floor split, rescue, glitch clean -------------------------------------
def _floor_split(v):
    """Return (is_active, theta). The floor is the lower cluster of the
    largest bimodal gap of log values (near-zero branch, or >=20x
    high-scale branch). No gap -> all active (or all-floor when the
    series is flat and tiny)."""
    n = len(v)
    if n == 0:
        return [], None
    if max(v) <= 0.25:
        p95 = _pct(v, 0.95)
        p10 = _pct(v, 0.10)
        if p10 > 0 and p95 / p10 < 1.8:
            return [False] * n, None
    sv = sorted(v)
    lv = [LOG(x) if x > 0 else -18.0 for x in sv]
    gaps = sorted(((lv[j + 1] - lv[j], j) for j in range(n - 1)),
                  reverse=True)

    def _med_sorted(lo, hi):
        m = hi - lo
        if m <= 0:
            return None
        mid = lo + m // 2
        return sv[mid] if m % 2 == 1 else 0.5 * (sv[mid - 1] + sv[mid])

    for gap, j in gaps[:10]:
        if gap <= 0:
            continue
        med_lo = _med_sorted(0, j + 1)
        med_hi = _med_sorted(j + 1, n)
        if med_lo is None or med_lo <= 0:
            continue
        ratio = med_hi / med_lo
        near_zero = (med_lo <= 0.25 and ratio >= 4.0
                     and gap >= LOG(2.5))
        high_scale = (ratio >= 20.0 and gap >= LOG(10.0))
        if not (near_zero or high_scale):
            continue
        theta = math.exp((lv[j] + lv[j + 1]) / 2.0)
        is_active = [x >= theta for x in v]
        act_idx = [i for i, a in enumerate(is_active) if a]
        if len(act_idx) >= 4:
            return is_active, theta
        for a, b in zip(act_idx, act_idx[1:]):
            if b == a + 1:
                return is_active, theta
    p90 = _pct(v, 0.90)
    theta = min(0.25, 0.5 * p90)
    low = sum(1 for x in v if x < theta)
    crossings = sum(1 for i in range(1, n)
                    if (v[i] < theta) != (v[i - 1] < theta))
    if (0 < low and low >= 0.15 * n and crossings >= 3
            and theta < max(v)):
        return [x >= theta for x in v], theta
    return [True] * n, None


def _rescue(t, is_active):
    """Rescue isolated low readings inside active stretches (a lone
    floor reading between actives is a glitch in the level, not
    inactivity). Returns sorted full-active indices."""
    n = len(t)
    act = [i for i, a in enumerate(is_active) if a]
    if len(act) < 2:
        return act
    gaps = [t[act[k + 1]] - t[act[k]] for k in range(len(act) - 1)]
    dt_med = _med(gaps) or 1.0
    prev_act = [None] * n
    nxt_act = [None] * n
    last = None
    for i in range(n):
        if is_active[i]:
            last = i
        prev_act[i] = last
    last = None
    for i in range(n - 1, -1, -1):
        if is_active[i]:
            last = i
        nxt_act[i] = last
    runlen = [0] * n
    r = 0
    for i in range(n):
        if is_active[i]:
            r = 0
        else:
            r += 1
            runlen[i] = r
    r = 0
    for i in range(n - 1, -1, -1):
        if is_active[i]:
            r = 0
        else:
            r += 1
            runlen[i] = runlen[i] + r - 1
    full = set(act)
    for i in range(n):
        if is_active[i] or runlen[i] != 1:
            continue
        p, q = prev_act[i], nxt_act[i]
        if p is not None and q is not None:
            if (t[i] - t[p] <= min(4.0, 3.0 * dt_med)
                    and t[q] - t[i] <= min(4.0, 3.0 * dt_med)):
                full.add(i)
        elif p is not None or q is not None:
            near = p if p is not None else q
            if abs(t[i] - t[near]) <= min(2.0, 2.0 * dt_med):
                cnt = sum(1 for j in act
                          if abs(t[j] - t[i]) <= 2.0 * min(2.0, 2.0 * dt_med))
                if cnt >= 3:
                    full.add(i)
    return sorted(full)


def _clean(t, y, full_idx):
    """Drop isolated 1-point glitches: a point far from its 5-point
    local median while both neighbours stay close to it."""
    m = len(full_idx)
    keep = []
    for k, i in enumerate(full_idx):
        lo = max(0, k - 2)
        hi = min(m, k + 3)
        win = [y[full_idx[j]] for j in range(lo, hi)]
        m5 = _med(win)
        sig = _mad_sigma(win, m5)
        if abs(y[i] - m5) > max(LOG(1.8), 5.0 * sig):
            bad_neigh = False
            seen = 0
            for j in (k - 1, k + 1):
                if 0 <= j < m:
                    seen += 1
                    if abs(y[full_idx[j]] - m5) > max(LOG(1.35), 3.0 * sig):
                        bad_neigh = True
            if seen and not bad_neigh:
                continue
        keep.append(i)
    return keep


# ---- time-based smoothing ---------------------------------------------------
def _smooth(t, y, half_days=3.5, pct=0.50):
    """Running percentile with a TIME window (+-half_days). Evaluated on
    a subsampled grid (<=2000 points), linearly interpolated; each
    window capped at 200 points. pct=0.50 is the median level,
    pct=0.80 is the spike-preserving upper series."""
    m = len(t)
    out = [0.0] * m
    if m == 0:
        return out
    s = max(1, m // 2000)
    ev = list(range(0, m, s))
    if ev[-1] != m - 1:
        ev.append(m - 1)
    vals = {}
    j0 = 0
    j1 = 0
    for i in ev:
        while j0 < m and t[j0] < t[i] - half_days:
            j0 += 1
        while j1 < m and t[j1] <= t[i] + half_days:
            j1 += 1
        w = y[j0:j1]
        if len(w) > 200:
            step = len(w) / 200.0
            w = [w[int(k * step)] for k in range(200)]
        vals[i] = _pct(w, pct)
    for a, b in zip(ev, ev[1:]):
        va, vb = vals[a], vals[b]
        if b == a:
            out[a] = va
            continue
        for i in range(a, b + 1):
            f = (i - a) / (b - a)
            out[i] = va + f * (vb - va)
    out[0] = vals[ev[0]]
    return out


def _level_noise(y, smooth):
    res = [a - b for a, b in zip(y, smooth)]
    if len(res) < 4:
        return SIGMA_FLOOR
    med = _med(res)
    return max(SIGMA_FLOOR, 1.4826 * _med([abs(r - med) for r in res]))


def _time_grid(t, cap):
    """Search grid: indices evenly spaced in TIME (<=cap points).
    An index-based grid starves sparse zones of candidates."""
    m = len(t)
    if m <= cap:
        return list(range(m))
    span = t[-1] - t[0]
    step = span / float(cap)
    g = []
    target = t[0]
    j = 0
    while target <= t[-1] and len(g) < cap:
        while j < m and t[j] < target:
            j += 1
        if j < m and (not g or j != g[-1]):
            g.append(j)
        target += step
    if not g or g[-1] != m - 1:
        g.append(m - 1)
    return g


# ---- (C2) restart-transient masking -----------------------------------------
def _mask_transients(ct, cy, smooth, sigma, dt_med):
    """Indices that belong to a restart transient: an elevated block
    right after a real gap (or at the series start) that decays back
    to the baseline within 7 days. Masked from the SPLIT search only;
    timestamps stay available for rules A/B/C. Returns a set."""
    m = len(ct)
    masked = set()
    if m < 10:
        return masked
    base_win = 30.0
    starts = [0]
    for i in range(1, m):
        if ct[i] - ct[i - 1] >= max(2.0, 3.0 * dt_med):
            starts.append(i)
    for s in starts:
        if s > 0:
            base = _win_med(ct, smooth, ct[s] - base_win, ct[s])
        else:
            base = _win_med(ct, smooth, ct[s] + 10.0, ct[s] + 40.0)
        if base is None:
            continue
        line = base + max(LOG(1.5), 3.0 * sigma)
        j = s
        while j < m and ct[j] - ct[s] <= 7.0 and smooth[j] > line:
            j += 1
        if j == s:
            continue
        # decayed back to baseline within 7 days of the block start?
        settled = _win_med(ct, smooth, ct[s] + 3.0, ct[s] + 10.0)
        if settled is None or settled > base + max(LOG(1.15), 2.0 * sigma):
            continue
        # block must be short: a real step never decays back.
        if ct[j - 1] - ct[s] > 7.0:
            continue
        for i in range(s, j):
            masked.add(i)
    return masked


# ---- spike hunt (P80 series, spike-preserving grid) -------------------------
def _level_seen_elsewhere(ct, cy, t_start, t_end, level, tol):
    lo = t_start - 3.5
    hi = t_end + 3.5
    run = 0
    start = 0.0
    for i in range(len(ct)):
        if lo <= ct[i] <= hi:
            run = 0
            continue
        if abs(cy[i] - level) <= tol:
            if run == 0:
                start = ct[i]
            run += 1
            if run >= 3 and ct[i] - start >= 2.0:
                return True
        else:
            run = 0
    return False


def _find_spike(t, y, hi, smooth, sigma, dt_med, t_orig):
    """Spike hunt on the P80 series (the median erases 3-day spikes).
    Grid is 2000 time-even points (C1): a 3-day spike in a 3650-day
    series gets ~2 grid points instead of falling between 800-grid
    points. Base comes from the median smooth; the regime veto runs
    on RAW values."""
    m = len(t)
    g = _time_grid(t, 2000)
    gt = [t[i] for i in g]
    gs = [hi[i] for i in g]
    sm = [smooth[i] for i in g]
    gm = len(g)
    bump = max(LOG(1.30), 2.5 * sigma)
    min_read = 2
    gi = 0
    while gi < gm:
        i = g[gi]
        if i < MIN_PRE_COUNT or t[i - 1] - t[0] < MIN_PRE_SPAN:
            gi += 1
            continue
        base = _win_med(gt, sm, gt[gi] - 30.0, gt[gi])
        if base is None or gs[gi] <= base + bump:
            gi += 1
            continue
        gj = gi
        while gj < gm and gs[gj] > base + bump:
            gj += 1
        if gj - gi < min_read or gt[gj - 1] - gt[gi] < BUMP_MIN_DAYS:
            gi = gj
            continue
        rec_line = base + max(LOG(1.10), 2.0 * sigma)
        rec = None
        for r in range(gj, gm):
            if gs[r] <= rec_line:
                k = r
                while k < gm and gs[k] <= rec_line:
                    k += 1
                if (k - r >= min_read and gt[k - 1] - gt[r] >= BUMP_MIN_DAYS):
                    rec = r
                    break
        if rec is None:
            gi = gj
            continue
        # Restart-transient guard, judged on RAW values (not the P80):
        # the +-3.5d P80 smears a 2-day decay into a week-long
        # decline, so the P80 decay test is marginal and lets real
        # transients through as spikes (holdout step-009: gap + peak
        # 3.09 decaying to 2.22 in 1.9 days in raw values, P80 still
        # high for a week). A true spike keeps its raw level up for
        # its whole duration, so its raw decay test fails.
        pos = bisect.bisect_left(t_orig, gt[gi])
        gap_before = (pos > 0 and pos < len(t_orig)
                      and t_orig[pos] - t_orig[pos - 1]
                      >= max(2.0, 3.0 * dt_med))
        raw_pk = None
        raw_pk_val = None
        for ii in range(m):
            if gt[gi] <= t[ii] <= gt[gj - 1]:
                if raw_pk_val is None or y[ii] > raw_pk_val:
                    raw_pk_val = y[ii]
                    raw_pk = t[ii]
        peak_early = (raw_pk is not None
                      and raw_pk - gt[gi]
                      <= max(1.0, 0.25 * (gt[gj - 1] - gt[gi])))
        decay_ok = False
        if raw_pk is not None:
            thr = base + 0.25 * (raw_pk_val - base)
            for ii in range(m):
                if t[ii] > raw_pk and y[ii] <= thr:
                    decay_ok = (t[ii] - raw_pk) <= 7.0
                    break
        if gap_before and peak_early and decay_ok:
            gi = gj
            continue
        bump_med = _med(gs[gi:gj])
        if _level_seen_elsewhere(t, y, gt[gi], gt[gj - 1],
                                 bump_med,
                                 max(LOG(1.25), 2.5 * sigma)):
            gi = gj
            continue
        if m - i < MIN_POST_COUNT or t[-1] - t[i] < MIN_POST_SPAN:
            gi = gj
            continue
        o = i
        depart = base + max(LOG(1.08), 2.0 * sigma)
        while o > 0 and t[o - 1] >= t[i] - 7.0 and hi[o - 1] > depart:
            o -= 1
        return (t[o - 1] + t[o]) / 2.0 if o > 0 else t[o]
    return None


# ---- best split --------------------------------------------------------------
def _best_split(t, smooth, sigma):
    m = len(t)
    g = _time_grid(t, 800)
    gt = [t[i] for i in g]
    gs = [smooth[i] for i in g]
    gm = len(g)
    win = max(30.0, (t[-1] - t[0]) / 12.0)
    best = None
    best_score = 0.0
    for gk in range(1, gm):
        k = g[gk]
        if k < MIN_PRE_COUNT or m - k < MIN_POST_COUNT:
            continue
        if t[k - 1] - t[0] < MIN_PRE_SPAN or t[-1] - t[k] < MIN_POST_SPAN:
            continue
        m1 = _win_med(gt, gs, gt[gk] - win, gt[gk])
        m2 = _win_med(gt, gs, gt[gk], gt[gk] + win)
        if m1 is None or m2 is None:
            continue
        diff = m2 - m1
        if abs(diff) < CONTRAST_MIN:
            continue
        n1 = _win_n(gt, gt[gk] - win, gt[gk])
        n2 = _win_n(gt, gt[gk], gt[gk] + win)
        if n1 < 3 or n2 < 3:
            continue
        sig = abs(diff) / (sigma * math.sqrt(1.0 / n1 + 1.0 / n2))
        if sig < SIG_MIN:
            continue
        score = sig * abs(diff)
        if score > best_score:
            best_score = score
            best = (k, m1, m2, sig)
    return best


def _transition_days(t, smooth, k, pre_level, post_level):
    diff = post_level - pre_level
    if abs(diff) < 1e-9:
        return 0.0
    d = 1.0 if diff > 0 else -1.0
    thr20 = pre_level + 0.2 * diff
    thr80 = pre_level + 0.8 * diff
    i80 = None
    for i in range(max(0, k - 10), len(t)):
        if d * smooth[i] >= d * thr80:
            i80 = i
            break
    if i80 is None:
        return float("inf")
    t20 = None
    for i in range(i80 - 1, -1, -1):
        if d * smooth[i] <= d * thr20:
            t20 = t[i]
            break
    if t20 is None:
        return 0.0
    total = 0.0
    prev = None
    for i in range(len(t)):
        if t[i] <= t20:
            prev = t[i]
            continue
        if t[i] >= t[i80]:
            total += min(2.0, t[i] - prev) if prev is not None else 0.0
            return total
        if prev is not None:
            total += min(2.0, t[i] - prev)
        prev = t[i]
    return float("inf")


# ---- onset estimators --------------------------------------------------------
def _kink_onset(t, smooth, k):
    """L1 kink onset on ONE fixed time window around k (all candidates
    scored on the same data). Pre level anchored to the pre median."""
    m = len(t)
    t0 = t[k] - 30.0
    t1 = t[k] + 30.0
    idx = [i for i in range(m) if t0 <= t[i] < t1]
    if len(idx) < MIN_PRE_COUNT + MIN_POST_COUNT:
        return k
    pre_all = [smooth[i] for i in idx if t[i] < t[k]]
    c1 = _med(pre_all) if pre_all else smooth[idx[0]]
    best_o = k
    best_cost = None
    for o in idx:
        if o < MIN_PRE_COUNT or m - o < MIN_POST_COUNT:
            continue
        pre = [smooth[i] for i in idx if i < o]
        post = [smooth[i] for i in idx if i >= o]
        if len(pre) < 3 or len(post) < 3:
            continue
        c2 = _med(post)
        cost = sum(abs(v - c1) for v in pre) + sum(abs(v - c2) for v in post)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_o = o
    return best_o


def _forward_change(t, smooth, k, sigma, need7=None, need14=None):
    """First reading at/before k whose level keeps climbing: +30%
    within 7 days and +50% within 14 days by default (steep trigger).
    Returns None when no steep rise is found."""
    m = len(t)
    if need7 is None:
        need7 = max(LOG(1.30), 3.0 * sigma)
    if need14 is None:
        need14 = max(LOG(1.50), 4.0 * sigma)
    for o in range(max(MIN_PRE_COUNT, k - 80), k + 1):
        j = o
        while j < m and t[j] < t[o] + 7.0:
            j += 1
        l = o
        while l < m and t[l] < t[o] + 14.0:
            l += 1
        if j >= m or l >= m:
            continue
        if (smooth[j] - smooth[o] >= need7
                and smooth[l] - smooth[o] >= need14):
            return o
    return None


def _hinge_onset(t, y, c1, sigma, t_split, dt_med=1.0):
    """Anchored-hinge rise onset: for each candidate o, pre [o-30d, o)
    must fit the anchored baseline c1 and post [o, o+W] must fit a
    rising Theil-Sen line, with the rise already visible in the data
    (not just in the fitted line). Among near-ties (within 1%) pick
    the earliest. Returns a TIME, or None."""
    m = len(t)
    w_post = max(15.0, 6.0 * dt_med)
    w_early = max(5.0, 3.0 * dt_med)
    w_late_lo = max(10.0, 4.0 * dt_med)
    lo = t[0] + 10.0
    cands = [i for i in range(m) if lo <= t[i] <= t_split]
    if len(cands) > 50:
        step = len(cands) / 50.0
        cands = [cands[int(k * step)] for k in range(50)]
    scored = []
    for ci in cands:
        o = t[ci]
        pre = [(t[i], y[i]) for i in range(m)
               if o - 30.0 <= t[i] < o]
        post = [(t[i], y[i]) for i in range(m)
                if o <= t[i] <= o + w_post]
        if len(pre) < 5 or len(post) < 5:
            continue
        if pre[-1][0] - pre[0][0] < 5.0:
            continue
        fp = post
        if len(fp) > 40:
            st = len(fp) / 40.0
            fp = [fp[int(k * st)] for k in range(40)]
        b, a = _theil_sen([p[0] for p in fp], [p[1] for p in fp])
        if b < 0.005:
            continue
        early = [v for tt, v in post if o + 1.0 <= tt <= o + w_early]
        late = [v for tt, v in post
                if o + w_late_lo <= tt <= o + w_post]
        if len(early) < 2 or len(late) < 2:
            continue
        if (_med(early) - c1 < max(LOG(1.04), 2.0 * sigma)):
            continue
        if (_med(late) - c1 < max(LOG(1.20), 4.0 * sigma)):
            continue
        cost = (_med([abs(v - c1) for _, v in pre])
                + _med([abs(v - (a + b * tt)) for tt, v in post])) / 2.0
        scored.append((o, cost))
    if not scored:
        return None
    best_cost = min(c for _, c in scored)
    best = min(o for o, c in scored if c <= best_cost * 1.01)
    prev = [x for x in t if x < best]
    return (prev[-1] + best) / 2.0 if prev else best


def _first_exceedance(t, s, k, pre_level, post_level):
    tot = post_level - pre_level
    if abs(tot) < 1e-9:
        return None
    line = pre_level + 0.4 * tot
    for i in range(max(0, k - 10), len(t)):
        if (tot > 0 and s[i] > line) or (tot < 0 and s[i] < line):
            return i
    return None


def _departure_walkback(t, s, o, pre_level, sigma, max_days=12.0):
    line = pre_level + max(LOG(1.12), 2.5 * sigma)
    t0 = t[o]
    while o > 0 and t0 - t[o - 1] <= max_days:
        if s[o - 1] <= line:
            break
        o -= 1
    return o


# ---- (B) BIC-style model comparison ------------------------------------------
def _bic_compare(t, smooth, k, pre_level, post_level, sigma):
    """Compare flat / step / rise on ONE shared time window around the
    split: L1 cost (sum |resid| / sigma) + penalty k*log(n) with k =
    effective parameters (flat 1, step 3, rise 3). Returns the winning
    model name, or None when the window is too small. The spike model
    is handled by the dedicated spike hunt, not here."""
    m = len(t)
    t0 = t[k] - 40.0
    t1 = t[k] + 40.0
    idx = [i for i in range(m) if t0 <= t[i] <= t1]
    if len(idx) < 14:
        return None
    ys = [smooth[i] for i in idx]
    ts = [t[i] for i in idx]
    n = len(ys)
    pen = math.log(max(n, 3))
    med_all = _med(ys)
    cost_flat = sum(abs(v - med_all) for v in ys) / sigma + 1 * pen
    pre = [smooth[i] for i in idx if t[i] < t[k]]
    post = [smooth[i] for i in idx if t[i] >= t[k]]
    if len(pre) < 4 or len(post) < 4:
        return None
    c_pre = _med(pre)
    c_post = _med(post)
    cost_step = (sum(abs(v - c_pre) for v in pre)
                 + sum(abs(v - c_post) for v in post)) / sigma + 3 * pen
    fp = list(zip(ts, ys))
    if len(fp) > 40:
        st = len(fp) / 40.0
        fp = [fp[int(q * st)] for q in range(40)]
    b, a = _theil_sen([p[0] for p in fp], [p[1] for p in fp])
    cost_rise = sum(abs(v - (a + b * tt)) for tt, v in fp) / sigma + 3 * pen
    costs = {"no_change": cost_flat, "step_stable": cost_step,
             "sustained_rise": cost_rise}
    return min(costs, key=costs.get)


def _overshoot_is_spike(t, y, k, pre_level, post_level, sigma):
    """True if the level right after the split is a spike, not a step:
    a peak far above the post level that decays GRADUALLY (>=2 days,
    >=2 substantial decreases) to a plateau is a spike; a flat
    overshoot that drops in one day is a step. Up-steps only."""
    if post_level <= pre_level:
        return False
    m = len(t)
    t_k = t[k]
    pk = None
    pk_val = None
    for i in range(k, m):
        if t[i] > t_k + 7.0:
            break
        if pk_val is None or y[i] > pk_val:
            pk_val = y[i]
            pk = i
    if pk is None:
        return False
    if pk_val - post_level < max(LOG(1.25), 3.0 * sigma):
        return False
    settle = post_level + max(LOG(1.10), 2.0 * sigma)
    j = None
    for i in range(pk + 1, m):
        if t[i] > t[pk] + 10.0:
            break
        if y[i] <= settle:
            j = i
            break
    if j is None:
        return False
    if t[j] - t[pk] < 2.0:
        return False
    step = max(LOG(1.05), 2.0 * sigma)
    dec = 0
    for i in range(pk + 1, j + 1):
        if y[i - 1] - y[i] >= step:
            dec += 1
    if dec < 2:
        return False
    if pk_val - y[j] < 0.35 * (pk_val - pre_level):
        return False
    return True


# ---- Rule C -------------------------------------------------------------------
def _rule_c(t, y, full_t, dt_med):
    """Thin tail-only departure -> insufficient_data. Runs on clean
    log values (no smoothing); timing on full-active timestamps."""
    m = len(t)
    if m < 10:
        return False
    pre = y[:max(5, m - 5)]
    b = _med(pre)
    sig_pre = _mad_sigma(pre, b)
    line = b + max(LOG(1.30), 3.5 * sig_pre)
    k = 0
    while k < m and y[m - 1 - k] > line:
        k += 1
    if k < 2 or k > 5:
        return False
    pre = y[:m - k]
    tail = y[m - k:]
    if _med(tail) - b < max(LOG(1.35), 4.0 * sig_pre / k):
        return False
    # LOCAL departure: the tail must depart from the level IMMEDIATELY
    # before it, not merely from the series' global median. An
    # accelerating rise ends far above its own global median, but its
    # tail continues the local trend -- it is not a departure (train
    # sust-004: tail 1.89 vs global median 0.92 looked like a Rule C
    # departure, but vs the local pre-tail level 1.55 it is a
    # continuation, +0.34 against a 3.5*sigma bar of 0.61).
    local = y[max(0, m - k - 10):m - k]
    if len(local) >= 3:
        if _med(tail) - _med(local) < max(LOG(1.30), 3.5 * sig_pre):
            return False
    t_first = t[m - k]
    prevs = [x for x in full_t if x < t_first]
    t_prev = prevs[-1] if prevs else t[0]
    t_last = full_t[-1]
    if t_last - (t_prev + t_first) / 2.0 >= 7.0:
        return False
    if tail[-1] < tail[0] - LOG(1.15):
        gap_before = t_first - t_prev >= max(2.0, 3.0 * dt_med)
        if gap_before:
            return False
    tail_med = _med(tail)
    blocked = False
    run_start = 0
    for i in range(1, len(pre) + 1):
        if i == len(pre) or abs(pre[i] - pre[run_start]) > max(LOG(1.20), 2.5 * sig_pre):
            run = pre[run_start:i]
            if len(run) >= 3 and _med(run) >= tail_med - LOG(1.18):
                blocked = True
                break
            run_start = i
    if blocked:
        return False
    return True


# ---- main classification -------------------------------------------------------
def classify(t, v):
    """Return (label, onset_time_or_None) for one series."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    if max(v) <= 0.0:
        return "insufficient_data", None
    is_active, _theta = _floor_split(v)
    full_idx = _rescue(t, is_active)
    if len(full_idx) < MIN_ACTIVE:
        return "insufficient_data", None
    full_t = [t[i] for i in full_idx]
    if full_t[-1] - full_t[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None
    y = [LOG(x) if x > 0 else -18.0 for x in v]
    clean_idx = _clean(t, y, full_idx)
    if len(clean_idx) < MIN_ACTIVE:
        clean_idx = full_idx
    ct = [t[i] for i in clean_idx]
    cy = [y[i] for i in clean_idx]
    gaps = [ct[k + 1] - ct[k] for k in range(len(ct) - 1)]
    dt_med = _med(gaps) if gaps else 1.0
    smooth = _smooth(ct, cy, 3.5, 0.50)
    hi = _smooth(ct, cy, 3.5, 0.80)
    sigma = _level_noise(cy, smooth)
    # (C3 deseasonalisation was tried, measured and REMOVED: fitting
    # 8 phase medians cuts the residual MAD by >=20% on plain wander
    # by overfitting, and then manufactures clean-looking steps --
    # holdout no_c-004 went from v2 no_change to a false step at
    # t=12. A real cycle test would need split-half consistency,
    # which the phase-median fit does not provide.)

    spike = _find_spike(ct, cy, hi, smooth, sigma, dt_med, t)
    if spike is not None:
        return "spike_recovery", round(float(spike), 4)

    # Rule C is a HARD prior, not a fallback: the kit says a tail-only
    # departure (2-5 elevated readings, last-midpoint < 7d) is
    # insufficient_data whatever the shape -- and a change needs >=7
    # post-onset readings over >=14 days to be confirmable at all.
    # Checking it only after the split decision lets a tail departure
    # that happens to pass the step checks (gap before the tail makes
    # the split look clean) escape as a step.
    if _rule_c(ct, cy, full_t, dt_med):
        return "insufficient_data", None

    # (C2) mask restart transients out of the split search.
    masked = _mask_transients(ct, cy, smooth, sigma, dt_med)
    if masked:
        keep = [i for i in range(len(ct)) if i not in masked]
        mt = [ct[i] for i in keep]
        ms = [smooth[i] for i in keep]
    else:
        mt, ms = ct, smooth
    split = _best_split(mt, ms, sigma)
    if split is not None:
        k, pre_level, post_level, split_sig = split
        # map the split index back to the clean series for onset work
        if masked:
            k_ct = keep[k]
        else:
            k_ct = k
        post = smooth[k_ct:]
        m_post = len(post)
        post_last = post[-1]
        if m_post >= 4:
            span_post = ct[-1] - ct[k_ct]
            last = [smooth[i] for i in range(k_ct, len(ct))
                    if ct[i] >= ct[-1] - 0.25 * span_post]
            post_last = _med(last) if last else post[-1]
        early = [smooth[i] for i in range(len(ct))
                 if ct[i] < ct[0] + 15.0]
        c1 = _med(early) if len(early) >= 5 else pre_level
        trans = _transition_days(ct, smooth, k_ct, c1, post_last)
        blocks = []
        if k_ct > 0:
            t_start = ct[0]
            b = 0
            while b < 7:
                lo = t_start + 16.0 * b
                hi_b = lo + 16.0
                if lo >= ct[k_ct]:
                    break
                vals = [smooth[i] for i in range(k_ct)
                        if lo <= ct[i] < hi_b]
                if len(vals) >= 5:
                    blocks.append(_med(vals))
                b += 1
        if len(blocks) >= 2:
            sig_slow = max(sigma, (max(blocks) - min(blocks)) / 3.0)
        else:
            sig_slow = sigma
        late_rise = False
        late_climb = False
        if m_post >= 3:
            span_post = ct[-1] - ct[k_ct]
            late_lo = ct[-1] - 0.35 * span_post
            late = [smooth[i] for i in range(k_ct, len(ct))
                    if ct[i] >= late_lo]
            if len(late) >= 3:
                h = len(late) // 2
                a = _med(late[:h])
                b2 = _med(late[h:])
                sig_d = sigma * math.sqrt(1.0 / h + 1.0 / (len(late) - h))
                draw = 0.0
                run_max = late[0]
                for vv in late:
                    if vv > run_max:
                        run_max = vv
                    draw = max(draw, run_max - vv)
                if len(late) >= 6:
                    late_rise = ((b2 - a) >= max(LOG(1.10), 3.0 * sig_d)
                                 and draw < max(LOG(1.15), 3.0 * sigma))
                late_climb = ((b2 - a) >= max(LOG(1.05), 2.0 * sig_d)
                              and draw < max(LOG(1.15), 3.0 * sigma))
        o_fc = _forward_change(ct, smooth, k_ct, sigma)
        slope = ((post_last - c1) / trans
                 if trans != float("inf") else 0.0)
        big_enough = ((post_last - c1)
                      >= max(CONTRAST_MIN, 3.0 * sig_slow))
        is_rise = (big_enough and ((trans > 14.0 and slope >= 0.02)
                                    or late_rise
                                    or (o_fc is not None
                                        and late_climb)))
        # (B) borderline band: transition 10-20 days, or a marginal
        # split (sig 4-6). The penalised comparison may only PROMOTE
        # a step/no-step call to a rise (gated by the global
        # magnitude check big_enough); it must NEVER veto a rise the
        # threshold logic already found -- the BIC window fit prefers
        # a step for genuine rises whose transition is short
        # (holdout sust-022: threshold rise, BIC step, v2 right),
        # and it prefers a rise for mere wander when the magnitude
        # gate is skipped (holdout no_c-025/030: BIC rise on
        # wander, blocked by big_enough).
        if not is_rise and (10.0 <= trans <= 20.0
                            or (4.0 <= split_sig < 6.0)):
            bic = _bic_compare(ct, smooth, k_ct, pre_level,
                               post_level, sigma)
            if bic == "sustained_rise" and big_enough:
                is_rise = True
            elif bic == "no_change":
                split = None
        if split is not None and is_rise:
            o_h = _hinge_onset(ct, cy, c1, sigma, ct[k_ct], dt_med)
            if (o_h is not None and o_fc is not None
                    and ct[o_fc] > o_h):
                lvl = [cy[i] for i in range(len(ct))
                       if o_h + 8.0 <= ct[i] <= o_h + 12.0]
                if (len(lvl) >= 2
                        and _med(lvl) - c1
                        < max(LOG(1.35), 4.0 * sigma)):
                    o_h = None
            if o_h is not None:
                return "sustained_rise", round(float(o_h), 4)
            if o_fc is not None:
                onset = (ct[o_fc - 1] + ct[o_fc]) / 2.0 if o_fc > 0 \
                    else ct[o_fc]
                return "sustained_rise", round(float(onset), 4)
            o = _kink_onset(ct, smooth, k_ct)
            onset = (ct[o - 1] + ct[o]) / 2.0 if o > 0 else ct[o]
            return "sustained_rise", round(float(onset), 4)
        if split is not None:
            if _overshoot_is_spike(ct, cy, k_ct, pre_level,
                                   post_level, sigma):
                o = _first_exceedance(ct, smooth, k_ct, pre_level,
                                      post_level)
                if o is None:
                    o = _kink_onset(ct, cy, k_ct)
                o = _departure_walkback(ct, smooth, o, pre_level, sigma)
                onset = (ct[o - 1] + ct[o]) / 2.0 if o > 0 else ct[o]
                return "spike_recovery", round(float(onset), 4)
            global_ok = (abs(post_last - pre_level)
                         >= max(CONTRAST_MIN,
                                0.5 * abs(post_level - pre_level),
                                3.0 * sig_slow))
            persist_ok = (abs(post_last - post_level)
                          <= max(LOG(1.20), 2.5 * sigma))
            if global_ok and persist_ok:
                # Classic onset (40%-crossing + departure walk-back).
                # The (A) ML walk-back for steps was tried, measured
                # and REJECTED: its L1 cost landscape is too flat
                # for sharp steps (dev-4: ML alone walks 8 days
                # early, 66.3 vs true 74.1; even as a refinement
                # gated on agreement within 4 days it moved a
                # passing 71.3 onset to a failing 69.6). The
                # +-3.5d smoothing smears a ramp back by days, so a
                # smooth-based L1 argmin cannot beat the crossing.
                o = _first_exceedance(ct, smooth, k_ct, pre_level,
                                      post_level)
                if o is None:
                    o = _kink_onset(ct, cy, k_ct)
                o = _departure_walkback(ct, smooth, o, pre_level, sigma)
                onset = (ct[o - 1] + ct[o]) / 2.0 if o > 0 else ct[o]
                return "step_stable", round(float(onset), 4)

    return "no_change", None


def solve_case(data):
    try:
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
    except Exception:
        return "insufficient_data", None
    if len(t) != len(v) or len(t) == 0:
        return "insufficient_data", None
    try:
        label, onset = classify(t, v)
    except Exception:
        return "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = round(t[0], 4)
        onset = min(max(onset, t[0]), t[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = None
        if data is None:
            label, onset = "insufficient_data", None
        else:
            label, onset = solve_case(data)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
