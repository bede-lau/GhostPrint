"""Compact group-level contrast, campaign concentration, time-of-day decoy,
and passive beneficiary / aggressor refinement features for two-pass spoofing detection.

Exports:
    extra(row, f, z, index, root) -> float32 ndarray of shape (len(index), n_features)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl

C = pl.col

FEATURE_NAMES = [
    # 1. Group-level contrast & one-sidedness vs two-sided decoy (10)
    "grp_z_mean",
    "grp_z_boost",
    "grp_z_std",
    "grp_log_size_norm",
    "grp_distinct_ticks",
    "grp_cancel_frac",
    "grp_exit_sync",
    "opp_sync_cnt",
    "opp_z_contrast",
    "prob_side_imb_1500",
    # 2. Local concentration of OTHER coherent clusters outside immediate burst (10)
    "other_cl_w_180",
    "other_cl_w_600",
    "other_cl_w_1800",
    "other_cl_wraw_600",
    "other_cl_conc_600",
    "other_cl_conc_1800",
    "other_cl_sym_min_900",
    "other_cl_same_side_600",
    "other_cl_nearest_strong_ms",
    "other_cl_size_diff_600",
    # 3. Temporal decoy vs true campaign conditional on time of day & flow (7)
    "z_minus_q999",
    "grp_z_minus_q999",
    "cl_over_order_flow_600",
    "prob_rate_ratio_300",
    "local_flow_rate_300",
    "order_clock_frac",
    "log_dist_session_break_ms",
    # 4. Passive beneficiary & aggressor activity (11)
    "pb_opp_fill_vol_during",
    "pb_opp_max_order_vol",
    "pb_fresh_opp_trigger_ms",
    "pb_opp_fill_after_exit_asym",
    "pb_placed_during_and_filled",
    "agg_same_vol_during",
    "agg_opp_max_sweep_vol",
    "agg_opp_max_n_swept",
    "agg_vol_imb_during",
    "agg_ioc_opp_before_exit_ms",
    "agg_ioc_same_near_exit_ms",
]


def _resolve_tape(row: dict, root: Path) -> Path:
    root = Path(root)
    fid = row["file_id"]
    p1 = root / "features" / f"{fid}.parquet"
    if p1.is_file():
        return p1
    p2 = root.parent / "reserve" / "features" / f"{fid}.parquet"
    if p2.is_file():
        return p2
    p3 = Path("data/reserve/features") / f"{fid}.parquet"
    if p3.is_file():
        return p3
    raise FileNotFoundError(f"Tape not found for {fid} under {root}")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _range_max(vals: np.ndarray, left: np.ndarray, right: np.ndarray, default: float = 0.0) -> np.ndarray:
    out = np.full(len(left), default, dtype=np.float64)
    if len(vals) == 0:
        return out
    active = np.flatnonzero(right > left)
    for k in active:
        out[k] = vals[left[k]:right[k]].max()
    return out


def extra(row: dict, f: pl.DataFrame, z: np.ndarray, index: np.ndarray, root: Path) -> np.ndarray:
    """Compute compact novel float32 refinement features for candidate indices."""
    z = np.asarray(z, dtype=np.float64)
    index = np.asarray(index, dtype=np.int64)
    n = len(f)
    m = len(index)
    if m == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

    tape_path = _resolve_tape(row, Path(root))
    t = pl.read_parquet(
        tape_path,
        columns=["timestamp", "order_id", "aggressor_order_id", "msg_type", "side", "price", "size"],
    )
    ns = t["timestamp"].cast(pl.Int64).to_numpy()
    time_ms = (ns - ns[0]) * 1e-6
    t = t.with_columns(pl.Series("time", time_ms))

    # Per-order lifecycle & fill summary aligned to f
    orders = t.group_by("order_id").agg(
        C("time").first().alias("a"),
        C("time").last().alias("b"),
        C("side").first().alias("side"),
        C("price").first().alias("price"),
        C("size").first().alias("size"),
        (C("msg_type") == "TRADE").sum().alias("n_fill"),
        pl.when(C("msg_type") == "TRADE").then(C("size")).otherwise(0).sum().alias("fill_vol"),
        pl.when(C("msg_type") == "TRADE").then(C("time")).otherwise(None).max().alias("t_last_fill"),
        (C("msg_type").last() == "CANCEL").cast(pl.Int8).alias("ends_cancel"),
    )
    frame = f.select("order_id").join(orders, on="order_id", maintain_order="left")
    a = frame["a"].to_numpy().astype(np.float64)
    b = frame["b"].to_numpy().astype(np.float64)
    s = frame["side"].to_numpy().astype(np.int8)
    p = np.rint(frame["price"].to_numpy().astype(np.float64) / float(row["tick_size"]))
    q = frame["size"].to_numpy().astype(np.float64)
    ends_cancel = frame["ends_cancel"].to_numpy().astype(np.float64)

    med_q = float(np.median(q)) if n > 0 else 1.0
    if not np.isfinite(med_q) or med_q <= 0.0:
        med_q = 1.0
    z_q999 = float(np.quantile(z, 0.999)) if n > 0 else 0.0

    # --- 1. Group-level contrast & one-sidedness vs opposite-side decoy ---
    u = index[:, None]
    v = np.clip(u + np.r_[-48:0, 1:49], 0, n - 1)
    da = np.abs(a[u] - a[v])
    db = np.abs(b[u] - b[v])
    dx = np.abs(p[u] - p[v])
    same_side = (s[u] == s[v]) & (v != u)
    opp_side = (s[u] != s[v]) & (v != u)
    ladder = same_side & (dx >= 1) & (dx <= 24)

    # Physically coherent tight same-side ladder group (unfiltered by z!)
    grp = ladder & (da <= 1500.0) & (db <= 2500.0)
    n_grp = grp.sum(axis=1)
    n_tot = n_grp + 1.0

    z_u = z[index]
    z_v = z[v]
    grp_z_sum = z_u + np.where(grp, z_v, 0.0).sum(axis=1)
    grp_z_mean = grp_z_sum / n_tot
    grp_z_boost = grp_z_mean - z_u
    grp_z_sq = (z_u - grp_z_mean) ** 2 + np.where(grp, (z_v - grp_z_mean[:, None]) ** 2, 0.0).sum(axis=1)
    grp_z_std = np.sqrt(np.maximum(grp_z_sq / n_tot, 0.0))

    grp_size_sum = q[index] + np.where(grp, q[v], 0.0).sum(axis=1)
    grp_log_size_norm = np.log1p(grp_size_sum / med_q)

    # Exact number of distinct price levels in tight group + self
    p_mat = np.concatenate([p[u], np.where(grp, p[v], np.inf)], axis=1)
    p_mat.sort(axis=1)
    finite_p = np.isfinite(p_mat)
    diffs = (p_mat[:, 1:] != p_mat[:, :-1]) & finite_p[:, 1:] & finite_p[:, :-1]
    grp_distinct_ticks = 1.0 + diffs.sum(axis=1)

    grp_cancel_frac = (ends_cancel[index] + np.where(grp, ends_cancel[v], 0.0).sum(axis=1)) / n_tot

    b_grp_min = np.where(grp, b[v], b[u]).min(axis=1)
    b_grp_max = np.where(grp, b[v], b[u]).max(axis=1)
    dur_u = np.maximum(b[index] - a[index], 0.0)
    dur_grp_mean = (dur_u + np.where(grp, np.maximum(b[v] - a[v], 0.0), 0.0).sum(axis=1)) / n_tot
    grp_exit_sync = np.log1p(np.maximum(b_grp_max - b_grp_min, 0.0)) - np.log1p(dur_grp_mean)

    # Opposite-side synchronous quote-pull decoy contrast
    opp_sync = opp_side & (da <= 1500.0) & (db <= 2500.0)
    opp_sync_cnt = opp_sync.sum(axis=1).astype(np.float64)
    opp_near = opp_side & (da <= 1500.0)
    opp_max_z = np.where(opp_near, z_v, -8.0).max(axis=1)
    opp_z_contrast = grp_z_mean - opp_max_z

    # Exact one-sidedness of first-stage probability across ALL tape orders in ±1.5s
    prob = _sigmoid(z)
    prob_bid_cs = np.r_[0.0, np.where(s == 1, prob, 0.0).cumsum()]
    prob_ask_cs = np.r_[0.0, np.where(s == -1, prob, 0.0).cumsum()]
    a_idx = a[index]
    s_idx = s[index]
    lo15 = np.searchsorted(a, a_idx - 1500.0, side="left")
    hi15 = np.searchsorted(a, a_idx + 1500.0, side="right")
    bid_p15 = prob_bid_cs[hi15] - prob_bid_cs[lo15]
    ask_p15 = prob_ask_cs[hi15] - prob_ask_cs[lo15]
    same_p15 = np.maximum(np.where(s_idx == 1, bid_p15, ask_p15) - prob[index], 0.0)
    opp_p15 = np.maximum(np.where(s_idx == 1, ask_p15, bid_p15), 0.0)
    prob_side_imb_1500 = (same_p15 - opp_p15) / (same_p15 + opp_p15 + 1e-4)

    # --- 2. Local concentration of OTHER coherent clusters outside immediate burst ---
    is_coh = n_grp >= 1
    cand_w_cal = np.where(is_coh, _sigmoid(grp_z_mean - z_q999 + 1.0), 0.0)
    cand_w_raw = np.where(is_coh, _sigmoid(grp_z_mean), 0.0)
    cand_log_q = np.log1p(q[index] / med_q)

    coh_pos = np.flatnonzero(is_coh)
    other_cl_w_180 = np.zeros(m, dtype=np.float64)
    other_cl_w_600 = np.zeros(m, dtype=np.float64)
    other_cl_w_1800 = np.zeros(m, dtype=np.float64)
    other_cl_wraw_600 = np.zeros(m, dtype=np.float64)
    other_cl_conc_600 = np.zeros(m, dtype=np.float64)
    other_cl_conc_1800 = np.zeros(m, dtype=np.float64)
    other_cl_sym_min_900 = np.zeros(m, dtype=np.float64)
    other_cl_same_side_600 = np.full(m, 0.5, dtype=np.float64)
    other_cl_nearest_strong_ms = np.full(m, np.log1p(1e7), dtype=np.float64)
    other_cl_size_diff_600 = np.full(m, np.nan, dtype=np.float64)

    if len(coh_pos) > 0:
        ord_c = coh_pos[np.argsort(a_idx[coh_pos], kind="stable")]
        t_c = a_idx[ord_c]
        w_c = cand_w_cal[ord_c]
        wr_c = cand_w_raw[ord_c]
        s_c = s_idx[ord_c]
        q_c = cand_log_q[ord_c]

        # Collapse contiguous coherent candidates within 5s into distinct bursts
        starts = np.r_[0, np.flatnonzero(np.diff(t_c) > 5000.0) + 1]
        k_cl = len(starts)
        ends = np.r_[starts[1:], len(t_c)]

        cl_t = np.empty(k_cl, dtype=np.float64)
        cl_w = np.empty(k_cl, dtype=np.float64)
        cl_wr = np.empty(k_cl, dtype=np.float64)
        cl_side = np.empty(k_cl, dtype=np.int8)
        cl_q = np.empty(k_cl, dtype=np.float64)
        for k in range(k_cl):
            sl = slice(starts[k], ends[k])
            cl_t[k] = 0.5 * (t_c[sl][0] + t_c[sl][-1])
            cl_w[k] = w_c[sl].max()
            cl_wr[k] = wr_c[sl].max()
            cl_side[k] = 1 if (s_c[sl] * w_c[sl]).sum() >= 0.0 else -1
            cl_q[k] = q_c[sl].mean()

        cs_w = np.r_[0.0, cl_w.cumsum()]
        cs_wr = np.r_[0.0, cl_wr.cumsum()]
        cs_w_bid = np.r_[0.0, np.where(cl_side == 1, cl_w, 0.0).cumsum()]
        cs_w_ask = np.r_[0.0, np.where(cl_side == -1, cl_w, 0.0).cumsum()]
        cs_wq = np.r_[0.0, (cl_w * cl_q).cumsum()]

        b_lo = np.searchsorted(cl_t, a_idx - 8000.0, side="left")
        b_hi = np.searchsorted(cl_t, a_idx + 8000.0, side="right")
        self_w = cs_w[b_hi] - cs_w[b_lo]
        self_wr = cs_wr[b_hi] - cs_wr[b_lo]
        self_wb = cs_w_bid[b_hi] - cs_w_bid[b_lo]
        self_wa = cs_w_ask[b_hi] - cs_w_ask[b_lo]
        self_wq = cs_wq[b_hi] - cs_wq[b_lo]
        rest_day_w = np.maximum(cs_w[-1] - self_w, 0.0)

        def _other_sum(cs: np.ndarray, self_val: np.ndarray, radius_ms: float) -> np.ndarray:
            lo = np.searchsorted(cl_t, a_idx - radius_ms, side="left")
            hi = np.searchsorted(cl_t, a_idx + radius_ms, side="right")
            return np.maximum((cs[hi] - cs[lo]) - self_val, 0.0)

        other_cl_w_180 = _other_sum(cs_w, self_w, 180_000.0)
        other_cl_w_600 = _other_sum(cs_w, self_w, 600_000.0)
        other_cl_w_1800 = _other_sum(cs_w, self_w, 1_800_000.0)
        other_cl_wraw_600 = _other_sum(cs_wr, self_wr, 600_000.0)

        other_cl_conc_600 = other_cl_w_600 / (rest_day_w + 1e-4)
        other_cl_conc_1800 = other_cl_w_1800 / (rest_day_w + 1e-4)

        lo900 = np.searchsorted(cl_t, a_idx - 900_000.0, side="left")
        hi900 = np.searchsorted(cl_t, a_idx + 900_000.0, side="right")
        bef900 = np.maximum(cs_w[b_lo] - cs_w[lo900], 0.0)
        aft900 = np.maximum(cs_w[hi900] - cs_w[b_hi], 0.0)
        other_cl_sym_min_900 = np.minimum(bef900, aft900)

        other_wb_600 = _other_sum(cs_w_bid, self_wb, 600_000.0)
        other_wa_600 = _other_sum(cs_w_ask, self_wa, 600_000.0)
        other_same_600 = np.where(s_idx == 1, other_wb_600, other_wa_600)
        has_o600 = other_cl_w_600 > 1e-4
        other_cl_same_side_600 = np.where(has_o600, other_same_600 / np.maximum(other_cl_w_600, 1e-4), 0.5)

        other_wq_600 = _other_sum(cs_wq, self_wq, 600_000.0)
        other_cl_size_diff_600 = np.where(
            has_o600, np.abs(cand_log_q - other_wq_600 / np.maximum(other_cl_w_600, 1e-4)), np.nan
        )

        # Nearest OTHER strong coherent cluster outside ±8s
        strong_t = cl_t[cl_w >= 0.4]
        if len(strong_t) > 0:
            l_idx = np.searchsorted(strong_t, a_idx - 8000.0, side="left")
            r_idx = np.searchsorted(strong_t, a_idx + 8000.0, side="right")
            d_left = np.where(l_idx > 0, a_idx - strong_t[np.maximum(l_idx - 1, 0)], 1e7)
            d_right = np.where(r_idx < len(strong_t), strong_t[np.minimum(r_idx, len(strong_t) - 1)] - a_idx, 1e7)
            other_cl_nearest_strong_ms = np.log1p(np.minimum(1e7, np.minimum(d_left, d_right)))

    # --- 3. Temporal decoy vs true campaign conditional on time of day & flow ---
    z_minus_q999 = z_u - z_q999
    grp_z_minus_q999 = grp_z_mean - z_q999

    lo600_a = np.searchsorted(a, a_idx - 600_000.0, side="left")
    hi600_a = np.searchsorted(a, a_idx + 600_000.0, side="right")
    frac_ord_600 = (hi600_a - lo600_a) / max(n, 1)
    cl_over_order_flow_600 = other_cl_conc_600 / (frac_ord_600 + 1e-4)

    prob_cs = np.r_[0.0, prob.cumsum()]
    lo300_a = np.searchsorted(a, a_idx - 300_000.0, side="left")
    hi300_a = np.searchsorted(a, a_idx + 300_000.0, side="right")
    lo8_a = np.searchsorted(a, a_idx - 8000.0, side="left")
    hi8_a = np.searchsorted(a, a_idx + 8000.0, side="right")
    other_p300 = np.maximum((prob_cs[hi300_a] - prob_cs[lo300_a]) - (prob_cs[hi8_a] - prob_cs[lo8_a]), 0.0)
    other_n300 = np.maximum((hi300_a - lo300_a) - (hi8_a - lo8_a), 1)
    day_prob_rate = prob_cs[-1] / max(n, 1)
    prob_rate_ratio_300 = (other_p300 / other_n300) / (day_prob_rate + 1e-6)

    # Detect large session gaps (>60s, e.g., HKEX lunch break) purely from timestamps
    a_diffs = np.diff(a)
    gap_pos = np.flatnonzero(a_diffs > 60_000.0)
    total_gap_ms = float(a_diffs[gap_pos].sum()) if len(gap_pos) > 0 else 0.0
    active_day_ms = max(float(a[-1] - a[0]) - total_gap_ms, 1000.0)

    # Active span inside [a_idx - 300s, a_idx + 300s] clamped to session bounds and minus lunch gap overlap
    w_start = np.maximum(a[0], a_idx - 300_000.0)
    w_end = np.minimum(a[-1], a_idx + 300_000.0)
    active_span_300 = np.maximum(w_end - w_start, 1000.0)
    break_pts = [a[0], a[-1]]
    for gp in gap_pos:
        gs, ge = float(a[gp]), float(a[gp + 1])
        break_pts.extend([gs, ge])
        overlap = np.maximum(0.0, np.minimum(w_end, ge) - np.maximum(w_start, gs))
        active_span_300 = np.maximum(active_span_300 - overlap, 1000.0)

    local_flow_rate_300 = ((hi300_a - lo300_a) / active_span_300) / (n / active_day_ms)
    order_clock_frac = index / max(n - 1, 1)
    bp_arr = np.asarray(break_pts, dtype=np.float64)
    dist_break = np.abs(a_idx[:, None] - bp_arr[None, :]).min(axis=1)
    log_dist_session_break_ms = np.log1p(dist_break)

    # --- 4. Passive beneficiary & aggressor activity ---
    grp_hi = ladder & (da <= 1500.0) & (z_v > -1.5)
    g_start = np.where(grp_hi, a[v], a[u]).min(axis=1)
    g_end = np.where(grp_hi, b[v], b[u]).min(axis=1)
    g_finish = np.where(grp_hi, b[v], b[u]).max(axis=1)

    # Stream A: filled resting orders (passive beneficiaries)
    filled_ord = orders.filter(C("n_fill") > 0).sort("t_last_fill")
    pb_opp_fill_vol_during = np.zeros(m, dtype=np.float64)
    pb_opp_max_order_vol = np.zeros(m, dtype=np.float64)
    pb_fresh_opp_trigger_ms = np.full(m, np.log1p(1e6), dtype=np.float64)
    pb_opp_fill_after_exit_asym = np.zeros(m, dtype=np.float64)
    pb_placed_during_and_filled = np.zeros(m, dtype=np.float64)

    if filled_ord.height > 0:
        fo_t = filled_ord["t_last_fill"].to_numpy().astype(np.float64)
        fo_a = filled_ord["a"].to_numpy().astype(np.float64)
        fo_s = filled_ord["side"].to_numpy().astype(np.int8)
        fo_v = filled_ord["fill_vol"].to_numpy().astype(np.float64)
        fo_fresh = (fo_t - fo_a) <= 30_000.0

        for direction in (1, -1):
            cmask = s_idx == direction
            if not np.any(cmask):
                continue
            opp_m = fo_s == -direction
            if not np.any(opp_m):
                continue
            ot = fo_t[opp_m]
            oa = fo_a[opp_m]
            ov = fo_v[opp_m]
            ofresh = fo_fresh[opp_m]
            ocs = np.r_[0.0, ov.cumsum()]

            gs_m = g_start[cmask]
            ge_m = g_end[cmask]
            gf_m = g_finish[cmask]

            l_d = np.searchsorted(ot, gs_m, side="left")
            r_d = np.searchsorted(ot, gf_m + 150.0, side="right")
            pb_opp_fill_vol_during[cmask] = np.log1p((ocs[r_d] - ocs[l_d]) / med_q)
            pb_opp_max_order_vol[cmask] = np.log1p(_range_max(ov, l_d, r_d, 0.0) / med_q)

            # Count resting opposite orders placed near/during spoof AND filled during spoof
            r_d2 = np.searchsorted(ot, gf_m + 200.0, side="right")
            cnt_pf = np.zeros(cmask.sum(), dtype=np.float64)
            active = np.flatnonzero(r_d2 > l_d)
            for k in active:
                a_slice = oa[l_d[k]:r_d2[k]]
                cnt_pf[k] = np.count_nonzero((a_slice >= gs_m[k] - 5000.0) & (a_slice <= ge_m[k]))
            pb_placed_during_and_filled[cmask] = cnt_pf

            # Trigger asymmetry: last opp fill before end+50 vs next opp fill after finish
            p_idx = np.searchsorted(ot, ge_m + 50.0, side="right")
            n_idx = np.searchsorted(ot, gf_m, side="right")
            prev_dt = np.where(p_idx > 0, np.maximum(0.0, ge_m - ot[np.maximum(p_idx - 1, 0)]), 1e6)
            next_dt = np.where(n_idx < len(ot), np.maximum(0.0, ot[np.minimum(n_idx, len(ot) - 1)] - gf_m), 1e6)
            pb_opp_fill_after_exit_asym[cmask] = np.log1p(np.minimum(1e6, prev_dt)) - np.log1p(np.minimum(1e6, next_dt))

            # Freshly placed (<30s old) passive opposite beneficiary fill before spoof exit
            ot_f = ot[ofresh]
            if len(ot_f) > 0:
                pf_idx = np.searchsorted(ot_f, ge_m + 50.0, side="right")
                fdt = np.where(pf_idx > 0, np.maximum(0.0, ge_m - ot_f[np.maximum(pf_idx - 1, 0)]), 1e6)
                pb_fresh_opp_trigger_ms[cmask] = np.log1p(np.minimum(1e6, fdt))

    # Stream B: Aggressor sweeps grouped by aggressor_order_id
    trades = t.filter((C("msg_type") == "TRADE") & C("aggressor_order_id").is_not_null())
    agg_same_vol_during = np.zeros(m, dtype=np.float64)
    agg_opp_max_sweep_vol = np.zeros(m, dtype=np.float64)
    agg_opp_max_n_swept = np.zeros(m, dtype=np.float64)
    agg_vol_imb_during = np.zeros(m, dtype=np.float64)
    agg_ioc_opp_before_exit_ms = np.full(m, np.log1p(1e6), dtype=np.float64)
    agg_ioc_same_near_exit_ms = np.full(m, np.log1p(1e6), dtype=np.float64)

    if trades.height > 0:
        aggs = trades.group_by("aggressor_order_id").agg(
            C("time").min().alias("agg_t"),
            C("side").first().alias("agg_side"),
            C("size").sum().alias("agg_vol"),
            pl.len().alias("agg_n"),
        ).sort("agg_t")

        resting_set = set(f["order_id"].to_list())
        agg_oids = aggs["aggressor_order_id"].to_list()
        agg_ioc = np.fromiter((oid not in resting_set for oid in agg_oids), dtype=bool, count=len(agg_oids))
        agg_t = aggs["agg_t"].to_numpy().astype(np.float64)
        agg_s = aggs["agg_side"].to_numpy().astype(np.int8)
        agg_v = aggs["agg_vol"].to_numpy().astype(np.float64)
        agg_n = aggs["agg_n"].to_numpy().astype(np.float64)

        same_v_raw = np.zeros(m, dtype=np.float64)
        opp_v_raw = np.zeros(m, dtype=np.float64)

        for direction in (1, -1):
            cmask = s_idx == direction
            if not np.any(cmask):
                continue
            gs_m = g_start[cmask]
            ge_m = g_end[cmask]
            gf_m = g_finish[cmask]

            # Aggressors hitting resting side == direction (i.e. aggressor on opposite side -direction!)
            sm = agg_s == direction
            if np.any(sm):
                st = agg_t[sm]
                sv = agg_v[sm]
                scs = np.r_[0.0, sv.cumsum()]
                ls = np.searchsorted(st, gs_m, side="left")
                rs500 = np.searchsorted(st, gf_m + 500.0, side="right")
                rs200 = np.searchsorted(st, gf_m + 200.0, side="right")
                agg_same_vol_during[cmask] = np.log1p((scs[rs500] - scs[ls]) / med_q)
                same_v_raw[cmask] = scs[rs200] - scs[ls]

                st_ioc = st[agg_ioc[sm]]
                if len(st_ioc) > 0:
                    pos = np.searchsorted(st_ioc, ge_m, side="left")
                    dl = np.where(pos > 0, ge_m - st_ioc[np.maximum(pos - 1, 0)], 1e6)
                    dr = np.where(pos < len(st_ioc), st_ioc[np.minimum(pos, len(st_ioc) - 1)] - ge_m, 1e6)
                    agg_ioc_same_near_exit_ms[cmask] = np.log1p(np.minimum(1e6, np.minimum(dl, dr)))

            # Aggressors hitting resting side == -direction (filling passive beneficiary side!)
            om = agg_s == -direction
            if np.any(om):
                ot = agg_t[om]
                ov = agg_v[om]
                on = agg_n[om]
                ocs = np.r_[0.0, ov.cumsum()]
                lo_a = np.searchsorted(ot, gs_m, side="left")
                ro150 = np.searchsorted(ot, gf_m + 150.0, side="right")
                ro200 = np.searchsorted(ot, gf_m + 200.0, side="right")
                opp_v_raw[cmask] = ocs[ro200] - ocs[lo_a]
                agg_opp_max_sweep_vol[cmask] = np.log1p(_range_max(ov, lo_a, ro150, 0.0) / med_q)
                agg_opp_max_n_swept[cmask] = _range_max(on, lo_a, ro150, 0.0)

                ot_ioc = ot[agg_ioc[om]]
                if len(ot_ioc) > 0:
                    pi = np.searchsorted(ot_ioc, ge_m + 50.0, side="right")
                    dt_i = np.where(pi > 0, np.maximum(0.0, ge_m - ot_ioc[np.maximum(pi - 1, 0)]), 1e6)
                    agg_ioc_opp_before_exit_ms[cmask] = np.log1p(np.minimum(1e6, dt_i))

        agg_vol_imb_during = (opp_v_raw - same_v_raw) / (opp_v_raw + same_v_raw + 1.0)

    out = np.column_stack([
        # 1. Group-level contrast & decoy one-sidedness
        grp_z_mean,
        grp_z_boost,
        grp_z_std,
        grp_log_size_norm,
        grp_distinct_ticks,
        grp_cancel_frac,
        grp_exit_sync,
        opp_sync_cnt,
        opp_z_contrast,
        prob_side_imb_1500,
        # 2. Local concentration of OTHER coherent clusters
        other_cl_w_180,
        other_cl_w_600,
        other_cl_w_1800,
        other_cl_wraw_600,
        other_cl_conc_600,
        other_cl_conc_1800,
        other_cl_sym_min_900,
        other_cl_same_side_600,
        other_cl_nearest_strong_ms,
        other_cl_size_diff_600,
        # 3. Temporal decoy vs true campaign conditional on time of day & flow
        z_minus_q999,
        grp_z_minus_q999,
        cl_over_order_flow_600,
        prob_rate_ratio_300,
        local_flow_rate_300,
        order_clock_frac,
        log_dist_session_break_ms,
        # 4. Passive beneficiary & aggressor activity
        pb_opp_fill_vol_during,
        pb_opp_max_order_vol,
        pb_fresh_opp_trigger_ms,
        pb_opp_fill_after_exit_asym,
        pb_placed_during_and_filled,
        agg_same_vol_during,
        agg_opp_max_sweep_vol,
        agg_opp_max_n_swept,
        agg_vol_imb_during,
        agg_ioc_opp_before_exit_ms,
        agg_ioc_same_near_exit_ms,
    ]).astype(np.float32)

    assert out.shape == (m, len(FEATURE_NAMES))
    return out
