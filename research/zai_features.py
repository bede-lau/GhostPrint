"""Fast vectorized sequential, two-end graph, ladder, reprice, book & trade feature engine.

Strictly uses only per-file L3 tape + (tick_size, lot_size).
Never uses labels, episode_id, file_id, symbol, date, or order_id as predictors.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl

C = pl.col

# Columns needed from raw L3 parquet (all 10 levels for book pressure + level share)
BOOK_COLS = [
    f"{side}_{kind}_{lvl}"
    for lvl in range(1, 11)
    for side in ("bid", "ask")
    for kind in ("price", "size", "count")
]
TAPE_COLS = ["seq", "timestamp", "order_id", "msg_type", "side", "price", "size", "fill_type"] + BOOK_COLS


def resolve_train_tape(file_id: str, train_root: Path = Path("data/train"),
                       reserve_root: Path = Path("data/reserve")) -> Path:
    p1 = train_root / "features" / f"{file_id}.parquet"
    if p1.is_file():
        return p1
    p2 = reserve_root / "features" / f"{file_id}.parquet"
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Tape not found for {file_id}")


def _safe_div(num: np.ndarray, den: np.ndarray, fill: float = np.nan) -> np.ndarray:
    out = np.full(num.shape, fill, dtype=np.float64)
    m = np.isfinite(num) & np.isfinite(den) & (den > 0)
    out[m] = num[m] / den[m]
    return out


def _window_count_sorted(sorted_arr: np.ndarray, query: np.ndarray, lo_off: float, hi_off: float) -> np.ndarray:
    """Count elements x in sorted_arr with query + lo_off <= x <= query + hi_off."""
    if len(sorted_arr) == 0:
        return np.zeros(len(query), dtype=np.int32)
    l = np.searchsorted(sorted_arr, query + lo_off, side="left")
    r = np.searchsorted(sorted_arr, query + hi_off, side="right")
    return (r - l).astype(np.int32)


def _window_sum_sorted(sorted_arr: np.ndarray, cumsum: np.ndarray, query: np.ndarray,
                       lo_off: float, hi_off: float) -> np.ndarray:
    """Sum weights of elements in sorted_arr within [query + lo_off, query + hi_off]."""
    if len(sorted_arr) == 0:
        return np.zeros(len(query), dtype=np.float64)
    l = np.searchsorted(sorted_arr, query + lo_off, side="left")
    r = np.searchsorted(sorted_arr, query + hi_off, side="right")
    return cumsum[r] - cumsum[l]


def _extract_order_graph_features(
    s0: np.ndarray, s1: np.ndarray, t0: np.ndarray, t1: np.ndarray,
    side: np.ndarray, p0: np.ndarray, p1: np.ndarray,
    lots0: np.ndarray, d0: np.ndarray, cancel: np.ndarray,
    ends_trade: np.ndarray, n_place: np.ndarray,
    t_repl1: np.ndarray, t_repl_last: np.ndarray,
    tick: float, top10_pre0: np.ndarray, top10_pre1: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute two-end (entry + exit + reprice) graph neighborhoods and arithmetic ladder scores."""
    n = len(s0)
    dur_ms = (t1 - t0) / 1e6

    # Outputs (initialized to inf for min gaps, 0 for counts/sums)
    min_joint_ms = np.full(n, np.inf)
    min_joint_dseq = np.full(n, np.inf)
    min_joint_any_ms = np.full(n, np.inf)
    min_mirror_joint_ms = np.full(n, np.inf)
    min_entry_ms = np.full(n, np.inf)
    min_entry_dseq = np.full(n, np.inf)
    min_exit_ms = np.full(n, np.inf)
    min_exit_dseq = np.full(n, np.inf)
    min_twin_size_ms = np.full(n, np.inf)
    min_ddur_ms = np.full(n, np.inf)
    min_benef_sync_ms = np.full(n, np.inf)
    min_benef_entry_ms = np.full(n, np.inf)
    min_benef_exit_ms = np.full(n, np.inf)

    # Counts & sums across unique candidate pairs!
    # To avoid double-counting pairs discovered in BOTH entry and exit orderings,
    # we keep entry-ordered and exit-ordered stats cleanly separated PLUS a deduplicated
    # two-end union via pair encoding (or separate entry-scan & exit-scan features + min/max).
    # Even better: deduplicate edges (u < v) from entry±18 and exit±18 in pure NumPy!
    # Max edges = 2 * 18 * n ~ 3.6M ints -> np.unique or radix? Actually faster:
    # Check if |rank_in[j] - rank_in[i]| <= K_IN when scanning exit order!
    # That skips duplicates in O(1) with ZERO sorting/hashing! Brilliant!!

    K_IN = 20
    K_OUT = 20

    # rank_in[idx] is simply idx because arrays are already in s0 order!
    order_out = np.argsort(s1, kind="stable")

    cnt_joint_20 = np.zeros(n, dtype=np.int16)
    cnt_joint_100 = np.zeros(n, dtype=np.int16)
    cnt_joint_500 = np.zeros(n, dtype=np.int16)
    cnt_joint_2000 = np.zeros(n, dtype=np.int16)
    cnt_joint_dseq15 = np.zeros(n, dtype=np.int16)
    cnt_joint_any_200 = np.zeros(n, dtype=np.int16)
    cnt_mirror_100 = np.zeros(n, dtype=np.int16)
    cnt_mirror_500 = np.zeros(n, dtype=np.int16)

    cnt_entry_50 = np.zeros(n, dtype=np.int16)
    cnt_entry_200 = np.zeros(n, dtype=np.int16)
    cnt_entry_1000 = np.zeros(n, dtype=np.int16)
    cnt_entry_opp_200 = np.zeros(n, dtype=np.int16)
    cnt_entry_repl_500 = np.zeros(n, dtype=np.int16)
    sum_entry_lots_200 = np.zeros(n, dtype=np.float64)
    sum_entry_lots_1000 = np.zeros(n, dtype=np.float64)

    cnt_exit_20 = np.zeros(n, dtype=np.int16)
    cnt_exit_100 = np.zeros(n, dtype=np.int16)
    cnt_exit_500 = np.zeros(n, dtype=np.int16)
    cnt_exit_opp_100 = np.zeros(n, dtype=np.int16)
    cnt_exit_repl_500 = np.zeros(n, dtype=np.int16)
    sum_exit_lots_100 = np.zeros(n, dtype=np.float64)
    sum_exit_dur_100 = np.zeros(n, dtype=np.float64)

    cnt_fifo_peers = np.zeros(n, dtype=np.int16)
    cnt_wave_peers = np.zeros(n, dtype=np.int16)
    cnt_same_repl_peers = np.zeros(n, dtype=np.int16)
    cnt_same_price_joint_100 = np.zeros(n, dtype=np.int16)
    cnt_benef_sync_500 = np.zeros(n, dtype=np.int16)

    # Bitmasks of distinct tick offsets dx in 1..24 for arithmetic ladder scoring!
    # Signed tick offset: s_off = (p0[j] - p0[i]) * side[i] / tick in [-12, +12], mapped to bits 0..24!
    in_tick_mask_200 = np.zeros(n, dtype=np.uint32)
    in_tick_mask_1000 = np.zeros(n, dtype=np.uint32)
    out_tick_mask_100 = np.zeros(n, dtype=np.uint32)
    joint_tick_mask_200 = np.zeros(n, dtype=np.uint32)
    fifo_tick_mask = np.zeros(n, dtype=np.uint32)

    # Peer characteristic accumulators (for joint<=500ms or entry<=200ms or exit<=100ms layer peers)
    peer_d0_sum = np.zeros(n, dtype=np.float64)
    peer_lots_sum = np.zeros(n, dtype=np.float64)
    peer_n_acc = np.zeros(n, dtype=np.int16)
    peer_exact_size_cnt = np.zeros(n, dtype=np.int16)
    peer_dur_ratio_sum = np.zeros(n, dtype=np.float64)
    peer_dur_ratio_cnt = np.zeros(n, dtype=np.int16)

    has_repl = n_place > 1
    near_touch = np.isfinite(d0) & (d0 >= -1) & (d0 <= 1)

    def _process_pairs(i: np.ndarray, j: np.ndarray, skip_in_window: bool):
        if skip_in_window:
            # Skip any pair already visited during entry scan (|i - j| <= K_IN)
            keep = np.abs(i - j) > K_IN
            if not np.any(keep):
                return
            i = i[keep]
            j = j[keep]

        da = np.abs(t0[j] - t0[i]) / 1e6
        db = np.abs(t1[j] - t1[i]) / 1e6
        dsa = np.abs(s0[j] - s0[i]).astype(np.float64)
        dsb = np.abs(s1[j] - s1[i]).astype(np.float64)
        joint = np.maximum(da, db)
        joint_ds = np.maximum(dsa, dsb)

        same = side[i] == side[j]
        signed_dp_i = np.rint((p0[j] - p0[i]) * side[i] / tick).astype(np.int32)
        dx = np.abs(signed_dp_i)

        layer_tight = same & (dx >= 1) & (dx <= 6)
        layer_wide = same & (dx >= 1) & (dx <= 12)
        both_c = cancel[i] & cancel[j]
        rem_tight = layer_tight & both_c
        rem_wide = layer_wide & both_c
        opp = ~same

        # Min gaps (np.minimum.at handles duplicate indices properly!)
        for mask, val, arr in (
            (rem_tight, joint, min_joint_ms),
            (rem_tight, joint_ds, min_joint_dseq),
            (layer_tight, joint, min_joint_any_ms),
            (opp & both_c, joint, min_mirror_joint_ms),
            (layer_tight, da, min_entry_ms),
            (layer_tight, dsa, min_entry_dseq),
            (rem_tight, db, min_exit_ms),
            (rem_tight, dsb, min_exit_dseq),
            (layer_tight & (np.abs(lots0[i] - lots0[j]) <= 0.05 * np.maximum(lots0[i], lots0[j])), da, min_twin_size_ms),
        ):
            idx_m = np.flatnonzero(mask)
            if len(idx_m):
                ii, jj, vv = i[idx_m], j[idx_m], val[idx_m]
                np.minimum.at(arr, ii, vv)
                np.minimum.at(arr, jj, vv)

        # Lifetime difference (FIFO / constant duration staggered layers)
        ddur = np.abs(dur_ms[j] - dur_ms[i])
        max_dur = np.maximum(dur_ms[i], dur_ms[j])
        min_dur = np.minimum(dur_ms[i], dur_ms[j])
        dur_rat = np.where(max_dur > 1.0, min_dur / np.maximum(max_dur, 1.0), 0.0)

        m_dd = rem_tight & (da <= 10_000.0)
        idx_m = np.flatnonzero(m_dd)
        if len(idx_m):
            ii, jj, vv = i[idx_m], j[idx_m], ddur[idx_m]
            np.minimum.at(min_ddur_ms, ii, vv)
            np.minimum.at(min_ddur_ms, jj, vv)

        # Counts (joint)
        for mask, arr in (
            (rem_wide & (joint <= 20.0), cnt_joint_20),
            (rem_wide & (joint <= 100.0), cnt_joint_100),
            (rem_wide & (joint <= 500.0), cnt_joint_500),
            (rem_wide & (joint <= 2000.0), cnt_joint_2000),
            (rem_wide & (joint_ds <= 15.0), cnt_joint_dseq15),
            (layer_wide & (joint <= 200.0), cnt_joint_any_200),
            (opp & both_c & (joint <= 100.0), cnt_mirror_100),
            (opp & both_c & (joint <= 500.0), cnt_mirror_500),
            (same & (dx == 0) & both_c & (joint <= 100.0), cnt_same_price_joint_100),
        ):
            idx_m = np.flatnonzero(mask)
            if len(idx_m):
                np.add.at(arr, i[idx_m], 1)
                np.add.at(arr, j[idx_m], 1)

        # Entry burst counts & sums
        for thresh, arr in ((50.0, cnt_entry_50), (200.0, cnt_entry_200), (1000.0, cnt_entry_1000)):
            idx_m = np.flatnonzero(layer_wide & (da <= thresh))
            if len(idx_m):
                ii, jj = i[idx_m], j[idx_m]
                np.add.at(arr, ii, 1)
                np.add.at(arr, jj, 1)
                if thresh == 200.0:
                    np.add.at(sum_entry_lots_200, ii, lots0[jj])
                    np.add.at(sum_entry_lots_200, jj, lots0[ii])
                elif thresh == 1000.0:
                    np.add.at(sum_entry_lots_1000, ii, lots0[jj])
                    np.add.at(sum_entry_lots_1000, jj, lots0[ii])

        idx_m = np.flatnonzero(opp & (da <= 200.0))
        if len(idx_m):
            np.add.at(cnt_entry_opp_200, i[idx_m], 1)
            np.add.at(cnt_entry_opp_200, j[idx_m], 1)

        idx_m = np.flatnonzero(layer_wide & (da <= 500.0) & has_repl[i] & has_repl[j])
        if len(idx_m):
            np.add.at(cnt_entry_repl_500, i[idx_m], 1)
            np.add.at(cnt_entry_repl_500, j[idx_m], 1)

        # Exit burst counts & sums
        for thresh, arr in ((20.0, cnt_exit_20), (100.0, cnt_exit_100), (500.0, cnt_exit_500)):
            idx_m = np.flatnonzero(rem_wide & (db <= thresh))
            if len(idx_m):
                ii, jj = i[idx_m], j[idx_m]
                np.add.at(arr, ii, 1)
                np.add.at(arr, jj, 1)
                if thresh == 100.0:
                    np.add.at(sum_exit_lots_100, ii, lots0[jj])
                    np.add.at(sum_exit_lots_100, jj, lots0[ii])
                    np.add.at(sum_exit_dur_100, ii, dur_ms[jj])
                    np.add.at(sum_exit_dur_100, jj, dur_ms[ii])

        idx_m = np.flatnonzero(opp & both_c & (db <= 100.0))
        if len(idx_m):
            np.add.at(cnt_exit_opp_100, i[idx_m], 1)
            np.add.at(cnt_exit_opp_100, j[idx_m], 1)

        idx_m = np.flatnonzero(rem_wide & (db <= 500.0) & has_repl[i] & has_repl[j])
        if len(idx_m):
            np.add.at(cnt_exit_repl_500, i[idx_m], 1)
            np.add.at(cnt_exit_repl_500, j[idx_m], 1)

        # FIFO staggered ladder peers: da <= 10s, ddur <= 150ms (or dur_rat >= 0.92 & ddur <= 500ms)
        m_fifo = rem_wide & (da <= 10_000.0) & ((ddur <= 150.0) | ((dur_rat >= 0.92) & (ddur <= 500.0)))
        idx_m = np.flatnonzero(m_fifo)
        if len(idx_m):
            ii, jj = i[idx_m], j[idx_m]
            np.add.at(cnt_fifo_peers, ii, 1)
            np.add.at(cnt_fifo_peers, jj, 1)
            bit_i = (np.uint32(1) << (signed_dp_i[idx_m] + 12).astype(np.uint32))
            bit_j = (np.uint32(1) << (-signed_dp_i[idx_m] + 12).astype(np.uint32))
            np.bitwise_or.at(fifo_tick_mask, ii, bit_i)
            np.bitwise_or.at(fifo_tick_mask, jj, bit_j)

        # Disjoint flashing wave peers: non-overlapping short orders stepping in price!
        disjoint = (t0[j] > t1[i]) | (t0[i] > t1[j])
        m_wave = (rem_tight & disjoint & (da <= 3500.0) &
                  (dur_ms[i] <= 500.0) & (dur_ms[j] <= 500.0) & (dur_rat >= 0.4))
        idx_m = np.flatnonzero(m_wave)
        if len(idx_m):
            np.add.at(cnt_wave_peers, i[idx_m], 1)
            np.add.at(cnt_wave_peers, j[idx_m], 1)

        # Same-replacement-count / coordinated replacer peers
        m_srepl = (layer_wide & has_repl[i] & has_repl[j] &
                   ((da <= 5000.0) | (db <= 5000.0)) &
                   (np.abs(n_place[i].astype(np.int32) - n_place[j].astype(np.int32)) <= 2))
        idx_m = np.flatnonzero(m_srepl)
        if len(idx_m):
            np.add.at(cnt_same_repl_peers, i[idx_m], 1)
            np.add.at(cnt_same_repl_peers, j[idx_m], 1)

        # Tick bitmasks for exact arithmetic ladder detection!
        for mask, arr in (
            (layer_wide & (da <= 200.0), in_tick_mask_200),
            (layer_wide & (da <= 1000.0), in_tick_mask_1000),
            (rem_wide & (db <= 100.0), out_tick_mask_100),
            (rem_wide & (joint <= 200.0), joint_tick_mask_200),
        ):
            idx_m = np.flatnonzero(mask)
            if len(idx_m):
                ii, jj = i[idx_m], j[idx_m]
                off = signed_dp_i[idx_m]
                np.bitwise_or.at(arr, ii, np.uint32(1) << (off + 12).astype(np.uint32))
                np.bitwise_or.at(arr, jj, np.uint32(1) << (-off + 12).astype(np.uint32))

        # Peer summary stats for tight two-end OR entry OR exit peers
        m_peer = layer_wide & ((joint <= 500.0) | (da <= 150.0) | (both_c & (db <= 100.0)))
        idx_m = np.flatnonzero(m_peer)
        if len(idx_m):
            ii, jj = i[idx_m], j[idx_m]
            di_v = np.where(np.isfinite(d0[jj]), d0[jj], 0.0)
            dj_v = np.where(np.isfinite(d0[ii]), d0[ii], 0.0)
            np.add.at(peer_d0_sum, ii, di_v)
            np.add.at(peer_d0_sum, jj, dj_v)
            np.add.at(peer_lots_sum, ii, lots0[jj])
            np.add.at(peer_lots_sum, jj, lots0[ii])
            np.add.at(peer_n_acc, ii, 1)
            np.add.at(peer_n_acc, jj, 1)
            eq_sz = (lots0[ii] == lots0[jj]).astype(np.int16)
            np.add.at(peer_exact_size_cnt, ii, eq_sz)
            np.add.at(peer_exact_size_cnt, jj, eq_sz)
            dr = dur_rat[idx_m]
            np.add.at(peer_dur_ratio_sum, ii, dr)
            np.add.at(peer_dur_ratio_sum, jj, dr)
            np.add.at(peer_dur_ratio_cnt, ii, 1)
            np.add.at(peer_dur_ratio_cnt, jj, 1)

        # Asymmetric beneficiary detection: i is candidate spoof (cancel or deep), j is candidate EP_LEG (opp side, near touch, ends in TRADE)
        # Check both directions: (i=spoof, j=benef) and (j=spoof, i=benef)
        for sp, bf in ((i, j), (j, i)):
            m_bf = (opp & ends_trade[bf] & near_touch[bf] & (t1[sp] >= t1[bf]))
            idx_m = np.flatnonzero(m_bf)
            if len(idx_m):
                ssp, bbf = sp[idx_m], bf[idx_m]
                in_g = np.abs(t0[ssp] - t0[bbf]) / 1e6
                out_g = (t1[ssp] - t1[bbf]) / 1e6  # >= 0: spoof exits AFTER beneficiary fills!
                sync = np.maximum(in_g, out_g)
                np.minimum.at(min_benef_sync_ms, ssp, sync)
                np.minimum.at(min_benef_entry_ms, ssp, in_g)
                np.minimum.at(min_benef_exit_ms, ssp, out_g)
                hit = out_g <= 500.0
                if np.any(hit):
                    np.add.at(cnt_benef_sync_500, ssp[hit], 1)

    # Pass 1: Entry order (s0)
    idx_all = np.arange(n, dtype=np.int32)
    for k in range(1, K_IN + 1):
        if k >= n:
            break
        _process_pairs(idx_all[:-k], idx_all[k:], skip_in_window=False)

    # Pass 2: Exit order (s1) — deduplicated against entry window!
    for k in range(1, K_OUT + 1):
        if k >= n:
            break
        _process_pairs(order_out[:-k], order_out[k:], skip_in_window=True)

    # Pass 3: Coordinated reprice peers (among orders with n_place > 1, sorted by first replacement time!)
    min_repl_sync_ms = np.full(n, np.inf)
    cnt_repl_sync_200 = np.zeros(n, dtype=np.int16)
    cnt_repl_sync_2000 = np.zeros(n, dtype=np.int16)
    repl_idx = np.flatnonzero(has_repl & np.isfinite(t_repl1))
    if len(repl_idx) > 1:
        r_ord = repl_idx[np.argsort(t_repl1[repl_idx], kind="stable")]
        m_r = len(r_ord)
        for k in range(1, min(13, m_r)):
            ii, jj = r_ord[:-k], r_ord[k:]
            same = side[ii] == side[jj]
            dx = np.rint(np.abs(p0[jj] - p0[ii]) / tick)
            dt_r1 = np.abs(t_repl1[jj] - t_repl1[ii]) / 1e6
            dt_rl = np.abs(t_repl_last[jj] - t_repl_last[ii]) / 1e6
            dt_r = np.minimum(dt_r1, dt_rl)
            m = same & (dx >= 1) & (dx <= 12)
            idx_m = np.flatnonzero(m)
            if len(idx_m):
                u, v, vv = ii[idx_m], jj[idx_m], dt_r[idx_m]
                np.minimum.at(min_repl_sync_ms, u, vv)
                np.minimum.at(min_repl_sync_ms, v, vv)
                h200 = vv <= 200.0
                if np.any(h200):
                    np.add.at(cnt_repl_sync_200, u[h200], 1)
                    np.add.at(cnt_repl_sync_200, v[h200], 1)
                h2000 = vv <= 2000.0
                if np.any(h2000):
                    np.add.at(cnt_repl_sync_2000, u[h2000], 1)
                    np.add.at(cnt_repl_sync_2000, v[h2000], 1)

    # Decode bitmasks into (1) distinct tick count, (2) longest contiguous arithmetic ladder run for step d in {1, 2, 3}!
    def _ladder_metrics(mask_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Bit 12 is self (offset 0), bits 0..24 are offsets -12..+12
        # Count set bits in bits 0..24 (excluding bit 12)
        distinct = np.zeros(n, dtype=np.int8)
        for b in range(25):
            if b != 12:
                distinct += ((mask_arr >> b) & 1).astype(np.int8)
        # Longest contiguous arithmetic progression containing 0 for step d in {1, 2, 3}
        best_run = np.ones(n, dtype=np.int8)
        for d in (1, 2, 3):
            # Walk up: +d, +2d, ... and down: -d, -2d, ...
            up = np.zeros(n, dtype=np.int8)
            alive = np.ones(n, dtype=bool)
            for step in range(1, 12 // d + 1):
                has = ((mask_arr >> (12 + step * d)) & 1).astype(bool)
                alive &= has
                up += alive
            dn = np.zeros(n, dtype=np.int8)
            alive = np.ones(n, dtype=bool)
            for step in range(1, 12 // d + 1):
                has = ((mask_arr >> (12 - step * d)) & 1).astype(bool)
                alive &= has
                dn += alive
            best_run = np.maximum(best_run, (1 + up + dn).astype(np.int8))
        return distinct, best_run

    in_dist_200, in_ladder_200 = _ladder_metrics(in_tick_mask_200)
    in_dist_1000, in_ladder_1000 = _ladder_metrics(in_tick_mask_1000)
    out_dist_100, out_ladder_100 = _ladder_metrics(out_tick_mask_100)
    joint_dist_200, joint_ladder_200 = _ladder_metrics(joint_tick_mask_200)
    fifo_dist, fifo_ladder = _ladder_metrics(fifo_tick_mask)

    def _clean(v: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(v), v, np.nan)

    def _log_gap(v: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(v), np.log1p(np.maximum(v, 0.0)), np.nan)

    peer_n_f = np.maximum(peer_n_acc, 1).astype(np.float64)
    has_peer = peer_n_acc > 0

    return {
        "log_min_joint_ms": _log_gap(min_joint_ms),
        "log_min_joint_dseq": _log_gap(min_joint_dseq),
        "log_min_joint_any_ms": _log_gap(min_joint_any_ms),
        "log_min_mirror_joint_ms": _log_gap(min_mirror_joint_ms),
        "joint_minus_mirror_log": _log_gap(min_joint_ms) - _log_gap(min_mirror_joint_ms),
        "log_min_entry_ms": _log_gap(min_entry_ms),
        "log_min_entry_dseq": _log_gap(min_entry_dseq),
        "log_min_exit_ms": _log_gap(min_exit_ms),
        "log_min_exit_dseq": _log_gap(min_exit_dseq),
        "log_min_end_ms": np.fmin(_log_gap(min_entry_ms), _log_gap(min_exit_ms)),
        "log_min_twin_size_ms": _log_gap(min_twin_size_ms),
        "log_min_ddur_ms": _log_gap(min_ddur_ms),
        "log_min_repl_sync_ms": _log_gap(min_repl_sync_ms),
        "log_min_benef_sync_ms": _log_gap(min_benef_sync_ms),
        "log_min_benef_entry_ms": _log_gap(min_benef_entry_ms),
        "log_min_benef_exit_ms": _log_gap(min_benef_exit_ms),

        "cnt_joint_20": cnt_joint_20,
        "cnt_joint_100": cnt_joint_100,
        "cnt_joint_500": cnt_joint_500,
        "cnt_joint_2000": cnt_joint_2000,
        "cnt_joint_dseq15": cnt_joint_dseq15,
        "cnt_joint_any_200": cnt_joint_any_200,
        "cnt_mirror_100": cnt_mirror_100,
        "cnt_mirror_500": cnt_mirror_500,
        "joint_asym_100": (cnt_joint_100 - cnt_mirror_100).astype(np.int16),
        "joint_asym_500": (cnt_joint_500 - cnt_mirror_500).astype(np.int16),
        "cnt_same_price_joint_100": cnt_same_price_joint_100,

        "cnt_entry_50": cnt_entry_50,
        "cnt_entry_200": cnt_entry_200,
        "cnt_entry_1000": cnt_entry_1000,
        "cnt_entry_opp_200": cnt_entry_opp_200,
        "entry_asym_200": (cnt_entry_200 - cnt_entry_opp_200).astype(np.int16),
        "cnt_entry_repl_500": cnt_entry_repl_500,
        "entry_lots_over_top10_200": _safe_div(sum_entry_lots_200, top10_pre0, 0.0),
        "entry_lots_over_top10_1000": _safe_div(sum_entry_lots_1000, top10_pre0, 0.0),

        "cnt_exit_20": cnt_exit_20,
        "cnt_exit_100": cnt_exit_100,
        "cnt_exit_500": cnt_exit_500,
        "cnt_exit_opp_100": cnt_exit_opp_100,
        "exit_asym_100": (cnt_exit_100 - cnt_exit_opp_100).astype(np.int16),
        "cnt_exit_repl_500": cnt_exit_repl_500,
        "exit_lots_over_top10_100": _safe_div(sum_exit_lots_100, top10_pre1, 0.0),
        "exit_peer_mean_log_dur_100": np.where(cnt_exit_100 > 0, np.log1p(sum_exit_dur_100 / np.maximum(cnt_exit_100, 1)), np.nan),

        "cnt_fifo_peers": cnt_fifo_peers,
        "cnt_wave_peers": cnt_wave_peers,
        "cnt_same_repl_peers": cnt_same_repl_peers,
        "cnt_repl_sync_200": cnt_repl_sync_200,
        "cnt_repl_sync_2000": cnt_repl_sync_2000,
        "cnt_benef_sync_500": cnt_benef_sync_500,

        "in_dist_200": in_dist_200,
        "in_ladder_200": in_ladder_200,
        "in_dist_1000": in_dist_1000,
        "in_ladder_1000": in_ladder_1000,
        "out_dist_100": out_dist_100,
        "out_ladder_100": out_ladder_100,
        "joint_dist_200": joint_dist_200,
        "joint_ladder_200": joint_ladder_200,
        "fifo_dist": fifo_dist,
        "fifo_ladder": fifo_ladder,
        "max_ladder_len": np.maximum.reduce([in_ladder_200, in_ladder_1000, out_ladder_100, joint_ladder_200, fifo_ladder]),

        "peer_mean_d0": np.where(has_peer, peer_d0_sum / peer_n_f, np.nan),
        "peer_lots_ratio": np.where(has_peer, np.log1p(lots0 / np.maximum(peer_lots_sum / peer_n_f, 1e-6)), np.nan),
        "peer_exact_size_cnt": peer_exact_size_cnt,
        "peer_mean_dur_ratio": np.where(peer_dur_ratio_cnt > 0, peer_dur_ratio_sum / np.maximum(peer_dur_ratio_cnt, 1), np.nan),
    }


def extract_session_features(tape: pl.DataFrame, tick: float, lot: float) -> pl.DataFrame:
    """Extract full V1 feature table for all distinct placed orders in one session."""
    n_rows = tape.height
    ts_ns = tape["timestamp"].cast(pl.Datetime("ns")).cast(pl.Int64).to_numpy()
    msg_arr = tape["msg_type"].to_numpy()
    side_arr = tape["side"].to_numpy()
    price_arr = tape["price"].to_numpy()
    size_arr = tape["size"].to_numpy()

    b1 = tape["bid_price_1"].to_numpy()
    a1 = tape["ask_price_1"].to_numpy()
    bs1 = tape["bid_size_1"].to_numpy().astype(np.float64)
    as1 = tape["ask_size_1"].to_numpy().astype(np.float64)

    # Pre-event BBO & 10-level aggregate book arrays (in O(10 * n_rows))
    bid_top5 = np.zeros(n_rows, dtype=np.float64)
    ask_top5 = np.zeros(n_rows, dtype=np.float64)
    bid_top10 = np.zeros(n_rows, dtype=np.float64)
    ask_top10 = np.zeros(n_rows, dtype=np.float64)
    for k in range(1, 11):
        bsk = np.nan_to_num(tape[f"bid_size_{k}"].to_numpy().astype(np.float64), nan=0.0)
        ask = np.nan_to_num(tape[f"ask_size_{k}"].to_numpy().astype(np.float64), nan=0.0)
        bid_top10 += bsk
        ask_top10 += ask
        if k <= 5:
            bid_top5 += bsk
            ask_top5 += ask

    mid = 0.5 * (b1 + a1)
    spread = np.rint((a1 - b1) / tick)
    obi1 = (bs1 - as1) / np.maximum(bs1 + as1, 1.0)
    obi5 = (bid_top5 - ask_top5) / np.maximum(bid_top5 + ask_top5, 1.0)
    obi10 = (bid_top10 - ask_top10) / np.maximum(bid_top10 + ask_top10, 1.0)

    # Pre-event BBO distance per tape row
    pre_b1 = np.empty(n_rows, dtype=np.float64)
    pre_a1 = np.empty(n_rows, dtype=np.float64)
    pre_b1[0] = np.nan
    pre_a1[0] = np.nan
    pre_b1[1:] = b1[:-1]
    pre_a1[1:] = a1[:-1]
    pre_same_bbo = np.where(side_arr == 1, pre_b1, pre_a1)
    dist_row = np.round((pre_same_bbo - price_arr) * side_arr / tick, 4)

    # Build order-level aggregations cleanly via Polars
    ev = tape.select("seq", "order_id", "msg_type", "side", "price", "size").with_columns(
        pl.Series("ts_ns", ts_ns),
        pl.Series("dist", dist_row),
    )

    is_place = C("msg_type") == "PLACE"
    is_trade = C("msg_type") == "TRADE"

    # Replacement trajectory per order (atomic CANCEL -> PLACE transitions)
    ev_r = ev.with_columns(
        C("msg_type").shift(1).over("order_id").alias("prev_msg"),
        C("price").shift(1).over("order_id").alias("prev_price"),
        C("size").shift(1).over("order_id").alias("prev_size"),
        C("dist").shift(1).over("order_id").alias("prev_dist"),
    ).filter(is_place & (C("prev_msg") == "CANCEL")).with_columns(
        (((C("price") - C("prev_price")) * C("side")) / tick).round(2).alias("dp"),
        (C("size") / pl.when(C("prev_size") > 0).then(C("prev_size"))).alias("srat"),
    )

    repl_agg = ev_r.group_by("order_id").agg(
        C("ts_ns").first().alias("t_repl1"),
        C("ts_ns").last().alias("t_repl_last"),
        C("dp").abs().sum().alias("abs_price_path"),
        (C("dp") > 0.01).sum().alias("n_price_toward"),
        (C("dp") < -0.01).sum().alias("n_price_away"),
        (C("srat") > 1.0001).sum().alias("n_size_up"),
        (C("srat") < 0.9999).sum().alias("n_size_dn"),
        C("srat").filter(C("dp").abs() < 0.01).max().alias("same_price_max_srat"),
        C("prev_dist").mean().alias("dist_at_repl_mean"),
        C("prev_dist").std().alias("dist_at_repl_std"),
    )

    orders = ev.group_by("order_id", maintain_order=True).agg(
        C("seq").first().alias("s0"),
        C("seq").last().alias("s1"),
        C("ts_ns").first().alias("t0"),
        C("ts_ns").last().alias("t1"),
        C("side").first().alias("side"),
        C("price").first().alias("p0"),
        C("price").last().alias("p1"),
        C("price").filter(is_place).last().alias("p_last_place"),
        C("size").first().alias("size0"),
        C("size").last().alias("size1"),
        C("size").filter(is_place).last().alias("size_last_place"),
        C("size").filter(is_place).max().alias("size_max_place"),
        C("ts_ns").filter(is_place).last().alias("t_last_place"),
        C("dist").first().alias("d0"),
        C("dist").last().alias("d1"),
        C("dist").min().alias("d_min"),
        C("dist").max().alias("d_max"),
        is_place.sum().alias("n_place"),
        is_trade.sum().alias("fills"),
        C("size").filter(is_trade).sum().alias("filled_size"),
        (C("msg_type").last() == "CANCEL").alias("cancel"),
        (C("msg_type").last() == "TRADE").alias("ends_trade"),
        (C("msg_type").last() == "PLACE").alias("ends_open"),
    ).filter(C("n_place") > 0).join(repl_agg, on="order_id", how="left", maintain_order="left")

    n = orders.height
    s0 = orders["s0"].to_numpy().astype(np.int64)
    s1 = orders["s1"].to_numpy().astype(np.int64)
    t0 = orders["t0"].to_numpy().astype(np.int64)
    t1 = orders["t1"].to_numpy().astype(np.int64)
    side = orders["side"].to_numpy().astype(np.int8)
    p0 = orders["p0"].to_numpy()
    p1 = orders["p1"].to_numpy()
    p_last_place = orders["p_last_place"].to_numpy()
    size0 = orders["size0"].to_numpy().astype(np.float64)
    size1 = orders["size1"].to_numpy().astype(np.float64)
    size_lp = orders["size_last_place"].to_numpy().astype(np.float64)
    size_mp = orders["size_max_place"].to_numpy().astype(np.float64)
    t_lp = orders["t_last_place"].to_numpy().astype(np.int64)
    d0 = orders["d0"].to_numpy()
    d1 = orders["d1"].to_numpy()
    d_min = orders["d_min"].to_numpy()
    d_max = orders["d_max"].to_numpy()
    n_place = orders["n_place"].to_numpy().astype(np.int32)
    fills = orders["fills"].to_numpy().astype(np.int32)
    filled_size = orders["filled_size"].fill_null(0).to_numpy().astype(np.float64)
    cancel = orders["cancel"].to_numpy()
    ends_trade = orders["ends_trade"].to_numpy()
    ends_open = orders["ends_open"].to_numpy()

    lots0 = size0 / lot
    lots1 = size1 / lot
    med_lots = float(np.median(lots0)) if n else 1.0
    q90_lots = float(np.quantile(lots0, 0.90)) if n else 1.0
    dur_ms = (t1 - t0) / 1e6
    steps = (s1 - s0).astype(np.float64)

    # Pre/Post indices (safe int64 clamping)
    pre0 = np.maximum(s0 - 1, 0)
    has_pre0 = s0 > 0
    pre1 = np.maximum(s1 - 1, 0)
    has_pre1 = s1 > 0

    # Match order's placement price to post-placement 10-level book!
    lvl0 = np.full(n, 11, dtype=np.int8)
    lvl_share0 = np.full(n, np.nan, dtype=np.float64)
    lvl_cnt0 = np.full(n, np.nan, dtype=np.float64)
    for k in range(1, 11):
        bp = tape[f"bid_price_{k}"].to_numpy()[s0]
        ap = tape[f"ask_price_{k}"].to_numpy()[s0]
        bs = tape[f"bid_size_{k}"].to_numpy()[s0].astype(np.float64)
        as_ = tape[f"ask_size_{k}"].to_numpy()[s0].astype(np.float64)
        bc = tape[f"bid_count_{k}"].to_numpy()[s0].astype(np.float64)
        ac = tape[f"ask_count_{k}"].to_numpy()[s0].astype(np.float64)
        sp_k = np.where(side == 1, bp, ap)
        ss_k = np.where(side == 1, bs, as_)
        sc_k = np.where(side == 1, bc, ac)
        hit = (lvl0 == 11) & np.isfinite(sp_k) & (np.abs(sp_k - p0) < tick * 0.25)
        lvl0[hit] = k
        lvl_share0[hit] = size0[hit] / np.maximum(ss_k[hit], 1.0)
        lvl_cnt0[hit] = sc_k[hit]

    same_sz1_pre0 = np.where(has_pre0, np.where(side == 1, bs1[pre0], as1[pre0]), np.nan)
    same_top5_pre0 = np.where(has_pre0, np.where(side == 1, bid_top5[pre0], ask_top5[pre0]), np.nan)
    same_top10_pre0 = np.where(has_pre0, np.where(side == 1, bid_top10[pre0], ask_top10[pre0]), np.nan)
    same_top10_pre1 = np.where(has_pre1, np.where(side == 1, bid_top10[pre1], ask_top10[pre1]), np.nan)

    # Signed OBI (positive = heavy on order's OWN side)
    obi1_pre0 = np.where(has_pre0, obi1[pre0] * side, np.nan)
    obi5_pre0 = np.where(has_pre0, obi5[pre0] * side, np.nan)
    obi10_pre0 = np.where(has_pre0, obi10[pre0] * side, np.nan)
    obi5_post0 = obi5[s0] * side
    obi10_post0 = obi10[s0] * side
    obi5_pre1 = np.where(has_pre1, obi5[pre1] * side, np.nan)
    obi10_pre1 = np.where(has_pre1, obi10[pre1] * side, np.nan)
    obi5_post1 = obi5[s1] * side
    obi10_post1 = obi10[s1] * side

    # Book evolution around t0+100ms, t1+100ms, t1+1s, t1+5s
    idx_in_p100 = np.minimum(np.searchsorted(ts_ns, t0 + 100_000_000, side="right") - 1, n_rows - 1)
    idx_out_p100 = np.minimum(np.searchsorted(ts_ns, t1 + 100_000_000, side="right") - 1, n_rows - 1)
    idx_out_p1s = np.minimum(np.searchsorted(ts_ns, t1 + 1_000_000_000, side="right") - 1, n_rows - 1)
    idx_out_p5s = np.minimum(np.searchsorted(ts_ns, t1 + 5_000_000_000, side="right") - 1, n_rows - 1)

    obi10_surge_in100 = obi10[idx_in_p100] * side - obi10_pre0
    obi10_collapse_out100 = obi10[idx_out_p100] * side - obi10_pre1
    obi10_collapse_out1s = obi10[idx_out_p1s] * side - obi10_pre1

    mid_pre0 = np.where(has_pre0, mid[pre0], np.nan)
    mid_pre1 = np.where(has_pre1, mid[pre1], np.nan)
    mid_shift_life = (mid_pre1 - mid_pre0) * side / tick
    mid_shift_out100 = (mid[idx_out_p100] - mid_pre1) * side / tick
    mid_shift_out1s = (mid[idx_out_p1s] - mid_pre1) * side / tick
    mid_shift_out5s = (mid[idx_out_p5s] - mid_pre1) * side / tick

    spread0 = np.where(has_pre0, spread[pre0], np.nan)
    spread1 = np.where(has_pre1, spread[pre1], np.nan)

    # Local message rate & terminal cancellation burst / null coincidence calibration!
    session_dur_s = max((ts_ns[-1] - ts_ns[0]) / 1e9, 1.0)
    session_rate = n_rows / session_dur_s
    msgs_in_2s = _window_count_sorted(ts_ns, t0, -1_000_000_000, 1_000_000_000) / 2.0
    msgs_out_2s = _window_count_sorted(ts_ns, t1, -1_000_000_000, 1_000_000_000) / 2.0
    rel_rate_in = msgs_in_2s / max(session_rate, 1e-3)
    rel_rate_out = msgs_out_2s / max(session_rate, 1e-3)

    # Terminal cancel & initial placement streams by side (for Poisson surprise & imbalance)
    same_p_200 = np.zeros(n, dtype=np.int32)
    opp_p_200 = np.zeros(n, dtype=np.int32)
    same_p_bg = np.zeros(n, dtype=np.float64)
    same_c_100 = np.zeros(n, dtype=np.int32)
    opp_c_100 = np.zeros(n, dtype=np.int32)
    same_c_bg = np.zeros(n, dtype=np.float64)
    same_c_seq16 = np.zeros(n, dtype=np.int32)
    opp_c_seq16 = np.zeros(n, dtype=np.int32)

    for s_val in (-1, 1):
        # All first placements on side s_val (already sorted by t0 & s0)
        p_m = side == s_val
        p_t = t0[p_m]
        # Terminal cancels on side s_val
        c_m = (side == s_val) & cancel
        c_t = np.sort(t1[c_m])
        c_s = np.sort(s1[c_m])

        sm = side == s_val
        om = side == -s_val

        # Placements around t0 (subtract 1 for self on same side)
        same_p_200[sm] = np.maximum(_window_count_sorted(p_t, t0[sm], -200_000_000, 200_000_000) - 1, 0)
        opp_p_200[om] = _window_count_sorted(p_t, t0[om], -200_000_000, 200_000_000)
        bg_p_tot = _window_count_sorted(p_t, t0[sm], -10_000_000_000, 10_000_000_000)
        bg_p_in = _window_count_sorted(p_t, t0[sm], -1_000_000_000, 1_000_000_000)
        same_p_bg[sm] = np.maximum(bg_p_tot - bg_p_in, 0) * (0.4 / 18.0)  # expected count in 400ms

        # Terminal cancels around t1 (subtract self if cancel)
        self_c = cancel[sm].astype(np.int32)
        same_c_100[sm] = np.maximum(_window_count_sorted(c_t, t1[sm], -100_000_000, 100_000_000) - self_c, 0)
        opp_c_100[om] = _window_count_sorted(c_t, t1[om], -100_000_000, 100_000_000)
        bg_c_tot = _window_count_sorted(c_t, t1[sm], -10_000_000_000, 10_000_000_000)
        bg_c_in = _window_count_sorted(c_t, t1[sm], -1_000_000_000, 1_000_000_000)
        same_c_bg[sm] = np.maximum(bg_c_tot - bg_c_in, 0) * (0.2 / 18.0)  # expected count in 200ms

        same_c_seq16[sm] = np.maximum(_window_count_sorted(c_s, s1[sm], -16, 16) - self_c, 0)
        opp_c_seq16[om] = _window_count_sorted(c_s, s1[om], -16, 16)

    place_surprise = np.log1p(same_p_200) - np.log1p(same_p_bg)
    cancel_surprise = np.log1p(same_c_100) - np.log1p(same_c_bg)

    # Opposing & Same-side Trade Context around exit t1 and during life [t0, t1]
    is_tr = msg_arr == "TRADE"
    tr_seq = np.flatnonzero(is_tr).astype(np.int64)
    tr_ts = ts_ns[tr_seq]
    tr_side = side_arr[tr_seq]
    tr_lots = size_arr[tr_seq].astype(np.float64) / lot

    opp_tr_prev_ms = np.full(n, np.nan)
    opp_tr_prev_dseq = np.full(n, np.nan)
    opp_tr_next_ms = np.full(n, np.nan)
    same_tr_prev_ms = np.full(n, np.nan)
    opp_tr_cnt_50 = np.zeros(n, dtype=np.int32)
    opp_tr_cnt_200 = np.zeros(n, dtype=np.int32)
    opp_tr_cnt_1000 = np.zeros(n, dtype=np.int32)
    opp_tr_vol_500 = np.zeros(n, dtype=np.float64)
    same_tr_vol_500 = np.zeros(n, dtype=np.float64)
    opp_tr_vol_after500 = np.zeros(n, dtype=np.float64)
    opp_tr_vol_life = np.zeros(n, dtype=np.float64)
    same_tr_vol_life = np.zeros(n, dtype=np.float64)

    for tr_s in (-1, 1):
        m_s = tr_side == tr_s
        ts_s = tr_ts[m_s]
        sq_s = tr_seq[m_s]
        vl_s = tr_lots[m_s]
        cs_s = np.zeros(len(vl_s) + 1, dtype=np.float64)
        if len(vl_s):
            np.cumsum(vl_s, out=cs_s[1:])

        # Orders whose OPPOSING resting side is tr_s (i.e. side == -tr_s)
        om = side == -tr_s
        if len(sq_s) and np.any(om):
            t1_o, s1_o, t0_o = t1[om], s1[om], t0[om]
            pos = np.searchsorted(sq_s, s1_o, side="left")
            hp = pos > 0
            lag_ms = np.full(len(t1_o), np.nan)
            lag_ds = np.full(len(t1_o), np.nan)
            lag_ms[hp] = (t1_o[hp] - ts_s[pos[hp] - 1]) / 1e6
            lag_ds[hp] = (s1_o[hp] - sq_s[pos[hp] - 1]).astype(np.float64)
            opp_tr_prev_ms[om] = lag_ms
            opp_tr_prev_dseq[om] = lag_ds

            pos_r = np.searchsorted(sq_s, s1_o, side="right")
            hn = pos_r < len(sq_s)
            nxt = np.full(len(t1_o), np.nan)
            nxt[hn] = (ts_s[pos_r[hn]] - t1_o[hn]) / 1e6
            opp_tr_next_ms[om] = nxt

            opp_tr_cnt_50[om] = _window_count_sorted(ts_s, t1_o, -50_000_000, -1)
            opp_tr_cnt_200[om] = _window_count_sorted(ts_s, t1_o, -200_000_000, -1)
            opp_tr_cnt_1000[om] = _window_count_sorted(ts_s, t1_o, -1_000_000_000, -1)
            opp_tr_vol_500[om] = _window_sum_sorted(ts_s, cs_s, t1_o, -500_000_000, -1)
            opp_tr_vol_after500[om] = _window_sum_sorted(ts_s, cs_s, t1_o, 1, 500_000_000)

            l_life = np.searchsorted(sq_s, s0[om], side="right")
            r_life = np.searchsorted(sq_s, s1_o, side="left")
            opp_tr_vol_life[om] = cs_s[r_life] - cs_s[l_life]

        # Orders whose SAME resting side is tr_s
        sm = side == tr_s
        if len(sq_s) and np.any(sm):
            t1_s, s1_s = t1[sm], s1[sm]
            pos = np.searchsorted(sq_s, s1_s, side="left")
            hp = pos > 0
            lag_ms = np.full(len(t1_s), np.nan)
            lag_ms[hp] = (t1_s[hp] - ts_s[pos[hp] - 1]) / 1e6
            same_tr_prev_ms[sm] = lag_ms
            same_tr_vol_500[sm] = _window_sum_sorted(ts_s, cs_s, t1_s, -500_000_000, -1)
            l_life = np.searchsorted(sq_s, s0[sm], side="right")
            r_life = np.searchsorted(sq_s, s1_s, side="left")
            # Subtract focal order's own filled lots to keep contextual trades independent!
            same_tr_vol_life[sm] = np.maximum((cs_s[r_life] - cs_s[l_life]) - filled_size[sm] / lot, 0.0)

    # Replacement features
    t_repl1 = orders["t_repl1"].to_numpy().astype(np.float64)
    t_repl_last = orders["t_repl_last"].to_numpy().astype(np.float64)
    abs_price_path = orders["abs_price_path"].fill_null(0.0).to_numpy()
    n_price_toward = orders["n_price_toward"].fill_null(0).to_numpy().astype(np.int32)
    n_price_away = orders["n_price_away"].fill_null(0).to_numpy().astype(np.int32)
    n_size_up = orders["n_size_up"].fill_null(0).to_numpy().astype(np.int32)
    n_size_dn = orders["n_size_dn"].fill_null(0).to_numpy().astype(np.int32)
    same_p_srat = orders["same_price_max_srat"].to_numpy()
    dist_repl_mean = orders["dist_at_repl_mean"].to_numpy()
    dist_repl_std = orders["dist_at_repl_std"].to_numpy()

    # Graph / Ladder / Beneficiary neighborhood features
    graph_feats = _extract_order_graph_features(
        s0=s0, s1=s1, t0=t0, t1=t1, side=side, p0=p0, p1=p1,
        lots0=lots0, d0=d0, cancel=cancel, ends_trade=ends_trade,
        n_place=n_place, t_repl1=t_repl1, t_repl_last=t_repl_last,
        tick=tick, top10_pre0=same_top10_pre0 / lot, top10_pre1=same_top10_pre1 / lot,
    )

    # Assemble clean Polars DataFrame
    lot_rank = pl.Series(lots0).rank(method="average").to_numpy() / max(n, 1)
    dur_rank = pl.Series(dur_ms).rank(method="average").to_numpy() / max(n, 1)
    withdrawn = np.where(cancel, _safe_div(size1, size_lp, 0.0), 0.0)
    last_span_ms = (t1 - t_lp) / 1e6
    first_span_ms = np.where(np.isfinite(t_repl1), (t_repl1 - t0) / 1e6, np.nan)
    repl_rate = (n_place - 1) / np.maximum(dur_ms / 1000.0, 0.01)

    cols = {
        "order_id": orders["order_id"],
        # Group 1: Lifecycle & scale-invariant shape (scale-free across instruments!)
        "log_lots_over_med": np.log1p(lots0 / max(med_lots, 1e-6)),
        "lots_over_q90": lots0 / max(q90_lots, 1e-6),
        "lot_rank": lot_rank,
        "log_last_lots_over_med": np.log1p(lots1 / max(med_lots, 1e-6)),
        "dist0": d0,
        "dist1": d1,
        "dist_min": d_min,
        "dist_max": d_max,
        "dist_change": d1 - d0,
        "dist_to_min": d0 - d_min,
        "dist_over_spread": d0 / np.maximum(np.nan_to_num(spread0, nan=1.0), 1.0),
        "spread0": spread0,
        "spread_change": spread1 - spread0,
        "mid_shift_life": mid_shift_life,
        "mid_shift_out100": mid_shift_out100,
        "mid_shift_out1s": mid_shift_out1s,
        "mid_shift_out5s": mid_shift_out5s,
        "log_elapsed_ms": np.log1p(np.maximum(dur_ms, 0.0)),
        "log_steps": np.log1p(np.maximum(steps, 0.0)),
        "dur_rank": dur_rank,
        "log_dur_x_rate": np.log1p(np.maximum(dur_ms / 1000.0 * session_rate, 0.0)),
        "cancel": cancel.astype(np.int8),
        "ends_trade": ends_trade.astype(np.int8),
        "ends_open": ends_open.astype(np.int8),
        "fills": fills,
        "fill_frac": filled_size / np.maximum(size0, 1.0),
        "withdrawn": withdrawn,

        # Group 2: Replacements & reprices
        "n_place": n_place,
        "log_n_repl": np.log1p(np.maximum(n_place - 1, 0)),
        "log_repl_rate": np.log1p(np.maximum(repl_rate, 0.0)),
        "repl_per_step": (n_place - 1) / np.maximum(steps, 1.0),
        "price_shift": np.rint((p_last_place - p0) * side / tick),
        "abs_price_path": abs_price_path,
        "n_price_toward": n_price_toward,
        "n_price_away": n_price_away,
        "n_size_up": n_size_up,
        "n_size_dn": n_size_dn,
        "size_ratio_last": _safe_div(size_lp, size0, 1.0),
        "size_ratio_max": _safe_div(size_mp, size0, 1.0),
        "same_price_max_srat": same_p_srat,
        "log_last_span_ms": np.log1p(np.maximum(last_span_ms, 0.0)),
        "last_span_frac": np.where(dur_ms > 1e-3, last_span_ms / np.maximum(dur_ms, 1e-3), 1.0),
        "log_first_span_ms": np.where(np.isfinite(first_span_ms), np.log1p(np.maximum(first_span_ms, 0.0)), np.nan),
        "log_mean_spell_ms": np.log1p(np.maximum(dur_ms / np.maximum(n_place, 1), 0.0)),
        "dist_at_repl_mean": dist_repl_mean,
        "dist_at_repl_std": dist_repl_std,

        # Group 3: 10-level book footprint & pressure shift
        "lvl0": lvl0,
        "lvl_share0": lvl_share0,
        "lvl_cnt0": lvl_cnt0,
        "log_rel_sz1": np.where(np.isfinite(same_sz1_pre0) & (same_sz1_pre0 > 0), np.log1p(size0 / np.maximum(same_sz1_pre0, 1.0)), np.nan),
        "rel_sz1": _safe_div(size0, same_sz1_pre0, np.nan),
        "rel_sz5": _safe_div(size0, same_top5_pre0, np.nan),
        "rel_sz10": _safe_div(size0, same_top10_pre0, np.nan),
        "obi1_pre0": obi1_pre0,
        "obi5_pre0": obi5_pre0,
        "obi10_pre0": obi10_pre0,
        "dobi5_in": obi5_post0 - obi5_pre0,
        "dobi10_in": obi10_post0 - obi10_pre0,
        "obi5_pre1": obi5_pre1,
        "obi10_pre1": obi10_pre1,
        "dobi5_out": obi5_post1 - obi5_pre1,
        "dobi10_out": obi10_post1 - obi10_pre1,
        "obi10_change_life": obi10_pre1 - obi10_pre0,
        "obi10_surge_in100": obi10_surge_in100,
        "obi10_collapse_out100": obi10_collapse_out100,
        "obi10_collapse_out1s": obi10_collapse_out1s,

        # Group 5: Opposing & same-side trades
        "log_opp_tr_prev_ms": np.where(np.isfinite(opp_tr_prev_ms), np.log1p(np.maximum(opp_tr_prev_ms, 0.0)), np.nan),
        "log_opp_tr_prev_dseq": np.where(np.isfinite(opp_tr_prev_dseq), np.log1p(np.maximum(opp_tr_prev_dseq, 0.0)), np.nan),
        "log_opp_tr_next_ms": np.where(np.isfinite(opp_tr_next_ms), np.log1p(np.maximum(opp_tr_next_ms, 0.0)), np.nan),
        "log_same_tr_prev_ms": np.where(np.isfinite(same_tr_prev_ms), np.log1p(np.maximum(same_tr_prev_ms, 0.0)), np.nan),
        "opp_minus_same_tr_log": (
            np.where(np.isfinite(opp_tr_prev_ms), np.log1p(np.maximum(opp_tr_prev_ms, 0.0)), np.nan)
            - np.where(np.isfinite(same_tr_prev_ms), np.log1p(np.maximum(same_tr_prev_ms, 0.0)), np.nan)
        ),
        "opp_tr_cnt_50": opp_tr_cnt_50,
        "opp_tr_cnt_200": opp_tr_cnt_200,
        "opp_tr_cnt_1000": opp_tr_cnt_1000,
        "opp_tr_vol_500_rel": _safe_div(opp_tr_vol_500, same_top10_pre1 / lot, 0.0),
        "tr_vol_imb_500": (opp_tr_vol_500 - same_tr_vol_500) / (opp_tr_vol_500 + same_tr_vol_500 + 1.0),
        "opp_tr_vol_after500_rel": _safe_div(opp_tr_vol_after500, same_top10_pre1 / lot, 0.0),
        "tr_vol_imb_life": (opp_tr_vol_life - same_tr_vol_life) / (opp_tr_vol_life + same_tr_vol_life + 1.0),
        "log_opp_tr_vol_life_norm": np.log1p(opp_tr_vol_life / max(med_lots, 1e-6)),
        "log_same_tr_vol_life_norm": np.log1p(same_tr_vol_life / max(med_lots, 1e-6)),

        # Group 6: Local tape rate & Poisson burst surprise
        "log_rel_rate_in": np.log1p(np.maximum(rel_rate_in, 0.0)),
        "log_rel_rate_out": np.log1p(np.maximum(rel_rate_out, 0.0)),
        "same_p_200": same_p_200,
        "place_burst_imb_200": (same_p_200 - opp_p_200) / (same_p_200 + opp_p_200 + 1.0),
        "place_surprise": place_surprise,
        "same_c_100": same_c_100,
        "cancel_burst_imb_100": (same_c_100 - opp_c_100) / (same_c_100 + opp_c_100 + 1.0),
        "cancel_burst_imb_seq16": (same_c_seq16 - opp_c_seq16) / (same_c_seq16 + opp_c_seq16 + 1.0),
        "cancel_surprise": cancel_surprise,
    }
    cols.update(graph_feats)

    # Cast float64 -> float32 for compact caching & fast tree histogramming
    df = pl.DataFrame(cols)
    float_cols = [c for c, dt in df.schema.items() if dt == pl.Float64]
    if float_cols:
        df = df.with_columns([pl.col(c).cast(pl.Float32) for c in float_cols])
    return df


def feature_columns(df: pl.DataFrame) -> list[str]:
    exclude = {"order_id", "file_id", "label", "episode_id", "symbol"}
    return [c for c in df.columns if c not in exclude]


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    files = pl.read_parquet("data/train/files.parquet").sort("file_id")
    row = files.filter(C("symbol") == "700").row(0, named=True)
    tape = pl.read_parquet(resolve_train_tape(row["file_id"]), columns=TAPE_COLS)
    feats = extract_session_features(tape, row["tick_size"], row["lot_size"])
    dt = time.perf_counter() - t0
    expected = tape.filter(C("msg_type") == "PLACE")["order_id"].unique(maintain_order=True)
    assert feats["order_id"].equals(expected), "Order ID mismatch!"
    print(f"Extracted {feats.height} orders x {len(feature_columns(feats))} features in {dt:.2f}s")
    print("Columns:", feature_columns(feats))
