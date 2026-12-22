"""Causal SI-HMM score tracker with wide-window relocalisation recovery.

Uses a ``track(act, on, pitches, offsets)`` signature and strictly causal
frame-by-frame state interface (``new_state`` + ``si_hmm_step``).

Keeps the base tracker (parameters and Viterbi kernel) and adds a causal, event-driven Smith-Waterman relocalisation layer that
activates only when the main tracker's recent onset fit becomes poor:

1. Causal acoustic onset ring buffer (``B_MAX = 20`` slots, ~11 KB state):
   Records rising-edge acoustic onset peaks (``max_rf >= 0.42``, merging rolled-chord
   peaks within ``<= 2`` frames / 40 ms) alongside the main Viterbi tracker's net
   cumulative log-likelihood gain ``b_val`` per acoustic onset. Because the buffer is
   event-driven (not wall-clock driven), pauses and fermatas push zero events and
   never degrade the fit score.
2. Low-overhead lost-state trigger:
   Fires at most once every ``check_stride = 2`` acoustic onsets when (a) the main
   tracker is overdue for the next score event (protecting long held chords and
   un-notated cadenzas up to ``overdue_cap_s = 6.0`` s) AND (b) net Viterbi gain over
   the last ``trig_w = 10`` acoustic onsets drops to ``<= 10.0`` (vs ~30-45 on track).
3. Full-score Smith-Waterman mini-Viterbi relocalisation:
   Aligns the last ``reloc_w = 16`` buffered acoustic onsets across ``[0, M - 1]``
   using the tracker's Bayesian pitch-emission LLR + skip costs + tempo-consistency
   penalty + insertion penalty + mild log-distance tie-breaker. Tracks distinct
   matched pitches via a 128-bit bitmask (rejecting 1-2 pitch trills and repeated
   accompaniment ostinatos) and alignment time span (rejecting short ornament runs).
4. Strict GLRT jump & 2-step trajectory confirmation:
   Requires high absolute fit (``>= 24.0``, ``>= 7`` matched onsets, ``>= 5`` distinct
   pitches, ``>= 1.0`` s span), clear margin over both the local mini-Viterbi score
   and the main tracker's own recent gain (``>= 14.0``), uniqueness over the best
   competing peak outside ``+-15`` events (``>= 6.0``), and 2-step forward-advancing
   trajectory confirmation separated by ``0.7..6.0`` s. On jump, resets the active
   trellis and seeds a ``+-8`` event neighborhood around the relocalised position from
   the mini-Viterbi's final row (carrying its tempo estimate).
"""
import numba as nb
import numpy as np

FPS = 50.0
LAT = 0.12
B_MAX = 20

PARAMS = dict(
    # --- Base tracker parameters ---
    p_hit=0.45,
    q0=0.01,
    pi_prior=0.05,
    gamma=0.5,
    step_cost=0.25,
    skip_base=0.55,
    skip_note=0.40,
    lam_fast=5.5,
    lam_slow=1.0,
    fast_cap=3.0,
    fast_cap_skip_add=1.5,
    pause_cap=1.5,
    tau0=0.06,
    max_skip=16,
    win_back=80,
    win_fwd=100,
    max_win_back=200,
    max_win_fwd=400,
    min_rep_dt=3.5 / FPS,
    tail_ratio=0.98,
    chord_decay=0.85,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    max_neg_dp=-160.0,
    stay_decay=0.5,
    stay_overdue=1.5,
    unexp_pen=0.55,
    # --- Causal relocalisation parameters (tuned on development data only) ---
    buf_thr=0.42,
    merge_frames=2,
    reloc_w=16,
    trig_w=10,
    trig_max_gain=10.0,
    check_stride=2,
    jump_cooldown=12,
    reloc_radius=0,
    reloc_max_skip=5,
    reloc_ins_pen=2.2,
    reloc_t_lam=2.5,
    reloc_t_cap=3.0,
    reloc_dist_alpha=0.4,
    local_r=25,
    excl_r=15,
    min_score=24.0,
    min_matches=7,
    min_pitches=5,
    min_span_s=1.0,
    margin_local=14.0,
    margin_second=6.0,
    confirm_steps=2,
    confirm_min_dt=0.7,
    confirm_max_dt=6.0,
    overdue_cap_s=6.0,
    seed_r=8,
)


@nb.njit(inline="always")
def _popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@nb.njit
def _reloc_search(
    buf_rf,
    buf_t,
    buf_head,
    w_len,
    k_cur,
    on,
    pitches,
    offsets,
    ev_skip_cs,
    p_hit,
    q0,
    pi_prior,
    gamma,
    step_cost,
    unexp_pen,
    tau0,
    init_tempo,
    reloc_radius,
    reloc_max_skip,
    reloc_ins_pen,
    reloc_t_lam,
    reloc_t_cap,
    reloc_dist_alpha,
    local_r,
    excl_r,
    rdp,
    rt,
    rt0,
    rv,
    rnm,
    rlast,
    rplo,
    rphi,
    ndp,
    nt,
    nt0,
    nv,
    nnm,
    nlast,
    nplo,
    nphi,
):
    """Causal Smith-Waterman mini-Viterbi over the last ``w_len`` buffered acoustic onsets."""
    M = len(on)
    NEG_INF = -1e18
    if reloc_radius > 0 and k_cur >= 0:
        s_lo = k_cur - reloc_radius
        s_hi = k_cur + reloc_radius
        if s_lo < 0:
            s_lo = 0
        if s_hi >= M:
            s_hi = M - 1
    else:
        s_lo = 0
        s_hi = M - 1

    inv_pi = 1.0 / pi_prior
    inv_1mpi = 1.0 / (1.0 - pi_prior)
    L_ev = np.empty(88, dtype=np.float64)

    for m in range(s_lo, s_hi + 1):
        rdp[m] = NEG_INF
        rt[m] = -1.0
        rt0[m] = -1.0
        rv[m] = init_tempo
        rnm[m] = 0
        rlast[m] = -1
        rplo[m] = np.uint64(0)
        rphi[m] = np.uint64(0)

    bcap = buf_rf.shape[0]
    start_slot = (buf_head - w_len) % bcap

    for i in range(w_len):
        slot = (start_slot + i) % bcap
        t_i = buf_t[slot]
        n_loud = 0
        for p in range(88):
            u = float(buf_rf[slot, p])
            if u >= 0.5:
                n_loud += 1
            if u < 1e-5:
                u = 1e-5
            elif u > 1.0 - 1e-5:
                u = 1.0 - 1e-5
            num = (1.0 - p_hit) * (1.0 - u) * inv_1mpi + p_hit * u * inv_pi
            den = (1.0 - q0) * (1.0 - u) * inv_1mpi + q0 * u * inv_pi
            L_ev[p] = np.log(num / den)

        for m in range(s_lo, s_hi + 1):
            best_val = NEG_INF
            best_t = -1.0
            best_t0 = -1.0
            best_v = init_tempo
            best_nm = 0
            best_last = -1
            best_plo = np.uint64(0)
            best_phi = np.uint64(0)

            # Insertion: extra/unmatched acoustic onset i
            if rdp[m] > NEG_INF * 0.5:
                v_ins = rdp[m] - reloc_ins_pen
                if v_ins > 0.0:
                    best_val = v_ins
                    best_t = rt[m]
                    best_t0 = rt0[m]
                    best_v = rv[m]
                    best_nm = rnm[m]
                    best_last = rlast[m]
                    best_plo = rplo[m]
                    best_phi = rphi[m]

            p_s = offsets[m]
            p_e = offsets[m + 1]
            sz = p_e - p_s
            if sz > 0:
                if sz == 1:
                    llr = L_ev[pitches[p_s]]
                else:
                    llr = 0.0
                    for idx in range(p_s, p_e):
                        llr += L_ev[pitches[idx]]
                    if gamma != 0.0:
                        llr /= float(sz) ** gamma

                if unexp_pen > 0.0 and n_loud > 0:
                    explained = 0
                    for idx in range(p_s, p_e):
                        if buf_rf[slot, pitches[idx]] >= 0.5:
                            explained += 1
                    extra = n_loud - explained
                    if extra > 0:
                        llr -= unexp_pen * float(extra)

                if llr > step_cost:
                    mlo = np.uint64(0)
                    mhi = np.uint64(0)
                    for idx in range(p_s, p_e):
                        pp = pitches[idx]
                        if buf_rf[slot, pp] >= 0.30:
                            if pp < 64:
                                mlo |= np.uint64(1) << np.uint64(pp)
                            else:
                                mhi |= np.uint64(1) << np.uint64(pp - 64)

                    # Fresh Smith-Waterman suffix start at (i, m)
                    v_start = llr - step_cost
                    if v_start > best_val:
                        best_val = v_start
                        best_t = t_i
                        best_t0 = t_i
                        best_v = init_tempo
                        best_nm = 1
                        best_last = i
                        best_plo = mlo
                        best_phi = mhi

                    # Advance from j -> m
                    j_lo = m - reloc_max_skip - 1
                    if j_lo < s_lo:
                        j_lo = s_lo
                    for j in range(j_lo, m):
                        base = rdp[j]
                        if base <= NEG_INF * 0.5:
                            continue
                        dt = t_i - rt[j]
                        if dt < 0.015:
                            continue
                        db = on[m] - on[j]
                        if db <= 1e-6:
                            continue
                        inst_v = db / dt
                        if inst_v < 0.2 or inst_v > 12.0:
                            continue
                        sk = ev_skip_cs[m] - ev_skip_cs[j + 1]
                        t_pen = 0.0
                        vj = rv[j]
                        if rnm[j] >= 2:
                            dt_exp = db / vj
                            lr = np.log((dt + tau0) / (dt_exp + tau0))
                            tp = reloc_t_lam * lr * lr
                            if tp > reloc_t_cap:
                                tp = reloc_t_cap
                            t_pen = tp
                        val = base + llr - step_cost - sk - t_pen
                        if val > best_val:
                            best_val = val
                            best_t = t_i
                            best_t0 = rt0[j]
                            best_nm = rnm[j] + 1
                            best_last = i
                            best_plo = rplo[j] | mlo
                            best_phi = rphi[j] | mhi
                            cv = inst_v
                            if cv < 0.3:
                                cv = 0.3
                            elif cv > 9.0:
                                cv = 9.0
                            if rnm[j] < 2:
                                best_v = cv
                            else:
                                dlog = np.log(cv / vj)
                                if dlog > 0.8:
                                    dlog = 0.8
                                elif dlog < -0.8:
                                    dlog = -0.8
                                best_v = vj * np.exp(0.35 * dlog)
                                if best_v < 0.3:
                                    best_v = 0.3
                                elif best_v > 9.0:
                                    best_v = 9.0

            ndp[m] = best_val
            nt[m] = best_t
            nt0[m] = best_t0
            nv[m] = best_v
            nnm[m] = best_nm
            nlast[m] = best_last
            nplo[m] = best_plo
            nphi[m] = best_phi

        for m in range(s_lo, s_hi + 1):
            rdp[m] = ndp[m]
            rt[m] = nt[m]
            rt0[m] = nt0[m]
            rv[m] = nv[m]
            rnm[m] = nnm[m]
            rlast[m] = nlast[m]
            rplo[m] = nplo[m]
            rphi[m] = nphi[m]

    best_k = -1
    best_adj = NEG_INF
    best_raw = NEG_INF
    best_nm = 0
    best_np = 0
    best_span = 0.0
    s_local = 0.0

    for m in range(s_lo, s_hi + 1):
        sc = rdp[m]
        if sc <= NEG_INF * 0.5:
            continue
        if k_cur >= 0 and abs(m - k_cur) <= local_r:
            if sc > s_local:
                s_local = sc
        if rlast[m] >= w_len - 2:
            d_pen = 0.0
            if reloc_dist_alpha > 0.0 and k_cur >= 0:
                d_pen = reloc_dist_alpha * np.log(1.0 + abs(m - k_cur) / 50.0)
            adj = sc - d_pen
            if adj > best_adj:
                best_adj = adj
                best_raw = sc
                best_k = m
                best_nm = rnm[m]
                best_np = _popcount64(rplo[m]) + _popcount64(rphi[m])
                best_span = rt[m] - rt0[m]

    s_second = 0.0
    if best_k >= 0:
        for m in range(s_lo, s_hi + 1):
            if abs(m - best_k) > excl_r:
                sc = rdp[m]
                if sc > s_second:
                    s_second = sc

    return best_k, best_raw, best_adj, s_local, s_second, best_nm, best_np, best_span


@nb.njit
def si_hmm_step(
    act,
    f0,
    dp,
    t_ent,
    v_est,
    n_steps,
    prev_a,
    r_prev1,
    buf_rf,
    buf_t,
    buf_bval,
    st,
    on,
    pitches,
    offsets,
    p_hit=0.45,
    q0=0.01,
    pi_prior=0.05,
    gamma=0.5,
    step_cost=0.25,
    skip_base=0.55,
    skip_note=0.40,
    lam_fast=5.5,
    lam_slow=1.0,
    fast_cap=3.0,
    fast_cap_skip_add=1.5,
    pause_cap=1.5,
    tau0=0.06,
    max_skip=16,
    win_back=80,
    win_fwd=100,
    max_win_back=200,
    max_win_fwd=400,
    min_rep_dt=3.5 / FPS,
    tail_ratio=0.98,
    chord_decay=0.85,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    max_neg_dp=-160.0,
    stay_decay=0.5,
    stay_overdue=1.5,
    unexp_pen=0.55,
    buf_thr=0.42,
    merge_frames=2,
    reloc_w=16,
    trig_w=10,
    trig_max_gain=10.0,
    check_stride=2,
    jump_cooldown=12,
    reloc_radius=0,
    reloc_max_skip=5,
    reloc_ins_pen=2.2,
    reloc_t_lam=2.5,
    reloc_t_cap=3.0,
    reloc_dist_alpha=0.4,
    local_r=25,
    excl_r=15,
    min_score=24.0,
    min_matches=7,
    min_pitches=5,
    min_span_s=1.0,
    margin_local=14.0,
    margin_second=6.0,
    confirm_steps=2,
    confirm_min_dt=0.7,
    confirm_max_dt=6.0,
    overdue_cap_s=6.0,
    seed_r=8,
):
    """Strictly causal frame-by-frame Viterbi score tracker with relocalisation recovery.

    Calling this function one frame at a time (``act[f:f+1], f``) produces bit-for-bit
    identical states and outputs to calling it on a contiguous slice.
    """
    T = act.shape[0]
    M = len(on)
    N = M + 1
    NEG_INF = -1e18

    out_k = np.empty(T, dtype=np.int32)
    if T == 0 or M == 0:
        for f in range(T):
            out_k[f] = 0
        return out_k

    L1 = np.empty(88, dtype=np.float64)
    Lc = np.empty(88, dtype=np.float64)
    rf_arr = np.empty(88, dtype=np.float32)

    ev_skip = np.empty(M, dtype=np.float64)
    next_db = np.empty(M, dtype=np.float64)
    for m in range(M):
        sz = offsets[m + 1] - offsets[m]
        ev_skip[m] = skip_base + skip_note * (float(sz) ** (1.0 - gamma)) if sz > 0 else skip_base
        next_db[m] = (on[m + 1] - on[m]) if (m + 1 < M) else 1.0
    ev_skip_cs = np.zeros(M + 1, dtype=np.float64)
    for m in range(M):
        ev_skip_cs[m + 1] = ev_skip_cs[m] + ev_skip[m]

    new_dp = np.empty(N, dtype=np.float64)
    new_t = np.empty(N, dtype=np.float64)
    new_v = np.empty(N, dtype=np.float64)
    new_ns = np.empty(N, dtype=np.int32)

    # Scratch arrays for relocaliser (only touched when trigger fires)
    rdp = np.empty(M, dtype=np.float64)
    rt = np.empty(M, dtype=np.float64)
    rt0 = np.empty(M, dtype=np.float64)
    rv = np.empty(M, dtype=np.float64)
    rnm = np.empty(M, dtype=np.int32)
    rlast = np.empty(M, dtype=np.int32)
    rplo = np.empty(M, dtype=np.uint64)
    rphi = np.empty(M, dtype=np.uint64)
    ndp = np.empty(M, dtype=np.float64)
    nt = np.empty(M, dtype=np.float64)
    nt0 = np.empty(M, dtype=np.float64)
    nv = np.empty(M, dtype=np.float64)
    nnm = np.empty(M, dtype=np.int32)
    nlast = np.empty(M, dtype=np.int32)
    nplo = np.empty(M, dtype=np.uint64)
    nphi = np.empty(M, dtype=np.uint64)

    inv_pi = 1.0 / pi_prior
    inv_1mpi = 1.0 / (1.0 - pi_prior)

    best_state = st[0]
    act_lo = st[1]
    act_hi = st[2]
    prev_loud = st[3]
    buf_head = st[4]
    buf_count = st[5]
    ev_total = st[6]
    last_ev_f = st[7]
    last_check_ev = st[8]
    last_jump_ev = st[9]
    cand_k = st[10]
    cand_ev = st[11]
    n_jumps = st[12]
    n_checks = st[13]

    bcap = buf_rf.shape[0]
    pending_gain = buf_bval[bcap]
    cand_t = buf_bval[bcap + 1]

    for f in range(T):
        gf = f0 + f
        t_now = gf / FPS
        any_pos = False
        max_rf = 0.0
        n_loud = 0

        for p in range(88):
            af = float(act[f, p])
            ap = float(prev_a[p])
            prev_a[p] = act[f, p]

            rf = af if af >= tail_ratio * ap else 0.0
            rf_arr[p] = rf
            if rf > max_rf:
                max_rf = rf
            if rf >= 0.5:
                n_loud += 1

            uc = rf
            v1 = chord_decay * float(r_prev1[p])
            if v1 > uc:
                uc = v1
            r_prev1[p] = rf

            if uc > pi_prior or rf > pi_prior:
                any_pos = True

            u1 = rf
            if u1 < 1e-5:
                u1 = 1e-5
            elif u1 > 1.0 - 1e-5:
                u1 = 1.0 - 1e-5
            num = (1.0 - p_hit) * (1.0 - u1) * inv_1mpi + p_hit * u1 * inv_pi
            den = (1.0 - q0) * (1.0 - u1) * inv_1mpi + q0 * u1 * inv_pi
            L1[p] = np.log(num / den)

            u2 = uc
            if u2 < 1e-5:
                u2 = 1e-5
            elif u2 > 1.0 - 1e-5:
                u2 = 1.0 - 1e-5
            num = (1.0 - p_hit) * (1.0 - u2) * inv_1mpi + p_hit * u2 * inv_pi
            den = (1.0 - q0) * (1.0 - u2) * inv_1mpi + q0 * u2 * inv_pi
            Lc[p] = np.log(num / den)

        if not any_pos:
            prev_loud = 0
            out_k[f] = best_state - 1 if best_state > 0 else 0
            continue

        # Keep state 0 out of the active range even after a frame with no viable score states
        if best_state == 0:
            act_lo = 1

        k_lo = best_state - win_back
        k_hi = best_state + win_fwd
        if best_state > 0:
            if act_lo > 0 and act_lo < k_lo:
                k_lo = act_lo
            if k_lo < best_state - max_win_back:
                k_lo = best_state - max_win_back
            f_hi = act_hi + max_skip + 1
            if f_hi > k_hi:
                k_hi = f_hi
            if k_hi > best_state + max_win_fwd:
                k_hi = best_state + max_win_fwd
        if k_lo < 1:
            k_lo = 1
        if k_hi > M:
            k_hi = M

        # STAY branch (+ leading-edge-only overdue-stay decay + end-of-score guard)
        is_loud_now = 1 if (max_rf >= 0.5) else 0
        loud_frame = (stay_decay > 0.0) and (is_loud_now == 1) and (prev_loud == 0)
        prev_loud = is_loud_now

        for k in range(k_lo, k_hi + 1):
            val_stay = dp[k]
            if loud_frame and val_stay > NEG_INF * 0.5 and n_steps[k] >= 2:
                ev_k = k - 1
                if ev_k < M - 1:
                    dt_s = t_now - t_ent[k]
                    dt_exp_next = next_db[ev_k] / v_est[k]
                    if dt_s > stay_overdue * (dt_exp_next + tau0):
                        p_s = offsets[ev_k]
                        p_e = offsets[ev_k + 1]
                        max_in_k = 0.0
                        for idx in range(p_s, p_e):
                            rv_k = float(rf_arr[pitches[idx]])
                            if rv_k > max_in_k:
                                max_in_k = rv_k
                        if max_in_k < 0.35:
                            val_stay -= stay_decay
            new_dp[k] = val_stay
            new_t[k] = t_ent[k]
            new_v[k] = v_est[k]
            new_ns[k] = n_steps[k]

        # ADVANCE branch
        for k in range(k_lo, k_hi + 1):
            ev_k = k - 1
            p_start = offsets[ev_k]
            p_end = offsets[ev_k + 1]
            sz = p_end - p_start
            if sz == 0:
                continue

            if sz == 1:
                llr = L1[pitches[p_start]]
            else:
                llr = 0.0
                for idx in range(p_start, p_end):
                    llr += Lc[pitches[idx]]
                if gamma != 0.0:
                    llr /= float(sz) ** gamma

            if unexp_pen > 0.0 and n_loud > 0:
                explained = 0
                for idx in range(p_start, p_end):
                    if rf_arr[pitches[idx]] >= 0.5:
                        explained += 1
                extra = n_loud - explained
                if extra > 0:
                    llr -= unexp_pen * float(extra)

            if llr <= step_cost:
                continue

            j_lo = k - max_skip - 1
            if j_lo < 0:
                j_lo = 0

            best_val = new_dp[k]
            best_t = new_t[k]
            best_v = new_v[k]
            best_ns = new_ns[k]

            for j in range(j_lo, k):
                base = dp[j]
                if base <= NEG_INF * 0.5:
                    continue

                if j == 0:
                    sk = ev_skip_cs[ev_k]
                    val = base + llr - step_cost - sk
                    if val > best_val:
                        best_val = val
                        best_t = t_now
                        best_v = init_tempo
                        best_ns = 1
                else:
                    ev_j = j - 1
                    dt = t_now - t_ent[j]
                    if dt < 1e-6:
                        continue
                    if dt < min_rep_dt:
                        overlap = False
                        j_ps = offsets[ev_j]
                        j_pe = offsets[ev_j + 1]
                        for a_i in range(p_start, p_end):
                            pa = pitches[a_i]
                            for b_i in range(j_ps, j_pe):
                                if pitches[b_i] == pa:
                                    overlap = True
                                    break
                            if overlap:
                                break
                        if overlap:
                            continue

                    n_sk = k - j - 1
                    sk = ev_skip_cs[ev_k] - ev_skip_cs[ev_j + 1]
                    db = on[ev_k] - on[ev_j]
                    vj = v_est[j]
                    t_pen = 0.0
                    if n_steps[j] >= 2 and db > 0.0:
                        dt_exp = db / vj
                        lr = np.log((dt + tau0) / (dt_exp + tau0))
                        trust = 1.0 if n_steps[j] >= 5 else 0.25 * (n_steps[j] - 1)
                        if lr < 0.0:
                            tp = trust * lam_fast * lr * lr
                            fc = fast_cap + fast_cap_skip_add * float(n_sk)
                            if fc > 0.0 and tp > fc:
                                tp = fc
                            t_pen = tp
                        else:
                            tp = trust * lam_slow * lr * lr
                            if tp > pause_cap:
                                tp = pause_cap
                            t_pen = tp

                    val = base + llr - step_cost - sk - t_pen
                    if val > best_val:
                        best_val = val
                        best_t = t_now
                        best_ns = n_steps[j] + 1
                        if (k - j) <= 4 and dt >= 0.04 and db > 0.02 and dt <= 2.5:
                            inst_v = db / dt
                            if inst_v < 0.3:
                                inst_v = 0.3
                            elif inst_v > 9.0:
                                inst_v = 9.0
                            if n_steps[j] < 3:
                                best_v = inst_v
                            else:
                                dlog = np.log(inst_v / vj)
                                if dlog > max_vstep:
                                    dlog = max_vstep
                                elif dlog < -max_vstep:
                                    dlog = -max_vstep
                                best_v = vj * np.exp(tempo_alpha * dlog)
                                if best_v < 0.3:
                                    best_v = 0.3
                                elif best_v > 9.0:
                                    best_v = 9.0
                        else:
                            best_v = vj

            new_dp[k] = best_val
            new_t[k] = best_t
            new_v[k] = best_v
            new_ns[k] = best_ns

        for k in range(k_lo, k_hi + 1):
            dp[k] = new_dp[k]
            t_ent[k] = new_t[k]
            v_est[k] = new_v[k]
            n_steps[k] = new_ns[k]

        if k_lo < act_lo:
            act_lo = k_lo
        if k_hi > act_hi:
            act_hi = k_hi

        b_s = 0
        b_val = dp[0]
        for k in range(act_lo, act_hi + 1):
            if dp[k] > b_val:
                b_val = dp[k]
                b_s = k

        new_lo = N
        new_hi = 0
        if dp[0] > NEG_INF * 0.5:
            dp[0] -= b_val
            if dp[0] < max_neg_dp:
                dp[0] = NEG_INF
        for k in range(act_lo, act_hi + 1):
            if dp[k] > NEG_INF * 0.5:
                v = dp[k] - b_val
                if v < max_neg_dp:
                    dp[k] = NEG_INF
                else:
                    dp[k] = v
                    if k < new_lo:
                        new_lo = k
                    if k > new_hi:
                        new_hi = k
        act_lo = new_lo if new_lo <= new_hi else 0
        act_hi = new_hi
        best_state = b_s

        if b_val > -10.0 and b_val < 20.0:
            pending_gain += b_val

        # --- Causal acoustic onset ring buffer & relocalisation check ---
        if max_rf >= buf_thr:
            new_ev = False
            if buf_count > 0 and (gf - last_ev_f) <= merge_frames:
                slot = (buf_head - 1) % bcap
                for p in range(88):
                    if rf_arr[p] > buf_rf[slot, p]:
                        buf_rf[slot, p] = rf_arr[p]
                buf_bval[slot] += pending_gain
                pending_gain = 0.0
            else:
                slot = buf_head % bcap
                for p in range(88):
                    buf_rf[slot, p] = rf_arr[p]
                buf_t[slot] = t_now
                buf_bval[slot] = pending_gain
                pending_gain = 0.0
                buf_head = (buf_head + 1) % bcap
                if buf_count < bcap:
                    buf_count += 1
                ev_total += 1
                last_ev_f = gf
                new_ev = True

            if new_ev and reloc_w > 0 and M > local_r and buf_count >= reloc_w:
                if (ev_total - last_check_ev) >= check_stride and (ev_total - last_jump_ev) >= jump_cooldown:
                    not_overdue = False
                    if best_state > 0 and n_steps[best_state] >= 3:
                        ev_b = best_state - 1
                        dt_s = t_now - t_ent[best_state]
                        dt_exp_next = next_db[ev_b] / v_est[best_state]
                        if dt_exp_next > overdue_cap_s:
                            dt_exp_next = overdue_cap_s
                        if dt_s < dt_exp_next:
                            not_overdue = True

                    gain_trig = 0.0
                    tw = trig_w if trig_w <= buf_count else buf_count
                    for ii in range(tw):
                        sl = (buf_head - 1 - ii) % bcap
                        gain_trig += buf_bval[sl]

                    if (not not_overdue) and gain_trig <= trig_max_gain:
                        last_check_ev = ev_total
                        n_checks += 1
                        gain_w = 0.0
                        for ii in range(reloc_w):
                            sl = (buf_head - 1 - ii) % bcap
                            gain_w += buf_bval[sl]
                        if gain_w < 0.0:
                            gain_w = 0.0

                        k_cur = best_state - 1 if best_state > 0 else -1
                        bk, braw, badj, sloc, ssec, bnm, bnp, bspan = _reloc_search(
                            buf_rf,
                            buf_t,
                            buf_head,
                            reloc_w,
                            k_cur,
                            on,
                            pitches,
                            offsets,
                            ev_skip_cs,
                            p_hit,
                            q0,
                            pi_prior,
                            gamma,
                            step_cost,
                            unexp_pen,
                            tau0,
                            init_tempo,
                            reloc_radius,
                            reloc_max_skip,
                            reloc_ins_pen,
                            reloc_t_lam,
                            reloc_t_cap,
                            reloc_dist_alpha,
                            local_r,
                            excl_r,
                            rdp,
                            rt,
                            rt0,
                            rv,
                            rnm,
                            rlast,
                            rplo,
                            rphi,
                            ndp,
                            nt,
                            nt0,
                            nv,
                            nnm,
                            nlast,
                            nplo,
                            nphi,
                        )
                        ref_local = sloc if sloc > gain_w else gain_w
                        far_enough = (k_cur < 0) or (abs(bk - k_cur) > local_r)
                        good_cand = (
                            bk >= 0
                            and far_enough
                            and bnm >= min_matches
                            and bnp >= min_pitches
                            and bspan >= min_span_s
                            and braw >= min_score
                            and (braw - ref_local) >= margin_local
                            and (braw - ssec) >= margin_second
                        )
                        if good_cand:
                            do_jump = False
                            if confirm_steps <= 1:
                                do_jump = True
                            else:
                                if cand_k >= 0:
                                    dev = ev_total - cand_ev
                                    dt_c = t_now - cand_t
                                    dk_c = bk - cand_k
                                    if dt_c > confirm_max_dt or dev > check_stride * 6:
                                        cand_k = bk
                                        cand_ev = ev_total
                                        cand_t = t_now
                                    elif dt_c >= confirm_min_dt:
                                        if 0 < dk_c <= 4 * dev + 8:
                                            do_jump = True
                                        else:
                                            cand_k = bk
                                            cand_ev = ev_total
                                            cand_t = t_now
                                else:
                                    cand_k = bk
                                    cand_ev = ev_total
                                    cand_t = t_now
                            if do_jump:
                                dp[0] = NEG_INF
                                if act_lo > 0 and act_hi >= act_lo:
                                    for k in range(act_lo, act_hi + 1):
                                        dp[k] = NEG_INF
                                s_lo_j = bk - seed_r
                                s_hi_j = bk + seed_r
                                if s_lo_j < 0:
                                    s_lo_j = 0
                                if s_hi_j >= M:
                                    s_hi_j = M - 1
                                n_lo = N
                                n_hi = 0
                                for m in range(s_lo_j, s_hi_j + 1):
                                    if m == bk or (rdp[m] > braw - 20.0 and rnm[m] >= 2):
                                        s = m + 1
                                        dp[s] = rdp[m] - braw
                                        t_ent[s] = rt[m]
                                        v_est[s] = rv[m]
                                        ns_v = rnm[m]
                                        if ns_v > 5:
                                            ns_v = 5
                                        n_steps[s] = ns_v
                                        if s < n_lo:
                                            n_lo = s
                                        if s > n_hi:
                                            n_hi = s
                                s_star = bk + 1
                                dp[s_star] = 0.0
                                t_ent[s_star] = rt[bk]
                                v_est[s_star] = rv[bk]
                                n_steps[s_star] = 5 if bnm >= 5 else bnm
                                best_state = s_star
                                act_lo = n_lo
                                act_hi = n_hi
                                cand_k = -1
                                cand_ev = 0
                                cand_t = -1.0
                                last_jump_ev = ev_total
                                n_jumps += 1
                        else:
                            if cand_k >= 0 and (t_now - cand_t) > confirm_max_dt:
                                cand_k = -1
                    elif gain_trig > trig_max_gain:
                        cand_k = -1

        out_k[f] = best_state - 1 if best_state > 0 else 0

    buf_bval[bcap] = pending_gain
    buf_bval[bcap + 1] = cand_t
    st[0] = best_state
    st[1] = act_lo
    st[2] = act_hi
    st[3] = prev_loud
    st[4] = buf_head
    st[5] = buf_count
    st[6] = ev_total
    st[7] = last_ev_f
    st[8] = last_check_ev
    st[9] = last_jump_ev
    st[10] = cand_k
    st[11] = cand_ev
    st[12] = n_jumps
    st[13] = n_checks
    return out_k


def new_state(M, init_tempo=2.0, bcap=B_MAX):
    """Allocate fresh causal Viterbi + relocalisation state for a score with M onset events."""
    N = M + 1
    dp = np.full(N, -1e18)
    dp[0] = 0.0
    st = np.zeros(14, np.int64)
    st[7] = -1000   # last_ev_f
    st[9] = -1000   # last_jump_ev
    st[10] = -1     # cand_k
    buf_bval = np.zeros(bcap + 2, np.float64)
    buf_bval[bcap + 1] = -1.0  # cand_t
    return [
        dp,
        np.full(N, -1.0),
        np.full(N, float(init_tempo)),
        np.zeros(N, np.int32),
        np.zeros(88, np.float32),
        np.zeros(88, np.float32),
        np.zeros((bcap, 88), np.float32),
        np.zeros(bcap, np.float64),
        buf_bval,
        st,
    ]


def track(act, on, pitches, offsets):
    """Return one score index per 50 Hz frame, with -1 before the first match."""
    act = np.ascontiguousarray(act, dtype=np.float32)
    on = np.ascontiguousarray(on, dtype=np.float64)
    pitches = np.ascontiguousarray(pitches, dtype=np.int32)
    offsets = np.ascontiguousarray(offsets, dtype=np.int32)
    ks = np.full(len(act), -1, np.int32)
    if len(act) == 0 or len(on) == 0:
        return ks
    state = new_state(len(on), init_tempo=PARAMS["init_tempo"], bcap=max(B_MAX, PARAMS["reloc_w"] + 2))
    bounds = state[-1]
    for f in range(len(act)):
        bounds[1] = 1
        si_hmm_step(act[f:f + 1], f, *state, on, pitches, offsets, **PARAMS)
        if bounds[0] > 0:
            ks[f] = bounds[0] - 1
            ks[f + 1:] = si_hmm_step(act[f + 1:], f + 1, *state, on, pitches, offsets, **PARAMS)
            break
    return ks
