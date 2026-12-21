"""Live frame-by-frame (50 Hz) causal next-onset reporter.

Drop-in streaming equivalent of ``report2(ks, on, ...)`` that processes one
tracker score-index frame at a time in O(1) amortized time per frame (~few us),
matching ``report2(ks[:f+1], on)[1][1 + 2*f]`` bit-for-bit on every frame.
"""
from bisect import bisect_left
from collections import deque
import math

import numpy as np

LAT = 0.12
DEFAULT_LEAD = 0.105
DEFAULT_CAP = 0.40
PERIODS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
SCALE = 12
K_LOOKAHEAD = 6


class Report2Online:
    """Streaming 50 Hz frame-by-frame next-onset reporter.

    Parameters:
    ``Report2Online(on, lead=0.105, cap=0.40, *, lat=None, w_geom=0.20,
    geom_tau=2.0, hor_offset=-0.02, hor_skip_scale=0.03,
    periods=(0.5, 1.0, 2.0, 3.0, 4.0, 6.0), met_alpha=1.0, vmax=12.0)``.

    Methods
    -------
    push(k)
        Advance by one 50 Hz frame with tracker score index ``k`` (``-1`` before
        first match).
    position()
        Return the reported score beat (float) for the current frame, equal to
        ``report2(ks[:f+1], on, ...)[1][1 + 2*f]``.
    """

    def __init__(
        self,
        on,
        lead=DEFAULT_LEAD,
        cap=DEFAULT_CAP,
        *,
        lat=None,
        w_geom=0.20,
        geom_tau=2.0,
        hor_offset=-0.02,
        hor_skip_scale=0.03,
        periods=PERIODS,
        met_alpha=1.0,
        vmax=12.0,
    ):
        self.lead = float(lead)
        self.cap = float(cap)
        self.lat = LAT if lat is None else float(lat)
        self.w_geom = float(w_geom)
        self.geom_tau = float(geom_tau)
        self.hor_offset = None if hor_offset is None else float(hor_offset)
        self.hor_skip_scale = float(hor_skip_scale)
        self.met_alpha = float(met_alpha)
        self.vmax = float(vmax)

        self._inv_gtau = 1.0 / self.geom_tau
        self._hor_clean = (
            None
            if self.hor_offset is None
            else min(max(self.lead + self.hor_offset, 0.02), self.cap)
        )

        on_arr = np.asarray(on, dtype=np.float64)
        n_on = len(on_arr)
        self._n_on = n_on
        self._last_on = n_on - 1
        self._on = on_arr.tolist()
        self._step_db = (
            [self._on[i + 1] - self._on[i] for i in range(n_on - 1)]
            if n_on >= 2
            else []
        )
        self._mids = (
            (0.5 * (on_arr[1:] + on_arr[:-1])).tolist() if n_on >= 2 else []
        )

        # Static score phase bins for online metrical relative-slowness model
        self._periods = tuple(periods) if self.met_alpha > 0.0 else ()
        self._n_p = len(self._periods)
        self._met_decay = 0.90
        self._met_prior = 2.0
        self._r2_thresh = 0.08
        self._loss_decay = 0.96

        if n_on > 0 and self._n_p > 0:
            rel_b = np.rint((on_arr - on_arr[0]) * SCALE).astype(np.int64)
            nbins_list = [int(round(P * SCALE)) for P in self._periods]
            self._on_bins = [(rel_b % nb).tolist() for nb in nbins_list]
            self._tab_sum = [[0.0] * nb for nb in nbins_list]
            self._tab_cnt = [[self._met_prior] * nb for nb in nbins_list]
            self._tab_loss = [0.0] * self._n_p
        else:
            self._on_bins = []
            self._tab_sum = []
            self._tab_cnt = []
            self._tab_loss = []

        self._base_loss = 0.0
        self._n_eval = 0.0
        self._mean_r = 1.0

        # Streaming frame & event state
        self._frame = -1
        self._prev_k = -1
        self._has_event = False
        self._win = deque()  # (ev_tick, ev_beat) within trailing 3 s window

        self._cur_ev_tick = 0
        self._cur_ev_s = 0.0
        self._cur_idx = 0
        self._cur_beat = self._on[0] if n_on > 0 else 0.0
        self._prev_v3_ev = 0.0

        self._sr = 0.0
        self._g_sum = 0.0
        self._g_w = 0.0
        self._cur_v_geom = 0.0
        self._cur_smult = [1.0] * K_LOOKAHEAD
        self._cur_hor_eff = self._hor_clean

        self._dirty = False
        self._pos = self._on[0] if n_on > 0 else 0.0

    def _on_event(self, ev_tick, k_int):
        n_on = self._n_on
        last_on = self._last_on
        idx = k_int if k_int < n_on else last_on
        ev_s = ev_tick / 100.0
        ev_b = self._on[idx]
        vmax = self.vmax

        # Causal 3 s trailing tempo at this event (matches k3e / v3_ev)
        win = self._win
        win.append((ev_tick, ev_b))
        target = ev_tick - 300
        while len(win) > 1 and win[0][0] < target:
            win.popleft()
        sp3e = ev_tick - win[0][0]
        if sp3e > 50:
            v3_cur = (ev_b - win[0][1]) * 100.0 / sp3e
            if v3_cur < 0.0:
                v3_cur = 0.0
            elif v3_cur > vmax:
                v3_cur = vmax
        else:
            v3_cur = 0.0

        n_p = self._n_p
        if self._has_event:
            dt = ev_s - self._cur_ev_s
            db = ev_b - self._cur_beat
            dk = idx - self._cur_idx

            self._sr = 0.94 * self._sr + (0.06 if dk > 1 else 0.0)

            g_sum = self._g_sum
            g_w = self._g_w
            if dt > 0.0:
                lam_g = math.exp(-dt * self._inv_gtau)
                g_sum *= lam_g
                g_w *= lam_g
                if db > 1e-6 and dt > 0.015:
                    if dt < 2.0:
                        spd = db / dt
                        if spd > vmax:
                            spd = vmax
                        elif spd < 0.1:
                            spd = 0.1
                        g_sum += math.log(spd)
                        g_w += 1.0
                elif db < -1e-6:
                    g_sum *= 0.3
                    g_w *= 0.3
            self._g_sum = g_sum
            self._g_w = g_w
            self._cur_v_geom = math.exp(g_sum / g_w) if g_w >= 1.5 else 0.0

            v_ref = self._prev_v3_ev
            if n_p > 0 and dk == 1 and db > 1e-6 and 0.015 < dt < 1.5 and v_ref > 0.2:
                r = (dt / db) * v_ref
                if r < 0.35:
                    r = 0.35
                elif r > 2.8:
                    r = 2.8
                y = r - self._mean_r
                self._mean_r = 0.97 * self._mean_r + 0.03 * r

                prev_idx = self._cur_idx
                ld = self._loss_decay
                md = self._met_decay
                mp = self._met_prior
                self._base_loss = ld * self._base_loss + y * y
                self._n_eval = ld * self._n_eval + 1.0

                on_bins = self._on_bins
                tab_sum = self._tab_sum
                tab_cnt = self._tab_cnt
                tab_loss = self._tab_loss
                for p in range(n_p):
                    bp = on_bins[p][prev_idx]
                    ts_p = tab_sum[p]
                    tc_p = tab_cnt[p]
                    pred_y = ts_p[bp] / tc_p[bp]
                    ep = y - pred_y
                    tab_loss[p] = ld * tab_loss[p] + ep * ep
                    ts_p[bp] = md * ts_p[bp] + y
                    tc_p[bp] = md * (tc_p[bp] - mp) + mp + 1.0
        else:
            self._has_event = True

        # Recompute lookahead metrical slowness multipliers for this event
        smult = [1.0] * K_LOOKAHEAD
        if n_p > 0 and self._n_eval >= 8.0 and self._base_loss > 1e-6:
            w_sum = 0.0
            best_r2 = 0.0
            active_p = []
            inv_bl = 1.0 / self._base_loss
            tab_loss = self._tab_loss
            for p in range(n_p):
                r2 = 1.0 - tab_loss[p] * inv_bl
                if r2 > 0.0:
                    if r2 > best_r2:
                        best_r2 = r2
                    wp = r2 * r2
                    active_p.append((p, wp))
                    w_sum += wp
            if best_r2 > 0.015 and w_sum > 0.0:
                conf = best_r2 / self._r2_thresh
                if conf > 1.0:
                    conf = 1.0
                scale_w = (conf * self.met_alpha) / w_sum
                on_bins = self._on_bins
                tab_sum = self._tab_sum
                tab_cnt = self._tab_cnt
                for s in range(K_LOOKAHEAD):
                    ks_step = idx + s
                    if ks_step >= n_on:
                        ks_step = last_on
                    est = 0.0
                    for p, wp in active_p:
                        bp = on_bins[p][ks_step]
                        est += wp * (tab_sum[p][bp] / tab_cnt[p][bp])
                    m_s = 1.0 + scale_w * est
                    if m_s < 0.45:
                        m_s = 0.45
                    elif m_s > 2.2:
                        m_s = 2.2
                    smult[s] = m_s

        self._cur_ev_tick = ev_tick
        self._cur_ev_s = ev_s
        self._cur_idx = idx
        self._cur_beat = ev_b
        self._prev_v3_ev = v3_cur
        self._cur_smult = smult

        if self.hor_offset is not None:
            frac = self._sr / self.hor_skip_scale
            if frac > 1.0:
                frac = 1.0
            self._cur_hor_eff = self._hor_clean + (self.cap - self._hor_clean) * frac

    def push(self, k):
        """Process one 50 Hz frame with tracker score index ``k``."""
        self._frame += 1
        k_int = int(k)
        is_chg = (k_int != self._prev_k) and (k_int >= 0)
        self._prev_k = k_int

        if self._n_on == 0:
            return

        if is_chg:
            self._on_event(2 * self._frame, k_int)

        if self._has_event:
            self._dirty = True

    def _compute_position(self):
        now = 2 * self._frame
        current = self._cur_idx
        beat = self._cur_beat
        raw_age = (now - self._cur_ev_tick) / 100.0

        # Diluted 3 s trailing tempo at tick `now`
        win = self._win
        target = now - 300
        while len(win) > 1 and win[0][0] < target:
            win.popleft()
        sp3 = now - win[0][0]
        vmax = self.vmax
        if sp3 > 50:
            tempo = (beat - win[0][1]) * 100.0 / sp3
            if tempo < 0.0:
                tempo = 0.0
            elif tempo > vmax:
                tempo = vmax
        else:
            tempo = 0.0

        # Pause-safe blend with time-decayed geometric event-rate tempo
        w_geom = self.w_geom
        if w_geom > 0.0:
            vg = self._cur_v_geom * (self.geom_tau / (self.geom_tau + raw_age))
            if vg > 0.05 and tempo > 0.05:
                vg_cap = 1.5 * tempo
                if vg < vg_cap:
                    vg_cap = vg
                tempo = (1.0 - w_geom) * tempo + w_geom * vg_cap

        t_eff = self.lead + raw_age
        if t_eff > self.cap:
            t_eff = self.cap
        has_v = tempo > 0.05
        inv_v = (1.0 / tempo) if has_v else 1e9

        # Step-by-step expected arrival times T[0..K_LOOKAHEAD-1]
        last_on = self._last_on
        step_db = self._step_db
        smult = self._cur_smult

        # K_LOOKAHEAD == 6
        rem = last_on - current
        t0 = (step_db[current] * inv_v * smult[0]) if rem > 0 else 1e9
        t1 = t0 + ((step_db[current + 1] * inv_v * smult[1]) if rem > 1 else 1e9)
        t2 = t1 + ((step_db[current + 2] * inv_v * smult[2]) if rem > 2 else 1e9)
        t3 = t2 + ((step_db[current + 3] * inv_v * smult[3]) if rem > 3 else 1e9)
        t4 = t3 + ((step_db[current + 4] * inv_v * smult[4]) if rem > 4 else 1e9)
        t5 = t4 + ((step_db[current + 5] * inv_v * smult[5]) if rem > 5 else 1e9)

        # Skip-rate-adaptive causal censoring horizon
        if self.hor_offset is not None:
            t_lim = t0 + self._cur_hor_eff
            if t_lim < t_eff:
                t_eff = t_lim

        # Switch from event m to m+1 when t_eff crosses temporal midpoint
        step = 1
        if t_eff >= 0.5 * (t0 + t1):
            step = 2
        if t_eff >= 0.5 * (t1 + t2):
            step = 3
        if t_eff >= 0.5 * (t2 + t3):
            step = 4
        if t_eff >= 0.5 * (t3 + t4):
            step = 5
        if t_eff >= 0.5 * (t4 + t5):
            step = 6

        pred_idx = current + step
        if pred_idx > last_on:
            pred_idx = last_on

        # Rare >6-event cascade fallback
        if has_v and t_eff >= t5:
            phase_far = beat + tempo * t_eff
            n_far = bisect_left(self._mids, phase_far)
            if n_far <= current:
                n_far = current + 1
            pred_idx = n_far if n_far < self._n_on else last_on

        # Display-only flowing beat: glide from the matched event at the current tempo (same lead as the
        # snapped report), wait at the next unheard score event, never move backwards.
        nxt = self._on[current + 1] if current < last_on else beat
        flow = beat + tempo * min(raw_age + self.lead, self.cap * 4)
        if flow > nxt:
            flow = nxt
        snap = self._on[pred_idx]
        target = snap if snap > flow else flow  # never behind the scored report for long
        prev = getattr(self, "_flow", None)
        if prev is None:
            prev = target
        f = prev + 0.5 * (target - prev)  # ~30 ms glide instead of a hard jump (50 Hz frames)
        self._flow = f if f > prev else prev
        return snap

    def flow_position(self):
        """Smooth, monotone display position. Not used for the benchmark report."""
        self.position()
        return getattr(self, "_flow", self._on[0])

    def position(self):
        """Return the reported score beat for the current frame."""
        if self._dirty:
            self._pos = self._compute_position()
            self._dirty = False
        return self._pos
