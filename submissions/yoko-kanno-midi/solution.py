"""Self-contained causal event-driven SI-HMM MIDI score follower with a note-identity reporter.

Uses exact MIDI note-on events (pitch, timestamp) with 128-bit chord pitch-set
bitmasks, recency-weighted insertion costs (rapid trill/tremolo absorption +
fresh structural pitch penalty), recent-pitch ostinato skip discounting,
asymmetric tempo tracking, and a causal Smith-Waterman relocaliser.
The follower (si_midi_online.py) keeps its state; nid.NidReporter reports, per
note-on, the beat of the score chord that this note's pitch belongs to (nearest chord around the
follower's state that holds the pitch in a free slot). See nid.py.
"""
import sys
from pathlib import Path

import numpy as np
from matchmaker import register_method
from matchmaker.base import OnlineAlignment
from matchmaker.features.midi import PitchProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import si_midi_online as SM  # noqa: E402
from nid import NidReporter  # noqa: E402


class EventSIMidiFollower(OnlineAlignment):
    def __init__(self, score_positions, part, tempo=120.0, queue=None, params=None, **kwargs):
        super().__init__(score_positions=score_positions, queue=queue)
        self.on, self.s_lo, self.s_hi, self.s_sz = SM.score_bitmasks(part)
        if len(self.on) == 0:
            raise ValueError("score has no note onsets")
        self.cfg = dict(SM.PARAMS)
        if params:
            self.cfg.update(params)
        init_v = (
            float(np.clip(tempo / 60.0, self.cfg["v_min"], self.cfg["v_max"]))
            if tempo
            else self.cfg["init_tempo"]
        )
        self.cfg["init_tempo"] = init_v
        self.ev_skip_cs = SM.build_ev_skip_cs(
            self.s_lo,
            self.s_hi,
            self.s_sz,
            self.cfg["skip_base"],
            self.cfg["skip_note"],
            self.cfg["ost_lookback"],
            self.cfg["ost_note_scale"],
            self.cfg["ost_base_scale"],
        )
        self.state = SM.new_state(
            len(self.on),
            init_tempo=init_v,
            bcap=max(SM.B_MAX, self.cfg["reloc_w"] + 2),
        )
        self.nid = NidReporter(self.on, self.s_lo, self.s_hi)
        self.k = 0
        self.b = float(self.on[0])
        self._p1 = np.empty(1, dtype=np.int32)
        self._t1 = np.empty(1, dtype=np.float64)

    def step(self, features):
        t = float(self.current_perf_time)
        p_list = np.atleast_1d(features)
        if len(p_list) == 1:
            self._p1[0] = int(p_list[0])
            self._t1[0] = t
            k = int(SM.midi_hmm_step(
                self._p1, self._t1, *self.state,
                self.on, self.s_lo, self.s_hi, self.s_sz, self.ev_skip_cs,
                **self.cfg,
            )[0])
            self.b = self.nid.step(self._p1[0], t, k)
        else:
            p_arr = np.asarray(p_list, dtype=np.int32)
            t_arr = np.full(len(p_arr), t, dtype=np.float64)
            ks = SM.midi_hmm_step(
                p_arr, t_arr, *self.state,
                self.on, self.s_lo, self.s_hi, self.s_sz, self.ev_skip_cs,
                **self.cfg,
            )
            for p, kk in zip(p_arr, ks):
                self.b = self.nid.step(p, t, kk)
            k = int(ks[-1])
        self.k = k
        b = self.on[k]
        index = int(np.searchsorted(self.score_positions, b, side="right")) - 1
        self.current_index = int(np.clip(index, 0, len(self.score_positions) - 1))

    def is_still_following(self):
        return len(self.on) == 1 or super().is_still_following()

    def get_current_position(self):
        return float(self.b)   # NID beat; current_index (stop rule) stays on the follower state


register_method(
    "yoko-kanno-midi",
    input_type="midi",
    build_processor=lambda mm: PitchProcessor(piano_range=False, return_pitch_list=True),
    build_follower=lambda mm: EventSIMidiFollower(
        score_positions=mm.score_positions,
        part=mm.score_part,
        tempo=mm.tempo,
        queue=mm.stream.queue,
    ),
    default_kwargs={"polling_period": None},
)
