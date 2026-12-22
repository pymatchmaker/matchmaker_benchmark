"""Note-identity (NID) reporter: a causal output layer on top of any MIDI score follower.

The follower keeps its own state. For each note-on the reporter decides which score onset THIS note
belongs to and reports that onset's beat for this event only (the follower state is never changed):
  - pitch p in the follower's current chord S_k -> onset k (normal case);
  - else the first candidate onset whose chord holds p in a slot not yet claimed:
      forward  k+1..k+F  (the follower lags: it has not yet advanced to a chord being played),
      backward k-1..k-W  (late note of an earlier chord: voice asynchrony, rolled chord, late inner
                          voice), only if that onset was current or claimed at most dt_max s ago;
    order=0: all forward candidates first, then backward; order=1: nearest first (k+1, k-1, k+2, ...);
  - else onset k (extra / ornament / wrong note).
Every attributed note claims its pitch in that onset, so one score note absorbs at most one stray note.
Notes that are not in the GT (extras, wrong notes) cost nothing however they are reported, so the
layer only needs to be right for notes that were actually played from the score.
Exactly causal: output i uses only note-ons <= i and follower outputs <= i.
"""
import numpy as np

NID_PARAMS = dict(W=8, F=4, dt_max=1.0, order=1)   # chosen on development data only


class NidReporter:
    def __init__(self, on, s_lo, s_hi, W=8, F=4, dt_max=1.0, order=1):
        self.on = np.asarray(on, dtype=np.float64)
        self.mask = [int(a) | (int(b) << 64) for a, b in zip(s_lo, s_hi)]
        self.claim = [0] * len(self.on)          # pitches attributed to each onset so far
        self.seen = np.full(len(self.on), -1e9)  # last time each onset was current or claimed
        M = len(self.on)
        fw = lambda k: range(k + 1, min(M, k + 1 + F))
        bw = lambda k: range(k - 1, max(-1, k - 1 - W), -1)
        if order == 0:
            self.cands = lambda k: [*fw(k), *bw(k)]
        else:   # nearest index first, forward wins ties
            self.cands = lambda k: sorted([*fw(k), *bw(k)], key=lambda j: (abs(j - k), j < k))
        self.dt_max = dt_max

    def step(self, p, t, k):
        """Pitch p, time t, follower onset index k (0-based into on) -> reported beat."""
        bit, k = 1 << int(p), int(k)
        self.seen[k] = t
        j_rep = k
        if not self.mask[k] & bit:
            for j in self.cands(k):
                if self.mask[j] & bit and not self.claim[j] & bit and (j > k or t - self.seen[j] <= self.dt_max):
                    j_rep = j
                    break
        if self.mask[j_rep] & bit:
            self.claim[j_rep] |= bit
            self.seen[j_rep] = t
        return self.on[j_rep]


def nid_report(p_arr, t_arr, ks, on, s_lo, s_hi, **params):
    """Batch form: follower outputs ks (onset indices) -> reported beats, one per note-on."""
    r = NidReporter(on, s_lo, s_hi, **params)
    return np.array([r.step(p, t, k) for p, t, k in zip(p_arr, t_arr, ks)], dtype=np.float64)


if __name__ == "__main__":
    # chords {60,64} @0, {62} @1, {67} @2. Follower: 0,1,1,1,1,1.
    # late 64 -> back to 0; second late 64 -> claimed, stays at 1; 65 (in no chord) -> 1;
    # 67 while the follower still sits on onset 1 -> forward to 2.
    on = np.array([0.0, 1.0, 2.0])
    lo = np.array([1 << 60, 1 << 62, 0], dtype=np.uint64)
    hi = np.array([1 << 0, 0, 1 << 3], dtype=np.uint64)   # 64 -> hi bit 0, 67 -> hi bit 3
    out = nid_report([60, 62, 64, 64, 65, 67], [0.0, 0.5, 0.52, 0.6, 0.7, 0.9], [0, 1, 1, 1, 1, 1], on, lo, hi)
    assert list(out) == [0.0, 1.0, 0.0, 1.0, 1.0, 2.0], out
    print("ok", out)
