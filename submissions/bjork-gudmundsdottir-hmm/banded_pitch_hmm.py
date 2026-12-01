"""Matchmaker's PitchHMM (the MIDI method `pthmm`) with a forward step whose cost does not grow with the score.

The model is the one `matchmaker.prob.PitchHMM` builds with its default
arguments (`has_insertions=True`, `piano_range=True`):

- States: one per score chord and one "inserted" state between two chords,
  at the position halfway between them.
- Observation: a chord as a vector over the 88 keys. Its probability in a
  state is the product over the keys of p (key played) or 1 - p (not
  played), with the pitch profiles of
  `matchmaker.prob.hmm.compute_discrete_pitch_profiles`.
- Transition from state i: a left-skewed Gumbel density (scale 1) over the
  target state, with its mode two states further for a chord state and one
  state further for an inserted state, so always at the next chord. Every
  row is divided by its sum over all states. The density is exactly zero in
  double precision from 7 states past the mode on, and from about 745 states
  before it.
- Start: `matchmaker.prob.hmm.init_dist`.

Matchmaker's step multiplies the forward variable with the full transition
matrix (number of states squared) and evaluates the observation in every
state. This step does the same arithmetic on the states within REACH of the
current one and leaves the others at zero. REACH is above the 745 states a
single transition can reach at all, so the only thing dropped is probability
left over further away than that from earlier steps. The memory is one block
of (2 REACH + 1) squared numbers per parity of the window start instead of
the full matrix.

We compared the state after every chord with Matchmaker's PitchHMM on the 20
validation pieces, with the chords of five different transcriptions
(107,070 chords): never a different state, forward variables equal to 8e-16.
"""

import numpy as np
from matchmaker.prob.hmm import compute_discrete_pitch_profiles, init_dist
from scipy.stats import gumbel_l

REACH = 768  # states on each side of the current one that a step uses
LEFT, RIGHT = 760, 8  # the transition density is exactly zero outside these offsets from its mode
NORMALISER_FLOOR = 1e-6  # as in hiddenmarkov.forward_algorithm_step


class BandedPitchHMM:
    def __init__(self, score_note_array):
        # as PitchHMM._build_hmm_modules
        onsets = np.unique(score_note_array["onset_beat"])
        chord_pitches = [score_note_array["pitch"][score_note_array["onset_beat"] == onset] for onset in onsets]
        self.profiles = compute_discrete_pitch_profiles(chord_pitches=chord_pitches, piano_range=True, inserted_states=True)
        self.score_positions = np.insert(onsets, np.arange(1, len(onsets)), onsets[:-1] + 0.5 * np.diff(onsets))
        n = self.n_states = len(self.score_positions)
        self.initial = init_dist(n_states=n, dist=gumbel_l)

        # Row i of Matchmaker's stable_transition_matrix(scale=1.0, inserted_states=True) is
        # gumbel_l.pdf(j, loc=i + 2) for even i and gumbel_l.pdf(j, loc=i + 1) for odd i, over
        # the target states j = 0 .. n - 1, divided by its sum.
        offsets = np.arange(-LEFT, RIGHT + 1)
        self.kernel = gumbel_l.pdf(offsets, loc=0, scale=1.0)
        if self.kernel[0] != 0.0 or self.kernel[-1] != 0.0:
            raise RuntimeError("the transition density is not zero at the edges of the kernel")
        shift = np.where(np.arange(n) % 2 == 0, 2, 1)  # mode of row i is i + shift[i]
        mode = np.arange(n) + shift
        cumulative = np.concatenate(([0.0], np.cumsum(self.kernel)))
        first = np.clip(-mode, -LEFT, RIGHT + 1)  # offset of target state 0
        last = np.clip(n - 1 - mode, -LEFT - 1, RIGHT)  # offset of target state n - 1
        self.row_scale = 1.0 / (cumulative[last + LEFT + 1] - cumulative[first + LEFT])

        # blocks[p][a, b]: density of the step from state lo + a to state lo + b, for lo of parity p
        width = min(2 * REACH + 1, n)
        a, b = np.arange(width)[:, None], np.arange(width)[None, :]
        self.blocks = []
        for parity in (0, 1):
            offset = b - a - np.where((a + parity) % 2 == 0, 2, 1)
            inside = (offset >= -LEFT) & (offset <= RIGHT)
            self.blocks.append(np.where(inside, self.kernel[np.clip(offset, -LEFT, RIGHT) + LEFT], 0.0))

        self.forward = None
        self.current_index = 0

    def _observation(self, vector, lo, hi):
        """Probability of the chord in the states lo .. hi - 1, as compute_bernoulli_pitch_probabilities."""
        profiles = self.profiles[lo:hi]
        return np.prod(np.where(vector > 0, profiles, 1.0 - profiles), axis=1)

    def step(self, vector):
        """One chord (88 keys, 1 where a note starts). Sets current_index to the most likely state."""
        vector = np.asarray(vector)
        n = self.n_states
        if self.forward is None:
            lo, hi = 0, min(n, 2 * REACH + 1)  # the start distribution is zero from about state 70 on
            prior = self.initial[lo:hi]
        else:
            lo, hi = max(0, self.current_index - REACH), min(n, self.current_index + REACH + 1)
            source = self.forward[lo:hi] * self.row_scale[lo:hi]
            prior = np.dot(self.blocks[lo % 2][: hi - lo, : hi - lo].T, source)
        updated = self._observation(vector, lo, hi) * prior
        updated /= max(updated.sum(), NORMALISER_FLOOR)
        self.forward = np.zeros(n)
        self.forward[lo:hi] = updated
        self.current_index = lo + int(np.argmax(updated))

    def get_current_position(self):
        return float(self.score_positions[self.current_index])
