"""
IMPORTANT: THIS IS JUST AN INDIVIDUAL FAST TEST I RAN REGARDING MIDI
Online score follower for MIDI: windowed DTW over pitch + pitch-class features,
with step penalties and a forward re-localisation when the match degrades.
"""

from collections import deque
from pathlib import Path

import numpy as np
from matchmaker import register_method
from matchmaker.base import OnlineAlignment

INPUT_TYPE = "midi"  # must match metadata.yaml

# Tunable parameters (all counted in score states / observations)
BACK = 5  # states kept behind the current position
AHEAD = 60  # states searched ahead of the current position
MAX_STEP = 5  # largest forward jump per observation
STAY_PEN = 0.10  # cost of consuming an observation without moving
SKIP_PEN = 0.15  # cost of moving without consuming an observation
CHROMA_W = 0.35  # weight of the pitch-class part of the features
LOST_K = 7  # observations used to decide that we are lost
LOST_THR = 0.65  # mean local cost above which we consider ourselves lost
RECOVER = 70  # how far ahead to look when re-localising
JUMP_MARGIN = 0.25  # required improvement before jumping

_FOLD = np.zeros((88, 12), dtype=np.float32)
_FOLD[np.arange(88), (np.arange(88) + 21) % 12] = 1.0


def expand(x: np.ndarray) -> np.ndarray:
    """Pitch vector (88) -> pitch + weighted pitch class (100), unit length."""
    x = np.atleast_2d(x).astype(np.float32)
    if x.shape[1] == 88:
        x = np.hstack([x, CHROMA_W * (x @ _FOLD)])
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


class OnlineDTW(OnlineAlignment):
    """One DTW column per observation, in an asymmetric window around the
    current state. Position never moves backwards."""

    def __init__(self, states, state_beats, score_positions, queue) -> None:
        super().__init__(
            score_positions=score_positions, queue=queue, reference_features=states
        )
        self.states = expand(states)
        self.state_beats = state_beats
        self.cost = np.full(len(states), np.inf)
        self.state = 0
        self.n_observations = 0
        self.recent = deque(maxlen=LOST_K)
        self.recent_cost = deque(maxlen=LOST_K)

    def step(self, features: np.ndarray) -> None:
        for observation in expand(features):
            self._update(observation)
        beat = self.state_beats[self.state]
        index = np.searchsorted(self.score_positions, beat + 1e-6, side="right") - 1
        self.current_index = max(int(index), 0)

    def _update(self, obs: np.ndarray) -> None:
        n = len(self.states)
        start = max(self.state - BACK, 0)
        end = min(self.state + AHEAD + 1, n)
        local = 1.0 - self.states[start:end] @ obs

        prev = self.cost
        cost = np.full(n, np.inf)
        first = self.n_observations == 0
        for k, c in enumerate(local):
            i = start + k
            left = cost[i - 1] if i > 0 else np.inf
            if first:
                best_prev = 0.0 if i == 0 else left
            else:
                best_prev = min(
                    prev[i] + STAY_PEN,
                    prev[i - 1] if i > 0 else np.inf,
                    left + SKIP_PEN,
                )
            cost[i] = c + best_prev
        self.cost = cost
        self.n_observations += 1

        norm = cost[start:end] / (np.arange(start, end) + self.n_observations)
        best = start + int(np.argmin(norm))
        self.state = int(np.clip(best, self.state, self.state + MAX_STEP))

        self.recent.append(obs)
        self.recent_cost.append(float(1.0 - self.states[self.state] @ obs))
        if len(self.recent) == LOST_K and np.mean(self.recent_cost) > LOST_THR:
            self._relocalise()

    def _relocalise(self) -> None:
        """Look further ahead for the place where the last observations fit."""
        k_obs = LOST_K
        obs = np.stack(self.recent)
        lo = max(self.state, k_obs - 1)
        hi = min(self.state + RECOVER, len(self.states) - 1)
        if hi < lo:
            return
        cands = np.arange(lo, hi + 1)
        score = np.zeros(len(cands))
        for k in range(k_obs):
            score += 1.0 - self.states[cands - (k_obs - 1) + k] @ obs[k]
        score /= k_obs
        j = int(np.argmin(score))
        current = float(np.mean(self.recent_cost))
        if score[j] < current - JUMP_MARGIN and score[j] < LOST_THR:
            self.state = int(cands[j])
            self.cost = np.full(len(self.states), np.inf)
            self.cost[self.state] = score[j] * (self.state + self.n_observations)
            self.recent.clear()
            self.recent_cost.clear()

    def get_current_position(self) -> float:
        return float(self.state_beats[self.state])


def build_reference(mm) -> np.ndarray:
    """Score features, one row per onset: which of the 88 piano keys start there."""
    notes = mm.score_part.note_array()
    onsets = np.unique(notes["onset_beat"])
    states = np.zeros((len(onsets), 88), dtype=np.float32)
    states[np.searchsorted(onsets, notes["onset_beat"]), notes["pitch"] - 21] = 1
    return states


def build_follower(mm) -> OnlineDTW:
    """Called once per piece."""
    return OnlineDTW(
        states=mm.reference_features,
        state_beats=mm.score_positions,
        score_positions=mm.score_positions,
        queue=mm.stream.queue,
    )


register_method(
    Path(__file__).resolve().parent.name,  # the name of the submission folder
    input_type=INPUT_TYPE,
    build_follower=build_follower,
    build_reference=build_reference,
    default_kwargs={"processor": "pitch", "piano_range": True, "polling_period": 0.05},
)


