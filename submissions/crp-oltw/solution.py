"""Online DTW score follower with timbre-robust chroma (CRP) features.

A submission is this single file. It defines a feature processor, a follower,
and registers them once.
"""

from pathlib import Path

import numpy as np
from scipy.fft import dct, idct
from matchmaker import register_method
from matchmaker.base import OnlineAlignment
from matchmaker.features.processor import Processor
from matchmaker.utils.misc import generate_score_audio

INPUT_TYPE = "audio"  # must match metadata.yaml

# Follower parameters (in hops of the reference)
WINDOW = 150  # search range around the current position
MAX_STEP = 3  # largest jump forward per hop

# Feature parameters
N_FFT = 8192     # samples of audio behind each feature vector (~186 ms)
GAMMA = 100.0    # log compression: log(1 + GAMMA * energy)
N_REMOVE = 15    # lowest DCT coefficients removed (timbre); tune on the valid fold


def normalize(x: np.ndarray) -> np.ndarray:
    """Scale feature vectors to unit length."""
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


class CRPProcessor(Processor):
    """Timbre-robust chroma (CRP, Mueller & Ewert 2010): one 12-d vector per hop.

    Live, the stream passes the last N_FFT samples on every hop and this returns
    one row. For the score, it receives the whole synthesized audio and returns
    one row per hop, aligned with the live rows.
    """

    def __init__(self, sample_rate: int, hop_length: int) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_fft = N_FFT  # the stream reads this to decide how much audio to pass
        self.window = np.hanning(N_FFT).astype(np.float32)
        # filterbank: FFT bin -> nearest MIDI pitch (0..119)
        freqs = np.fft.rfftfreq(N_FFT, 1 / sample_rate)
        midi = np.round(69 + 12 * np.log2(np.maximum(freqs, 1e-6) / 440)).astype(int)
        self.bank = np.zeros((len(freqs), 120), np.float32)
        ok = (midi >= 0) & (midi < 120) & (freqs > 25)
        self.bank[np.flatnonzero(ok), midi[ok]] = 1.0

    def reset(self) -> None:
        pass  # no state: each vector only depends on its own window

    def __call__(self, data):
        y, t = data
        y = np.asarray(y, np.float32)
        if len(y) > self.n_fft:
            # whole score: pad so that row i ends on the same sample as live row i
            y = np.concatenate((np.zeros(self.n_fft - 2 * self.hop_length, np.float32), y))
        if len(y) < self.n_fft:
            y = np.concatenate((np.zeros(self.n_fft - len(y), np.float32), y))
        n = 1 + (len(y) - self.n_fft) // self.hop_length
        frames = np.lib.stride_tricks.sliding_window_view(y, self.n_fft)[:: self.hop_length][:n]
        rows = [self._crp(frames[i : i + 256]) for i in range(0, n, 256)]  # batches save memory
        return np.concatenate(rows), t

    def _crp(self, frames: np.ndarray) -> np.ndarray:
        power = np.abs(np.fft.rfft(frames * self.window, axis=1)) ** 2
        pitch = np.log1p(GAMMA * (power @ self.bank))         # (n, 120) log pitch energy
        coef = dct(pitch, type=2, norm="ortho", axis=1)
        coef[:, :N_REMOVE] = 0                                # drop the spectral envelope
        pitch = idct(coef, type=2, norm="ortho", axis=1)
        chroma = pitch.reshape(len(pitch), 10, 12).sum(axis=1)  # fold to C, C#, ..., B
        return normalize(chroma).astype(np.float32)


class OnlineDTW(OnlineAlignment):
    """One DTW column per observation, around the current position."""

    def __init__(self, states, state_beats, score_positions, queue) -> None:
        super().__init__(
            score_positions=score_positions, queue=queue, reference_features=states
        )
        self.states = normalize(states)
        self.state_beats = state_beats
        self.cost = np.full(len(states), np.inf)  # last column of accumulated costs
        self.state = 0
        self.n_observations = 0

    def step(self, features: np.ndarray) -> None:
        """Update the position with one observation (audio frame)."""
        for observation in np.atleast_2d(features):
            self._update(normalize(observation))
        beat = self.state_beats[self.state]
        index = np.searchsorted(self.score_positions, beat + 1e-6, side="right") - 1
        self.current_index = max(int(index), 0)

    def _update(self, observation: np.ndarray) -> None:
        start = max(self.state - WINDOW, 0)
        end = min(self.state + WINDOW, len(self.states))
        local_cost = 1 - self.states[start:end] @ observation  # cosine distance

        cost = np.full(len(self.states), np.inf)
        for i, c in zip(range(start, end), local_cost):
            if self.n_observations == 0:
                previous = 0 if i == 0 else cost[i - 1]
            else:
                previous = min(
                    self.cost[i],  # stay
                    self.cost[i - 1] if i > 0 else np.inf,  # advance
                    cost[i - 1] if i > 0 else np.inf,  # skip
                )
            cost[i] = c + previous
        self.cost = cost
        self.n_observations += 1

        # normalize by path length, so early states are not preferred
        steps = np.arange(start, end) + self.n_observations
        best = start + int(np.argmin(cost[start:end] / steps))
        self.state = int(np.clip(best, self.state, self.state + MAX_STEP))

    def get_current_position(self) -> float:
        return float(self.state_beats[self.state])


def build_processor(mm) -> CRPProcessor:
    """The same processor makes the score features and the live features."""
    return CRPProcessor(mm.sample_rate, mm.hop_length)


def build_reference(mm) -> np.ndarray:
    """Score features: the synthesized score through the same processor."""
    audio = generate_score_audio(mm.score_part, mm.tempo, mm.sample_rate)
    features, _ = mm.processor((audio.astype(np.float32), 0.0))
    mm.processor.reset()  # the same processor then handles the live input
    return features


def build_follower(mm) -> OnlineDTW:
    """Called once per piece."""
    return OnlineDTW(
        states=mm.reference_features,
        state_beats=mm.ref_frame_to_beat(),
        score_positions=mm.score_positions,
        queue=mm.stream.queue,
    )


register_method(
    Path(__file__).resolve().parent.name,  # the name of the submission folder
    input_type=INPUT_TYPE,
    build_follower=build_follower,
    build_processor=build_processor,
    build_reference=build_reference,
    default_kwargs={"sample_rate": 44100, "frame_rate": 30},
)