"""Audio score follower: online DTW over chroma and piano-note activations.

The live audio and a synthesized rendering of the score go through the same
processor, which describes every frame (50 per second) in three ways:

  * chroma: energy of the 12 pitch classes, from a 4096-sample STFT;
  * chroma onsets: the half-wave rectified frame-to-frame increase of the
    chroma, which marks where something new starts;
  * piano notes: the sounding-note and onset activations of the 88 keys from
    madmom's piano note CNN (Kelz, Boeck and Widmer, ICASSP 2019), computed
    here one frame at a time in numpy from the weights in notes_cnn_2019.npz.

The local cost of the online DTW is one minus the cosine similarity of the
weighted, concatenated views. Where the CNN hears no notes its view is zero,
it does not favour any position, and the chroma decides.

The CNN needs 5 frames (100 ms) of future context, so all views of a live
frame are emitted 5 frames late. The reported position is moved on by the
tempo followed over the last second to make up for the delay, and is then
snapped to a note of the score: the previous onset, or the next one once the
estimate is 40 % of the way to it.
"""

from collections import deque
from pathlib import Path

import numpy as np
from matchmaker import register_method
from matchmaker.base import OnlineAlignment
from matchmaker.features.processor import Processor
from matchmaker.utils.misc import generate_score_audio
from partitura.io.exportmidi import get_ppq

SAMPLE_RATE = 44100
FRAME_RATE = 50
HOP = SAMPLE_RATE // FRAME_RATE
FRAME_SIZE = 4096
LAG = 5  # frames of future context the note CNN needs

# Online DTW
WINDOW = 250  # reference frames searched ahead of the current state (5 s)
BACK = 250  # and behind it
MAX_STEP = 3  # largest move of the state per live frame
SLOPE_FRAMES = 50  # frames over which the followed tempo is measured (1 s)
SNAP = 0.4  # fraction of the way to the next onset at which it is reported

# Weights of the four views in the local cost
W_CHROMA = 1.0
W_CHROMA_ONSETS = 1.0
W_NOTES = 2.0
W_NOTE_ONSETS = 1.0

N_CHROMA, N_KEYS = 12, 88
WEIGHTS_FILE = Path(__file__).resolve().with_name("notes_cnn_2019.npz")


# ---------------------------------------------------------------------------
# madmom's piano note CNN, one frame at a time
# ---------------------------------------------------------------------------


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def _conv_matrix(weights):
    """(c_in, c_out, kt, kf) convolution kernels -> (kt * c_in * kf, c_out) correlation matrix."""
    flipped = weights[:, :, ::-1, ::-1]  # madmom convolves, we correlate
    return np.ascontiguousarray(flipped.transpose(2, 0, 3, 1).reshape(-1, weights.shape[1]))


def _conv_row(rows, matrix, bias, kf):
    """One output row of a valid convolution over the last kt input rows.

    rows: (kt, n_bins, c_in) -> (n_bins - kf + 1, c_out)
    """
    windows = np.lib.stride_tricks.sliding_window_view(rows, kf, axis=1)  # (kt, F', c_in, kf)
    windows = windows.transpose(1, 0, 2, 3).reshape(windows.shape[1], -1)
    return _elu(windows @ matrix + bias)


class StreamingNoteCNN:
    """Frame-by-frame version of madmom.features.notes.CNNPianoNoteProcessor's network."""

    def __init__(self, w):
        self.bn_scale = (w["bn_inv_std"] * w["bn_gamma"]).astype(np.float32)
        self.bn_shift = (w["bn_beta"] - w["bn_mean"] * w["bn_inv_std"] * w["bn_gamma"]).astype(np.float32)
        self.convs = []
        for k in (1, 2, 3):
            weights = w[f"conv{k}_weights"]
            self.convs.append((_conv_matrix(weights), w[f"conv{k}_bias"], weights.shape[2], weights.shape[3]))
        self.heads = []  # sounding notes, note onsets
        for k in (0, 1):
            weights = w[f"head{k}_conv_weights"]
            self.heads.append((_conv_matrix(weights), w[f"head{k}_conv_bias"], weights.shape[3],
                               w[f"head{k}_ff_weights"], w[f"head{k}_ff_bias"]))
        self.reset()

    def reset(self):
        self.buffers = [deque(maxlen=kt) for _, _, kt, _ in self.convs] + [deque(maxlen=3)]
        self.started = False

    def _push_one(self, spec_row):
        x = (spec_row * self.bn_scale + self.bn_shift)[:, None]  # (bins, 1 channel)
        for buffer, (matrix, bias, kt, kf) in zip(self.buffers[:3], self.convs):
            buffer.append(x)
            if len(buffer) < kt:
                return None
            x = _conv_row(np.stack(buffer), matrix, bias, kf)
        self.buffers[3].append(x)
        if len(self.buffers[3]) < 3:
            return None
        rows = np.stack(self.buffers[3])
        out = []
        for matrix, bias, kf, ff_w, ff_b in self.heads:
            h = _conv_row(rows, matrix, bias, kf)  # (F', 10)
            v = h.T.reshape(-1)
            out.append(1.0 / (1.0 + np.exp(-(v @ ff_w + ff_b))))
        return np.stack(out, axis=-1)  # (88, 2): sounding note, onset

    def push(self, spec_row):
        """Add the newest spectrogram frame; return the activations of the frame LAG frames back."""
        if not self.started:  # madmom pads the start by repeating the first frame 5 times
            self.started = True
            for _ in range(LAG):
                self._push_one(spec_row)
        return self._push_one(spec_row)


# ---------------------------------------------------------------------------
# Processor: chroma + note activations, identical for score and performance
# ---------------------------------------------------------------------------


class HybridProcessor(Processor):
    n_fft = FRAME_SIZE  # the stream then hands over FRAME_SIZE samples per hop

    def __init__(self):
        super().__init__()
        with np.load(WEIGHTS_FILE) as w:
            w = dict(w)
        self.window = np.hanning(FRAME_SIZE).astype(np.float32)
        self.filterbank = w["filterbank"]  # (2048 FFT bins, 144 log-spaced bands)
        self.chroma_fb = w["chroma_filterbank"]  # (12, 2049 FFT bins)
        self.cnn = StreamingNoteCNN(w)
        self.reset()

    def reset(self):
        self.cnn.reset()
        self.chroma_delay = deque(maxlen=LAG + 1)

    def _frame(self, frame):
        spectrum = np.fft.rfft(frame * self.window)
        magnitude = np.abs(spectrum).astype(np.float32)
        spec = np.log10(1.0 + magnitude[: FRAME_SIZE // 2] @ self.filterbank)
        chroma = self.chroma_fb @ (magnitude**2)
        chroma = chroma / (chroma.max() + 1e-9)
        return spec, chroma

    def __call__(self, data):
        y, f_time = data
        frame = np.asarray(y, dtype=np.float32)[-FRAME_SIZE:]
        if len(frame) < FRAME_SIZE:
            frame = np.pad(frame, (FRAME_SIZE - len(frame), 0))
        spec, chroma = self._frame(frame)
        notes = self.cnn.push(spec)
        if notes is None:
            notes = np.zeros((N_KEYS, 2), dtype=np.float32)
        self.chroma_delay.append(chroma)  # the chroma waits for the CNN
        row = np.concatenate([self.chroma_delay[0], notes[:, 0], notes[:, 1]]).astype(np.float32)
        return row[None, :], f_time

    def offline(self, audio):
        """Features of a whole recording, frame j aligned with time j / FRAME_RATE (no delay)."""
        self.reset()
        audio = np.concatenate([np.zeros(FRAME_SIZE - HOP, np.float32), audio.astype(np.float32),
                                np.zeros(HOP * (LAG + 1), np.float32)])
        rows = []
        for end in range(FRAME_SIZE, len(audio) + 1, HOP):
            rows.append(self((audio[end - FRAME_SIZE:end], 0.0))[0][0])
        self.reset()
        # the stream drops its first output; the live rows come LAG frames late
        return np.stack(rows[1 + LAG:])


# ---------------------------------------------------------------------------
# Follower
# ---------------------------------------------------------------------------


def _normalize(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def _views(rows, previous_chroma):
    """Weighted, concatenated and normalized views of one or more feature rows."""
    chroma = rows[..., :N_CHROMA]
    notes = rows[..., N_CHROMA:N_CHROMA + N_KEYS]
    onsets = rows[..., N_CHROMA + N_KEYS:]
    blocks = [
        W_CHROMA * _normalize(chroma),
        W_CHROMA_ONSETS * _normalize(np.maximum(chroma - previous_chroma, 0.0)),
        W_NOTES * _normalize(notes),
        W_NOTE_ONSETS * _normalize(onsets),
    ]
    return _normalize(np.concatenate(blocks, axis=-1))


class HybridOnlineDTW(OnlineAlignment):
    def __init__(self, reference_rows, state_beats, score_positions, queue):
        super().__init__(score_positions=score_positions, queue=queue, reference_features=reference_rows)
        previous = np.vstack([reference_rows[:1, :N_CHROMA], reference_rows[:-1, :N_CHROMA]])
        self.states = _views(reference_rows, previous).astype(np.float32)
        self.state_beats = np.asarray(state_beats, dtype=float)
        self.n_states = len(self.states)
        self.cost = None
        self.state = 0
        self.n_observations = 0
        self.previous_chroma = None
        self.beat_history = deque(maxlen=SLOPE_FRAMES + 1)

    def step(self, features):
        for row in np.atleast_2d(features):
            chroma = row[:N_CHROMA]
            previous = chroma if self.previous_chroma is None else self.previous_chroma
            self.previous_chroma = chroma
            self._update(_views(row, previous))
            self.beat_history.append(self.state_beats[self.state])
        beat = self.get_current_position()
        index = np.searchsorted(self.score_positions, beat + 1e-6, side="right") - 1
        self.current_index = int(np.clip(index, 0, len(self.score_positions) - 1))

    def _update(self, observation):
        start = max(self.state - BACK, 0)
        end = min(self.state + WINDOW, self.n_states)
        local = 1.0 - self.states[start:end] @ observation
        cost = np.full(self.n_states, np.inf)
        skip = np.cumsum(local)
        if self.cost is None:
            # first observation: the path starts at the first reference frame
            cost[start:end] = skip
        else:
            # cost[i] = c[i] + min(prev[i], prev[i-1], cost[i-1]): stay, advance, or skip
            # a reference frame; the last term as a running minimum over cumulative costs
            prev = self.cost
            before = prev[start - 1:end - 1] if start > 0 else np.concatenate([[np.inf], prev[start:end - 1]])
            arrive = np.minimum(prev[start:end], before) + local
            with np.errstate(invalid="ignore"):
                cost[start:end] = skip + np.minimum.accumulate(arrive - skip)
        self.cost = cost
        self.n_observations += 1
        # best end point by cost per step (reference plus performance frames)
        steps = np.arange(start, end) + self.n_observations + 1
        best = start + int(np.argmin(cost[start:end] / steps))
        self.state = int(np.clip(best, self.state, self.state + MAX_STEP))

    def get_current_position(self):
        beat = float(self.state_beats[self.state])
        h = self.beat_history
        if len(h) == h.maxlen:  # make up for the CNN's delay at the followed tempo
            slope = (h[-1] - h[0]) / (len(h) - 1)
            beat += LAG * max(slope, 0.0)
        onsets = self.score_positions
        if beat < onsets[0]:
            return float(onsets[0])
        lo = int(np.clip(np.searchsorted(onsets, beat, side="right") - 1, 0, len(onsets) - 1))
        hi = min(lo + 1, len(onsets) - 1)
        span = max(float(onsets[hi] - onsets[lo]), 1e-9)
        return float(onsets[hi] if (beat - onsets[lo]) / span >= SNAP else onsets[lo])


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def build_processor(mm):
    return HybridProcessor()


def reference_frame_beats(mm, n_frames):
    """Score beat of each reference frame (Matchmaker's ref_frame_to_beat for this frame rate)."""
    ppq = get_ppq(mm.score_part)
    timeline = np.arange(n_frames) / FRAME_RATE * ppq * (float(mm.tempo) / 60.0)
    return np.asarray(mm.score_part.beat_map(timeline), dtype=float)


def build_reference(mm):
    """The score, synthesized at its notated tempo and passed through the same processor."""
    audio = generate_score_audio(mm.score_part, float(mm.tempo), mm.sample_rate)
    rows = mm.processor.offline(audio)
    mm.processor.reset()
    return rows


def build_follower(mm):
    return HybridOnlineDTW(
        reference_rows=mm.reference_features,
        state_beats=reference_frame_beats(mm, len(mm.reference_features)),
        score_positions=mm.score_positions,
        queue=mm.stream.queue,
    )


register_method(
    Path(__file__).resolve().parent.name,
    input_type="audio",
    build_follower=build_follower,
    build_processor=build_processor,
    build_reference=build_reference,
    default_kwargs={"sample_rate": SAMPLE_RATE, "frame_rate": FRAME_RATE},
)
