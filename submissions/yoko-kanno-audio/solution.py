"""Score-informed piano follower for audio input.

1. Listening: a piano onset CNN (weights from madmom's CNNPianoNoteProcessor, run in plain numpy)
   turns each 20 ms audio frame into 88 note-onset probabilities. It needs 5 frames of
   look-ahead, so each frame is known 120 ms after it happens on the benchmark clock.
2. Tracking: a causal Viterbi search over the score's onset events scores how well the
   expected notes of each event explain the onset probabilities (si_online.py).
3. Reporting: predict the score event from recent tracker steps, CNN evidence and changes
   in harmonic energy at the pitches of nearby score chords.
"""
import sys
from collections import deque
from pathlib import Path

import numpy as np
from matchmaker import register_method
from matchmaker.base import OnlineAlignment
from matchmaker.features.processor import Processor

sys.path.insert(0, str(Path(__file__).parent))
import piano_cnn as P  # noqa: E402
import si_online as S  # noqa: E402
from event_predictor import AudioReporter, HarmonicFlux  # noqa: E402

FPS = 50
HOP = P.HOP  # 882 samples at 44.1 kHz
PARAMS = S.PARAMS  # tracker parameters, tuned on dev only


class PianoOnsetProcessor(Processor):
    """Audio hop -> onset probabilities (88,) and harmonic flux of the newest frame the CNN can finish, or None."""

    n_fft = 4096  # makes the stream pass whole windows; only the newest hop is used

    def __init__(self):
        self.reset()

    def reset(self):
        self.audio = np.zeros(P.FRAME // 2, np.float32)  # madmom pads 2048 zeros before t=0
        self.specs = deque(maxlen=11)
        self.flux = HarmonicFlux(P.SR, HOP)

    def __call__(self, data):
        chunk, perf_time = data
        x = np.asarray(chunk, np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        flux = self.flux.push(x[-HOP:])
        self.audio = np.concatenate([self.audio, x[-HOP:]])
        # Consume a hop as soon as the next centred spectrum is available.
        if len(self.audio) >= P.FRAME:
            self.specs.append(P.spec_frame(self.audio[:P.FRAME]))
            self.audio = self.audio[HOP:]
        # network output for frame g needs spectrogram frames g-5 .. g+5 (first frame repeated as padding)
        g = len(self.specs) - 6
        if g < 0:
            return None, perf_time
        idx = np.clip(np.arange(g - 5, g + 6), 0, None)
        win = np.stack([self.specs[i] for i in idx])
        return (P.network(win)[0, :, 1].astype(np.float32), flux), perf_time


def score_events(part):
    na = part.note_array()
    on, inv = np.unique(na["onset_beat"].astype(float), return_inverse=True)
    lists, offsets = [], np.zeros(len(on) + 1, np.int32)
    for i in range(len(on)):
        ps = np.unique(na["pitch"][inv == i].astype(int) - 21)
        ps = ps[(ps >= 0) & (ps < 88)].astype(np.int32)
        lists.append(ps)
        offsets[i + 1] = offsets[i] + len(ps)
    return on, np.concatenate(lists) if lists else np.zeros(0, np.int32), offsets


class ScoreInformedFollower(OnlineAlignment):
    def __init__(self, score_positions, part, queue=None, **kwargs):
        super().__init__(score_positions=score_positions, queue=queue, **kwargs)
        self.on, self.pitches, self.offsets = score_events(part)
        if len(self.on) == 0:
            raise ValueError("score has no note onsets; the follower needs at least one")
        self.state = S.new_state(len(self.on), init_tempo=PARAMS["init_tempo"])
        self.frame = 0
        self.k = -1  # matched score event; -1 until the first real match
        # Repeated chords are ambiguous if the very first attack is clipped.
        p, o = self.pitches, self.offsets
        first = p[:o[1]]
        self.repeated_start = len(self.on) >= 3 and len(first) > 0 and all(
            np.array_equal(first, p[o[j]:o[j+1]]) for j in (1, 2))
        self.seeded = False
        self.first_match = None
        self.rep = AudioReporter(self.on, self.pitches, self.offsets)

    def step(self, features):
        if features is not None:
            features, flux = features
            if self.k < 0:
                self.state[-1][1] = 1  # keep state zero out of the active range until a real match
            evidence = features
            if self.repeated_start and self.frame < 6 and self.k < 0 and not self.seeded:
                first = self.pitches[:self.offsets[1]]
                if features[first].max() >= 0.05:
                    evidence = features.copy()
                    evidence[first] = np.maximum(.9, features[first])
                    self.seeded = True
            k = S.si_hmm_step(evidence[None, :], self.frame, *self.state,
                              self.on, self.pitches, self.offsets, **PARAMS)[0]
            if self.k < 0:
                best = int(self.state[-1][0])
                k = best - 1 if best > 0 else -1
            if self.seeded:
                if k > 0:
                    self.seeded = False
                elif k == 0 and self.first_match is None:
                    self.first_match = self.frame
            self.frame += 1
            self.rep.push(int(k) if k >= 0 else -1, features, flux)
            if k >= 0 and k != self.k:
                self.k = int(k)
        b = self.on[max(self.k, 0)]
        index = int(np.searchsorted(self.score_positions, b, side="right")) - 1
        self.current_index = int(np.clip(index, 0, len(self.score_positions) - 1))

    def is_still_following(self):
        return len(self.on) == 1 or super().is_still_following()  # a one-onset score has no 'next' to stop at

    def get_current_position(self):
        beat = self.rep.position()
        if self.seeded and self.first_match is not None and self.frame - 1 >= self.first_match + 10:
            beat = max(beat, self.on[1])
        return float(beat)


register_method(
    "yoko-kanno-audio",
    input_type="audio",
    build_processor=lambda mm: PianoOnsetProcessor(),
    build_follower=lambda mm: ScoreInformedFollower(
        score_positions=mm.score_positions, part=mm.score_part, queue=mm.stream.queue,
        reference_features=mm.reference_features),
    default_kwargs={"sample_rate": 44100, "hop_length": HOP},
)
