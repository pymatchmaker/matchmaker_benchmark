"""Write notes_cnn_2019.npz from madmom. Run once; solution.py does not import this.

Exports madmom's piano note CNN (notes/2019/notes_cnn.pkl, Kelz, Boeck and
Widmer, ICASSP 2019) with its weights unchanged, plus the two filterbanks the
processor needs, so that the follower runs on numpy alone:

  * the logarithmic filterbank of madmom's note spectrogram (24 bands per
    octave, 30 Hz to 10 kHz) on a 4096-sample frame at 44.1 kHz;
  * librosa's 12-bin chroma filterbank for the same frame size.

Needs madmom (git, 0.17.dev0) and librosa:
    python export_weights.py
"""

from pathlib import Path

import librosa
import numpy as np
from madmom.audio.filters import LogarithmicFilterbank
from madmom.audio.stft import fft_frequencies
from madmom.ml.nn import NeuralNetwork
from madmom.models import NOTES_CNN

SAMPLE_RATE, FRAME_SIZE = 44100, 4096

net = NeuralNetwork.load(NOTES_CNN[0])
bn, c1, c2, c3, heads = net.processors[:5]
arrays = dict(
    bn_gamma=bn.gamma, bn_beta=bn.beta, bn_mean=bn.mean, bn_inv_std=bn.inv_std,
    filterbank=np.asarray(
        LogarithmicFilterbank(fft_frequencies(FRAME_SIZE // 2, SAMPLE_RATE), num_bands=24, fmin=30, fmax=10000,
                              norm_filters=True, unique_filters=True), dtype=np.float32),
    chroma_filterbank=librosa.filters.chroma(sr=SAMPLE_RATE, n_fft=FRAME_SIZE, n_chroma=12).astype(np.float32),
)
for k, conv in enumerate((c1, c2, c3), 1):
    arrays[f"conv{k}_weights"], arrays[f"conv{k}_bias"] = conv.weights, conv.bias
# Only the first two heads are used: sounding notes and note onsets.
for k, head in enumerate(heads.processors[:2]):
    conv, _, _, ff = head.processors
    arrays[f"head{k}_conv_weights"], arrays[f"head{k}_conv_bias"] = conv.weights, conv.bias
    arrays[f"head{k}_ff_weights"], arrays[f"head{k}_ff_bias"] = ff.weights, ff.bias

np.savez_compressed(Path(__file__).with_name("notes_cnn_2019.npz"), **arrays)
