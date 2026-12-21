"""Pure-numpy piano onset CNN (weights from madmom's CNNPianoNoteProcessor, CC BY-NC-SA 4.0).
No madmom needed at run time."""
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

W = {k: v for k, v in np.load(Path(__file__).with_name("piano_cnn.npz")).items()}
FRAME, HOP, SR = 4096, 882, 44100
WINDOW = np.hanning(FRAME).astype(np.float32)


def spec_frame(frame):
    """One 4096-sample float frame -> 144 log-filtered bands."""
    mag = np.abs(np.fft.rfft(frame * WINDOW))[:2048].astype(np.float32)
    return np.log10(1 + mag @ W["filterbank"])


def conv(x, w, b):
    """Valid 2-D convolution, x (T, F, Cin), w (Cin, Cout, kt, kf) -> ELU."""
    kt, kf = w.shape[2:]
    win = sliding_window_view(x, (kt, kf), axis=(0, 1))  # (T', F', Cin, kt, kf)
    y = np.einsum("tfcij,coij->tfo", win, w[:, :, ::-1, ::-1], optimize=True) + b  # true convolution (kernel flipped), as madmom
    return np.where(y > 0, y, np.expm1(np.minimum(y, 0)))


def network(spec):
    """spec (T+10, 144), padded by 5 frames each side -> (T, 88, 3) [frame, onset, offset]."""
    x = (spec - W["bn_mean"]) * W["bn_inv_std"] * W["bn_gamma"] + W["bn_beta"]
    x = x[:, :, None]
    for i in (1, 2, 3):
        x = conv(x, W[f"c{i}_w"], W[f"c{i}_b"])
    outs = []
    for h in range(3):
        y = conv(x, W[f"h{h}_cw"], W[f"h{h}_cb"])  # (T, 106, 10)
        y = y.transpose(0, 2, 1).reshape(len(y), -1)  # (T, 1060)
        outs.append(1 / (1 + np.exp(-(y @ W[f"h{h}_fw"] + W[f"h{h}_fb"]))))
    return np.dstack(outs)
