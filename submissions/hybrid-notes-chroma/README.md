# Online DTW on piano notes and chroma

Manuel Josué Malla Campoverde (Universidad Técnica de Machala);
Gabrielly ([gabyxsantos](https://github.com/gabyxsantos)),
Lucas Dias Cler ([828lucas](https://github.com/828lucas)) and Felipe
([felapas](https://github.com/felapas)) (Universidade Federal de Minas Gerais).

An audio score follower. The score is synthesized at its notated tempo and
both it and the live audio are described frame by frame (50 frames per
second) in the same way; an online DTW keeps track of the cheapest path
between the two.

## How it works

1. **Three views of every frame** (`HybridProcessor`).
   - Chroma: energy of the 12 pitch classes, from a 4096-sample STFT.
   - Chroma onsets: the half-wave rectified increase of the chroma over the
     previous frame.
   - Piano notes: madmom's piano note CNN (Kelz, Böck and Widmer, 2019) gives,
     for each of the 88 keys, the probability that it sounds and that it has
     just started. madmom computes it for a whole recording at once;
     `StreamingNoteCNN` computes the same network one spectrogram frame at a
     time in numpy.
2. **Local cost.** Each view is normalized, weighted (chroma 1, chroma onsets
   1, notes 2, note onsets 1), concatenated and normalized again. The cost of
   a reference frame is one minus its cosine similarity with the live frame.
   Where the CNN hears no notes its part of the vector is zero and does not
   favour any position, so the chroma decides.
3. **Online DTW** (`HybridOnlineDTW`). The accumulated cost allows staying,
   advancing or skipping a reference frame. The state is the reference frame
   with the lowest cost per step within 5 seconds of the current one; it
   never moves back and moves at most 3 frames per live frame.
4. **Reported position.** The CNN needs 5 frames of future context, so the
   state is 100 ms behind the audio. The reported position is moved on by the
   tempo followed over the last second, and then snapped to a note of the
   score: the previous onset, or the next one once the estimate is 40 % of the
   way to it.

On the validation fold this tracks 20 of 20 performances, with median beat
error 0.000 and mean beat error 0.101.

## Files

| File | What it is | Licence |
|---|---|---|
| `solution.py` | Processor, follower and registration | Apache-2.0 |
| `notes_cnn_2019.npz` | madmom's note CNN weights and the two filterbanks | CC BY-NC-SA 4.0 |
| `export_weights.py` | How `notes_cnn_2019.npz` was made (needs madmom and librosa; not imported by `solution.py`) | Apache-2.0 |
| `requirements.txt` | No dependencies beyond the benchmark environment | |

## Attribution for `notes_cnn_2019.npz`

The weights are madmom's piano note CNN, `notes/2019/notes_cnn.pkl` in
[CPJKU/madmom_models](https://github.com/CPJKU/madmom_models), by Rainer Kelz,
Sebastian Böck and Gerhard Widmer. They are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and so
is this file.

Changes: we exported the weights of the network's first layers and of its
first two output heads (sounding notes and onsets) into a numpy `.npz` file,
together with madmom's logarithmic filterbank and librosa's chroma
filterbank, so the follower needs nothing but numpy. The weight values are
unchanged.

## References

- R. Kelz, S. Böck and G. Widmer. Deep Polyphonic ADSR Piano Note
  Transcription. ICASSP 2019, pp. 246 to 250.
- S. Böck, F. Korzeniowski, J. Schlüter, F. Krebs and G. Widmer. madmom: a
  new Python Audio and Music Signal Processing Library. ACM Multimedia 2016.
- S. Dixon. Live Tracking of Musical Performances Using On-Line Time Warping.
  DAFx 2005.
