# Transcribe twice, follow with a pitch HMM

Team Björk Guðmundsdóttir (Matthias Nagl, Klaus Lex, Kevin Eberl), Music
Informatics WS26, JKU Linz.

Our third audio score follower. Like our second one
(`bjork-gudmundsdottir-dual`), it turns the audio into notes with two
streaming piano transcribers: a slower one whose notes decide where in the
score the performer is, and a faster one whose notes decide when the next
chord comes. The transcribers and their weights are unchanged. The follower
changes in two places:

1. **Where:** Matchmaker's pitch HMM (`pthmm`) takes the place of the
   event-level online time warping.
2. **When:** a fast chord only counts if its pitch fits the score chord it
   would move to.

## Why

Both changes come from the validation fold.

- **The time warping runs ahead on repeated chords.** In the Vienna 4x22
  excerpt of Chopin's op. 38, which is built from repeated chords, the
  event-level online time warping was ahead of the played chord on 15 % of
  the chords and never behind, and it reached the end of the score 11
  seconds before the pianist did. It only moves forward, so every extra note
  of the transcriber can push it on and nothing pulls it back. With the
  notes of our transcriber without lookahead it lost 6 validation pieces
  over 6 runs (3 training seeds, 2 ways of forming chords). Where we traced
  it, it ran ahead within the first seconds and never came back. The pitch
  HMM keeps probability on the neighbouring score positions and can move
  back. On the same notes it lost 2.
- **The fast layer counted chords without looking at them.** In
  `bjork-gudmundsdottir-dual` every fast chord moved the output one score
  chord further. A false note of the fast transcriber, or the second half of
  a spread chord, then put the output a whole chord too far until the slow
  follower caught up. That made the mean error on two of the four Vienna
  4x22 validation pieces worse than in our first submission, although the
  median was better.

## How it works

1. **Transcription** (`DualProcessor` in `solution.py`, unchanged). One
   log-filtered spectrogram (4096-sample window, hop 882, 50 frames per
   second) is computed one frame at a time and fed to two networks of our
   own transcriber (`transcriber_b/stream.py`, numpy). Both have 5 blocks of
   3x3 convolutions, a one-directional GRU with 256 units, and sigmoid heads
   for onset, sounding note and offset of the 88 keys (1.5 million
   parameters).
   - `anchor.npz`: 5 frames of lookahead. A note starts where the onset
     activation of a key is at least 0.5, higher than one frame earlier and
     at least as high as one frame later, and the key has not started a note
     in the last 50 ms. Onsets are final 166 ms after their frame.
   - `fast.npz`: no lookahead. The same rule without the condition on the
     next frame. Onsets are final 46 ms after their frame.
2. **Following where** (`TranscriptionFollower`). The anchor's onsets within
   35 ms of the first note of a chord form one chord. Each chord, as a
   vector over the 88 keys, is one observation of the pitch HMM. The HMM is
   Matchmaker's `PitchHMM` with its default arguments: one state per score
   chord, one inserted state between two chords, the same pitch profiles,
   start distribution and transition density.
3. **Banded step** (`banded_pitch_hmm.py`). Matchmaker's step multiplies
   with the full transition matrix, so its time grows with the square of the
   score length (13 to 16 ms per chord at 3,700 to 4,000 states on our
   machine). Ours
   does the same arithmetic on the 768 states before and after the current
   one. A single transition cannot reach further than that in double
   precision, so only probability left over further away from earlier steps
   is dropped. On the 20 validation pieces, with the chords of five
   different transcriptions (107,070 chords), it ended in the same state as
   Matchmaker's step after every chord.
4. **Following when** (`DualFollower`). The fast onsets are grouped into
   chords at their first note (35 ms). A fast chord that starts more than
   35 ms after the anchor's last chord moves the reported position one score
   chord further, if one of its notes has a pitch of that score chord. A
   fast chord that does not fit is ignored. When the anchor takes its next
   chord, the count starts again from there.
5. **Reported position.** From the last chord (fast or anchor), the position
   moves on at the tempo the anchor followed over the last 4 seconds (at most
   8 beats per second, for at most 1.5 seconds after the chord), as in
   `bjork-gudmundsdottir`.

## Validation fold

One run of the benchmark's own runner on the 20 validation performances for
each of our three submissions:

| | Tracked | Mean of per-piece median beat errors | Mean of per-piece mean beat errors | Within 0.1 beat | Within 0.5 beat |
|---|---|---|---|---|---|
| `bjork-gudmundsdottir` | 20/20 | 0.085 | 0.183 | 0.667 | 0.919 |
| `bjork-gudmundsdottir-dual` | 20/20 | 0.023 | 0.159 | 0.792 | 0.924 |
| this submission | 20/20 | 0.013 | 0.096 | 0.867 | 0.952 |

The mean error is lower than in `bjork-gudmundsdottir` on all 20 pieces and
lower than in `bjork-gudmundsdottir-dual` on 19. Real-time factor about 0.16
(two pieces at a time on a 2-core machine).

What these numbers do not show:

- Both changes were developed on these 20 pieces, after a close look at two
  of them, so this is not an unbiased estimate. Neither change has a tuned
  setting.
- The pitch HMM fails in its own way: it can fall behind for a while and
  come back. One validation piece (`asap/Piano_Sonatas_10-1/Hou02M`) has a
  higher mean error than in `bjork-gudmundsdottir-dual` for that reason
  (0.145 against 0.095 beats). With other notes than the ones used here it
  lost a validation piece like that (with the notes of our first
  submission's transcriber, and with one of three training seeds of our
  transcriber without lookahead).
- All 6 Batik validation pieces are tracked by all three submissions, so the
  validation fold says nothing about Batik.

## What we saw of the evaluation fold

After our first two entries had been evaluated, we read the public
leaderboard, its rows per dataset only. Our entries lose pieces on Batik,
and with the same AMT notes Matchmaker's pitch HMM loses none there while
its Arzt follower does. That was our reason to try the pitch HMM. We did not
open the per-piece evaluation results, and we never ran anything on the
evaluation fold. The choice was made on the validation fold, as described
above. We asked the course organisers before submitting an entry that the
leaderboard prompted, and they agreed.

## Training data

Both networks are the ones of `bjork-gudmundsdottir-dual`, trained by us on
the MAESTRO v3.0.0 train split only. The MAESTRO validation split chose the
checkpoint (best onset F1) and the onset threshold (0.5 for both). ASAP's
audio are MAESTRO recordings: all 42 ASAP recordings of the benchmark folds
(10 valid, 32 eval) are in MAESTRO's test split, listed in
`asap_in_maestro.csv` with their MAESTRO file names. That split was never
prepared or read, and our data preparation stops if any of the 42 appears in
the train or validation split. We used MAESTRO with the agreement of the
course instructor. Batik and Vienna 4x22 are not part of MAESTRO.

## Files

| File | What it is | Licence |
|---|---|---|
| `solution.py` | Processor, both followers and registration | Apache-2.0 |
| `banded_pitch_hmm.py` | Matchmaker's pitch HMM with the banded step | Apache-2.0 |
| `transcriber_b/` | Our transcriber's spectrogram and frame-by-frame numpy network | Apache-2.0 |
| `anchor.npz` | Weights of the network with lookahead, trained by us | CC BY-NC-SA 4.0 |
| `fast.npz` | Weights of the network without lookahead, trained by us | CC BY-NC-SA 4.0 |
| `settings.json` | Both onset thresholds and the weights' sha256 | |
| `asap_in_maestro.csv` | The 42 benchmark recordings in MAESTRO's test split | |
| `requirements.txt` | No dependencies beyond the benchmark environment | |

The weights carry CC BY-NC-SA 4.0 because MAESTRO, their training data, is
licensed under it. `banded_pitch_hmm.py` builds its model with two functions
of `matchmaker.prob.hmm` and follows Matchmaker's `PitchHMM`.

## References

- J. Park, C. Cancino-Chacón, S. Chiruthapudi and J. Nam. Matchmaker: An
  open-source library for real-time piano score following and systematic
  evaluation. ISMIR 2025. (The pitch HMM `pthmm` and the benchmark.)
- C. Hawthorne et al. Enabling Factorized Piano Music Modeling and Generation
  with the MAESTRO Dataset. ICLR 2019.
- C. Hawthorne et al. Onsets and Frames: Dual-Objective Piano Transcription.
  ISMIR 2018. (Our sounding-note head also gets the onset probabilities, as
  there.)
- R. Kelz, S. Böck and G. Widmer. Deep Polyphonic ADSR Piano Note
  Transcription. ICASSP 2019. (The spectrogram features.)
