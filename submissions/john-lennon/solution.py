"""Template submission — copy this directory, rename it, and edit.

    cp -r submissions/_template submissions/your-name

A submission has two halves, the same two every score follower has:

1. a **follower** — a ``matchmaker.base.OnlineAlignment`` subclass that turns a
   stream of observations into a score position;
2. a **processor** — turns raw MIDI messages or audio frames into the features
   your follower consumes. Naming a standard one in ``default_kwargs`` is
   usually enough.

You then call ``register_method`` once, and everything else — score loading,
streaming, evaluation — is done for you and is identical to what the built-in
methods get. Nothing here is benchmark-specific: this file works with plain
matchmaker too.

Test it without touching a dataset:

    python matchmaker_eval/validate_submission.py submissions/your-name --smoke

Then tune on the validation fold (never the eval fold — see docs/eval-protocol.md):

    python matchmaker_eval/run_submission.py submissions/your-name --fold valid
"""

from matchmaker import register_method
from matchmaker.base import OnlineAlignment
from matchmaker.features.midi import PitchProcessor # Import PitchProcessor - the default MIDI Processor
import numpy as np
from numpy.typing import NDArray
from typing import List, Set, Optional

# MIDI STREAM and PROCESSOR CONFIGURATION

GROUPING_PERIOD = 0.025 # MidiStream groups MIDI messages arriving within each 25 ms polling window into a single performance observation.
PIANO_RANGE = True # Restrict performance pitches to the standard piano MIDI range: MIDI 21 (A0) through MIDI 108 (C8).
RETURN_PITCH_LIST = True # Used to return a list of detected pitches instead of an 88-dimensional binary piano-roll vector.
PIANO_OFFSET = 21 # PitchProcessor subtracts 21 from MIDI pitches when piano_range=True. Apply the same offset to the score pitches.

def build_processor(mm):
    """
        Build the MIDI performance processor.

        MidiStream handles the temporal grouping of MIDI messages.
        PitchProcessor converts each resulting frame into a list of pitches.
    """
    return PitchProcessor(
        piano_range=PIANO_RANGE,
        return_pitch_list=RETURN_PITCH_LIST,
    )

def build_reference(mm):
    """
        Build the score representation using Partitura.

        Notes sharing the same onset beat are grouped into one score
        compound event, represented as a set of MIDI pitch indices.
    """

    note_array = mm.score_part.note_array() # Extract the score note array from the Partitura score part.

    # Extract score onset beats and MIDI pitches.
    onsets = note_array["onset_beat"]
    midi_pitches = note_array["pitch"]

    # Ensure score pitches are compatible with the configured piano range used by the performance processor.
    if PIANO_RANGE:
        if np.any( (midi_pitches < 21) | (midi_pitches > 108) ):
            raise ValueError( "The score contains pitches outside the configured piano range (MIDI 21-108).")

    # Convert MIDI pitches into the same pitch-index representation returned by PitchProcessor.
    pitches = midi_pitches - PIANO_OFFSET

    unique_onsets = np.unique(onsets) # Keep Every Onset Beat EXACTLY ONES - Uniqueness

    # Group notes sharing the same onset into score compound events. Each event is represented as a set of unique pitches.
    return [ set(pitches[onsets == onset].astype(int)) for onset in unique_onsets ]

class GroupedDannenbergFollower(OnlineAlignment):
    """
        Dannenberg-inspired online DP score follower using grouped MIDI observations.

        Score representation: Each score state represents one compound event: a set of pitches sharing the same score onset beat.
        Performance representation: Each performance observation represents a set of pitches received within one MIDI polling window.

        Dynamic Programming:
        ----------
            - Rows represent score compound events.
            - Columns represent grouped performance observations.

            Each new performance observation updates one DP column using three possible transitions:
                1. Same-row: extend the alignment within the current score event.
                2. Diagonal: advance to the next score event and match pitches.
                3. Vertical: skip a score event, applying a missing-pitch penalty.

        Parameters
        ----------
        reference_features : List[Set[int]]
            MIDI pitch set for each score onset (one per ``score_positions`` entry).
        score_positions : np.ndarray
            Beat position of each score onset.
        queue : optional
            Input queue for streaming.
        c_m : float
            Cost per missing score note when advancing past a score cevt (Sec. 8, default 0.5).
        c_e : float
            Cost per extra performance note not in the current score cevt (Sec. 8, default 0.0).
        window : int
            Number of score cevts ahead of the current best alignment position to consider (default 50).
        tempo : float
            Initial tempo in BPM. Used to initialize the tempo estimate for score-position interpolation (default 120.0).
        smoothing : float
            Exponential smoothing coefficient for tempo tracking (default 0.5).
        """

    # Score representation
    score_cevts: List[Set[int]]
    n_states: int

    # DP parameters
    c_m: float
    c_e: float
    window: int
    smoothing: float

    # Current and Previous DP columns
    _values: NDArray[np.float64] # DP scores for the current column; indices correspond to score rows.
    _used: List[Set[int]] # Sets of score pitches already matched in each score row of the current column.
    _prev_values: NDArray[np.float64] # DP scores from the previous column
    _prev_used: List[Set[int]] # Sets of score pitches already matched in each score row of the previous column.

    # Best alignment
    _best_value: float
    _best_row: int

    # Tempo tracking
    _beats_per_second: float
    _anchor_beat: float
    _anchor_time: float
    _prev_match_time: Optional[float]
    _prev_match_beat: Optional[float]

    def __init__(
            self,
            reference_features,
            score_positions,
            queue = None,
            c_m: float = 0.5,
            c_e: float = 0.0,
            window: int = 50,
            tempo: float = 120.0,
            smoothing: float = 0.5,
            **kwargs,

    ) -> None:
        super().__init__(
            reference_features=reference_features,
            score_positions=score_positions,
            queue=queue,
        )

        self.score_cevts = reference_features
        self.n_states = len(self.score_cevts)
        self.c_m = c_m
        self.c_e = c_e
        self.window = window
        self.smoothing = smoothing

        # Calculate the number of pitches in each compound score event
        sizes = np.array([len(score_event) for score_event in reference_features], dtype=np.float64)

        # Initialise one DP value per score row.
        self._values = np.zeros(self.n_states, dtype=np.float64)

        # Initialize the DP column so that the alignment starts at the beginning of the score (row 0).
        # Each subsequent row receives a cumulative penalty for the pitches belonging to all preceding score events, since those events would have to be skipped to reach that row.
        # Example:
        # Row 0: no preceding score events to skip.
        # Row 1: penalty for skipping event 0.
        # Row 2: penalty for skipping events 0 and 1.
        if self.n_states > 1:
            self._values[1:] = ( # Update all DP rows except the first one (row 0).
                -self.c_m * # Apply the negative cost assigned to each missing score pitch.
                np.cumsum(sizes) # Calculate cumulative count of pitches across score events.
                [:-1] # Exclude the final (total) cumulative sum, keeping only preceding-event pitch counts.
                )

        # Initialize the matched-pitch sets for the current DP column. The sets are empty as no performance is received initially.
        self._used = [set() for _ in range(self.n_states)]

        # Preserve the initial DP column as the previous column.
        self._prev_values = self._values.copy()

        # Initialize the previous column's matched-pitch sets. Again an empty set.
        self._prev_used = [set() for _ in range(self.n_states)]

        # Best alignment
        self._best_value = float("-inf")
        self._best_row = 0

        # Tempo tracking and position interpolation

        self._beats_per_second = tempo / 60.0

        # Initial score/performance alignment anchor.
        self._anchor_beat = float(score_positions[0])
        self._anchor_time = 0.0

        # Previous alignment point used for tempo estimation.
        self._prev_match_time = None
        self._prev_match_beat = None


    def step(self, features) -> None:
        """Consume one grouped performance observation and update the dynamic programming column.

        Unlike the original Dannenberg implementation, which processes individual performance pitches, this extension processes all pitches in one observation simultaneously.
        The Reward functionality must be modified - reward all newly matched pitches, rather than just one pitch:
            - For the same-row transition, the score becomes: y_val + newly matched - (cost_extra * extra).
            - For the diagonal transition, the score becomes: w_val + matched - (cost_miss * missing pitches in previous score event) - (cost_extra * extra).
            - For the vertical transition, the score calculation remains unchanged.
        It must return quickly — a real-time follower has one frame period to work in,
        and the benchmark reports your real-time factor.
        """

        if features is None: return

        # Receive Performance Observation: Convert the grouped observation into a set of unique pitches.
        observed = set( int(pitch) for pitch in np.atleast_1d(features) ) # Old: pitch = int(np.atleast_1d(features)[0])

        # Ignore empty observations.
        if not observed: return

        # ======================= SAME AS ORIGINAL: =======================

        # Restrict the DP search to a local score window.
        note_time = self.current_perf_time
        lo = max(0, self._best_row - 10)
        hi = min(self.n_states, self._best_row + self.window)

        # Preserve the previous DP column. Shift columns: save current as previous (Sec. 6, p. 285).
        for r in range(lo, hi): self._prev_values[r] = self._values[r]
        for r in range(lo, hi): self._prev_used[r] = self._used[r].copy()

        # Update DP column. One column corresponds to one grouped observation.
        for r in range(lo, hi):
            B = self.score_cevts[r] # B: pitches belonging to the current score event.

        # ======================= SAME-ROW TRANSITION: Extend Current Score Event =======================

            y_val = float(self._prev_values[r])
            y_used = self._prev_used[r] # Set with Previous Matched Pitches

        # ======================= MODIFICATION: =======================
            matched = observed & B # Pitches present in both the performance observation and the current score event.
            newly_matched = matched - y_used # Pitches that have not already been matched within the current score event.
            extra = observed - B # Performance pitches not belonging to the score event.

            # Extend the current alignment by rewarding newly matched pitches and penalizing extra performance pitches.
            z_val = (
                y_val
                + len(newly_matched)
                - self.c_e * len(extra)
            ) # Old: z_val -= self.c_e (for extra note - pitch not in B), z_val = y_val + 1 (for newly matched - pitch in B and pitch not in y_used)

            # Preserve all previously matched pitches and add the newly observed matches.
            z_used = y_used | matched # Old: z_used = y_used | {pitch}

        # ======================= DIAGONAL TRANSITION: Match and Advance to Next Score Event =======================

        # ======================= SAME AS ORIGINAL: =======================
            if r > lo:
                A = self.score_cevts[r - 1] # A: set of pitches belonging to the preceding score event.
                w_val = float(self._prev_values[r - 1])
                w_used = self._prev_used[r - 1]
                missing_in_A = len(A - w_used) # Penalize pitches from the preceding event that were not matched before advancing.

        # ======================= MODIFICATION: =======================
                # Advance to the current score event, rewarding all observed pitches that match it.
                d = (
                    w_val
                    + len(matched)
                    - self.c_m * missing_in_A
                    - self.c_e * len(extra)
                ) # Old: d = w_val + 1 - self.c_m * missing_in_A

                # A diagonal transition is only possible if at least one observed pitch matches the current score event.
                if len(matched) > 0 and d > z_val: # Old: if d > z_val
                    z_val = d
                    z_used = matched.copy() # Old: z_used = {pitch}

        # ======================= VERTICAL TRANSITION: Skip Score Event =======================

        # ======================= SAME AS ORIGINAL: =======================
            if r > lo:
                A_skip = self.score_cevts[r - 1]

                # Use the already updated value from the preceding row in the current DP column.
                x_val = float(self._values[r - 1])
                x_used = self._used[r - 1]

                # Penalize unmatched pitches in the skipped event.
                missing_in_A_skip = len(A_skip - x_used)

                v = (
                    x_val
                    - self.c_m * missing_in_A_skip
                )
                # Preserve the original Dannenberg tie-breaking rule: the vertical transition wins when scores are equal.
                if v >= z_val:
                    z_val = v
                    z_used = set()

            # Store the best result for the current score event.
            self._values[r] = z_val
            self._used[r] = z_used

        # Find the best score event in the current DP column
        best_r = lo + int(np.argmax(self._values[lo:hi]))
        best_v = float(self._values[best_r])

        # Update the alignment only when the best DP score improves.
        if best_v > self._best_value:
            self._best_value = best_v
            self._best_row = best_r
            self.current_index = best_r

            # Update tempo estimation
            beat = float(self.score_positions[best_r])
            if self._prev_match_time is not None:
                elapsed = note_time - self._prev_match_time
                advanced = beat - self._prev_match_beat
                # Ignore implausible tempo updates.
                if elapsed > 0.05 and 0 < advanced < 16:
                    rate = advanced / elapsed
                    self._beats_per_second = (
                            self.smoothing * self._beats_per_second
                            + (1 - self.smoothing) * rate
                    )
            # Update score/performance interpolation anchors.
            self._anchor_beat = beat
            self._anchor_time = note_time
            self._prev_match_time = note_time
            self._prev_match_beat = beat

    # ======================= SAME AS DANNENBERG ORIGINAL: =======================
    def get_current_position(self) -> float:
        """
            Estimate the current score position between score events
            using the latest alignment anchor and estimated tempo.
        """
        drift = self._beats_per_second * (
                self.current_perf_time - self._anchor_time
        )
        pos = self._anchor_beat + drift
        # Do not interpolate beyond the next score event.
        if self.current_index + 1 < self.n_states:
            cap = float(self.score_positions[self.current_index + 1])
            pos = min(pos, cap)
        return pos

    # ======================= SAME AS DANNENBERG ORIGINAL: =======================
    def is_still_following(self) -> bool:
        """Return False once the final score event has been reached."""
        return self.current_index < self.n_states - 1


def build_follower(mm):
    """Build a fresh follower for one piece.

    ``mm`` is the ``Matchmaker`` running this piece. It carries the score side
    of the problem — ``mm.score_positions``, ``mm.reference_features``,
    ``mm.score_part``, ``mm.tempo``, ``mm.frame_rate``, ``mm.config`` — and the
    stream's ``mm.stream.queue``.

    It deliberately gives you no way to read the performance ahead of time: the
    observations arrive one at a time through the queue, which is what online
    score following means.
    """
    if len(mm.score_positions) != len(mm.reference_features):
        raise ValueError("Score positions and reference features must have the same length.")

    return GroupedDannenbergFollower(
        score_positions=mm.score_positions,
        queue=mm.stream.queue,
        reference_features=mm.reference_features,
    )


register_method(
    "john-lennon",
    input_type="midi",
    build_follower=build_follower,
    build_processor=build_processor,
    build_reference=build_reference,
    default_kwargs={"polling_period": GROUPING_PERIOD},
)
