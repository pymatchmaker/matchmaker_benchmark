"""Compare the best audio score follower of each dataset with offline alignment.

    python matchmaker_eval/stats/compare_offline.py --offline <offline results> FOLDER [...]

Wilcoxon signed-rank (error) and exact McNemar (tracking), Holm over datasets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_methods import (
    DATASETS,
    METHODS,
    Piece,
    Row,
    Table,
    adjust,
    load,
    matrices,
    mcnemar,
    rank_biserial,
    wilcoxon,
    write,
)


def load_offline(folder: Path) -> dict[str, dict[str, Piece]]:
    """Read the offline alignment runs.

    Parameters
    ----------
    folder : Path
        Folder searched for ``metrics.json``.

    Returns
    -------
    dict
        ``{dataset: {piece_id: piece}}``.
    """
    pieces = {}
    for path in sorted(Path(folder).rglob("metrics.json")):
        if "raw-shards" in path.parts:
            continue
        run = json.loads(path.read_text())
        if not all(p.get("offline") for p in run["pieces"]):
            raise SystemExit(f"{path} is not an offline run")
        for piece in run["pieces"]:
            dataset = pieces.setdefault(piece["dataset"], {})
            if piece["piece_id"] in dataset:
                raise SystemExit(f"{piece['piece_id']} appears twice under {folder}")
            dataset[piece["piece_id"]] = piece
    if not pieces:
        raise SystemExit(f"No offline metrics.json under {folder}")
    return pieces


def best(tracked: np.ndarray, error: np.ndarray, select: str) -> int:
    """Pick the best method.

    Parameters
    ----------
    tracked : np.ndarray of bool, shape (pieces, methods)
        Whether each piece was tracked.
    error : np.ndarray of float, shape (pieces, methods)
        MeanAE; NaN where not tracked.
    select : str
        ``"tracking"`` (ties: lowest error) or ``"error"``.

    Returns
    -------
    int
        Column index of the method.
    """
    rate = tracked.mean(0)
    mean = np.array(
        [np.nanmean(c) if (~np.isnan(c)).any() else np.inf for c in error.T]
    )
    keys = (mean, -rate) if select == "tracking" else (mean,)  # last key sorts first
    return int(np.lexsort(keys)[0])


def compare(
    table: Table, offline: dict[str, dict[str, Piece]], select: str
) -> list[Row]:
    """Test the best audio method of each dataset against offline alignment.

    Parameters
    ----------
    table : dict
        Output of :func:`compare_methods.load`.
    offline : dict
        Output of :func:`load_offline`.
    select : str
        ``"tracking"`` or ``"error"``.

    Returns
    -------
    list of dict
        All error rows, then all tracking rows, with keys ``dataset``,
        ``method``, ``measure``, ``test``, ``n``, ``method_value``,
        ``offline_value``, ``median_difference``, ``p``, ``p_holm``,
        ``significant``, ``effect``, ``effect_name``.
    """
    errors, tracking = [], []
    for dataset in DATASETS:
        if ("audio", dataset) not in table:
            continue
        entries = table["audio", dataset]
        methods, tracked, error = matrices("audio", entries)
        i = best(tracked, error, select)
        records = entries[methods[i]]
        pieces = sorted(records)
        reference = offline.get(dataset, {})
        if sorted(reference) != pieces:
            raise SystemExit(
                f"Offline results for {dataset} do not cover the same pieces"
            )
        for piece in pieces:
            if reference[piece].get("data_sha256") != records[piece].get("data_sha256"):
                raise SystemExit(
                    f"{piece}: offline run was scored against different data"
                )

        ref_tracked = np.array([bool(reference[p]["tracked"]) for p in pieces])
        both = tracked[:, i] & ref_tracked
        a = error[both, i]
        b = np.array(
            [reference[p]["mean_b"] for p, keep in zip(pieces, both) if keep],
            dtype=float,
        )
        where = {"dataset": DATASETS[dataset], "method": METHODS["audio"][methods[i]]}
        errors.append(
            {
                **where,
                "measure": "error",
                "test": "Wilcoxon signed-rank",
                "n": int(both.sum()),
                "method_value": float(a.mean()),
                "offline_value": float(b.mean()),
                "median_difference": float(np.median(a - b)),
                "p": wilcoxon(a - b),
                "effect": rank_biserial(b - a),
                "effect_name": "rank-biserial",
            }
        )
        only_method, only_offline, p = mcnemar(tracked[:, i], ref_tracked)
        tracking.append(
            {
                **where,
                "measure": "tracking",
                "test": "exact McNemar",
                "n": len(pieces),
                "method_value": float(tracked[:, i].mean()),
                "offline_value": float(ref_tracked.mean()),
                "median_difference": "",
                "p": p,
                "effect": float(tracked[:, i].mean() - ref_tracked.mean()),
                "effect_name": "tracking rate difference",
            }
        )

    return adjust(errors) + adjust(tracking)


def main() -> None:
    """Command-line entry point.

    Writes ``offline_<select>.csv`` to ``--output``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--offline", required=True, type=Path)
    parser.add_argument("--select", choices=("tracking", "error"), default="tracking")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args()

    rows = compare(load(args.folders), load_offline(args.offline), args.select)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / f"offline_{args.select}.csv", rows)
    print("Positive effect: the online method is better than offline alignment.")
    print(
        f"{'dataset':14} {'method':15} {'measure':9} {'n':>4} {'method':>7} {'offline':>7} "
        f"{'effect':>7} {'p (Holm)':>9}"
    )
    for r in rows:
        print(
            f"{r['dataset']:14} {r['method']:15} {r['measure']:9} {r['n']:4} "
            f"{r['method_value']:7.3f} {r['offline_value']:7.3f} {r['effect']:7.2f} "
            f"{r['p_holm']:9.2g}"
        )


if __name__ == "__main__":
    main()
