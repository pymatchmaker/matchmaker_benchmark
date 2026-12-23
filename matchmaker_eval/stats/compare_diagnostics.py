"""The tests of compare_methods.py on the controlled perturbations.

    python matchmaker_eval/stats/compare_diagnostics.py FOLDER [LATER_FOLDER ...]

Folders are unpacked ``benchmark-results-diagnosis`` artifacts; later ones win.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_methods import METHODS, analyse, write


def load(folders: list[Path]) -> dict:
    """Read the perturbation results of the known methods.

    Parameters
    ----------
    folders : list of Path
        Unpacked diagnosis artifacts; later ones win.

    Returns
    -------
    dict
        ``{input_type: {entry: {case_id: case}}}``.
    """
    table: dict = {input_type: {} for input_type in METHODS}
    for folder in folders:
        files = sorted(Path(folder).glob("raw/diagnosis-perturbations-*/metrics.json"))
        if not files:
            raise SystemExit(f"No perturbation results under {folder}")
        for path in files:
            for case in json.loads(path.read_text())["pieces"]:
                entry = f"{case['method']}-{case['input_type']}"
                if (
                    entry in METHODS[case["input_type"]]
                ):  # the methods in the manuscript
                    table[case["input_type"]].setdefault(entry, {})[
                        case["case_id"]
                    ] = case
    return table


def main() -> None:
    """Command-line entry point.

    Writes ``diagnostics_omnibus.csv`` and ``diagnostics_pairwise.csv``
    to ``--output``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args()

    omnibus, pairs = [], []
    for input_type, entries in load(args.folders).items():
        o, p = analyse(input_type, "perturbations", entries)
        omnibus += o
        pairs += p

    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "diagnostics_omnibus.csv", omnibus)
    write(args.output / "diagnostics_pairwise.csv", pairs)

    for row in omnibus:
        family = [
            r
            for r in pairs
            if (r["input"], r["measure"]) == (row["input"], row["measure"])
        ]
        print(
            f"\n{row['input']} {row['measure']}: {row['test']} = {row['statistic']:.1f}, "
            f"p = {row['p']:.2g}, effect {row['effect']:.2f}, conditions {row['n_pieces']}"
        )
        if not family:
            print("  pairs not tested")
            continue
        print(
            f"  {sum(r['significant'] for r in family)} of {len(family)} pairs significant:"
        )
        for r in family:
            if r["significant"]:
                # first name is the better method
                a, b = (
                    (r["method_a"], r["method_b"])
                    if r["effect"] > 0
                    else (r["method_b"], r["method_a"])
                )
                print(f"    {a} > {b}  (n={r['n']}, p={r['p_holm']:.2g})")


if __name__ == "__main__":
    main()
