"""Split multi-dataset fold runs into per-dataset submission directories.

Each published record lives under ``results/submissions/<entry>-<dataset>/``
with its own per-dataset ``metrics.json`` and ``evaluation_key``.
"""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for path in (REPO_ROOT, REPO_ROOT / "matchmaker_eval"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from matchmaker_eval.folds import RESULTS_DIR
from matchmaker_eval.provenance import (
    SHARED_COMPONENTS,
    dataset_fold_sha256,
    evaluation_record,
)

PIECE_PATH_PREFIXES = ("wp", "gt")


def dataset_entry_id(submission: str, dataset: str) -> str:
    return f"{submission}-{dataset}"


def build_dataset_metrics(metrics: dict, dataset: str, pieces: list) -> dict:
    """Slice one dataset out of a multi-dataset fold metrics record."""
    fold = metrics.get("fold", "")
    ds_block = (metrics.get("datasets") or {}).get(dataset) or {}
    ds_fold_sha = dataset_fold_sha256(fold, dataset) or metrics.get("fold_sha256", "")
    old_components = (metrics.get("evaluation") or {}).get("components") or {}
    if old_components:
        code = {name: old_components.get(name) for name in SHARED_COMPONENTS}
        code["fold_sha256"] = ds_fold_sha
        evaluation = evaluation_record(code, pieces)
    else:
        evaluation = metrics.get("evaluation")

    piece_ids = {p.get("piece_id") for p in pieces}
    failures = [f for f in metrics.get("failures", []) if f.get("piece_id") in piece_ids]
    n_pieces = ds_block.get("n_pieces", len(pieces))
    n_tracked = ds_block.get("n_tracked", sum(1 for p in pieces if p.get("tracked")))
    n_failed = ds_block.get("n_failed", len(failures))
    return {
        **metrics,
        "dataset": dataset,
        "fold_sha256": ds_fold_sha,
        "evaluation": evaluation,
        "n_pieces": n_pieces,
        "fold_size": n_pieces if not metrics.get("partial") else metrics.get("fold_size", n_pieces),
        "n_tracked": n_tracked,
        "n_failed": n_failed,
        "n_estimated_bpm": sum(1 for p in pieces if p.get("used_estimated_bpm")),
        "failures": failures,
        "summary_all": ds_block.get("summary_all", {}),
        "summary_tracked": ds_block.get("summary_tracked", {}),
        "datasets": {dataset: ds_block} if ds_block else {},
        "pieces": pieces,
    }


def copy_piece_files(source_dir: Path, target_dir: Path, pieces: list) -> None:
    for piece in pieces:
        index = piece["index"]
        for prefix in PIECE_PATH_PREFIXES:
            src = source_dir / f"{prefix}_{index}.tsv"
            if src.exists():
                shutil.copy2(src, target_dir / src.name)
        meter = source_dir / f"meter_{index}.json"
        if meter.exists():
            shutil.copy2(meter, target_dir / meter.name)


def split_run_by_dataset(run_dir: Path, dest_submissions: Path) -> list:
    """Write one ``<submission>-<dataset>`` directory per dataset in ``run_dir``."""
    metrics = json.loads((run_dir / "metrics.json").read_text())
    submission = metrics["submission"]
    existing_dataset = metrics.get("dataset")
    if existing_dataset:
        entry_id = dataset_entry_id(submission, existing_dataset)
        target = dest_submissions / entry_id
        if target.resolve() != run_dir.resolve():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(run_dir, target)
        return [entry_id]

    by_dataset = defaultdict(list)
    for piece in metrics.get("pieces", []):
        if piece.get("dataset"):
            by_dataset[piece["dataset"]].append(piece)

    written = []
    for dataset, pieces in sorted(by_dataset.items()):
        entry_id = dataset_entry_id(submission, dataset)
        target = dest_submissions / entry_id
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        sliced = build_dataset_metrics(metrics, dataset, pieces)
        (target / "metrics.json").write_text(json.dumps(sliced, indent=2, default=float) + "\n")
        copy_piece_files(run_dir, target, pieces)
        written.append(entry_id)
    return written


def stage_by_dataset(source_root: Path, results_dir: Path) -> list:
    """Stage every run in ``source_root`` into ``results_dir/submissions/<entry>-<dataset>/``."""
    dest_submissions = Path(results_dir) / "submissions"
    dest_submissions.mkdir(parents=True, exist_ok=True)
    staged = []
    for metrics_path in sorted(Path(source_root).glob("*/metrics.json")):
        staged.extend(split_run_by_dataset(metrics_path.parent, dest_submissions))
    return staged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    stage_cmd = sub.add_parser("stage", help="split and stage runs into results/submissions/")
    stage_cmd.add_argument("source", type=Path, help="directory holding <entry>/metrics.json runs")
    stage_cmd.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    staged = stage_by_dataset(args.source, args.results_dir)
    print(f"staged {len(staged)} per-dataset entry(ies) into {args.results_dir / 'submissions'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
