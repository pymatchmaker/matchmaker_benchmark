"""Significance tests between score followers, per dataset and input type.

    python matchmaker_eval/stats/compare_methods.py                # download the latest release
    python matchmaker_eval/stats/compare_methods.py FOLDER [...]   # use results on disk

Tracking: Cochran's Q, then exact McNemar. Error (MeanAE per piece): Friedman on
the pieces all methods tracked, then Wilcoxon signed-rank. Holm-corrected.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import urllib.request
import zipfile
from http.client import HTTPResponse
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ALPHA = 0.05

#: Entry name -> label in the manuscript.
METHODS = {
    "audio": {
        "dixon-audio": "OLTWDixon",
        "arzt-audio": "OLTWArzt",
        "arzt_tempo-audio": "OLTWArzt-Tempo",
        "outerhmm-audio": "OPHMM",
        "skf-audio": "SKF",
        "pfkorz-audio": "PF*",
        "amt-pthmm-audio": "AMT+symbolic",
    },
    "midi": {
        "dannenberg-midi": "Dannenberg",
        "hmm-midi": "HMM",
        "pthmm-midi": "PTHMM",
        "outerhmm-midi": "OPHMM",
        "dixon-midi": "OLTWDixon",
        "arzt-midi": "OLTWArzt",
        "SLT_OLTW-midi": "SLT_OLTW",
        "OTM-midi": "OTM",
        "pfkorz-midi": "PF*",
    },
}

DATASETS = {
    "asap": "(n)ASAP",
    "batik": "Batik",
    "vienna": "Vienna4x22",
    "chorale": "ChoraleBricks",
    "kraisler": "KRAISLER",
    "winterreise": "SWD",
    "urmp": "URMP",
}


REPOSITORY = "pymatchmaker/matchmaker_benchmark"
API = f"https://api.github.com/repos/{REPOSITORY}"
SNAPSHOT = "benchmark-snapshot.zip"
BEYOND = "benchmark-results-beyond_piano"
DOWNLOADS = Path(__file__).resolve().parent / "data" / "download"

#: One piece of a ``metrics.json``.
Piece = dict[str, Any]
#: entry -> piece_id -> piece
Entries = dict[str, dict[str, Piece]]
#: (input type, dataset) -> entries
Table = dict[tuple[str, str], Entries]
#: One line of an output CSV.
Row = dict[str, Any]


def request(url: str, token: str | None = None) -> HTTPResponse:
    """Open a URL.

    Parameters
    ----------
    url : str
        Address to open.
    token : str, optional
        GitHub token.

    Returns
    -------
    http.client.HTTPResponse
        Open response.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "matchmaker-stats"})
    if token:  # not forwarded when GitHub redirects to its file storage
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req, timeout=120)


def get_json(url: str, token: str | None = None) -> Any:
    """Fetch and decode a JSON document.

    Parameters
    ----------
    url : str
        Address of the document.
    token : str, optional
        GitHub token.

    Returns
    -------
    Any
        Decoded JSON.
    """
    with request(url, token) as response:
        return json.load(response)


def newest_release(releases: list[dict]) -> dict:
    """Find the newest release with a results snapshot.

    Parameters
    ----------
    releases : list of dict
        Releases as returned by the GitHub API.

    Returns
    -------
    dict
        The newest published ``vX.Y.Z`` release.
    """
    usable = [
        r
        for r in releases
        if re.fullmatch(r"v\d+\.\d+\.\d+", r["tag_name"])
        and not r["draft"]
        and not r["prerelease"]
        and any(a["name"] == SNAPSHOT for a in r["assets"])
    ]
    if not usable:
        raise SystemExit(f"No results release found in {REPOSITORY}")
    return max(usable, key=lambda r: r["published_at"])


def beyond_asset(release: dict) -> dict | None:
    """Find the beyond-piano zip of a release.

    Parameters
    ----------
    release : dict
        One release from the GitHub API.

    Returns
    -------
    dict or None
        Its newest matching asset.
    """
    found = [a for a in release["assets"] if a["name"].endswith(f"{BEYOND}.zip")]
    return max(found, key=lambda a: a["updated_at"], default=None)


def unpack(url: str, folder: Path, token: str | None = None) -> Path:
    """Download a zip once and extract its metrics files.

    Parameters
    ----------
    url : str
        Address of the zip.
    folder : Path
        Destination; reused if it exists.
    token : str, optional
        GitHub token.

    Returns
    -------
    Path
        ``folder``.
    """
    if folder.exists():
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    archive = folder.with_suffix(".zip")
    print(f"Downloading {folder.name} ...")
    with request(url, token) as response, archive.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    partial = folder.with_suffix(".partial")
    shutil.rmtree(partial, ignore_errors=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(
            partial, [n for n in bundle.namelist() if n.endswith("metrics.json")]
        )
    partial.rename(folder)
    archive.unlink()
    return folder


def download(piano_only: bool = False) -> list[Path]:
    """Fetch the latest results.

    Parameters
    ----------
    piano_only : bool, optional
        Skip the beyond-piano results.

    Returns
    -------
    list of Path
        Folders to analyse.
    """
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    release = newest_release(get_json(f"{API}/releases?per_page=100", token))
    tag = release["tag_name"]
    print(f"Latest release: {tag}")
    # Folders are named by asset id: a release's files can be replaced under the same tag.
    snapshot = next(a for a in release["assets"] if a["name"] == SNAPSHOT)
    folders = [
        unpack(
            snapshot["browser_download_url"],
            DOWNLOADS / tag / f"snapshot-{snapshot['id']}",
        )
    ]

    if piano_only:
        return folders

    asset = beyond_asset(release)
    if asset:
        folders.append(
            unpack(
                asset["browser_download_url"],
                DOWNLOADS / tag / f"beyond_piano-{asset['id']}",
            )
        )
        return folders

    runs = get_json(f"{API}/actions/artifacts?name={BEYOND}&per_page=100", token)[
        "artifacts"
    ]
    runs = [
        a
        for a in runs
        if not a["expired"] and a["workflow_run"]["head_branch"] == "main"
    ]
    artifact = max(runs, key=lambda a: a["created_at"], default=None)
    folder = (
        DOWNLOADS / "artifacts" / f"beyond_piano-{artifact['id']}" if artifact else None
    )
    cached = sorted(
        (DOWNLOADS / "artifacts").glob("beyond_piano-*[0-9]"),
        key=lambda p: p.stat().st_mtime,
    )
    if folder and (folder.exists() or token):
        folders.append(unpack(artifact["archive_download_url"], folder, token))
    elif cached:
        print(
            f"Warning: using the beyond-piano results already downloaded in {cached[-1]}"
        )
        folders.append(cached[-1])
    else:
        reason = (
            "set GITHUB_TOKEN to download the CI artifact"
            if artifact
            else "its CI artifact has expired"
        )
        # Stop rather than overwrite a full set of results with a piano-only one.
        raise SystemExit(
            f"No beyond-piano results: {tag} does not include them, and {reason}. "
            "Pass --piano-only to go on without them, or give the result folders."
        )
    return folders


def load(folders: list[Path]) -> Table:
    """Read the results of the known methods.

    Parameters
    ----------
    folders : list of Path
        Folders searched for ``<entry>/metrics.json``.

    Returns
    -------
    dict
        ``{(input_type, dataset): {entry: {piece_id: piece}}}``.
    """
    table = {}
    seen = set()
    for folder in folders:
        files = sorted(Path(folder).rglob("metrics.json"))
        if not files:
            raise SystemExit(f"No metrics.json under {folder}")
        for path in files:
            entry = path.parent.name
            input_type = next((t for t, m in METHODS.items() if entry in m), None)
            if input_type is None:
                continue
            run = json.loads(path.read_text())
            if run.get("partial"):
                raise SystemExit(f"{path} is a partial run")
            if (entry, run["fold"]) in seen:
                raise SystemExit(f"{entry} ({run['fold']}) was given twice")
            seen.add((entry, run["fold"]))
            for piece in run["pieces"]:
                key = (input_type, piece["dataset"])
                table.setdefault(key, {}).setdefault(entry, {})[
                    piece["piece_id"]
                ] = piece
    return table


def matrices(
    input_type: str, entries: Entries
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Arrange one dataset as pieces x methods.

    Parameters
    ----------
    input_type : str
        ``"audio"`` or ``"midi"``.
    entries : dict
        ``{entry: {piece_id: piece}}`` for one dataset.

    Returns
    -------
    methods : list of str
        Entry names, one per column.
    tracked : np.ndarray of bool, shape (pieces, methods)
        Whether each piece was tracked.
    error : np.ndarray of float, shape (pieces, methods)
        MeanAE in beats; NaN where not tracked.
    """
    methods = [m for m in METHODS[input_type] if m in entries]
    pieces = sorted(entries[methods[0]])
    for method in methods:
        if sorted(entries[method]) != pieces:
            raise SystemExit(f"{method} was not run on the same pieces as {methods[0]}")
    for piece in pieces:
        if len({entries[m][piece].get("data_sha256") for m in methods}) != 1:
            raise SystemExit(
                f"{piece} was scored against different data between methods"
            )
    tracked = np.array(
        [[bool(entries[m][p]["tracked"]) for m in methods] for p in pieces]
    )
    error = np.array(
        [
            [
                entries[m][p]["mean_b"] if entries[m][p]["tracked"] else np.nan
                for m in methods
            ]
            for p in pieces
        ],
        dtype=float,
    )
    return methods, tracked, error


def cochran_q(x: np.ndarray) -> tuple[float, int, float]:
    """Cochran's Q test.

    Parameters
    ----------
    x : np.ndarray, shape (pieces, methods)
        0/1 or bool outcomes.

    Returns
    -------
    q : float
        Test statistic.
    df : int
        Degrees of freedom.
    p : float
        p-value.
    """
    x = x.astype(float)
    k = x.shape[1]
    columns, rows, total = x.sum(0), x.sum(1), x.sum()
    denominator = k * total - (rows**2).sum()
    if denominator == 0:  # every piece has the same outcome for all methods
        return 0.0, k - 1, 1.0
    q = (k - 1) * (k * (columns**2).sum() - total**2) / denominator
    return float(q), k - 1, float(stats.chi2.sf(q, k - 1))


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar test.

    Parameters
    ----------
    a : np.ndarray of bool, shape (pieces,)
        Outcomes of method a.
    b : np.ndarray of bool, shape (pieces,)
        Outcomes of method b, same pieces.

    Returns
    -------
    only_a : int
        Pieces only a tracked.
    only_b : int
        Pieces only b tracked.
    p : float
        Two-sided p-value.
    """
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else stats.binomtest(only_a, n, 0.5).pvalue
    return only_a, only_b, float(p)


def wilcoxon(difference: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test (Pratt zeros).

    Parameters
    ----------
    difference : np.ndarray, shape (pieces,)
        Paired differences.

    Returns
    -------
    float
        p-value; 1 if all differences are zero.
    """
    if not np.any(difference):
        return 1.0
    # Set explicitly: SciPy's default choice differs between versions.
    size = np.abs(difference)
    untied = np.all(size > 0) and len(np.unique(size)) == len(size)
    method = "exact" if untied and len(size) <= 50 else "approx"
    test = stats.wilcoxon(difference, zero_method="pratt", method=method)
    return float(test.pvalue)


def rank_biserial(difference: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation (Pratt zeros).

    Parameters
    ----------
    difference : np.ndarray, shape (pieces,)
        Paired differences.

    Returns
    -------
    float
        In [-1, 1]; positive if differences are mostly positive.
    """
    ranks = stats.rankdata(np.abs(difference))
    positive, negative = ranks[difference > 0].sum(), ranks[difference < 0].sum()
    total = positive + negative
    return float((positive - negative) / total) if total else 0.0


def holm(p_values: list[float]) -> np.ndarray:
    """Holm correction.

    Parameters
    ----------
    p_values : list of float
        Raw p-values of one family.

    Returns
    -------
    np.ndarray
        Adjusted p-values, in the input order.
    """
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(scaled, 1.0)
    return adjusted


def analyse(
    input_type: str, dataset: str, entries: Entries
) -> tuple[list[Row], list[Row]]:
    """Run all tests on one dataset.

    Parameters
    ----------
    input_type : str
        ``"audio"`` or ``"midi"``.
    dataset : str
        Dataset key, e.g. ``"asap"``.
    entries : dict
        ``{entry: {piece_id: piece}}`` for one dataset.

    Returns
    -------
    omnibus : list of dict
        Tracking and error rows with keys ``input``, ``dataset``,
        ``measure``, ``test``, ``n_methods``, ``n_pieces``, ``statistic``,
        ``df``, ``p``, ``effect``, ``effect_name``.
    pairwise : list of dict
        Keys ``input``, ``dataset``, ``measure``, ``test``, ``method_a``,
        ``method_b``, ``n``, ``a``, ``b``, ``a_better``, ``b_better``, ``p``,
        ``p_holm``, ``significant``, ``effect``, ``effect_name``.
        Positive ``effect``: a is better.
    """
    methods, tracked, error = matrices(input_type, entries)
    names = [METHODS[input_type][m] for m in methods]
    where = {"input": input_type, "dataset": DATASETS.get(dataset, dataset)}
    omnibus, pairs = [], []

    q, df, p_tracking = cochran_q(tracked)
    omnibus.append(
        {
            **where,
            "measure": "tracking",
            "test": "Cochran Q",
            "n_methods": len(methods),
            "n_pieces": len(tracked),
            "statistic": q,
            "df": df,
            "p": p_tracking,
            "effect": q / (len(tracked) * df),
            "effect_name": "eta2_Q",
        }
    )

    common = error[tracked.all(axis=1)]
    chi2, p_error = 0.0, 1.0
    # With fewer than two pieces, or all errors tied within every piece, there is nothing to rank.
    if len(common) > 1 and np.any(common != common[:, :1]):
        chi2, p_error = stats.friedmanchisquare(*common.T)
    w = float(chi2) / (len(common) * (len(methods) - 1)) if len(common) else 0.0
    omnibus.append(
        {
            **where,
            "measure": "error",
            "test": "Friedman",
            "n_methods": len(methods),
            "n_pieces": len(common),
            "statistic": float(chi2),
            "df": len(methods) - 1,
            "p": float(p_error),
            "effect": w,
            "effect_name": "kendall_W",
        }
    )

    if p_tracking < ALPHA:
        family = []
        for i, j in combinations(range(len(methods)), 2):
            only_a, only_b, p = mcnemar(tracked[:, i], tracked[:, j])
            family.append(
                {
                    **where,
                    "measure": "tracking",
                    "test": "exact McNemar",
                    "method_a": names[i],
                    "method_b": names[j],
                    "n": len(tracked),
                    "a": float(tracked[:, i].mean()),
                    "b": float(tracked[:, j].mean()),
                    "a_better": only_a,
                    "b_better": only_b,
                    "p": p,
                    "effect": float(tracked[:, i].mean() - tracked[:, j].mean()),
                    "effect_name": "tracking rate difference",
                }
            )
        pairs += adjust(family)

    if p_error < ALPHA:
        family = []
        for i, j in combinations(range(len(methods)), 2):
            both = tracked[:, i] & tracked[:, j]
            if not both.any():
                continue
            a, b = error[both, i], error[both, j]
            family.append(
                {
                    **where,
                    "measure": "error",
                    "test": "Wilcoxon signed-rank",
                    "method_a": names[i],
                    "method_b": names[j],
                    "n": int(both.sum()),
                    "a": float(a.mean()),
                    "b": float(b.mean()),
                    "a_better": int((a < b).sum()),
                    "b_better": int((b < a).sum()),
                    "p": wilcoxon(a - b),
                    "effect": rank_biserial(b - a),
                    "effect_name": "rank-biserial",
                }
            )
        pairs += adjust(family)

    return omnibus, pairs


def adjust(family: list[Row]) -> list[Row]:
    """Holm-correct one family of tests.

    Parameters
    ----------
    family : list of dict
        Rows with a ``p`` key; modified in place.

    Returns
    -------
    list of dict
        The same rows with ``p_holm`` and ``significant``.
    """
    for row, p in zip(family, holm([r["p"] for r in family])):
        row["p_holm"] = float(p)
        row["significant"] = bool(p < ALPHA)
    return family


def write(path: Path, rows: list[Row]) -> None:
    """Write rows as CSV.

    Parameters
    ----------
    path : Path
        Output file.
    rows : list of dict
        Rows with identical keys; nothing is written if empty.
    """
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Command-line entry point.

    Writes ``omnibus.csv`` and ``pairwise.csv`` to ``--output``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "folders",
        nargs="*",
        type=Path,
        help="result folders; omit to download the latest release",
    )
    parser.add_argument(
        "--piano-only",
        action="store_true",
        help="when downloading, skip the beyond-piano results",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args()

    table = load(args.folders or download(args.piano_only))
    args.output.mkdir(parents=True, exist_ok=True)
    omnibus, pairs = [], []
    order = list(DATASETS)
    for input_type, dataset in sorted(table, key=lambda k: (k[0], order.index(k[1]))):
        entries = table[input_type, dataset]
        missing = [
            label for m, label in METHODS[input_type].items() if m not in entries
        ]
        if missing:
            print(
                f"Note: {input_type} {DATASETS[dataset]} has no results for {', '.join(missing)}"
            )
        o, p = analyse(input_type, dataset, entries)
        omnibus += o
        pairs += p

    write(args.output / "omnibus.csv", omnibus)
    write(args.output / "pairwise.csv", pairs)

    print(
        f"\n{'input':6} {'dataset':14} {'measure':9} {'stat':>8} {'df':>3} {'p':>9} {'effect':>7}  significant pairs"
    )
    for row in omnibus:
        family = [
            r
            for r in pairs
            if (r["input"], r["dataset"], r["measure"])
            == (row["input"], row["dataset"], row["measure"])
        ]
        count = (
            f"{sum(r['significant'] for r in family)}/{len(family)}"
            if family
            else "not run"
        )
        print(
            f"{row['input']:6} {row['dataset']:14} {row['measure']:9} {row['statistic']:8.1f} "
            f"{row['df']:3} {row['p']:9.2g} {row['effect']:7.2f}  {count}"
        )
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
