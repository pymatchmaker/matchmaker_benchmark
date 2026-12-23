"""Build the paper's tables (LaTeX) and a summary (Markdown) from result folders.

    python matchmaker_eval/stats/make_tables.py FOLDER [...] [--offline DIR] [--diagnostics DIR ...]

MeanAE, MedAE, sigma and alignment rates pool onsets. That needs the ``wp_*.tsv``
and ``gt_*.tsv`` files of a run (and matchmaker installed). Without them, the
all-tracked values come from ``metrics.json`` and the common-tracked ones are
left blank.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

import compare_diagnostics
from compare_methods import (
    ALPHA,
    DATASETS,
    METHODS,
    Row,
    Table,
    analyse,
    download,
    load,
    matrices,
)
from compare_offline import compare, load_offline

PIANO = ("asap", "batik", "vienna")
BEYOND = ("chorale", "kraisler", "winterreise", "urmp")

#: Given extra information: never bold, and left out of the common-tracked set.
TEMPO = "PF*"
#: Also never bold in the audio tables.
AMT = "AMT+symbolic"

PERTURBATION_ORDER = (
    "Dannenberg OLTWDixon OLTWArzt OLTWArzt-Tempo HMM PTHMM OPHMM SKF PF* OTM SLT_OLTW "
    "AMT+symbolic"
).split()

MACROS = {
    "Dannenberg": r"\mDannenberg{}",
    "HMM": r"\mHMM{}",
    "PTHMM": r"\mPTHMM{}",
    "OPHMM": r"\mOPHMM{}",
    "OLTWDixon": r"\mDixon{}",
    "OLTWArzt": r"\mArzt{}",
    "OLTWArzt-Tempo": r"\mArztTempo{}",
    "SLT_OLTW": r"\mSLT{}",
    "OTM": r"\mOTM{}",
    "SKF": r"\mSKF{}",
    "PF*": r"\mPF{}*",
    "AMT+symbolic": r"AMT+symbolic$^\ddagger$",
    "Offline": r"Offline$^\dagger$",
}


@dataclass
class Summary:
    """Pooled accuracy of one method over a set of pieces.

    Attributes
    ----------
    mean : float
        MeanAE in beats.
    std : float, optional
        Standard deviation of the absolute error.
    median : float, optional
        MedAE in beats.
    within : dict, optional
        Percentage of onsets within ``"0.1"``, ``"0.5"``, ``"1.0"`` beats.
    """

    mean: float
    std: float | None = None
    median: float | None = None
    within: dict[str, float] | None = None


# --------------------------------------------------------------------- inputs


def run_folders(folders: list[Path]) -> dict[tuple[str, str], Path]:
    """Locate the run folder of each entry and dataset.

    Parameters
    ----------
    folders : list of Path
        Folders searched for ``<entry>/metrics.json``.

    Returns
    -------
    dict
        ``{(entry, dataset): run folder}``.
    """
    found = {}
    for folder in folders:
        for path in sorted(Path(folder).rglob("metrics.json")):
            if "raw-shards" in path.parts:
                continue
            for dataset in json.loads(path.read_text())["datasets"]:
                found[path.parent.name, dataset] = path.parent
    return found


@cache
def read_run(folder: Path) -> dict:
    """Read a run's ``metrics.json``.

    Parameters
    ----------
    folder : Path
        Run folder.

    Returns
    -------
    dict
        Its contents.
    """
    return json.loads((folder / "metrics.json").read_text())


@cache
def events(folder: Path, index: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Read the onsets of one piece.

    Parameters
    ----------
    folder : Path
        Run folder.
    index : int
        Piece index, as in ``wp_<index>.tsv``.

    Returns
    -------
    expected : np.ndarray
        Ground-truth beats.
    predicted : np.ndarray
        Estimated beats at the same onsets.

    Returns None if either file is missing.
    """
    wp_file, gt_file = folder / f"wp_{index}.tsv", folder / f"gt_{index}.tsv"
    if not (wp_file.exists() and gt_file.exists()):
        return None
    from matchmaker.utils.eval import transfer_positions

    wp = np.loadtxt(wp_file, delimiter="\t", skiprows=1, ndmin=2)
    gt = np.loadtxt(gt_file, delimiter="\t", skiprows=1, ndmin=2)
    gt = gt[np.isfinite(gt[:, 0]) & np.isfinite(gt[:, 1])]
    predicted = transfer_positions(wp.T, gt[:, 0], 1, domain="score")
    valid = np.isfinite(predicted)
    return gt[valid, 1], predicted[valid]


def pooled(folder: Path, pieces: list[str]) -> Summary | None:
    """Pool the onsets of several pieces.

    Parameters
    ----------
    folder : Path
        Run folder.
    pieces : list of str
        Piece ids.

    Returns
    -------
    Summary or None
        None if ``pieces`` is empty or a file is missing.
    """
    index = {p["piece_id"]: p["index"] for p in read_run(folder)["pieces"]}
    data = [events(folder, index[p]) for p in pieces]
    if not data or any(d is None for d in data):
        return None
    expected, predicted = (np.concatenate(column) for column in zip(*data))
    error = np.abs(predicted - expected)
    within = {t: 100 * np.mean(error <= float(t)) for t in ("0.1", "0.5", "1.0")}
    return Summary(error.mean(), error.std(), np.median(error), within)


def to_summary(metrics: dict) -> Summary:
    """Convert a stored summary.

    Parameters
    ----------
    metrics : dict
        A ``summary_tracked`` block, rates as fractions.

    Returns
    -------
    Summary
        The same values, rates in percent.
    """
    keys = {"0.1": "accuracy_0.1b", "0.5": "accuracy_0.5b", "1.0": "accuracy_1b"}
    within = {t: 100 * metrics[k] for t, k in keys.items()}
    return Summary(metrics["mean_b"], metrics["std_b"], metrics["median_b"], within)


def all_tracked(folder: Path, dataset: str, tracked: list[str]) -> Summary | None:
    """Summarise a method over its tracked pieces.

    Parameters
    ----------
    folder : Path
        Run folder.
    dataset : str
        Dataset key, e.g. ``"asap"``.
    tracked : list of str
        Ids of the tracked pieces.

    Returns
    -------
    Summary or None
        Pooled from the paths if saved, else from ``metrics.json``.
    """
    if not tracked:
        return None
    from_paths = pooled(folder, tracked)
    if from_paths:
        return from_paths
    return to_summary(read_run(folder)["datasets"][dataset]["summary_tracked"])


# ----------------------------------------------------------------- formatting


def number(value: float | None, digits: int = 2) -> str:
    """Format a number.

    Parameters
    ----------
    value : float or None
        Number to format.
    digits : int, optional
        Decimals.

    Returns
    -------
    str
        ``"--"`` for None.
    """
    return "--" if value is None else f"{value:.{digits}f}"


def p_value(p: float, bold: bool = False) -> str:
    """Format a p-value for a table cell.

    Parameters
    ----------
    p : float
        p-value.
    bold : bool, optional
        Bold it if significant.

    Returns
    -------
    str
        LaTeX text.
    """
    text = "$<$.001" if p < 0.001 else "1" if p >= 0.9995 else f"{p:.3f}".lstrip("0")
    return rf"\textbf{{{text}}}" if bold and p < ALPHA else text


def overall_p(p: float) -> str:
    """Format the p-value shown under a dataset name.

    Parameters
    ----------
    p : float
        p-value.

    Returns
    -------
    str
        LaTeX text such as ``$p{<}.001$``.
    """
    return "$p{<}.001$" if p < 0.001 else "$p{=}" + f"{p:.3f}".lstrip("0") + "$"


def signed(value: float, digits: int) -> str:
    """Format a number with a LaTeX minus sign.

    Parameters
    ----------
    value : float
        Number to format.
    digits : int
        Decimals.

    Returns
    -------
    str
        LaTeX text.
    """
    return f"{value:.{digits}f}".replace("-", "$-$")


def best_of(cells: dict[str, str], highest: bool) -> set[str]:
    """Find the methods to print in bold.

    Parameters
    ----------
    cells : dict
        ``{method: printed value}``.
    highest : bool
        Whether higher is better.

    Returns
    -------
    set of str
        All methods tied for best, excluding PF* and AMT+symbolic.
    """
    values = {
        m: float(v) for m, v in cells.items() if m not in (TEMPO, AMT) and v != "--"
    }
    if not values:
        return set()
    target = max(values.values()) if highest else min(values.values())
    return {m for m, v in values.items() if v == target}


def mark(
    method: str, best: set[str], pairs: list[Row], measure: str
) -> tuple[bool, bool]:
    """Decide the shading and triangle of a cell.

    Parameters
    ----------
    method : str
        Method label of the cell.
    best : set of str
        Methods in bold.
    pairs : list of dict
        Pairwise rows from :func:`compare_methods.analyse`.
    measure : str
        ``"tracking"`` or ``"error"``.

    Returns
    -------
    shaded : bool
        Not significantly different from the bold method.
    wins : bool
        Significantly better than the bold method.
    """
    if not best:
        return False, False
    if method in best:
        return True, False
    for row in pairs:
        names = {row["method_a"], row["method_b"]}
        if row["measure"] == measure and method in names and names & best:
            if not row["significant"]:
                continue
            # A positive effect means method_a is the better one.
            wins = (row["effect"] > 0) == (row["method_a"] == method)
            return False, wins
    return True, False


# ---------------------------------------------------------------- main tables


def results_block(
    input_type: str,
    dataset: str,
    table: Table,
    runs: dict[tuple[str, str], Path],
    offline: tuple[dict, dict[tuple[str, str], Path]],
    markdown: list[str],
) -> list[str]:
    """Build one dataset's rows of a results table.

    Parameters
    ----------
    input_type : str
        ``"audio"`` or ``"midi"``.
    dataset : str
        Dataset key, e.g. ``"asap"``.
    table : dict
        Output of :func:`compare_methods.load`.
    runs : dict
        ``{(entry, dataset): run folder}``.
    offline : tuple
        Offline pieces and their run folders; empty dicts if not given.
    markdown : list of str
        Summary lines; appended to in place.

    Returns
    -------
    list of str
        LaTeX lines.
    """
    entries = table[input_type, dataset]
    methods, tracked, _ = matrices(input_type, entries)
    names = [METHODS[input_type][m] for m in methods]
    omnibus, pairs = analyse(input_type, dataset, entries)
    pieces = sorted(entries[methods[0]])

    direct = [i for i, n in enumerate(names) if n not in (TEMPO, AMT)]
    common = [p for p, row in zip(pieces, tracked) if row[direct].all()]

    rows = []  # name, TR, n tracked, common summary, all summary
    for i, (entry, name) in enumerate(zip(methods, names)):
        folder = runs[entry, dataset]
        own = [p for p, hit in zip(pieces, tracked[:, i]) if hit]
        rows.append(
            (
                name,
                100 * tracked[:, i].mean(),
                len(own),
                pooled(folder, common),
                all_tracked(folder, dataset, own),
            )
        )

    reference, reference_runs = offline
    if input_type == "audio" and dataset in reference:
        folder = next(f for (_, d), f in reference_runs.items() if d == dataset)
        own = [p for p in pieces if reference[dataset][p]["tracked"]]
        rows.append(
            (
                "Offline",
                100 * len(own) / len(pieces),
                len(own),
                pooled(folder, common),
                all_tracked(folder, dataset, own),
            )
        )

    # Columns of the printed table: (getter, digits, higher is better)
    midi = input_type == "midi"
    spread = [] if midi else [("median", 2, False)]
    rates = ["0.1", "0.5", "1.0"] if midi else ["0.5", "1.0"]
    fields = [("mean", 2, False), *spread, *[(r, 1, True) for r in rates]]

    def value(summary: Summary | None, field: str) -> float | None:
        """Get one column's value from a summary.

        Parameters
        ----------
        summary : Summary or None
            Source.
        field : str
            ``"mean"``, ``"median"`` or a tolerance such as ``"0.5"``.

        Returns
        -------
        float or None
            None if not available.
        """
        if summary is None:
            return None
        if field in ("mean", "median"):
            return getattr(summary, field)
        return (summary.within or {}).get(field)

    methods_only = [r for r in rows if r[0] != "Offline"]
    printed = {}
    for k in (3, 4):
        for field, digits, higher in fields:
            cells = {r[0]: number(value(r[k], field), digits) for r in methods_only}
            printed[k, field] = best_of(cells, higher)
    best_tr = best_of({r[0]: f"{r[1]:.1f}" for r in methods_only}, True)

    n = len(pieces)
    stats_p = {o["measure"]: o["p"] for o in omnibus}
    label = (
        rf"\makecell[l]{{\textbf{{{DATASETS[dataset]}}}\\($N{{=}}{n}$)\\[4pt]"
        rf"{{\tiny TR {overall_p(stats_p['tracking'])}}}\\"
        rf"{{\tiny AE {overall_p(stats_p['error'])}}}}}"
    )
    lines = [rf"\multirow{{{len(rows)}}}{{*}}{{{label}}}"]
    markdown += [
        f"\n## {input_type.upper()}: {DATASETS[dataset]} (N = {n})",
        f"\nTR {stats_p['tracking']:.3g}, error {stats_p['error']:.3g} (overall p-values).\n",
        "| Method | TR (%) | n common | MeanAE common | MeanAE all | MedAE all |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name, rate, count, common_summary, all_summary in rows:
        is_offline = name == "Offline"

        def cell(text: str, best: set[str], sigma: float | None = None) -> str:
            """Format a cell, bold if best.

            Parameters
            ----------
            text : str
                Printed value.
            best : set of str
                Methods in bold.
            sigma : float, optional
                Appended after a plus-minus sign.

            Returns
            -------
            str
                LaTeX text.
            """
            text = rf"\textbf{{{text}}}" if name in best else text
            return text if sigma is None else rf"{text}$\pm${sigma:.2f}"

        def shade(text: str, best: set[str], measure: str) -> str:
            """Add shading and triangle to a cell.

            Parameters
            ----------
            text : str
                Cell text.
            best : set of str
                Methods in bold.
            measure : str
                ``"tracking"`` or ``"error"``.

            Returns
            -------
            str
                LaTeX text.
            """
            if is_offline:
                return text
            shaded, wins = mark(name, best, pairs, measure)
            text += r"$^{\blacktriangle}$" if wins else ""
            return rf"\cellcolor{{statshade}} {text}" if shaded else text

        out = [
            MACROS[name],
            shade(f"{cell(f'{rate:.1f}', best_tr)} ({count}/{n})", best_tr, "tracking"),
            str(len(common)),
        ]
        for k, summary in ((3, common_summary), (4, all_summary)):
            for field, digits, _ in fields:
                sigma = (
                    summary.std if summary and field == "mean" and not midi else None
                )
                text = cell(
                    number(value(summary, field), digits), printed[k, field], sigma
                )
                if k == 3 and field == "mean" and summary:
                    text = shade(text, printed[k, field], "error")
                out.append(text)
        if is_offline:
            lines.append(r"\cmidrule(lr){2-12}")
        lines.append(" & " + " & ".join(out) + r" \\")
        markdown.append(
            f"| {name} | {rate:.1f} | {len(common)} | "
            f"{number(value(common_summary, 'mean'))} | "
            f"{number(value(all_summary, 'mean'))} | "
            f"{number(value(all_summary, 'median'))} |"
        )
    return lines


def results_table(input_type: str, blocks: list[list[str]], label: str) -> str:
    """Wrap dataset blocks in a results table.

    Parameters
    ----------
    input_type : str
        ``"audio"`` or ``"midi"``.
    blocks : list of list of str
        Outputs of :func:`results_block`.
    label : str
        LaTeX label.

    Returns
    -------
    str
        LaTeX source of the table.
    """
    midi = input_type == "midi"
    rates = ["0.1", "0.5", "1.0"] if midi else ["0.5", "1.0"]
    heads = [r"MeanAE$\downarrow$" if midi else r"MeanAE$\pm\sigma\downarrow$"]
    heads += [] if midi else [r"MedAE$\downarrow$"]
    heads += [rf"$\leq${r}b$\uparrow$" for r in rates]
    sub = " & ".join(heads)
    body = "\n\\midrule\n".join("\n".join(b) for b in blocks)
    return rf"""\begin{{table*}}[t]
\centering
\fontsize{{7.2}}{{9}}\selectfont
\setlength{{\tabcolsep}}{{{1 if midi else 2}pt}}
\renewcommand{{\arraystretch}}{{1.18}}
\begin{{tabular}}{{@{{}}ll*{{10}}{{c}}@{{}}}}
\toprule
\multirow{{3}}{{*}}{{\textbf{{Dataset}}}} & \multirow{{3}}{{*}}{{\textbf{{Method}}}} & \textbf{{Tracking Rate [\%]}} & \multicolumn{{9}}{{c}}{{\textbf{{Position accuracy}}}} \\
\cmidrule(lr){{4-12}}
& & & \multicolumn{{5}}{{c}}{{\textbf{{Common-tracked}}}} & \multicolumn{{4}}{{c}}{{\textbf{{All-tracked}}}} \\
\cmidrule(lr){{3-3}}
\cmidrule(lr){{4-8}}
\cmidrule(lr){{9-12}}
& & TR$\uparrow$ & $n$ & {sub} & {sub} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{{input_type.upper()} results (generated).}}
\label{{{label}}}
\end{{table*}}
"""


def sparc_table(table: Table, runs: dict[tuple[str, str], Path]) -> str:
    """Build the SPARC table.

    Parameters
    ----------
    table : dict
        Output of :func:`compare_methods.load`.
    runs : dict
        ``{(entry, dataset): run folder}``.

    Returns
    -------
    str
        LaTeX source of the table.
    """
    lines = []
    for input_type, title in (("audio", "Audio"), ("midi", "Symbolic")):
        datasets = [d for d in PIANO if (input_type, d) in table]
        if not datasets:
            continue
        entries = [
            e
            for e, n in METHODS[input_type].items()
            if n != AMT and all(e in table[input_type, d] for d in datasets)
        ]
        columns = []
        for d in datasets:
            cells = {
                METHODS[input_type][e]: number(
                    read_run(runs[e, d])["datasets"][d]["summary_tracked"].get(
                        "smoothness"
                    )
                )
                for e in entries
            }
            columns.append((cells, best_of(cells, True)))
        if lines:
            lines.append(r"\midrule")
        for i, e in enumerate(entries):
            name = METHODS[input_type][e]
            first = rf"\multirow{{{len(entries)}}}{{*}}{{{title}}}" if i == 0 else ""
            values = [
                rf"\textbf{{{c[name]}}}" if name in best else c[name]
                for c, best in columns
            ]
            lines.append(f"{first} & {MACROS[name]} & " + " & ".join(values) + r" \\")
    header = " & ".join(rf"\textbf{{{DATASETS[d]}}}" for d in PIANO)
    return tabular(
        "llccc",
        [rf"\textbf{{Input}} & \textbf{{Method}} & {header} \\", r"\midrule", *lines],
        r"SPARC ($\uparrow$), tracked performances.",
        "tab:sparc",
    )


def tabular(columns: str, lines: list[str], caption: str, label: str) -> str:
    """Build a plain booktabs table.

    Parameters
    ----------
    columns : str
        Column specification.
    lines : list of str
        Header and body lines.
    caption : str
        Caption.
    label : str
        LaTeX label.

    Returns
    -------
    str
        LaTeX source of the table.
    """
    body = "\n".join(lines)
    return rf"""\begin{{table}}[H]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{{columns}}}
\toprule
{body}
\bottomrule
\end{{tabular}}
\caption{{{caption}}}
\label{{{label}}}
\end{{table}}
"""


# ----------------------------------------------------------- statistics tables


def overall_table(omnibus: list[Row]) -> str:
    """Build the table of overall tests.

    Parameters
    ----------
    omnibus : list of dict
        Alternating tracking and error rows, one pair per dataset.

    Returns
    -------
    str
        LaTeX source of the table.
    """
    lines = [
        r" & & & \multicolumn{4}{c}{TR (Cochran's $Q$)} & \multicolumn{4}{c}{MeanAE (Friedman)} \\",
        r"\cmidrule(lr){4-7}\cmidrule(l){8-11}",
        r"Input & Dataset & $K$ & $n$ & $Q$ & $p$ & $\eta^2_Q$ & $n$ & $\chi^2$ & $p$ & $W$ \\",
        r"\midrule",
    ]
    for tr, ae in zip(omnibus[::2], omnibus[1::2]):
        cells = [
            "MIDI" if tr["input"] == "midi" else "Audio",
            tr["dataset"],
            str(tr["n_methods"]),
        ]
        for row in (tr, ae):
            cells += [
                str(row["n_pieces"]),
                f"{row['statistic']:.1f}",
                p_value(row["p"]),
                f"{row['effect']:.2f}",
            ]
        lines.append(" & ".join(cells) + r" \\")
    return tabular(
        "llcccccccccc",
        lines,
        "Overall tests. $K$: methods; $n$: performances entering the test.",
        "tab:supp_stats_overall",
    )


def pairwise_table(input_type: str, table: Table) -> str:
    """Build the long table of pairwise tests.

    Parameters
    ----------
    input_type : str
        ``"audio"`` or ``"midi"``.
    table : dict
        Output of :func:`compare_methods.load`.

    Returns
    -------
    str
        LaTeX source of the table.
    """
    head = r"""\toprule
 & & \multicolumn{5}{c}{TR (exact McNemar)} & \multicolumn{6}{c}{MeanAE (Wilcoxon signed-rank)} \\
\cmidrule(lr){3-7}\cmidrule(l){8-13}
Method A & Method B & A & B & A:B & $\Delta$ & $p$ & $n$ & A & B & A:B & $r_{rb}$ & $p$ \\"""
    lines = []
    for dataset, label in DATASETS.items():
        if (input_type, dataset) not in table:
            continue
        _, pairs = analyse(input_type, dataset, table[input_type, dataset])
        if not pairs:
            continue
        found = {(r["measure"], r["method_a"], r["method_b"]): r for r in pairs}
        names = list(dict.fromkeys((r["method_a"], r["method_b"]) for r in pairs))
        lines += [
            r"\midrule",
            rf"\multicolumn{{13}}{{l}}{{\textbf{{{label}}}}} \\*",
            r"\midrule",
        ]
        for a, b in names:
            cells = [MACROS[a].split("$")[0], MACROS[b].split("$")[0]]
            tr, ae = found.get(("tracking", a, b)), found.get(("error", a, b))
            cells += (
                ["--"] * 5
                if tr is None
                else [
                    f"{100 * tr['a']:.1f}",
                    f"{100 * tr['b']:.1f}",
                    f"{tr['a_better']}:{tr['b_better']}",
                    signed(100 * tr["effect"], 1),
                    p_value(tr["p_holm"], bold=True),
                ]
            )
            cells += (
                ["--"] * 6
                if ae is None
                else [
                    str(ae["n"]),
                    f"{ae['a']:.3f}",
                    f"{ae['b']:.3f}",
                    f"{ae['a_better']}:{ae['b_better']}",
                    signed(ae["effect"], 2),
                    p_value(ae["p_holm"], bold=True),
                ]
            )
            lines.append(" & ".join(cells) + r" \\")
    name = "audio" if input_type == "audio" else "MIDI"
    body = "\n".join(lines)
    return rf"""{{\scriptsize\setlength{{\tabcolsep}}{{3pt}}\renewcommand{{\arraystretch}}{{0.95}}
\begin{{longtable}}{{llccccccccccc}}
\caption{{Pairwise tests for {name} input. Bold $p$-values are below .05.}}\label{{tab:supp_stats_{input_type}}}\\
{head}
\endfirsthead
{head}
\endhead
\bottomrule
\endfoot
{body}
\end{{longtable}}
}}
"""


def offline_table(rows: list[Row], label: str, chosen: str) -> str:
    """Build one offline comparison table.

    Parameters
    ----------
    rows : list of dict
        Output of :func:`compare_offline.compare`.
    label : str
        LaTeX label.
    chosen : str
        Selection rule, for the caption.

    Returns
    -------
    str
        LaTeX source of the table.
    """
    half = len(rows) // 2
    lines = [
        r" & & \multicolumn{5}{c}{MeanAE (beats)} & \multicolumn{4}{c}{TR (\%)} \\",
        r"\cmidrule(lr){3-7}\cmidrule(l){8-11}",
        r"Dataset & Online method & $n$ & Online & Offline & $r_{rb}$ & $p$ & Online & Offline & $\Delta$ & $p$ \\",
        r"\midrule",
    ]
    for e, t in zip(rows[:half], rows[half:]):
        cells = [
            e["dataset"],
            MACROS[e["method"]].split("$")[0],
            str(e["n"]),
            f"{e['method_value']:.3f}",
            f"{e['offline_value']:.3f}",
            signed(e["effect"], 2),
            p_value(e["p_holm"], True),
            f"{100 * t['method_value']:.1f}",
            f"{100 * t['offline_value']:.1f}",
            signed(100 * t["effect"], 1),
            p_value(t["p_holm"], True),
        ]
        lines.append(" & ".join(cells) + r" \\")
    return tabular(
        "llccccccccc",
        lines,
        f"Offline alignment against the online audio method with the {chosen}.",
        label,
    )


# -------------------------------------------------------------- perturbations


def perturbation_table(folders: list[Path]) -> str:
    """Build the controlled-perturbation table.

    Parameters
    ----------
    folders : list of Path
        Unpacked diagnosis artifacts; later ones win.

    Returns
    -------
    str
        LaTeX source of the table.
    """
    data = compare_diagnostics.load(folders)
    columns = ["Deletions", "Insertions", "Oscillations", "Ramp", "Fumbles", "Detune"]
    counts: dict[str, int] = {}
    lines: list[str] = []
    for input_type, title in (("audio", "Audio"), ("midi", "MIDI")):
        if lines:
            lines.append(r"\midrule")
        first = title
        order = sorted(
            METHODS[input_type].items(), key=lambda m: PERTURBATION_ORDER.index(m[1])
        )
        for entry, name in order:
            if entry not in data[input_type]:
                continue
            cells = []
            for column in columns:
                cases = [
                    c
                    for c in data[input_type][entry].values()
                    if c["category"] == column
                ]
                if not cases:
                    cells.append("---")
                    continue
                counts[column] = max(counts.get(column, 0), len(cases))
                hits = [c["mean_b"] for c in cases if c["tracked"]]
                if column == "Fumbles":
                    symbol = r"$\checkmark$" if hits else r"$\times$"
                    cells.append(
                        f"{symbol}~{np.mean([c['mean_b'] for c in cases]):.2f}"
                    )
                    continue
                text = f"{np.mean(hits):.2f}" if hits else "--"
                if len(hits) < len(cases):
                    text += f" ({len(hits)}/{len(cases)})"
                cells.append(text)
            macro = MACROS[name].rstrip("*")
            lines.append(f"{first} & {macro} & " + " & ".join(cells) + r" \\")
            first = ""
    header = " & ".join(
        rf"\makecell{{\textbf{{{c}}}\\($n={counts.get(c, 0)}$)}}" for c in columns
    )
    return tabular(
        "llrrrrrr",
        [rf"\textbf{{Input}} & \textbf{{Method}} & {header} \\", r"\midrule", *lines],
        r"MeanAE in beats under controlled perturbations.",
        "tab:synthetic-results",
    )


# --------------------------------------------------------------------- output

PREAMBLE = r"""\documentclass{article}
\usepackage[margin=1.5cm]{geometry}
\usepackage{booktabs,multirow,makecell,longtable,pdflscape,float,amssymb}
\usepackage[table]{xcolor}
\definecolor{statshade}{gray}{0.83}
""" + "".join(
    rf"\newcommand{{{macro.split('{')[0]}}}{{\textsc{{{name.rstrip('*').replace('_', chr(92) + '_')}}}}}"
    + "\n"
    for name, macro in MACROS.items()
    if macro.startswith("\\m")
)


def write_preview(output: Path, names: list[str]) -> None:
    """Write ``preview.tex`` and compile it if ``latexmk`` exists.

    Parameters
    ----------
    output : Path
        Folder holding the table files.
    names : list of str
        Table file names without ``.tex``.
    """
    body = "\n\\clearpage\n".join(rf"\input{{{n}}}" for n in names)
    (output / "preview.tex").write_text(
        PREAMBLE
        + "\\begin{document}\n\\begin{landscape}\n"
        + body
        + "\n\\end{landscape}\n\\end{document}\n"
    )
    if shutil.which("latexmk"):
        done = subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-outdir=build",
                "preview.tex",
            ],
            cwd=output,
            capture_output=True,
            text=True,
        )
        where = output / "build"
        print(
            f"PDF: {where / 'preview.pdf'}"
            if done.returncode == 0
            else f"LaTeX failed, see {where / 'preview.log'}"
        )


def main() -> None:
    """Command-line entry point.

    Writes one ``.tex`` per table, ``summary.md`` and ``preview.tex``
    to ``--output``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="*", type=Path, help="omit to download")
    parser.add_argument("--offline", type=Path, help="offline alignment results")
    parser.add_argument("--diagnostics", nargs="+", type=Path, default=[])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "tables",
    )
    args = parser.parse_args()

    folders = args.folders or download()
    table, runs = load(folders), run_folders(folders)
    offline: tuple[dict, dict] = ({}, {})
    if args.offline:
        offline = (load_offline(args.offline), run_folders([args.offline]))

    markdown = ["# Results summary (generated by make_tables.py)"]
    tables: dict[str, str] = {}
    for name, input_type, datasets, label in (
        ("audio_piano", "audio", PIANO, "tab:audio_results"),
        ("audio_beyond", "audio", BEYOND, "tab:audio-results-multi-inst"),
        ("midi_piano", "midi", PIANO, "tab:midi-results"),
    ):
        blocks = [
            results_block(input_type, d, table, runs, offline, markdown)
            for d in datasets
            if (input_type, d) in table
        ]
        if blocks:
            tables[name] = results_table(input_type, blocks, label)

    tables["sparc"] = sparc_table(table, runs)
    order = list(DATASETS)
    keys = sorted(table, key=lambda k: (k[0], order.index(k[1])))
    tables["stats_overall"] = overall_table(
        [row for k in keys for row in analyse(k[0], k[1], table[k])[0]]
    )
    for input_type in ("audio", "midi"):
        if any(k[0] == input_type for k in table):
            tables[f"stats_pairwise_{input_type}"] = pairwise_table(input_type, table)
    if args.offline:
        for select, label, chosen in (
            ("tracking", "tab:supp_stats_offline_tr", "highest TR"),
            ("error", "tab:supp_stats_offline_error", "lowest mean error"),
        ):
            rows = compare(table, offline[0], select)
            tables[f"offline_{select}"] = offline_table(rows, label, chosen)
    if args.diagnostics:
        tables["perturbations"] = perturbation_table(args.diagnostics)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        (args.output / f"{name}.tex").write_text(text)
    (args.output / "summary.md").write_text("\n".join(markdown) + "\n")
    print(f"Written to {args.output}")
    if any("| -- |" in line for line in markdown):
        print("Note: cells shown as -- need the wp_/gt_ files of the runs.")
    write_preview(args.output, list(tables))


if __name__ == "__main__":
    main()
