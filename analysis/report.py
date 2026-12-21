"""Build the VOiCES report from saved evaluations, without running a model."""

import json
from pathlib import Path

from analysis.report_data import (
    MODES,
    RUNS,
    WINDOWED,
    checkpoint,
    classify,
    windows,
    write_csv,
)
from analysis.report_figures import figures
from model.storage import DATA

SUMMARY = "voices-summary.json"


def markdown(
    out: Path, audit: dict, scores: dict, runs: list[dict], results: list[dict]
) -> None:
    """Make compact tables for the report. Keep interpretation separate."""

    test = audit["test"]

    lines = [
        "# VOiCES evaluation",
        "",
        f"{test['pairs']:,} pairs from {test['sources']} test utterances "
        f"and {test['speakers']} speakers. Each pair has one physical "
        "recording and one digitally convolved recording.",
        "",
        "| Split | Speakers | Sources | Pairs |",
        "| --- | ---: | ---: | ---: |",
    ]

    for split in ("train", "validation", "test"):
        group = audit[split]
        lines.append(
            f"| {split} | {group['speakers']} | {group['sources']} "
            f"| {group['pairs']:,} |"
        )

    lines += [
        "",
        "## First four seconds",
        "",
        "Validation and test means weight the three conditions equally.",
        "",
        "| Checkpoint | Epoch | Validation | Standard | Short | "
        "Leading silence | Mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in runs:
        name = row["checkpoint"]
        validation = row["validation_balanced_accuracy_pct"]
        val = "—" if validation is None else f"{validation:.2f}%"
        cells = " | ".join(f"{n:.2f}%" for n in scores[name])
        lines.append(
            f"| `{name}` | {row['best_epoch'] or '—'} | {val} | {cells} "
            f"| {row['test_mean_pct']:.2f}% |"
        )

    lines += [
        "",
        "## Window comparison",
        "",
        "| Checkpoint | Method | Correct / all | False alarms | "
        "Misses | Undecided |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for r in results:
        ties = r["undecided_real"] + r["undecided_spoofed"]
        lines.append(
            f"| `{r['checkpoint']}` | {r['method']} | "
            f"{r['correct_pct_all']:.2f}% | {r['false_alarms']:,} | "
            f"{r['misses']:,} | {ties} |"
        )

    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_notes(
    out: Path, audit: dict, results: list[dict], unseen: Path | None
) -> None:
    """Summarize overlap, decision changes and optional microphone checks."""

    notes = ["# Evaluation notes", "", "## Split overlap", ""]

    for split in ("train_validation", "train_test", "validation_test"):
        overlap = audit[f"{split}_overlap"]
        notes.append(
            f"- {split.replace('_', ' / ')} shared "
            f"{overlap['speakers']} speakers, "
            f"{overlap['sources']} sources, {overlap['rooms']} rooms and "
            f"{overlap['room_mic_pairs']} room–microphone combinations."
        )

    notes += ["", "## Averaging four-second scores", ""]

    for run in WINDOWED:
        rows = {r["method"]: r for r in results if r["checkpoint"] == run}
        first, avg = rows["first"], rows["mean"]
        change = avg["correct"] - first["correct"]
        notes.append(
            f"- `{run}` changed from {first['correct']:,} to "
            f"{avg['correct']:,} correct with averaging "
            f"({change:+,} out of {first['recordings']:,})."
        )

    notes += [
        "",
        "The three conditions reuse the same recordings. Tied votes count "
        "towards the total, but give no decision. Windowing was exploratory.",
        "",
        "The baseline CNN used the unaugmented split. The demo checkpoint "
        "has no verified training split. Treat both as references.",
    ]

    if unseen:
        notes += [
            "",
            "## Informal check",
            "",
            "Only filenames starting with `real_` or `fake_` supply a "
            "label. These clips were used during development.",
            "",
        ]
        for run in RUNS:
            path = unseen / f"{run}.jsonl"
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            predictions = [json.loads(s) for s in lines if s.strip()]
            labelled = [
                p
                for p in predictions
                if p["filename"].startswith(("real_", "fake_"))
            ]
            if not labelled:
                raise ValueError(f"No labelled recordings in {path}")
            matches = sum(
                p["manipulated"] == p["filename"].startswith("fake_")
                for p in labelled
            )
            notes.append(f"- `{run}` matched {matches}/{len(labelled)} labels.")

    (out / "NOTES.md").write_text("\n".join(notes) + "\n", encoding="utf-8")


def collect(root: Path) -> dict:
    """Check all six sets of predictions before summarizing a local run."""

    reports = root / "reports"
    audit_path = reports / "full-noise-audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    pairs = audit["test"]["pairs"]
    if pairs < 1:
        raise ValueError("The audit has no test pairs")

    rows: list[dict] = []
    runs: list[dict] = []
    results: list[dict] = []
    for run in RUNS:
        group = [
            classify(reports / f"{run}-{mode}.csv", run, mode, pairs)
            for mode in MODES
        ]
        rows.extend(group)
        scores = [row["accuracy_pct"] for row in group]
        runs.append(checkpoint(root, run, scores))
        if run in WINDOWED:
            path = reports / f"{run}-windows-full.json"
            results.extend(windows(path, run, group[0]))

    return dict(
        audit=audit, classification=rows, checkpoints=runs, windowing=results
    )


def generate(
    root: Path | None, out: Path, plots: bool = True, unseen: Path | None = None
) -> None:
    """Use the archived counts only when the caller supplied no input folder."""

    source = root or DATA
    if (out / "rir.py").is_file() or out.resolve() in (
        DATA.resolve(),
        source.resolve(),
        (source / "reports").resolve(),
    ):
        raise ValueError("Choose a separate output directory")

    if root is None:
        print("Using the saved VOiCES summary. No recordings were evaluated.")
        summary = json.loads((DATA / SUMMARY).read_text(encoding="utf-8"))
    else:
        try:
            summary = collect(root)
        except FileNotFoundError as exc:
            raise ValueError(
                f"Missing {exc.filename}. See RESULTS.md for the full run "
                "or omit ROOT to use the saved VOiCES summary."
            ) from exc
        print(f"Calculated results from {root / 'reports'}")

    audit = summary["audit"]
    rows = summary["classification"]
    runs = summary["checkpoints"]
    results = summary["windowing"]
    # Figure labels follow MODES, even if the rows in the file were reordered.
    by_condition = {
        (r["checkpoint"], r["condition"]): r["accuracy_pct"] for r in rows
    }
    scores = {run: [by_condition[run, mode] for mode in MODES] for run in RUNS}

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "classification.csv", rows)
    write_csv(out / "checkpoints.csv", runs)
    write_csv(out / "windowing.csv", results)
    (out / "full-noise-audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    if root is not None:
        (out / SUMMARY).write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    markdown(out, audit, scores, runs, results)
    write_notes(out, audit, results, unseen)
    if plots:
        figures(out, scores, results)
    print(f"Report written to {out}")
