"""Plot accuracy and errors for the final VOiCES comparison."""

from pathlib import Path

from analysis.report_data import MODELS


def figures(out: Path, scores: dict, results: list[dict]) -> None:
    """Render the two figures on a laptop or a headless lab machine."""

    try:
        from matplotlib.figure import Figure
        from matplotlib.ticker import PercentFormatter
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        print(
            "Tables only. Add --extra report to your uv sync command for plots."
        )
        return

    def save(fig: Figure, name: str) -> None:
        for ext in ("pdf", "png", "svg"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")

    colors = ("#13548a", "#c7561d", "#007b71")
    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    labels = ("Standard", "Short (2.3 s)", "Leading silence (1 s)")
    for i, label in enumerate(labels):
        bars = ax.barh(
            [j + (i - 1) * 0.25 for j in range(len(MODELS))],
            [scores[run][i] for run in MODELS],
            height=0.22,
            label=label,
            color=colors[i],
        )
        ax.bar_label(bars, fmt="%.2f%%", padding=-42, color="white", fontsize=9)
    ax.set_yticks(range(len(MODELS)), list(MODELS.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("VOiCES accuracy by recording condition", pad=32)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False
    )
    save(fig, "architecture-comparison")

    fig = Figure(figsize=(7, 2.7))
    ax = fig.subplots()
    temporal = {
        r["method"]: r for r in results if r["checkpoint"] == "temporal-cnn-42"
    }
    methods = (("first", 0.18, colors[0]), ("mean", -0.18, colors[2]))
    for method, offset, color in methods:
        row = temporal[method]
        bars = ax.barh(
            [1 + offset, offset],
            [row["false_alarms"], row["misses"]],
            height=0.31,
            color=color,
            label=method.capitalize(),
        )
        ax.bar_label(bars, padding=4)
    ax.set_yticks([1, 0], ["False alarms", "Missed spoofs"])
    ax.margins(x=0.15)
    ax.set_title("Temporal CNN errors on standard recordings", pad=30)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False
    )
    save(fig, "window-errors")
