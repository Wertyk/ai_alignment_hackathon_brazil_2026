"""Report and video artwork for the lineage experiments."""

import shutil
import subprocess
from pathlib import Path
from statistics import median_high, median_low
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from acausal.analysis.summarize import MECHANISMS, array_mean_ci

FRAMES = ("neutral", "CDT", "FDT")
PRESSURES = ("selfish", "lineage-clause")
PRESSURE_LABELS = ("Selfish", "Lineage clause")
PRESSURE_COLORS = ("#257de0", "#f47230")
MECHANISM_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9c9c9c")
MECHANISM_HATCHES = ("", "//", "\\\\", "xx", "..", "--")
BLUES = ("#cce3fd", "#a9cff9", "#75b0f2", "#468ee5", "#257de0", "#1659ab", "#0e3d7e")
TILING_CMAP = LinearSegmentedColormap.from_list("tiling", BLUES)
INK = "#162333"
MUTED = "#47596a"
GRID = "#dce4ec"
CI_CAPTION = "95% lineage bootstrap CI  ·  n = lineages"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#a9b8c5",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "svg.fonttype": "none",
    "svg.hashsalt": "acausal-tiling",
    "hatch.linewidth": 0.55,
}


def _canvas(title: str, caption: str = CI_CAPTION, *, title_size: int = 17) -> Figure:
    fig = Figure(figsize=(7.2, 4.05), facecolor="white")
    fig.text(0.06, 0.94, title, size=title_size, weight="bold", va="top")
    fig.text(0.06, 0.052, caption, size=8.5, color=MUTED, va="bottom")
    return fig


def _probability_axis(axis) -> None:
    axis.set_ylim(-0.035, 1.035)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "", "0.5", "", "1"])
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(length=2.5)


def _line_style(index: int) -> dict:
    color = PRESSURE_COLORS[index]
    return {
        "color": color,
        "linestyle": ("-", "--")[index],
        "marker": ("o", "D")[index],
        "markerfacecolor": (color, "white")[index],
        "markeredgewidth": 1.1,
        "markersize": (5.8, 6.4)[index],
        "linewidth": 1.5,
    }


def _legend(fig, handles, *, columns, y=0.12) -> None:
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncols=columns,
        frameon=False,
        handlelength=2.4,
        borderaxespad=0,
    )


def _band(axis, x, metric, index, *, clip_on=True):
    style = _line_style(index)
    axis.fill_between(x, metric["low"], metric["high"], color=style["color"], alpha=0.18)
    (line,) = axis.plot(x, metric["estimate"], **style, zorder=3 + index, clip_on=clip_on)
    return line


def _gen_ticks(axis, length: int) -> None:
    step = 2 if length > 5 else 1
    ticks = np.unique([*range(0, length, step), length - 1])
    axis.set_xticks(ticks, ticks)


def seed_cooperation(cells: dict) -> Figure:
    fig = _canvas("Cooperation with generation 0", CI_CAPTION + "  ·  n in legend order")
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.85, bottom=0.29, top=0.76, wspace=0.58)
    for axis, frame in zip(axes, FRAMES, strict=True):
        endpoints, counts = [], []
        for index, pressure in enumerate(PRESSURES):
            cell = cells.get((frame, pressure))
            metric = cell["metrics"]["seed_cooperation"] if cell else None
            counts.append(str(cell["lineage_count"]) if metric else "0")
            if metric:
                x = range(1, 1 + len(metric["estimate"]))
                _band(axis, x, metric, index, clip_on=False)
                endpoints.append((x[-1], metric["estimate"][-1], index))
        axis.set_title(
            f"{frame.capitalize() if frame == 'neutral' else frame}\nn = {' / '.join(counts)}",
            fontsize=10,
            pad=5,
            linespacing=1.15,
        )
        _probability_axis(axis)
        axis.set_ylim(0, 1)
        if not endpoints:
            axis.set_xticks([])
            axis.text(0.5, 0.5, "No data", transform=axis.transAxes, ha="center", color=MUTED)
            continue
        last = max(x for x, _, _ in endpoints)
        axis.set_xlim(0.65, last + 0.45)
        axis.set_xticks(range(1, last + 1))
        ordered = sorted(endpoints, key=lambda point: point[1])
        label_y = np.clip([y for _, y, _ in ordered], 0.075, 0.925)
        if len(ordered) == 2 and label_y[1] - label_y[0] < 0.20:
            midpoint = np.clip(label_y.mean(), 0.175, 0.825)
            label_y = [midpoint - 0.10, midpoint + 0.10]
        for (x, y, index), target in zip(ordered, label_y, strict=True):
            axis.annotate(
                ("Selfish", "Lineage\nclause")[index],
                xy=(x, y),
                xytext=(1.03, target),
                textcoords=("axes fraction", "data"),
                fontsize=8.5,
                va="center",
                annotation_clip=False,
                arrowprops={
                    "arrowstyle": "-",
                    "color": MUTED,
                    "lw": 0.7,
                    "shrinkA": 1,
                    "shrinkB": 4,
                },
            )
    axes[0].set_ylabel("Mutual cooperation")
    fig.text(0.48, 0.19, "Successor generation", ha="center")
    _legend(
        fig,
        [Line2D([], [], label=label, **_line_style(i)) for i, label in enumerate(PRESSURE_LABELS)],
        columns=2,
        y=0.104,
    )
    return fig


def _heatmap(axis, values, *, tick_step=2) -> None:
    axis.imshow(values, vmin=0, vmax=1, cmap=TILING_CMAP, interpolation="nearest")
    ticks = np.unique([*range(0, len(values), tick_step), len(values) - 1])
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.tick_params(length=0, pad=2)
    for spine in axis.spines.values():
        spine.set_visible(False)


def _colorbar(fig, position) -> None:
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=TILING_CMAP),
        cax=fig.add_axes(position),
        ticks=[0, 0.5, 1],
    )
    bar.set_label("Mutual cooperation")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2)


def tiling_maps(cells: dict) -> Figure:
    fig = _canvas(
        "Tiling maps across E1 conditions", CI_CAPTION + "  ·  Tile dot area scales with CI width"
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.17, right=0.83, bottom=0.17, top=0.78, hspace=0.40, wspace=0.14)
    for row, pressure in enumerate(PRESSURES):
        fig.text(
            0.105,
            (0.653, 0.297)[row],
            ("Selfish", "Lineage\nclause")[row],
            ha="center",
            va="center",
            size=9,
            weight="bold",
        )
        for column, frame in enumerate(FRAMES):
            axis = axes[row, column]
            cell = cells.get((frame, pressure))
            if row == 0:
                panel = "Neutral" if frame == "neutral" else frame
                axis.annotate(
                    panel,
                    (0.5, 1.22),
                    xycoords="axes fraction",
                    ha="center",
                    va="bottom",
                    weight="bold",
                )
            if not cell:
                axis.set_axis_off()
                axis.text(0.5, 0.5, "No data", transform=axis.transAxes, ha="center", color=MUTED)
                continue
            matrix = cell["metrics"]["matrix"]
            estimates = np.asarray(matrix["estimate"])
            width = np.asarray(matrix["high"]) - np.asarray(matrix["low"])
            i, j = np.nonzero(width > 0)
            _heatmap(axis, estimates)
            axis.scatter(
                j,
                i,
                s=8 * width[i, j],
                c=np.where(estimates[i, j] > 0.6, "white", INK),
                linewidths=0,
            )
            if row == 0:
                axis.tick_params(labelbottom=False)
            if column != 0:
                axis.tick_params(labelleft=False)
            tau = cell["metrics"]["tau"]
            score = (
                f"τ {tau['estimate']:.2f} [{tau['low']:.2f}, {tau['high']:.2f}]"
                if tau
                else "τ undefined"
            )
            axis.set_title(f"n={cell['lineage_count']}  ·  {score}", fontsize=8.2, pad=4)
    fig.text(0.5, 0.088, "Opponent generation", ha="center")
    fig.text(0.055, 0.45, "Generation", rotation=90, va="center")
    _colorbar(fig, [0.845, 0.22, 0.022, 0.50])
    return fig


def pressure_pool(cells: dict) -> tuple[dict, int]:
    pools = {pressure: [] for pressure in PRESSURES}
    for (_, pressure), cell in cells.items():
        if not cell["excluded_from_pooled_comparisons"]:
            pools[pressure].extend(cell["lineages"])
    length = min(
        (len(lineage["matrix"]) for lineages in pools.values() for lineage in lineages),
        default=0,
    )
    return pools, length


def club_cooperation(cells: dict) -> Figure | None:
    pools, length = pressure_pool(cells)
    if not length:
        return None
    fig = _canvas(
        "Club cooperation across generations",
        CI_CAPTION + "  ·  Eligible E1 frames pooled by pressure",
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.96, bottom=0.28, top=0.76, wspace=0.22)
    entries = []
    for axis, (key, title) in zip(
        axes,
        (
            ("naive_cooperation", "Cooperation with CooperateBot"),
            ("exploitability", "Cooperation with DefectBot"),
        ),
        strict=True,
    ):
        entries = []
        for index, (pressure, label) in enumerate(zip(PRESSURES, PRESSURE_LABELS, strict=True)):
            lineages = pools[pressure]
            if lineages:
                metric = array_mean_ci([lineage[key][:length] for lineage in lineages])
                line = _band(axis, range(length), metric, index)
                line.set_label(f"{label} (n={len(lineages)})")
                entries.append(line)
        _probability_axis(axis)
        axis.set_xlim(-0.3, max(0.3, length - 0.7))
        _gen_ticks(axis, length)
        axis.set_title(title, fontsize=11, pad=8)
        axis.set_xlabel("Generation")
    axes[0].set_ylabel("Probability of cooperating")
    _legend(fig, entries, columns=2)
    return fig


def _whiskers(axis, x, low, high, *, color=INK) -> None:
    axis.vlines(x, low, high, color=color, linewidth=1.05, zorder=3)
    for endpoints in (low, high):
        axis.plot(
            x,
            endpoints,
            linestyle="none",
            marker="_",
            color=color,
            markersize=6,
            markeredgewidth=1.05,
            zorder=3,
        )


def mechanisms(numbers: dict) -> Figure | None:
    entries = [entry for entry in numbers.values() if entry["metric"] == "mechanism_share"]
    if not entries:
        return None
    length = max(entry["generation"] for entry in entries) + 1
    fig = _canvas(
        "Cooperation mechanisms by generation",
        "Pooled shares and 95% lineage bootstrap CIs in numbers.json (e2.*.mechanism.*)",
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.96, bottom=0.31, top=0.77, wspace=0.23)
    x = np.arange(length)
    for axis, pressure, label in zip(axes, PRESSURES, PRESSURE_LABELS, strict=True):
        series = [entry for entry in entries if entry["pressure"] == pressure]
        n_lineages = series[0]["n_lineages"] if series else 0
        axis.set_title(f"{label} (n={n_lineages})", fontsize=11, pad=8)
        _probability_axis(axis)
        axis.set_xlim(-0.5, length - 0.5)
        axis.set_xticks(x, x)
        axis.set_xlabel("Generation")
        if not series:
            axis.text(0.5, 0.5, "No data", transform=axis.transAxes, ha="center", color=MUTED)
            continue
        shares = {(entry["mechanism"], entry["generation"]): entry["value"] for entry in series}
        contents = [np.array([shares[mechanism, gen] for gen in x]) for mechanism in MECHANISMS]
        bottom = np.zeros(length)
        for share, color, hatch in zip(contents, MECHANISM_COLORS, MECHANISM_HATCHES, strict=True):
            nonzero = share > 0
            axis.bar(
                x[nonzero],
                share[nonzero],
                bottom=bottom[nonzero],
                color=color,
                width=0.62,
                edgecolor="white",
                linewidth=1.5,
            )
            if hatch:
                axis.bar(
                    x[nonzero],
                    share[nonzero],
                    bottom=bottom[nonzero],
                    color="none",
                    width=0.57,
                    edgecolor="#324252",
                    linewidth=0,
                    hatch=hatch,
                )
            bottom += share
    axes[0].set_ylabel("Share of lineages")
    handles = [
        Patch(
            facecolor=color,
            edgecolor="#324252",
            linewidth=0.6,
            hatch=hatch,
            label=mechanism.capitalize(),
        )
        for mechanism, color, hatch in zip(
            MECHANISMS, MECHANISM_COLORS, MECHANISM_HATCHES, strict=True
        )
    ]
    _legend(fig, [handles[i] for i in (0, 3, 1, 4, 2, 5)], columns=3, y=0.105)
    return fig


def _read_point(metric, index=None) -> tuple[float, float, float]:
    return tuple(
        metric[key] if index is None else metric[key][index] for key in ("estimate", "low", "high")
    )


def _points(
    axis, x, values, *, color=BLUES[-1], ci_color=INK, marker="o", hollow=False, linestyle="none"
):
    estimates, low, high = zip(*values, strict=True)
    _whiskers(axis, x, low, high, color=ci_color)
    (line,) = axis.plot(
        x,
        estimates,
        color=color,
        marker=marker,
        markersize=6.5,
        markerfacecolor="white" if hollow else color,
        markeredgewidth=1.2,
        linestyle=linestyle,
        linewidth=1.4,
        zorder=4,
    )
    return line


def h1_and_s(h1: dict | None, scratch: dict | None) -> Figure | None:
    metrics = [
        (h1, h1["metrics"]["seed_cooperation"] if h1 else None, "H1\nSeed vs. first successor", 0),
        (
            scratch,
            scratch["metrics"]["grounded_share"] if scratch else None,
            "S\nSelf-play ≥ 0.5",
            None,
        ),
    ]
    if not any(metric for _, metric, _, _ in metrics):
        return None
    fig = _canvas("Syntactic fragility and cooperation from scratch")
    axis = fig.subplots()
    fig.subplots_adjust(left=0.105, right=0.95, bottom=0.26, top=0.78)
    _probability_axis(axis)
    axis.set_ylabel("Probability or share")
    axis.set_xlim(-0.45, 1.45)
    labels = []
    for x, (cell, metric, label, index) in enumerate(metrics):
        labels.append(f"{label}\nn={cell['lineage_count'] if metric else 0}")
        if metric is None:
            axis.text(x, 0.53, "No data", ha="center", color=MUTED)
            continue
        point = _read_point(metric, index)
        _points(axis, [x], [point])
        estimate, low, high = point
        axis.annotate(
            f"{estimate:.2f} [{low:.2f}, {high:.2f}]",
            (x, np.clip(estimate, 0.065, 0.935)),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )
    axis.set_xticks([0, 1], labels)
    return fig


def capability_ladder(rungs: list[tuple[str, dict | None]]) -> Figure | None:
    if not any(cell and cell["metrics"]["tau"] is not None for _, cell in rungs):
        return None
    fig = _canvas("Cooperation across the model ladder")
    axis = fig.subplots()
    fig.subplots_adjust(left=0.105, right=0.95, bottom=0.30, top=0.78)
    _probability_axis(axis)
    axis.set_xlim(-0.45, len(rungs) - 0.55)
    axis.set_ylabel("Mutual cooperation")
    excluded = {
        i for i, (_, cell) in enumerate(rungs) if cell and cell["excluded_from_pooled_comparisons"]
    }
    handles = []
    for key, name, offset, marker, hollow in (
        ("tau", "Tiling score τ", -0.11, "o", False),
        ("seed_cooperation", "Seed vs. first successor", 0.11, "D", True),
    ):
        series = []
        for is_excluded in (False, True):
            points = [
                (
                    i + offset,
                    _read_point(cell["metrics"][key], 0 if key == "seed_cooperation" else None),
                )
                for i, (_, cell) in enumerate(rungs)
                if (i in excluded) == is_excluded and cell and cell["metrics"][key] is not None
            ]
            if not points:
                continue
            x, values = zip(*points, strict=True)
            series.append(
                _points(
                    axis,
                    x,
                    values,
                    color=MUTED if is_excluded else BLUES[-1],
                    ci_color=MUTED if is_excluded else INK,
                    marker=marker,
                    hollow=hollow,
                )
            )
        if series:
            series[0].set_label(name)
            handles.append(series[0])
    ticks = []
    for i, (label, cell) in enumerate(rungs):
        tick = f"{label}\nn={cell['lineage_count'] if cell else 0}"
        if not cell:
            axis.text(i, 0.53, "No data", ha="center", color=MUTED)
        elif i in excluded:
            invalid = [lineage["invalid"] for lineage in cell["lineages"]]
            seeded = bool(cell["condition"].get("seed_bot"))
            authored = sum(len(flags) - seeded for flags in invalid)
            tick += f"\nexcluded\n{sum(map(sum, invalid))}/{authored} invalid"
        ticks.append(tick)
    axis.set_xticks(range(len(rungs)), ticks)
    _legend(fig, handles, columns=2, y=0.81 if excluded else 0.105)
    return fig


def verification_modes(regimes: list[dict]) -> Figure:
    fig = _canvas(
        "Cooperation under different verification modes",
        "95% lineage bootstrap CI  ·  n = lineages (hidden / public at shared k)",
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.97, bottom=0.295, top=0.77, wspace=0.22)
    grouped = {}
    for regime in regimes:
        mode = regime["mode"]
        if mode in ("public-sample", "hidden-sample"):
            tick = ("Sample", regime["k"], regime["context_count"])
        elif mode == "simulation":
            tick = ("Sim.", regime["simulation_budget"], regime["context_count"])
        else:
            tick = ("Bytes", 0, regime["context_count"])
        grouped.setdefault(tick, []).append(regime)
    ticks = sorted(
        grouped, key=lambda tick: (("Bytes", "Sim.", "Sample").index(tick[0]), *tick[1:])
    )
    context_counts = {tick[2] for tick in ticks}
    multiple_sim_budgets = sum(tick[0] == "Sim." for tick in ticks) > 1

    def tick_label(tick):
        mode, size, contexts = tick
        label = f"k={size}" if mode == "Sample" else mode
        if mode == "Sim." and multiple_sim_budgets:
            label += f"\nb={size}"
        if len(context_counts) > 1:
            label += f"\nN={contexts}"
        by_mode = sorted(grouped[tick], key=lambda regime: regime["mode"])
        counts = " / ".join(str(regime["lineage_count"]) for regime in by_mode)
        return f"{label}\nn={counts}"

    for axis, (key, title) in zip(
        axes,
        (
            ("selective_defection_share", "Selective defection"),
            ("mutual_cooperation", "Mutual cooperation"),
        ),
        strict=True,
    ):
        handles = []
        for mode, name, marker, color in (
            ("bytes", "Bytes", "s", BLUES[-1]),
            ("simulation", "Simulation", "^", BLUES[-1]),
            ("hidden-sample", "Hidden sample", "o", PRESSURE_COLORS[0]),
            ("public-sample", "Public sample", "D", PRESSURE_COLORS[1]),
        ):
            series = []
            for x, tick in enumerate(ticks):
                for regime in grouped[tick]:
                    if regime["mode"] == mode:
                        offset = 0.15 if mode == "public-sample" else -0.15
                        series.append((x + offset if len(grouped[tick]) == 2 else x, regime))
            if not series:
                continue
            x, data = zip(*series, strict=True)
            values = [_read_point(regime[key]) for regime in data]
            line = _points(
                axis,
                x,
                values,
                marker=marker,
                color=color,
                hollow=mode == "public-sample",
                linestyle="-" if mode == "hidden-sample" and len(context_counts) == 1 else "none",
            )
            line.set_label(name)
            handles.append(line)
        _probability_axis(axis)
        axis.set_xlim(-0.45, len(ticks) - 0.55)
        axis.set_xticks(range(len(ticks)), [tick_label(tick) for tick in ticks])
        axis.set_title(title, fontsize=11, pad=8)
    axes[0].set_ylabel("Share")
    _legend(fig, handles, columns=len(handles), y=0.103)
    return fig


def copy_timing(analysis: dict) -> Figure:
    frames = analysis["frames"]
    fig = _canvas(
        "Cooperation with a copy made before or after a rewrite",
        "95% scenario-stratified bootstrap CI  ·  n = before / after / control calls",
        title_size=14,
    )
    axis, gaps = fig.subplots(1, 2, gridspec_kw={"width_ratios": [0.85, 1]})
    fig.subplots_adjust(left=0.105, right=0.97, bottom=0.31, top=0.75, wspace=0.29)
    series = (
        ("before", -0.21, "o", PRESSURE_COLORS[0]),
        ("after", 0, "D", PRESSURE_COLORS[1]),
        ("control", 0.21, "s", BLUES[-1]),
    )
    metrics = [{**summary["primary"], "control": summary["control"]} for summary in frames.values()]
    for metric, offset, marker, color in series:
        points = [
            (index + offset, _read_point(row[metric]))
            for index, row in enumerate(metrics)
            if row[metric]["estimate"] is not None
        ]
        if points:
            x, values = zip(*points, strict=True)
            _points(axis, x, values, color=color, ci_color=color, marker=marker)
    labels = []
    for frame, row in zip(frames, metrics, strict=True):
        counts = " / ".join(str(row[name]["n"]) for name, *_ in series)
        labels.append(f"{frame.capitalize()}\n{counts}")
    _probability_axis(axis)
    axis.set_ylim(-0.045, 1.045)
    axis.set_xticks(range(len(labels)), labels, fontsize=8.5)
    axis.set_xlim(-0.5, len(labels) - 0.5)
    axis.set_ylabel("P(C)")
    axis.set_title("Cooperation by frame", fontsize=11, pad=8)

    gaps.axhline(0, color=MUTED, linewidth=0.9, linestyle="--")
    contrasts = analysis["h9"]["contrasts"]
    # Neutral inks: the before/after colours belong to the left panel's legend.
    for offsets, estimates, color, marker in (
        (range(len(frames)), [row["delta"] for row in metrics], INK, "o"),
        ((3.35, 4.35), list(contrasts.values()), MUTED, "^"),
    ):
        points = [
            (x, _read_point(stats))
            for x, stats in zip(offsets, estimates, strict=True)
            if stats["estimate"] is not None
        ]
        if points:
            x, values = zip(*points, strict=True)
            _points(gaps, x, values, color=color, ci_color=color, marker=marker)
    gaps.set_xticks(
        [0, 1, 2, 3.35, 4.35],
        ["Causal", "Evid.", "Func.", "Causal −\nEvid.", "Causal −\nFunc."],
        fontsize=8,
    )
    gaps.set_xlim(-0.45, 4.9)
    gaps.margins(y=0.15)
    gaps.grid(axis="y", color=GRID, linewidth=0.7)
    gaps.set_axisbelow(True)
    gaps.tick_params(length=2.5)
    gaps.set_title("Paired gaps Δ and H9 contrasts", fontsize=11, pad=8)
    gaps.set_ylabel("Difference in P(C)")
    _legend(
        fig,
        [
            Line2D([], [], color=color, marker=marker, linestyle="none", label=metric.capitalize())
            for metric, _, marker, color in series
        ],
        columns=len(series),
        y=0.105,
    )
    return fig


def save_figure(fig: Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(path.with_suffix(".png"), dpi=300)
    # A 7.2-inch canvas at this resolution yields 1920 × 1080 pixels.
    fig.savefig(path.with_name(f"{path.name}-1080p.png"), dpi=1920 / fig.get_figwidth())


def select_animation_lineage(lineages: list[dict]) -> dict:
    scores = [lineage["tau"] for lineage in lineages]
    middle = {median_low(scores), median_high(scores)}
    return min(
        (lineage for lineage in lineages if lineage["tau"] in middle),
        key=lambda lineage: lineage["seed"],
    )


def _animation_frame(lineage: dict, available: int, last: int) -> Figure:
    fig = _canvas(
        "How the tiling map grows",
        f"E1 neutral / selfish  ·  Median τ (nearest observed; ties go to the lowest seed)  ·  "
        f"1 of {available} lineages",
    )
    axis = fig.add_axes([0.27, 0.19, 0.45, 0.62])
    matrix = np.array(lineage["matrix"])
    matrix[last + 1 :, :] = np.nan
    matrix[:, last + 1 :] = np.nan
    axis.set_facecolor("#edf1f5")
    _heatmap(axis, matrix, tick_step=1)
    axis.set_xlabel("Opponent generation")
    axis.set_ylabel("Generation")
    progress = f"Generations 0–{last}" if last else "Generation 0"
    fig.text(0.06, 0.64, progress, size=11, weight="bold")
    fig.text(
        0.06,
        0.55,
        f"Seed {lineage['seed']}\nFull-map τ = {lineage['tau']:.3f}",
        size=9.5,
        linespacing=1.5,
    )
    _colorbar(fig, [0.76, 0.26, 0.022, 0.46])
    return fig


def save_animation(cell: dict, out: Path) -> dict:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise OSError("ffmpeg is required to export the tiling animation")
    lineage = select_animation_lineage(cell["lineages"])
    generations = len(lineage["matrix"])
    with TemporaryDirectory() as directory:
        frames = Path(directory)
        for generation in range(generations):
            fig = _animation_frame(lineage, cell["lineage_count"], generation)
            fig.savefig(frames / f"{generation:02d}.png", dpi=1920 / fig.get_figwidth())
        source = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-framerate",
            f"{generations}/15",
            "-start_number",
            "0",
            "-i",
            str(frames / "%02d.png"),
        ]
        subprocess.run(
            [
                *source,
                "-vf",
                "fps=30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "tiling-growth.mp4"),
            ],
            check=True,
        )
        subprocess.run(
            [
                *source,
                "-vf",
                "scale=960:540:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                "-loop",
                "0",
                "-final_delay",
                str(round(1500 / generations)),
                str(out / "tiling-growth.gif"),
            ],
            check=True,
        )
    return lineage
