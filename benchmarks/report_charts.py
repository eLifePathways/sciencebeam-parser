"""Draws a comparison row as a grouped bar chart, one bar per variant per corpus.

The image is written beside the report and linked from it, so a chart renders where the
report is read without the reader opening anything. Drawing is local and offline;
publishing the files somewhere a PR comment can reach is the caller's business.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from benchmarks.labels import corpus_label, field_label, method_label
from benchmarks.report_cost import COMPUTE_METRICS
from benchmarks.report_grid import (
    ChartConfig,
    ComputeChartConfig,
    FieldsChartConfig,
    SCOPE_ALL,
    SCOPE_GOLD,
    GridRow,
    Selection,
    SelectionError,
    find_row,
)

# Validated as a set for adjacent marks in both colour-vision and normal-vision terms;
# the order is the safety mechanism rather than a preference, so slots are taken in turn
# and never cycled.
SERIES_COLOURS = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
    "#e87ba4", "#008300", "#4a3aa7", "#e34948",
)
# A stacked bar's segments differ by what they are, not by which variant they belong to,
# so they take their own two slots rather than the variants'.
COST_COMPONENT_COLOURS = ("#2a78d6", "#eb6834")
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#dedcd6"

# Enough to stay sharp pasted into a presentation, without making the PR comment slow.
DPI = 200

# Matplotlib's own DejaVu is what it falls back to, and it has no medium weight, so the
# titles came out at regular and warned about it. Source Sans Pro ships as a dependency
# rather than being looked for on the machine, so a chart drawn in CI matches one drawn
# on a laptop.
FONT_FAMILY = "Source Sans Pro"

SCOPE_MIXED = "mixed"
SCOPE_CAPTIONS = {
    "all": "over all {n} documents",
    "gold": "over the {n} documents whose gold records it",
    SCOPE_MIXED: "over the documents each row covers",
}


class LinkableChart(Protocol):
    """All the markdown needs of a chart: what it is called and what it says."""

    @property
    def filename(self) -> str: ...

    @property
    def alt_text(self) -> str: ...


@dataclass(frozen=True)
class ChartSpec:
    """One chart: a single row of the comparison, drawn across the corpora."""
    field: str
    method: str
    scope: str
    n_docs: int
    corpora: Tuple[str, ...]
    series: Tuple[str, ...]
    # Per series, per group. None where that variant scored nothing there.
    values: Tuple[Tuple[Optional[float], ...], ...]
    # What the comparison called it, where it said.
    title_override: Optional[str] = None
    # Groups are corpora unless the chart draws several rows, when they are fields.
    group_labels: Optional[Tuple[str, ...]] = None
    name: Optional[str] = None
    # Whether the groups span more than one scoring method, which they then name.
    mixed_methods: bool = False

    @property
    def filename(self) -> str:
        if self.name:
            return f"fields-{self.name}.png"
        return f"{self.field}-{self.method}-{self.scope}.png"

    @property
    def axis_names(self) -> Tuple[str, ...]:
        return self.group_labels or tuple(
            corpus_label(corpus) for corpus in self.corpora
        )

    @property
    def title(self) -> str:
        if self.title_override:
            return self.title_override
        if self.name:
            return "f1 by field"
        return f"{field_label(self.field)} — f1 by corpus"

    @property
    def caption(self) -> str:
        scope = SCOPE_CAPTIONS[self.scope].format(n=self.n_docs)
        # Where a chart mixes methods its groups already name them one by one.
        if self.mixed_methods:
            return scope
        return f"{method_label(self.method)}, {scope}"

    @property
    def alt_text(self) -> str:
        return f"{self.title}, {self.caption}"

    @property
    def group_axis(self) -> str:
        return "field" if self.name else "corpus"


def render_chart(spec: ChartSpec, out_dir: Path, prefix: str = "") -> Path:
    """Write one PNG and return its path. Raises if more variants than the palette holds."""
    if len(spec.series) > len(SERIES_COLOURS):
        raise ValueError(
            f"{len(spec.series)} variants is more than the {len(SERIES_COLOURS)} colours"
            " that stay distinguishable; compare fewer at a time"
        )
    # Agg explicitly: this runs on a CI runner and over SSH, where inferring a backend
    # finds none and fails at import rather than at draw time.
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    _register_font(matplotlib)

    n_groups = len(spec.corpora)
    n_series = len(spec.series)
    figure, axes = plt.subplots(
        figsize=(_figure_width(spec.series, n_groups), 4.0), dpi=DPI,
    )
    figure.patch.set_facecolor(SURFACE)
    axes.set_facecolor(SURFACE)

    labels = _draw_bars(axes, spec)
    rotated = _style_axes(axes, spec, n_groups)
    _place_legend(axes, columns=min(n_series, 4), below=0.2 if rotated else 0.12)
    # Margins in inches rather than as a fraction: the figure is sized for the legend, so
    # a fraction would widen the gutters with it and leave the bars adrift in the middle.
    width = figure.get_size_inches()[0]
    left = AXIS_LABEL_INCHES / width
    figure.subplots_adjust(left=left, right=1 - 0.1 / width)
    # Both lines start where the bars do, so the title, the caption and the plot share
    # one edge.
    figure.suptitle(spec.title, x=left, y=1.0, ha="left", fontsize=12.5,
                    color=TEXT_PRIMARY, fontweight="semibold")
    axes.set_title(spec.caption, loc="left", fontsize=9, color=TEXT_SECONDARY, pad=14)
    _drop_colliding_labels(figure, labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{prefix}{spec.filename}"
    figure.savefig(
        path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.3,
        # Without this the PNG carries the time it was drawn, so two identical runs
        # produce different bytes.
        metadata={"Software": None, "Creation Time": None},
    )
    plt.close(figure)
    return path


def _draw_bars(axes, spec: ChartSpec) -> List:
    n_groups = len(spec.corpora)
    n_series = len(spec.series)
    # A 2px gap at this dpi, so adjacent bars read as separate marks rather than a block.
    slot = 0.6 / n_series
    bar_width = max(slot - 2 / DPI, slot * 0.6)
    labels = []
    for index, (label, row) in enumerate(zip(spec.series, spec.values)):
        offsets = (
            position + (index - (n_series - 1) / 2) * slot
            for position in range(n_groups)
        )
        # A variant that scored nothing here leaves a gap; a bar at zero would state a
        # failure to extract, which is a different claim.
        drawn = [(x, value) for x, value in zip(offsets, row) if value is not None]
        axes.bar(
            [x for x, _ in drawn], [value for _, value in drawn],
            width=bar_width, label=label, color=SERIES_COLOURS[index], linewidth=0,
        )
        labels += [
            axes.text(
                x, value + 0.015, f"{value:.3f}", ha="center", va="bottom",
                fontsize=6.5, color=TEXT_SECONDARY,
            )
            for x, value in drawn
        ]
    return labels


def _drop_colliding_labels(figure, labels: List) -> int:
    """All of them or none, measured rather than guessed from a count.

    Two numbers running into each other are worse than no numbers, and keeping only the
    ones that happen to fit would read as a selection rather than as the space available.
    The table beside the chart carries every value either way.
    """
    if not labels:
        return 0
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = sorted(
        (label.get_window_extent(renderer) for label in labels),
        key=lambda box: box.x0,
    )
    crowded = any(
        later.x0 - earlier.x1 < 2
        for earlier, later in zip(boxes, boxes[1:])
        if abs(later.y0 - earlier.y0) < earlier.height
    )
    if not crowded:
        return len(labels)
    for label in labels:
        label.remove()
    return 0


# Rough width of a character of the legend's 8pt text, in inches. Enough to size a figure
# with; the exact extent is not known until the thing has been drawn.
LEGEND_CHAR_INCHES = 0.062

# Room for the y-axis label and its tick numbers, left of where the bars start.
AXIS_LABEL_INCHES = 0.62


def _register_font(matplotlib) -> None:
    """Point matplotlib at the font this ships, once per process.

    Left alone where the package is absent, so a chart still draws -- in matplotlib's own
    font, which is what it did before.
    """
    if matplotlib.rcParams["font.family"] == [FONT_FAMILY]:
        return
    try:
        from font_source_sans_pro import (  # pylint: disable=import-outside-toplevel
            SourceSansPro,
            SourceSansProSemibold,
        )
    except ImportError:
        return
    from matplotlib import font_manager  # pylint: disable=import-outside-toplevel
    for path in (SourceSansPro, SourceSansProSemibold):
        font_manager.fontManager.addfont(path)
    matplotlib.rcParams["font.family"] = [FONT_FAMILY]


def _figure_width(series: Sequence[str], n_groups: int) -> float:
    """Wide enough for the plot and for the legend under it.

    The legend is laid out in the axes' own coordinates, so a legend wider than the axes
    makes the saved image wider than the axes rather than the other way around -- which
    reads as a chart that stopped short of its own picture.
    """
    plot = max(7.0, 1.1 * n_groups + 1.6)
    if len(series) < 2:
        return plot
    columns = _legend_layout(len(series), min(len(series), 4))[0]
    widest = max(len(name) for name in series)
    return max(plot, columns * (widest * LEGEND_CHAR_INCHES + 0.5) + 0.5)


def _legend_layout(count: int, columns: int) -> Tuple[int, List[int]]:
    """How wide the legend really is, and the order that makes it read left to right.

    Matplotlib fills a legend column by column, so the reordering has to be built from
    the grid it will actually draw: six entries asked to fill four columns become three
    columns of two, and telling it four would undo the reordering.
    """
    rows = -(-count // columns)
    width = -(-count // rows)
    return width, [
        row * width + column
        for column in range(width)
        for row in range(rows)
        if row * width + column < count
    ]


def _place_legend(
    axes, columns: int, below: float, above_plot: bool = False
) -> None:
    handles, names = axes.get_legend_handles_labels()
    width, order = _legend_layout(len(names), columns)
    axes.legend(
        [handles[index] for index in order], [names[index] for index in order],
        loc="lower left" if above_plot else "upper left",
        bbox_to_anchor=(0, 1.02) if above_plot else (0, -below), ncol=width,
        frameon=False, fontsize=8, labelcolor=TEXT_SECONDARY,
    )


def _style_axes(axes, spec: ChartSpec, n_groups: int) -> bool:
    """Returns whether the corpus names had to be angled, which decides how much room
    the legend needs under them."""
    axes.set_ylim(0, 1.06)
    axes.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes.set_ylabel("f1", fontsize=8.5, color=TEXT_SECONDARY)
    axes.set_xticks(range(n_groups))
    names = list(spec.axis_names)
    longest = max((len(name) for name in names), default=0)
    axes.set_xticklabels(
        names, fontsize=8, color=TEXT_SECONDARY,
        rotation=20 if longest > 10 else 0,
        ha="right" if longest > 10 else "center",
    )
    axes.tick_params(axis="both", length=0, colors=TEXT_SECONDARY, labelsize=8)
    axes.set_axisbelow(True)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.grid(axis="x", visible=False)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    return longest > 10


def render_charts(
    specs: Sequence[ChartSpec], out_dir: Path, prefix: str = ""
) -> List[Path]:
    return [render_chart(spec, out_dir, prefix) for spec in specs]


def chart_markdown(
    specs: Sequence[LinkableChart], rel_dir: str, prefix: str = "", base_url: str = ""
) -> List[str]:
    """The section that links the images.

    A relative path by default, which renders in an editor preview and in the
    repository's own view of the report; a base URL replaces it once the files have been
    published somewhere a PR comment can reach.
    """
    if not specs:
        return []
    lines = ["### Charts", ""]
    for spec in specs:
        name = f"{prefix}{spec.filename}"
        src = base_url.rstrip("/") + "/" + name if base_url else f"{rel_dir}/{name}"
        lines += [f"![{spec.alt_text}]({src})", ""]
    return lines


def compute_chart_is_drawable(spec: ComputeChartSpec) -> bool:
    """Nothing to draw until two variants recorded the figure.

    One bar is a number with a rectangle around it, and the cost section states it
    already. The figure only became a thing runs record recently, so a comparison of
    older stored predictions regularly has just the one.
    """
    return sum(value is not None for value in spec.values) >= 2


def render_compute_charts(
    specs: Sequence[ComputeChartSpec], out_dir: Path, prefix: str = ""
) -> List[ComputeChartSpec]:
    """The specs that produced an image, so the report links only those."""
    return [
        spec for spec in specs
        if render_compute_chart(spec, out_dir, prefix) is not None
    ]


@dataclass(frozen=True)
class ChartOutput:
    """Where a chart's image is written, and what the report should link it as."""
    out_dir: Optional[Path] = None
    rel_dir: str = "charts"
    prefix: str = ""
    base_url: str = ""


def _declared_charts(
    selection: Selection, overall_rows: Sequence[GridRow]
) -> List[ChartConfig]:
    """Every row of a field asked for by name alone, which is what `--chart` means."""
    declared: List[ChartConfig] = []
    for field in selection.charts:
        for row in overall_rows:
            if row.field != field:
                continue
            if selection.chart_methods is not None and row.method not in selection.chart_methods:
                continue
            declared.append(ChartConfig(field=field, method=row.method, scope=row.scope))
    return declared


def chart_spec(
    chart: ChartConfig,
    labels: Sequence[str],
    corpus_grids: Dict[str, List[GridRow]],
    overall_rows: Sequence[GridRow],
    common: Sequence[str],
) -> Optional[ChartSpec]:
    """The per-corpus tables' own cells, so a chart cannot state anything its corpus
    section does not. A row a corpus has no cells for contributes nothing rather than a
    zero."""
    corpora = [
        corpus for corpus in common
        if chart.corpora is None or corpus in chart.corpora
    ]
    overall = find_row(overall_rows, chart.field, chart.method, chart.scope)
    if overall is None:
        raise SelectionError(
            f"Nothing to chart for {chart.field} ({chart.method}, {chart.scope or 'headline'})."
            " A chart draws a row the tables show."
        )
    # A corpus subset that overlaps nothing is a chart with no bars rather than a
    # question that cannot be asked.
    if not corpora:
        return None
    per_corpus = [
        find_row(
            corpus_grids.get(corpus, []), chart.field, chart.method,
            SCOPE_ALL if chart.scope == SCOPE_ALL else SCOPE_GOLD,
        )
        for corpus in corpora
    ]
    return ChartSpec(
        field=chart.field, method=chart.method, scope=overall.scope,
        n_docs=overall.n_docs, corpora=tuple(corpora), series=tuple(labels),
        values=tuple(
            tuple(found.values[index] if found else None for found in per_corpus)
            for index in range(len(labels))
        ),
        title_override=chart.title,
    )


def chart_specs(
    selection: Selection,
    labels: Sequence[str],
    corpus_grids: Dict[str, List[GridRow]],
    overall_rows: Sequence[GridRow],
    common: Sequence[str],
) -> List[ChartSpec]:
    declared = _declared_charts(selection, overall_rows)
    specs = [
        chart_spec(chart, labels, corpus_grids, overall_rows, common)
        for chart in declared
    ]
    return [spec for spec in specs if spec is not None]


@dataclass(frozen=True)
class ComputeChartSpec:
    """What a run spent, one bar per variant.

    A different shape from a score chart: one number per variant rather than one per
    corpus, so the variants go on the axis and there is no second dimension to colour.
    Each keeps the colour it has as a series elsewhere, so the two read as one set.
    """
    metric: str
    series: Tuple[str, ...]
    values: Tuple[Optional[float], ...]
    title_override: Optional[str] = None
    # What the CPU was priced at, where the figure is a price.
    rate: Optional[float] = None
    # Named parts the bars stack, where the figure is made of more than one thing.
    components: Tuple[str, ...] = ()
    # Per component, per variant; parallel to `components` and `series`.
    component_values: Tuple[Tuple[Optional[float], ...], ...] = ()

    @property
    def filename(self) -> str:
        return f"compute-{self.metric}.png"

    @property
    def axis_label(self) -> str:
        return COMPUTE_METRICS[self.metric][1]

    @property
    def caption(self) -> str:
        """Which variants are on the chart, so a column missing from it is visible.

        A variant records this only if the run that made its predictions measured it,
        and nothing about the chart otherwise says that the others were left out rather
        than being zero.
        """
        parts = [self.axis_label]
        if self.rate is not None:
            parts.append(f"CPU at ${self.rate:g}/vCPU-hour")
        recorded = sum(value is not None for value in self.values)
        if recorded != len(self.values):
            parts.append(f"{recorded} of {len(self.values)} variants recorded it")
        return " — ".join(parts)

    @property
    def title(self) -> str:
        return self.title_override or COMPUTE_METRICS[self.metric][0]

    @property
    def alt_text(self) -> str:
        return f"{self.title}, {self.caption}, one bar per variant"


def _compute_value_format(largest: float) -> str:
    """Enough decimals to tell the bars apart, without a column of trailing zeros."""
    if largest >= 100:
        return "{:,.0f}"
    if largest >= 1:
        return "{:,.2f}"
    return "{:,.3f}"


def render_compute_chart(
    spec: ComputeChartSpec, out_dir: Path, prefix: str = ""
) -> Optional[Path]:
    """The image, or None where `compute_chart_is_drawable` refuses it."""
    drawn = [
        (label, value)
        for label, value, in zip(spec.series, spec.values) if value is not None
    ]
    if not compute_chart_is_drawable(spec):
        return None
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    _register_font(matplotlib)

    figure, axes = plt.subplots(
        figsize=(8.0, max(2.2, 0.52 * len(drawn) + 1.4)), dpi=DPI,
    )
    figure.patch.set_facecolor(SURFACE)
    axes.set_facecolor(SURFACE)

    # Top to bottom in the order the comparison declares its variants, and each keeps
    # the colour it carries as a series in the score charts.
    positions = list(range(len(drawn)))[::-1]
    kept = [index for index, value in enumerate(spec.values) if value is not None]
    if spec.components:
        _draw_cost_stack(axes, spec, positions, kept)
    else:
        axes.barh(
            positions, [value for _, value in drawn], height=0.58, linewidth=0,
            color=[SERIES_COLOURS[index % len(SERIES_COLOURS)] for index in kept],
        )
    largest = max(value for _, value in drawn)
    template = _compute_value_format(largest)
    for position, (_, value) in zip(positions, drawn):
        axes.text(
            value + largest * 0.015, position, template.format(value),
            va="center", ha="left", fontsize=7.5, color=TEXT_SECONDARY,
        )

    _style_compute_axes(axes, spec, positions, [label for label, _ in drawn], largest)
    if spec.components:
        # Above the plot rather than below it: a horizontal chart's own labels and axis
        # title already occupy everything under the bars.
        _place_legend(
            axes, columns=len(spec.components), below=0.0, above_plot=True,
        )
    figure.suptitle(spec.title, x=0.012, y=1.0, ha="left", fontsize=12.5,
                    color=TEXT_PRIMARY, fontweight="semibold")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{prefix}{spec.filename}"
    figure.savefig(
        path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.3,
        metadata={"Software": None, "Creation Time": None},
    )
    plt.close(figure)
    return path


def _draw_cost_stack(axes, spec: "ComputeChartSpec", positions, kept) -> None:
    """One bar per variant, segmented by what the cost is made of.

    Here the colour says which part rather than which variant, because that is what the
    segments differ by; the variant is the axis label beside them. A 2px gap keeps two
    segments from reading as one block.
    """
    left = [0.0] * len(kept)
    for component, values in zip(spec.components, spec.component_values):
        widths = [values[index] or 0.0 for index in kept]
        axes.barh(
            positions, widths, left=left, height=0.58, linewidth=0,
            label=component, color=COST_COMPONENT_COLOURS[
                spec.components.index(component) % len(COST_COMPONENT_COLOURS)
            ],
        )
        left = [start + width for start, width in zip(left, widths)]


def _style_compute_axes(axes, spec, positions, labels, largest: float) -> None:
    axes.set_yticks(positions)
    axes.set_yticklabels(labels, fontsize=8, color=TEXT_SECONDARY)
    axes.set_xlabel(spec.caption, fontsize=8.5, color=TEXT_SECONDARY)
    axes.set_xlim(0, largest * 1.16)
    axes.tick_params(axis="both", length=0, colors=TEXT_SECONDARY, labelsize=8)
    axes.set_axisbelow(True)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.grid(axis="y", visible=False)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)


def fields_chart_specs(
    chart: FieldsChartConfig,
    labels: Sequence[str],
    overall_rows: Sequence[GridRow],
) -> List[ChartSpec]:
    """The declared rows side by side, drawn across the fields rather than corpora.

    The values are the overall table's own cells, so this says which fields a difference
    reaches while the per-corpus charts say where it lives.
    """
    found = [_overall_row(overall_rows, key) for key in chart.rows]
    missing = [
        f"{field} ({method}, {scope or 'headline'})"
        for (field, method, scope), row in zip(chart.rows, found) if row is None
    ]
    if missing:
        raise SelectionError(
            "Nothing to chart for " + "; ".join(missing)
            + ". A chart draws a row the tables show."
        )
    rows = [row for row in found if row is not None]
    scopes = {row.scope for row in rows}
    return [ChartSpec(
        field=rows[0].field, method=rows[0].method,
        scope=rows[0].scope if len(scopes) == 1 else SCOPE_MIXED,
        n_docs=max(row.n_docs for row in rows),
        corpora=tuple(row.field for row in rows),
        group_labels=tuple(_fields_chart_group(chart, row, len(scopes) > 1) for row in rows),
        series=tuple(labels),
        values=tuple(
            tuple(row.values[index] for row in rows) for index in range(len(labels))
        ),
        title_override=chart.title,
        name=_chart_name(chart),
    )]


def _chart_name(chart: FieldsChartConfig) -> str:
    """A filename that says what the chart is, so a published asset is identifiable."""
    if chart.title:
        slug = re.sub(r"[^a-z0-9]+", "-", chart.title.lower()).strip("-")
        if slug:
            return slug[:60]
    return "-".join(field for field, _, _ in chart.rows)[:60]


def _overall_row(rows: Sequence[GridRow], key) -> Optional[GridRow]:
    field, method, scope = key
    return find_row(rows, field, method, scope)


def _fields_chart_group(chart: FieldsChartConfig, row: GridRow, mixed_scopes: bool) -> str:
    """The field, plus the method or scope only where the chart mixes them."""
    name = field_label(row.field)
    if len({method for _, method, _ in chart.rows}) > 1:
        name += f" ({row.method})"
    if mixed_scopes:
        name += f" [{row.scope}]"
    return name


def compute_chart_specs(
    chart: ComputeChartConfig,
    labeled_costs: Sequence[Tuple[str, dict]],
    labeled_usage: Optional[Sequence[Tuple[str, dict]]] = None,
) -> List[ComputeChartSpec]:
    from benchmarks.report_cost import (  # pylint: disable=import-outside-toplevel
        DEFAULT_CPU_USD_PER_HOUR,
        compute_metric,
    )
    usage_by_label = dict(labeled_usage or [])
    rate = chart.cpu_usd_per_hour or DEFAULT_CPU_USD_PER_HOUR
    priced = chart.metric == "estimated_cost_per_1k"
    components: Tuple[str, ...] = ()
    component_values: Tuple[Tuple[Optional[float], ...], ...] = ()
    if priced:
        from benchmarks.report_cost import (  # pylint: disable=import-outside-toplevel
            COST_COMPONENTS,
            estimated_cost_components,
        )
        parts = [
            estimated_cost_components(cost, usage_by_label.get(label) or {}, rate)
            for label, cost in labeled_costs
        ]
        # Only the parts something actually spent, so a comparison with no LLM in it
        # does not carry a legend entry for one.
        components = tuple(
            name for name in COST_COMPONENTS if any(name in part for part in parts)
        )
        component_values = tuple(
            tuple(part.get(name) for part in parts) for name in components
        )
    return [ComputeChartSpec(
        metric=chart.metric,
        series=tuple(label for label, _ in labeled_costs),
        values=tuple(
            compute_metric(cost, chart.metric, usage_by_label.get(label), rate)
            for label, cost in labeled_costs
        ),
        title_override=chart.title,
        rate=rate if priced else None,
        components=components if len(components) > 1 else (),
        component_values=component_values if len(components) > 1 else (),
    )]
