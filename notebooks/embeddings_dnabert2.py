import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    from pathlib import Path
    import sys
    from collections import defaultdict
    from html import escape

    from rloops_llm_research.peaks import NARROWPEAK_COLUMNS, prepare_peak_table
    from rloops_llm_research.cutting import crop_around_summit
    from rloops_llm_research.sequences import attach_fasta
    from rloops_llm_research.model_inputs import SequenceDataset
    from rloops_llm_research.dnabert2_embeddings import OUTPUT_PATH, load_embeddings

    pca_seed = 2026

    def fit_pca(centered):
        torch.manual_seed(pca_seed)
        return torch.pca_lowrank(centered, q=8, center=False, niter=5)

    return (
        NARROWPEAK_COLUMNS,
        OUTPUT_PATH,
        Path,
        SequenceDataset,
        attach_fasta,
        crop_around_summit,
        defaultdict,
        escape,
        fit_pca,
        load_embeddings,
        mo,
        np,
        pd,
        plt,
        prepare_peak_table,
        sys,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Эмбеддинги DNABERT-2

    Один исходный пик соответствует одному примеру. Используем chr1-22, chrX, chrY.
    Метка общей группы ставится по перекрытию **исходных** пиков не менее
    25% длины каждого пика; затем длинные пики обрезаются до 2560 bp вокруг summit.
    Эмбеддинг: среднее последнего скрытого слоя по непустым токенам.
    Графики строятся по сохранённым эмбеддингам.
    """)
    return


@app.cell
def _(NARROWPEAK_COLUMNS, pd):
    s96_raw = pd.read_csv(
        "data/rlregions_S96.narrowPeak", sep="\t", header=None, names=NARROWPEAK_COLUMNS
    )
    drnh_raw = pd.read_csv(
        "data/rlregions_dRNH.narrowPeak", sep="\t", header=None, names=NARROWPEAK_COLUMNS
    )
    return drnh_raw, s96_raw


@app.cell
def _(drnh_raw, prepare_peak_table, s96_raw):
    peaks = prepare_peak_table(s96_raw, drnh_raw, shared_threshold=0.25)
    return (peaks,)


@app.cell
def _(pd, peaks):
    group_counts = pd.crosstab(peaks["group"], peaks["source"])
    group_counts
    return


@app.cell
def _(crop_around_summit, peaks):
    windows = crop_around_summit(peaks, max_bp=2560)
    return (windows,)


@app.cell
def _(attach_fasta, windows):
    examples = attach_fasta(windows, "data/hg38.fa")
    assert examples["sequence"].str.len().eq(examples["window_length"]).all()
    return (examples,)


@app.cell
def _(examples):
    lengths = examples.groupby("source")["window_length"].agg(["count", "min", "median", "max"])
    return (lengths,)


@app.cell
def _(lengths):
    lengths
    return


@app.cell
def _(SequenceDataset, examples):
    dataset = SequenceDataset(examples)
    assert len(dataset) == len(examples)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Эмбеддинги пиков

    `artifacts/dnabert2_embeddings.pt`: эмбеддинги и метаданные пиков.
    """)
    return


@app.cell
def _(OUTPUT_PATH, examples, load_embeddings, mo):

    mo.stop(not OUTPUT_PATH.exists(),
            mo.md("Эмбеддинги ещё не сохранены. После кластерного прогона откройте notebook снова."))
    embeddings, metadata = load_embeddings()
    expected = examples.drop(columns="sequence").reset_index(drop=True)
    check_columns = ["peak_id", "source", "group", "chr", "window_start", "window_end"]
    if not metadata[check_columns].equals(expected[check_columns]):
        raise ValueError("Сохранённые метаданные не совпадают с текущей подготовкой пиков")
    mo.md(f"Пики: **{len(metadata):,}**, размерность: **{embeddings.shape[1]}**.")
    return embeddings, metadata


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## PCA пиков

    Одна PCA для всех пиков. Знак осей произволен.
    """)
    return


@app.cell
def _(fit_pca, plt, torch):
    def project_pca(*batches, components=2):
        matrix = torch.cat(batches).float()
        matrix.sub_(matrix.mean(dim=0))
        _, values, axes = fit_pca(matrix)
        explained = (values[:components].square() / matrix.square().sum()).tolist()
        return (matrix @ axes[:, :components]).numpy(), explained

    def pca_figure(columns=1):
        size = (9, 7) if columns == 1 else (15, 5.5)
        fig, axes = plt.subplots(1, columns, figsize=size, layout="constrained", squeeze=False)
        fig.patch.set_facecolor("white")
        return fig, axes[0]

    def plot_pca(ax, layers, explained, title, *, axes=(0, 1), point_size=3):
        horizontal, vertical = axes
        ink = "#20252B"
        ax.set_facecolor("white")
        for points, label, color, alpha in layers:
            ax.scatter(
                points[:, horizontal], points[:, vertical], s=point_size, alpha=alpha,
                c=color, edgecolors="none", rasterized=True, label=f"{label} (n={len(points):,})",
            )
        ax.set_title(title, color=ink)
        for setter, component in ((ax.set_xlabel, horizontal), (ax.set_ylabel, vertical)):
            setter(f"PC{component + 1} · {explained[component]:.1%} дисперсии", color=ink)
        ax.tick_params(colors=ink)
        ax.grid(color="#E6E9ED", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(ink)
        ax.legend(frameon=False, markerscale=4, loc="best", labelcolor=ink)

    return pca_figure, plot_pca, project_pca


@app.cell
def _(metadata):
    source_styles = (
        ("S9.6", "S9.6", "#247BA0"),
        ("dRNH", "dRNH", "#E76F51"),
    )
    shared_styles = (
        ("S9.6_only", "S9.6-only", "#247BA0"),
        ("dRNH_only", "dRNH-only", "#E76F51"),
        ("shared", "shared ≥25%", "#7869AC"),
    )

    def peak_layers(coords, *, shared=False, alpha=0.35):
        column = "group" if shared else "source"
        styles = shared_styles if shared else source_styles
        if set(metadata[column]) != {value for value, _, _ in styles}:
            raise ValueError(f"Неожиданные метки в {column}")
        return [
            (coords[metadata[column].eq(value).to_numpy()], label, color, alpha)
            for value, label, color in styles
        ]

    return peak_layers, source_styles


@app.cell
def _(embeddings, pca_figure, peak_layers, plot_pca, project_pca):
    projection, explained = project_pca(embeddings, components=3)
    comparison_fig, (sources_ax, shared_ax) = pca_figure(2)
    plot_pca(sources_ax, peak_layers(projection), explained, "Исходные наборы")
    plot_pca(shared_ax, peak_layers(projection, shared=True), explained, "Группы по перекрытию")
    comparison_fig
    return explained, projection


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Дополнительные плоскости PCA

    PC1 × PC3 и PC2 × PC3 той же PCA.
    """)
    return


@app.cell
def _(explained, pca_figure, peak_layers, plot_pca, projection):
    alternative_fig, (pc13_ax, pc23_ax) = pca_figure(2)
    plot_pca(pc13_ax, peak_layers(projection), explained, "PC1 × PC3", axes=(0, 2))
    plot_pca(pc23_ax, peak_layers(projection), explained, "PC2 × PC3", axes=(1, 2))
    alternative_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Пики и случайные геномные негативы

    Негативы: 71 056 неперекрывающихся окон hg38 по 2 kb, выбранных после
    исключения окон с пиками S9.6/dRNH, ENCODE blacklist и >50% `N`.
    PCA рассчитывается отдельно для всех пиков с негативами, для S9.6 с
    негативами и для dRNH с негативами. Два графика общего набора используют
    одинаковые координаты и различаются окраской shared. Показаны PC1 × PC2.
    """)
    return


@app.cell
def _(Path, load_embeddings, mo):
    negative_path = Path("artifacts/dnabert2_negative_embeddings.pt")
    mo.stop(not negative_path.exists(), mo.md(
        "Эмбеддинги негативов ещё не сохранены; графики появятся после кластерного запуска."
    ))
    negative_embeddings, negative_metadata = load_embeddings(negative_path)
    if len(negative_metadata) != 71056 or not negative_metadata["source"].eq("negative").all():
        raise ValueError("Unexpected negative embeddings metadata")
    mo.md(f"Загружено **{len(negative_metadata):,}** негативов.")
    return (negative_embeddings,)


@app.cell
def _(
    embeddings,
    negative_embeddings,
    pca_figure,
    peak_layers,
    plot_pca,
    project_pca,
):
    combined_xy, combined_explained = project_pca(embeddings, negative_embeddings)
    peak_xy, negative_xy = combined_xy[:len(embeddings)], combined_xy[len(embeddings):]
    background = [(negative_xy, "Негативы", "#777777", 0.18)]
    combined_pca_fig, (combined_ax, combined_shared_ax) = pca_figure(2)
    plot_pca(combined_ax, background + peak_layers(peak_xy, alpha=0.3),
             combined_explained, "S9.6, dRNH и негативы")
    plot_pca(combined_shared_ax, background + peak_layers(peak_xy, shared=True, alpha=0.3),
             combined_explained, "Группы по перекрытию и негативы")
    combined_pca_fig
    return


@app.cell
def _(
    embeddings,
    metadata,
    negative_embeddings,
    pca_figure,
    plot_pca,
    project_pca,
    source_styles,
):
    pair_fig, pair_axes = pca_figure(2)
    for ax, (source, source_label, color) in zip(pair_axes, source_styles, strict=True):
        positives = embeddings[metadata["source"].eq(source).to_numpy(copy=True)]
        pair_xy, pair_explained = project_pca(positives, negative_embeddings)
        plot_pca(ax, [
            (pair_xy[len(positives):], "Негативы", "#777777", 0.18),
            (pair_xy[:len(positives)], source_label, color, 0.3),
        ], pair_explained, f"PCA: {source} и негативы")
    pair_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## PCA пиков и геномных аннотаций

    PCA и пределы осей рассчитаны по полным наборам. На графиках показана
    случайная выборка до 5 000 точек на группу для Z-DNA и GQ и до 1 500
    точек на группу для генных категорий и энхансеров. Seed: 2026.
    """)
    return


@app.cell
def _(
    Path,
    embeddings,
    load_embeddings,
    mo,
    np,
    peak_layers,
    plot_pca,
    project_pca,
):
    def plot_annotations(ax, annotations, title, *, max_points, alpha):
        directory = Path("artifacts/annotation_embeddings")
        missing = [key for key, _, _ in annotations if not (directory / f"{key}.pt").is_file()]
        mo.stop(bool(missing), mo.md(f"Нет файлов эмбеддингов: {', '.join(missing)}."))
        batches = [embeddings]
        for key, _, _ in annotations:
            vectors, records = load_embeddings(directory / f"{key}.pt")
            if records.empty or not records["source"].eq(key).all():
                raise ValueError(f"{key}: неожиданные метки эмбеддингов")
            batches.append(vectors)
        coords, variances = project_pca(*batches)
        offset = len(embeddings)
        layers = []
        for (_, label, color), batch in zip(annotations, batches[1:], strict=True):
            end = offset + len(batch)
            layers.append((coords[offset:end], label, color, alpha))
            offset = end
        layers += peak_layers(coords[:len(embeddings)], alpha=alpha)
        rng = np.random.default_rng(2026)
        sampled = []
        for points, label, color, opacity in layers:
            if len(points) > max_points:
                indices = rng.choice(len(points), max_points, replace=False)
                points = points[np.sort(indices)]
            sampled.append((points, label, color, opacity))
        plot_pca(ax, sampled, variances, title, point_size=5)
        ax.update_datalim(coords)
        ax.autoscale_view()
        for marker in ax.get_legend().legend_handles:
            marker.set_alpha(1)

    return (plot_annotations,)


@app.cell
def plot_flipons(pca_figure, plot_annotations):
    flipon_fig, (flipon_ax,) = pca_figure()
    plot_annotations(flipon_ax, (
        ("z_dna", "Z-DNABERT", "#6F4A8E"),
        ("gq", "GQ-DNABERT", "#428A63"),
    ), "Пики и предсказания Z-DNA / GQ", max_points=5_000, alpha=0.36)
    flipon_fig
    return


@app.cell
def plot_genomic_context(pca_figure, plot_annotations):
    context_fig, (genes_ax, enhancers_ax) = pca_figure(2)
    plot_annotations(genes_ax, (
        ("promoter", "Промоторы", "#6F4A8E"),
        ("exon", "Экзоны", "#428A63"),
        ("intron", "Интроны", "#B69900"),
    ), "Пики и генные категории", max_points=1_500, alpha=0.40)
    plot_annotations(enhancers_ax, (
        ("pELS", "pELS", "#6F4A8E"),
        ("dELS", "dELS", "#428A63"),
    ), "Пики и энхансеры", max_points=1_500, alpha=0.40)
    context_fig
    return


@app.cell
def _(Path, sys):
    sys.path.insert(0, str(Path("scripts").resolve()))
    from interval_overlap import count_hits, merge_intervals, read_intervals

    categories = {
        "promoter": "Promoter", "5utr": "5′UTR", "exon": "Exon",
        "intron": "Intron", "3utr": "3′UTR", "downstream": "Downstream",
        "distal_intergenic": "Distal intergenic",
        "pELS": "pELS", "dELS": "dELS",
    }
    annotation_paths = {
        key: Path("data/annotations/gencode_v50_basic") / f"{key}.bed"
        for key in categories if key not in ("pELS", "dELS")
    }
    annotation_paths.update({
        "pELS": Path("data/annotations/encode_v4_pELS.bed"),
        "dELS": Path("data/annotations/encode_v4_dELS.bed"),
    })
    return (
        annotation_paths,
        categories,
        count_hits,
        merge_intervals,
        read_intervals,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## PCA пиков по основной геномной категории

    Для каждого исходного пика берём наибольшее перекрытие с одной строкой BED.
    Категория присваивается при покрытии от 50% длины пика. При равном покрытии
    приоритет такой: 5′UTR, 3′UTR, pELS, dELS, промотор, downstream, экзон,
    интрон, дистальный межгенный участок. PCA рассчитана отдельно для каждого набора.
    """)
    return


@app.cell
def classify_peak_context(annotation_paths, metadata, np, read_intervals):
    from bisect import bisect_left, bisect_right
    from itertools import accumulate

    context_colors = {
        "5utr": "#1B9E77", "3utr": "#00A6D6", "pELS": "#E7298A",
        "dELS": "#A54A86", "promoter": "#D95F02", "downstream": "#A6761D",
        "exon": "#5B43B4", "intron": "#4477AA", "distal_intergenic": "#879900",
        "unassigned": "#888888",
    }
    def assign_context():
        best_bp = np.zeros(len(metadata), dtype=np.int64)
        assignments = np.full(len(metadata), "unassigned", dtype=object)
        overlaps = {}
        peak_lengths = (metadata["end"] - metadata["start"]).to_numpy()
        peak_intervals = list(metadata[["chr", "start", "end"]].itertuples(index=False, name=None))
        for category in context_colors:
            if category == "unassigned":
                continue
            hits = np.zeros(len(metadata), dtype=bool)
            raw, _, _ = read_intervals(annotation_paths[category])
            index = {}
            for chrom, intervals in raw.items():
                starts, ends = zip(*sorted(intervals), strict=True)
                index[chrom] = starts, ends, list(accumulate(ends, max))
            for row, (chrom, start, end) in enumerate(peak_intervals):
                if chrom not in index:
                    continue
                starts, ends, prefix_ends = index[chrom]
                first = bisect_right(prefix_ends, start)
                last = bisect_left(starts, end)
                hits[row] = first < last
                overlap = max(
                    (min(end, ends[i]) - max(start, starts[i]) for i in range(first, last)),
                    default=0,
                )
                if overlap > best_bp[row] and 2 * overlap >= peak_lengths[row]:
                    best_bp[row] = overlap
                    assignments[row] = category
            overlaps[category] = hits
            del raw, index
        return assignments, overlaps

    peak_context, context_overlaps = assign_context()
    return context_colors, context_overlaps, peak_context


@app.cell
def _(embeddings, metadata, peak_context, project_pca):
    context_projections = {}
    for context_source in ("dRNH", "S9.6"):
        source_mask = metadata["source"].eq(context_source).to_numpy(copy=True)
        source_coords, source_variance = project_pca(embeddings[source_mask])
        context_projections[context_source] = source_coords, source_variance, peak_context[source_mask]
    return (context_projections,)


@app.cell
def plot_peak_context(
    categories,
    context_colors,
    context_projections,
    pca_figure,
    plot_pca,
):
    context_by_source_fig, context_by_source_axes = pca_figure(2)
    for context_ax, (source_name, (coords, variance, labels)) in zip(
        context_by_source_axes, context_projections.items(), strict=True
    ):
        context_layers = [
            (coords[labels == category], categories.get(category, "Без класса"), color,
             0.18 if category == "unassigned" else 0.4)
            for category, color in reversed(context_colors.items())
            if (labels == category).any()
        ]
        plot_pca(context_ax, context_layers, variance, source_name)
    context_by_source_fig
    return


@app.cell
def peak_context_table(
    categories,
    context_colors,
    metadata,
    np,
    pd,
    peak_context,
):
    context_counts = pd.crosstab(peak_context, metadata["source"].to_numpy()).reindex(
        index=list(context_colors), columns=["dRNH", "S9.6"], fill_value=0,
    )
    def format_percentages(counts):
        total = int(counts.sum())
        units, remainders = np.divmod(counts.to_numpy() * 10_000, total)
        remaining = 10_000 - int(units.sum())
        units[np.argsort(-remainders, kind="stable")[:remaining]] += 1
        return [f"{value / 100:.2f}%" for value in units]

    context_percentages = pd.DataFrame({
        source: format_percentages(context_counts[source]) for source in context_counts
    })
    context_percentages.index = [categories.get(key, "Без класса") for key in context_counts.index]
    context_percentages.index.name = "Категория"
    context_percentages.reset_index()
    return


@app.cell(hide_code=True)
def _(mo):
    highlight_by_any_overlap = True

    rule = (
        "Выделены пики с пересечением категории от 1 bp. Один пик может "
        "выделяться в нескольких строках. «Без класса» относится к правилу 50%."
        if highlight_by_any_overlap
        else "Выделены пики, отнесённые к категории по правилу 50%."
    )
    mo.md(f"### Категории по отдельности\n\n{rule} Остальные пики показаны серым.")
    return (highlight_by_any_overlap,)


@app.cell
def _(
    categories,
    context_colors,
    context_overlaps,
    context_projections,
    highlight_by_any_overlap,
    metadata,
    pca_figure,
    plot_pca,
):
    def highlight_peak_context(category):
        fig, axes = pca_figure(2)
        label = categories.get(category, "Без класса")
        color = context_colors[category] if category != "unassigned" else "#333333"
        for ax, (source, (coords, variance, labels)) in zip(
            axes, context_projections.items(), strict=True
        ):
            highlighted = labels == category
            if highlight_by_any_overlap and category in context_overlaps:
                source_mask = metadata["source"].eq(source).to_numpy()
                highlighted = context_overlaps[category][source_mask]
            count = int(highlighted.sum())
            alpha = min(0.90, max(0.25, 30 / max(count, 1) ** 0.5))
            plot_pca(ax, [
                (coords[~highlighted], "Остальные", "#AAAAAA", 0.15),
                (coords[highlighted], label, color, alpha),
            ], variance, f"{source} · {label}")
            for marker in ax.get_legend().legend_handles:
                marker.set_alpha(1)
        return fig

    return (highlight_peak_context,)


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("5utr")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("3utr")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("pELS")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("dELS")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("promoter")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("downstream")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("exon")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("intron")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("distal_intergenic")
    return


@app.cell
def _(highlight_peak_context):
    highlight_peak_context("unassigned")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Геномные категории по четырём группам

    Доли исходных пиков с пересечением аннотации хотя бы на 1 bp.
    Семь геномных категорий: GENCODE v50 Basic. pELS и dELS: ENCODE SCREEN V4 (hg38).
    Категории перекрываются; сумма долей может превышать 100%.
    Shared: перекрытие ≥25% длины пика.
    """)
    return


@app.cell
def _(
    annotation_paths,
    categories,
    count_hits,
    defaultdict,
    escape,
    merge_intervals,
    metadata,
    mo,
    read_intervals,
):
    selections = {
        "S9.6 shared": metadata[(metadata["source"] == "S9.6") & (metadata["group"] == "shared")],
        "dRNH shared": metadata[(metadata["source"] == "dRNH") & (metadata["group"] == "shared")],
        "S9.6 only": metadata[metadata["group"] == "S9.6_only"],
        "dRNH only": metadata[metadata["group"] == "dRNH_only"],
    }
    queries = {}
    for label, table in selections.items():
        intervals = defaultdict(list)
        for chrom, start, end in table[["chr", "start", "end"]].itertuples(index=False, name=None):
            intervals[chrom].append((int(start), int(end)))
        queries[label] = intervals

    headers = list(selections)
    group_sizes = " · ".join(
        f"{escape(label)}: n={len(table):,}" for label, table in selections.items()
    )
    rows = []
    for key, label in categories.items():
        raw, _, _ = read_intervals(annotation_paths[key])
        annotation = {chrom: merge_intervals(rows) for chrom, rows in raw.items()}
        percentages = [
            f"{100 * count_hits(queries[name], annotation) / len(selections[name]):.2f}%"
            for name in selections
        ]
        rows.append((label, percentages))
    cell_style = "padding: 7px 10px; border-bottom: 1px solid #aaa5; white-space: nowrap;"
    heading = "<th style='" + cell_style + "text-align: left;'>Категория</th>" + "".join(
        f"<th style='{cell_style}text-align: right;'>{escape(header)}</th>" for header in headers
    )
    body = "".join(
        "<tr>" + f"<td style='{cell_style}'>{escape(label)}</td>" + "".join(
            f"<td style='{cell_style}text-align: right;'>{escape(value)}</td>" for value in percentages
        ) + "</tr>"
        for label, percentages in rows
    )
    mo.Html(
        "<div style='overflow-x: auto; max-width: 100%;'>"
        f"<p style='font-size: 0.8rem; margin: 0 0 8px;'>{group_sizes}</p>"
        f"<table style='border-collapse: collapse; width: 100%; font-size: 0.9rem;'>"
        f"<thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>"
    )
    return


if __name__ == "__main__":
    app.run()
