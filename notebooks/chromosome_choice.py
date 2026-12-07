import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    return mo, np, pd, plt


@app.cell
def _():
    # Historical settings of this comparison, including the chr14 pilot.
    scan_window = {"input_bp": 2048, "center_bp": 1024}
    scan_split = {"n_folds": 5, "bins_per_fold": 4, "negative_ratio": 2, "seed": 42}
    return scan_split, scan_window


@app.cell
def _(mo, scan_split, scan_window):
    mo.md(f"""
    # Выбор хромосомы для дообучения на dRNH

    Сколько примеров даёт каждая хромосома при отношении позитивных окон
    к негативным 1:{scan_split["negative_ratio"]}? Сравниваем до разбиения на выборки.

    Входные файлы — [hg38 UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz)
    (распакованный FASTA с индексом samtools faidx) и
    [консенсус RLBase](https://rlbase-data.s3.amazonaws.com/misc/rlregions_dRNH.narrowPeak).
    Координаты отсчитываем от нуля, правую границу исключаем.

    Для расчёта берём полные входы длиной {scan_window["input_bp"]} bp с начала хромосомы через
    {scan_window["center_bp"]} bp. Исключаем входы с N, blacklist не применяем.
    Метка окна зависит только от центральных {scan_window["center_bp"]} bp.
    Пять равных по координатам частей нужны, чтобы увидеть локальную
    неоднородность. Это ещё не разбиение для обучения.
    """)
    return


@app.cell
def _():
    from rloops_llm_research.data.sources import REFERENCE, RLBASE_PEAKS
    from rloops_llm_research.intervals import CANONICAL_CHROMOSOMES, overlap_bounds, read_bed

    chroms = CANONICAL_CHROMOSOMES
    peaks = read_bed(RLBASE_PEAKS["dRNH"], chromosomes=chroms)
    return REFERENCE, chroms, overlap_bounds, peaks


@app.cell
def _():
    from rloops_llm_research.sequences import IndexedFasta
    from rloops_llm_research.finetuning.windows import make_windows
    from rloops_llm_research.finetuning.splits import assign_folds, balance_bins, peak_bin_edges
    return IndexedFasta, assign_folds, balance_bins, make_windows, peak_bin_edges


@app.cell
def _(np, overlap_bounds, peak_bin_edges, scan_window):
    def count_windows(windows, size, intervals, *, n_bins=None):
        valid = windows.loc[windows.valid_sequence]
        starts = valid.center_start.to_numpy()
        ends = valid.center_end.to_numpy()
        midpoints = (starts + ends) // 2
        bp = valid.positive_bp.to_numpy()
        positive = bp > 0
        counts = np.bincount(midpoints[positive] * 5 // size, minlength=5)
        summary = dict(
            peaks=len(intervals), median_bp=np.median(intervals.end - intervals.start),
            valid=len(valid), pos=int(counts.sum()), pos_bp=int(bp.sum()),
            blocks=" / ".join(map(str, counts)), min_block=int(counts.min()),
            excluded=len(windows) - len(valid),
        )
        if n_bins is None:
            return summary, None, None

        first, stop = overlap_bounds(starts, ends, intervals.start, intervals.end)
        boundaries = {
            "по координатам": (np.arange(n_bins + 1) * size + n_bins - 1) // n_bins,
            "по пикам": peak_bin_edges(
                starts, ends, intervals, size, n_bins,
                first_center=int(windows.center_start.iloc[0]), window_count=len(windows),
                step=scan_window["center_bp"],
            ),
        }
        bin_counts, peak_ids = {}, {}
        for scheme, cuts in boundaries.items():
            indices = np.searchsorted(cuts[1:-1], midpoints, side="right")
            pos_bp = np.zeros(n_bins, dtype=np.int64)
            np.add.at(pos_bp, indices, bp)
            bin_counts[scheme] = dict(
                bin=np.arange(1, n_bins + 1), start=cuts[:-1], end=cuts[1:],
                valid=np.bincount(indices, minlength=n_bins),
                pos=np.bincount(indices[positive], minlength=n_bins), pos_bp=pos_bp,
            )
            peak_ids[scheme] = [set() for _ in range(n_bins)]
            for peak_id, (left, right) in enumerate(zip(first, stop)):
                for idx in np.unique(indices[left:right]):
                    peak_ids[scheme][idx].add(peak_id)
        return summary, bin_counts, peak_ids

    return (count_windows,)


@app.cell
def _(IndexedFasta, REFERENCE, assign_folds, chroms, count_windows, make_windows, pd, peaks, scan_split, scan_window):
    bin_chroms = ("chr10", "chr14")
    _summaries = {}
    _bin_rows = []
    _peak_bin_rows = []
    bin_peak_ids = {}
    _n_bins = scan_split["n_folds"] * scan_split["bins_per_fold"]
    _center_bp = scan_window["center_bp"]
    _negative_ratio = scan_split["negative_ratio"]
    with IndexedFasta(REFERENCE) as _fa:
        for _chrom in chroms:
            _peaks = peaks.loc[peaks.chrom == _chrom]
            _size = _fa.index[_chrom][0]
            _windows = make_windows(
                _fa, _chrom, _peaks, strict_acgt=(_chrom == "chr14"), **scan_window,
            )
            _summary, _bins, _peak_ids = count_windows(
                _windows, _size, _peaks, n_bins=_n_bins if _chrom in bin_chroms else None,
            )
            _summaries[_chrom] = _summary
            if _bins is not None:
                _bin_rows.append(pd.DataFrame(dict(chrom=_chrom, **_bins["по координатам"])))
                _peak_bin_rows.append(pd.DataFrame(dict(chrom=_chrom, **_bins["по пикам"])))
                bin_peak_ids[_chrom] = _peak_ids
            if _chrom == "chr14":
                pilot_windows, _ = assign_folds(_windows, _peaks, _size, **scan_split)
    counts = pd.DataFrame.from_dict(_summaries, orient="index").rename_axis("chrom")
    counts["neg"] = counts.valid - counts.pos
    counts["sample"] = (1 + _negative_ratio) * counts.pos
    counts["enough"] = counts.neg >= _negative_ratio * counts.pos
    counts["natural_pct"] = 100*counts.pos_bp/(_center_bp*counts.valid)
    counts["sample_pct"] = 100*counts.pos_bp/(_center_bp*counts["sample"].where(counts.enough))
    genome_pct = 100 * counts.pos_bp.sum() / (_center_bp * counts.valid.sum())
    bins_table = pd.concat(_bin_rows, ignore_index=True)
    peak_bins_table = pd.concat(_peak_bin_rows, ignore_index=True)
    five_table = (
        bins_table.assign(bin=(bins_table.bin - 1) // scan_split["bins_per_fold"] + 1)
        .groupby(["chrom", "bin"], as_index=False)
        .agg(start=("start", "min"), end=("end", "max"), valid=("valid", "sum"),
             pos=("pos", "sum"), pos_bp=("pos_bp", "sum"))
    )
    _metrics = ["valid", "pos", "pos_bp"]
    for _table in (bins_table, five_table, peak_bins_table):
        _totals = _table.groupby("chrom")[_metrics].sum().loc[list(bin_chroms)]
        pd.testing.assert_frame_equal(_totals, counts.loc[list(bin_chroms), _metrics])
        _table["natural_pct"] = (
            100 * _table.pos_bp / (_center_bp * _table.valid.where(_table.valid > 0))
        )
    return bin_chroms, bin_peak_ids, bins_table, counts, five_table, genome_pct, peak_bins_table, pilot_windows


@app.cell
def _(genome_pct, mo):
    mo.md(f"""
    **По всем 24 хромосомам** доля позитивных нуклеотидов в пригодных центрах
    равна {genome_pct:.4f}%.

    * **pos, neg** — числа окон каждого класса. **sample** — сколько окон
      потребовалось бы при 1:2 со всеми позитивными окнами. **enough**
      проверяет наличие фона без возвращения.
    * **natural_pct, sample_pct** — процент позитивных нуклеотидов в центрах
      до и после отбора. У негативных окон вклад в числитель нулевой.
    * **blocks** — числа позитивных окон в пяти частях слева направо.
      **min_block** — наименьшее из пяти чисел. Один пик может давать несколько окон.
    * **peaks, median_bp** относятся ко всем исходным пикам хромосомы.
      **valid, excluded** — числа полных окон без N и с N.

    Размер выборки служит ориентиром для сравнения стоимости эпохи.
    После разделения блоков нужно пересчитать баланс на train.
    Скорость зависит также от числа BPE-токенов и оборудования.
    """)
    return


@app.cell
def _(counts, genome_pct, mo, plt):
    _distance = (counts.natural_pct - genome_pct).abs()
    _closest = _distance.nsmallest(3).index
    chrom_fig, _ax = plt.subplots(figsize=(11, 4), layout="constrained")
    _ink = "#20252B"
    chrom_fig.patch.set_facecolor("white")
    _ax.set_facecolor("white")
    _ax.bar(
        counts.index, counts.natural_pct,
        color=["#167a78" if _chrom in _closest else "#a5b4c5" for _chrom in counts.index],
    )
    _ax.axhline(
        genome_pct, color="#263648", linestyle="--",
        label=f"По всем 24 хромосомам · {genome_pct:.4f}%",
    )
    _ax.set(
        title="Доля позитивных нуклеотидов до отбора окон",
        ylabel="Позитивные нуклеотиды, %",
    )
    _ax.title.set_color(_ink)
    _ax.yaxis.label.set_color(_ink)
    _ax.xaxis.label.set_color(_ink)
    _ax.tick_params(colors=_ink)
    _ax.tick_params(axis="x", labelrotation=45)
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.spines[["bottom", "left"]].set_color(_ink)
    _ax.legend(frameon=False, loc="upper left", labelcolor=_ink)
    plt.close(chrom_fig)

    _rows = "\n".join(
        f"| {_chrom} | {counts.natural_pct.at[_chrom]:.4f}% | {_distance.at[_chrom]:.4f} |"
        for _chrom in _closest
    )
    mo.vstack([
        chrom_fig,
        mo.md(
            "Цветом выделены три хромосомы с наименьшим абсолютным отклонением "
            "от взвешенной полногеномной доли.\n\n"
            "| Хромосома | Доля до отбора | Отклонение, п. п. |\n"
            "|---|---:|---:|\n"
            + _rows
        ),
    ])
    return


@app.cell
def _(counts, mo):
    mo.ui.table(counts.reset_index().sort_values("sample").round(2), pagination=False)
    return


@app.cell
def _(plt):
    def plot_bins(table, bin_chroms, genome_pct, bin_label):
        n_bins = table.bin.max()
        fig, _axes = plt.subplots(
            2, 2, figsize=(12, 4.7), sharex=True, sharey="row", layout="constrained",
        )
        _ink = "#20252B"
        _color = "#167a78"
        fig.patch.set_facecolor("white")

        for _chrom, (_pct_ax, _pos_ax) in zip(bin_chroms, _axes.T):
            _bins = table[table.chrom == _chrom]
            _missing = _bins.valid == 0
            _present = _bins[~_missing]
            _zero = _present[_present.pos == 0]

            for _ax in (_pct_ax, _pos_ax):
                _ax.set_facecolor("white")
                _ax.set(xlim=(0.5, n_bins + 0.5), xticks=range(1, n_bins + 1))
                _ax.tick_params(colors=_ink, labelsize=8)
                _ax.spines[["top", "right"]].set_visible(False)
                _ax.spines[["bottom", "left"]].set_color(_ink)
                _ax.scatter(
                    _bins.loc[_missing, "bin"], [0] * int(_missing.sum()),
                    marker="x", color=_ink, s=22, zorder=3, clip_on=False,
                )

            _pct_ax.set_title(_chrom, color=_ink)
            _pct_ax.bar(_present.bin, _present.natural_pct, color=_color, width=0.72)
            _pct_ax.scatter(
                _zero.bin, _zero.natural_pct, color=_color, s=12, zorder=3, clip_on=False,
            )
            _pct_ax.axhline(genome_pct, color="#263648", linestyle="--", linewidth=1.2)

            _bars = _pos_ax.bar(_present.bin, _present.pos, color=_color, width=0.72)
            _pos_ax.bar_label(_bars, fmt="%d", padding=2, fontsize=7, color=_ink)
            _pos_ax.set_xlabel(bin_label, color=_ink)

        _axes[0, 0].set_ylabel("Позитивные нуклеотиды, %", color=_ink)
        _axes[1, 0].set_ylabel("Позитивные окна", color=_ink)
        _axes[0, 0].set_ylim(0, 1.08 * max(genome_pct, table.natural_pct.max()))
        _axes[1, 0].set_ylim(0, 1.16 * max(1, table.pos.max()))
        plt.close(fig)
        return fig

    return (plot_bins,)


@app.cell
def _(bin_chroms, bins_table, five_table, genome_pct, mo, plot_bins):
    five_fig = plot_bins(five_table, bin_chroms, genome_pct, "Зона")
    bins_fig = plot_bins(bins_table, bin_chroms, genome_pct, "Бин")
    mo.vstack([
        mo.md(f"""
        ## Распределение по chr10 и chr14

        Каждую хромосому делим на 20 равных по координатам бинов. Окно
        целиком относим к бину, в который попадает его середина.
        Объединяем по четыре соседних бина в зону и пересчитываем долю
        по суммарному числу пригодных центров. Пунктир показывает долю по всем
        24 хромосомам ({genome_pct:.4f}%). Крестик означает отсутствие
        пригодных окон. Точка на верхнем графике и подпись 0 на нижнем
        означают, что среди пригодных окон позитивных нет.
        """),
        mo.md("### Пять зон"),
        five_fig,
        mo.ui.table(five_table.round({"natural_pct": 4}), pagination=False),
        mo.md("### Двадцать бинов"),
        bins_fig,
        mo.ui.table(bins_table.round({"natural_pct": 4}), pagination=False),
    ])
    return bins_fig, five_fig


@app.cell
def _(balance_bins, bin_peak_ids, bins_table, mo, np, pd, peak_bins_table, scan_split, scan_window):
    def _coordinate_folds(bins):
        totals = np.zeros((scan_split["n_folds"], 2), dtype=int)
        labels = np.empty(len(bins), dtype=int)
        for row in bins.sort_values(["pos", "bin"], ascending=[False, True]).itertuples():
            f = min(range(scan_split["n_folds"]), key=lambda i: tuple(totals[i]))
            totals[f] += (row.pos, row.valid)
            labels[row.bin - 1] = f + 1
        return labels

    _rows = []
    for _scheme, _table in [("по координатам", bins_table), ("по пикам", peak_bins_table)]:
        for _chrom, _bins in _table.groupby("chrom", sort=False):
            _bins = _bins.sort_values("bin")
            if _scheme == "по пикам":
                _labels = balance_bins(_bins.valid.to_numpy(), scan_split["n_folds"], scan_split["bins_per_fold"])
            else:
                _labels = _coordinate_folds(_bins)
            for _f, _group in _bins.groupby(_labels):
                _numbers = _group.bin.tolist()
                _ids = set().union(*(bin_peak_ids[_chrom][_scheme][i-1] for i in _numbers))
                _rows.append(dict(
                    chrom=_chrom, scheme=_scheme, fold=_f, bins=", ".join(map(str, _numbers)),
                    peaks=len(_ids), **_group[["valid", "pos", "pos_bp"]].sum().to_dict(),
                ))

    fold_table = pd.DataFrame(_rows)
    fold_table["natural_pct"] = (
        100 * fold_table.pos_bp / (scan_window["center_bp"] * fold_table.valid.where(fold_table.valid > 0))
    )
    fold_table = fold_table[[
        "chrom", "scheme", "fold", "bins", "valid", "pos", "pos_bp", "natural_pct", "peaks",
    ]]
    mo.vstack([
        mo.md("""
        ### Пять фолдов до зазоров

        **По координатам.** Перебираем 20 равных бинов по убыванию `pos`,
        при равенстве по номеру бина. Каждый бин добавляем в фолд с наименьшим
        суммарным `pos`, при равенстве сравниваем `valid`, затем номер фолда.
        Число бинов в фолде может различаться.

        **По пикам.** Сортируем исходные пики по первому пригодному центру
        с перекрытием хотя бы на 1 bp и делим их на 20 последовательных групп,
        размеры которых отличаются максимум на один пик. Ставим границы между
        группами посередине на сетке центров, сохраняя порядок границ.
        Если первые центры пиков совпадают, разнести их по границе нельзя.
        Перебираем бины по убыванию `valid`, при равенстве по номеру бина.
        Добавляем бин в фолд с наименьшим суммарным `valid` среди тех, где
        меньше четырёх бинов. При равенстве выбираем фолд с меньшим номером.

        `peaks` — число разных исходных пиков, которые перекрывают хотя бы на
        1 bp пригодный центр в фолде. До введения зазоров один пик может
        учитываться в нескольких фолдах.
        """),
        mo.ui.table(fold_table.round({"natural_pct": 4}), pagination=False),
    ])
    return (fold_table,)


@app.cell
def _(mo, np, pilot_windows, scan_window):
    _eligible = pilot_windows.loc[pilot_windows.valid_sequence]
    _removed = _eligible.loc[_eligible.boundary_excluded]
    chr14_windows = (
        _eligible.loc[~_eligible.boundary_excluded, ["input_start", "input_end", "fold", "positive_bp"]]
        .rename(columns={"input_start": "start", "input_end": "end", "positive_bp": "pos_bp"})
        .reset_index(drop=True)
    )
    _changes = np.flatnonzero(np.diff(chr14_windows.fold))
    _gaps = np.diff(chr14_windows.start)[_changes] - scan_window["input_bp"]
    _after = chr14_windows.groupby("fold").agg(
        valid=("start", "size"), pos=("pos_bp", lambda x: (x > 0).sum()), pos_bp=("pos_bp", "sum")
    )
    _after["natural_pct"] = 100 * _after.pos_bp / (scan_window["center_bp"] * _after.valid)
    mo.vstack([
        mo.md(f"""
        ### chr14 после удаления пограничных окон

        На каждой границе разных фолдов исключаем по одному пригодному окну
        с каждой стороны. Границ — {len(_changes)}, удалено окон — {len(_removed)},
        из них позитивных — {(_removed.positive_bp > 0).sum()}.
        Минимальный зазор между полными входами разных фолдов — {_gaps.min()} bp.
        Проверено, что ни один пик dRNH не пересекает входы разных фолдов.
        В таблице приведены все оставшиеся окна до отбора 1:2.
        """),
        mo.ui.table(_after.reset_index().round(4)),
    ])
    return (chr14_windows,)


if __name__ == "__main__":
    app.run()
