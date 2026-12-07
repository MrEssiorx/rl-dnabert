import marimo

__generated_with = "0.25.1"
app = marimo.App(layout_file="layouts/comparison.grid.json")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib
    import numpy as np

    from rloops_llm_research.intervals import read_narrowpeak

    matplotlib.style.use('default')
    return np, pd, plt, read_narrowpeak


@app.cell
def _(read_narrowpeak):
    data_s96 = read_narrowpeak("data/rlregions_S96.narrowPeak")
    data_s96["length"] = data_s96["end"] - data_s96["start"]
    return (data_s96,)


@app.cell
def _(read_narrowpeak):
    data_drnh = read_narrowpeak("data/rlregions_dRNH.narrowPeak")
    data_drnh["length"] = data_drnh["end"] - data_drnh["start"]
    return (data_drnh,)


@app.cell
def _(data_drnh, data_s96, plt):
    plt.figure(figsize=(10, 6))
    # xs = range(0, 3000)
    # ys_s96 = [(data_s96['score'] < x).sum() / len(data_s96) for x in xs]
    # ys_drnh = [(data_drnh['score'] < x).sum() / len(data_drnh) for x in xs]
    # plt.plot(xs, ys_s96, label='s9.6')
    # plt.plot(xs, ys_drnh, label='dRNH')
    plt.ecdf(data_s96["score"], label="s9.6")
    plt.ecdf(data_drnh["score"], label="dRNH")
    plt.legend()
    plt.title("score, ecdf")
    plt.ylim(0, 1)
    plt.xlim(0, 1500)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Эта картинка выглядет немного пугающе -- похоже, что некоторый загадочный `score` у dRNH ощутимо хуже чем у S9.6? Действительно ли это говорит о худшем качестве этой сборки?
    """)
    return


@app.cell
def _(data_s96, np):
    print("Корреляция score в S9.3 с lenght, length**0.5, length**0.4")
    print(np.corrcoef((data_s96["score"], data_s96["length"], data_s96["length"] ** 0.5), data_s96["length"] ** 0.4)[0][1:])
    return


@app.cell
def _(data_drnh, np):
    print("Корреляция score в dRNH с lenght, length**0.5, length**0.4")
    print(np.corrcoef((data_drnh["score"], data_drnh["length"], data_drnh["length"] ** 0.5), data_drnh["length"] ** 0.4)[0][1:])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Полученный прежде факт: участки, находимые S9.6 в среднем **значительно** длиннее, чем находимые dRNH. Логичной гипотезой является тогда что длина участка и его `score` коррелируют, что подтверждается!
    """)
    return


@app.cell
def _(data_drnh, data_s96, plt):
    plt.figure(figsize=(10, 6))
    plt.ecdf(data_s96["length"], label="s9.6")
    plt.ecdf(data_drnh["length"], label="dRNH")
    plt.legend()
    plt.title("length (logscale), ecdf")
    plt.xscale('log')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Пересечение пиков S9.6 и dRNH

    Координаты `.narrowPeak` — полуоткрытые интервалы `[start, end)`.
    Пересечение означает хотя бы 1 общий bp. Отдельно считаются все контиги
    и основные хромосомы chr1–22, chrX, chrY.
    """)
    return


@app.cell
def _(data_drnh, data_s96, pd):
    from rloops_llm_research.intervals import CANONICAL_CHROMOSOMES, find_overlaps, require_disjoint

    require_disjoint(data_s96)
    require_disjoint(data_drnh)

    def summarize(s96, drnh, label):
        pairs = find_overlaps(s96, drnh)
        shared = int(pairs.bp.sum())
        union = int(s96.length.sum() + drnh.length.sum()) - shared
        return dict(group=label, s96_peaks=len(s96), drnh_peaks=len(drnh),
                    s96_with_overlap=pairs["query"].nunique(), drnh_with_overlap=pairs.target.nunique(),
                    overlapping_pairs=len(pairs), shared_bp=shared,
                    union_bp=union, jaccard_bp=shared / union), pairs

    primary_s96 = data_s96[data_s96.chrom.isin(CANONICAL_CHROMOSOMES)]
    primary_drnh = data_drnh[data_drnh.chrom.isin(CANONICAL_CHROMOSOMES)]
    all_summary, _ = summarize(data_s96, data_drnh, "all contigs")
    _primary_summary, primary_pairs = summarize(primary_s96, primary_drnh, "chr1-22, chrX, chrY")
    overlap_summary = pd.DataFrame([all_summary, _primary_summary])
    return CANONICAL_CHROMOSOMES, overlap_summary, primary_drnh, primary_pairs, primary_s96


@app.cell
def _(overlap_summary):
    overlap_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Насколько перекрыт каждый пик

    Только chr1–22, chrX, chrY. Для каждого пика складываем все основания,
    общие с пиками другого набора, и делим на **длину этого пика**.
    Пик считается один раз на каждом пороге; процент в таблице — доля от
    **всех пиков своего набора** на выбранных хромосомах.
    """)
    return


@app.cell
def _(np, overlap_summary, pd, primary_drnh, primary_pairs, primary_s96):
    def coverages(table, side):
        lengths = table.length.to_numpy()
        covered = np.zeros(len(lengths), dtype=np.int64)
        np.add.at(covered, primary_pairs[side].to_numpy(), primary_pairs.bp.to_numpy())
        return list(zip(covered, lengths, strict=True))

    s96_coverages = coverages(primary_s96, "query")
    drnh_coverages = coverages(primary_drnh, "target")

    primary_summary = overlap_summary.loc[overlap_summary["group"] == "chr1-22, chrX, chrY"].iloc[0]
    assert all(0 <= covered <= length for covered, length in s96_coverages + drnh_coverages)
    assert sum(covered for covered, _ in s96_coverages) == primary_summary["shared_bp"]
    assert sum(covered for covered, _ in drnh_coverages) == primary_summary["shared_bp"]
    assert sum(covered > 0 for covered, _ in s96_coverages) == primary_summary["s96_with_overlap"]
    assert sum(covered > 0 for covered, _ in drnh_coverages) == primary_summary["drnh_with_overlap"]

    threshold_rows = []
    for name, coverages in (("S9.6", s96_coverages), ("dRNH", drnh_coverages)):
        for threshold in (10, 25, 50):
            count = sum(100 * covered >= threshold * length for covered, length in coverages)
            threshold_rows.append({
                "набор": name,
                "перекрыто не менее": f"{threshold}% длины пика",
                "число пиков": count,
                "всего пиков": len(coverages),
                "доля набора, %": round(100 * count / len(coverages), 2),
            })
    overlap_thresholds = pd.DataFrame(threshold_rows)
    return drnh_coverages, overlap_thresholds, s96_coverages


@app.cell
def _(overlap_thresholds):
    overlap_thresholds
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Три группы для графика эмбеддингов

    Пик входит в общую группу, если с другим набором перекрыто **не менее 25%
    его собственной длины**. Поэтому два пересекающихся пика могут получить
    разные метки: порог проверяется отдельно для каждого пика.
    """)
    return


@app.cell
def _(drnh_coverages, pd, s96_coverages):
    s96_shared = sum(100 * covered >= 25 * length for covered, length in s96_coverages)
    drnh_shared = sum(100 * covered >= 25 * length for covered, length in drnh_coverages)
    embedding_groups = pd.DataFrame([
        {"группа": "только S9.6", "пиков S9.6": len(s96_coverages) - s96_shared,
         "пиков dRNH": 0, "всего пиков": len(s96_coverages) - s96_shared},
        {"группа": "только dRNH", "пиков S9.6": 0,
         "пиков dRNH": len(drnh_coverages) - drnh_shared,
         "всего пиков": len(drnh_coverages) - drnh_shared},
        {"группа": "общие", "пиков S9.6": s96_shared,
         "пиков dRNH": drnh_shared, "всего пиков": s96_shared + drnh_shared},
    ])
    assert embedding_groups["всего пиков"].sum() == len(s96_coverages) + len(drnh_coverages)
    return (embedding_groups,)


@app.cell
def _(embedding_groups):
    embedding_groups
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Геномные аннотации и внешние варианты

    Геномные категории построены по GENCODE v50 Basic (hg38).
    В каждой строке показана доля **пиков** с перекрытием аннотации хотя бы на
    1 bp; знаменатель — пики на chr1–22, chrX, chrY. Один пик может пересечь
    несколько категорий. pELS и dELS — кандидатные энхансерные элементы ENCODE
    SCREEN Registry V4 (hg38). Z-DNA и GQ — опубликованные предсказания
    Z-DNABERT и GQ-DNABERT, переведённые из hg19 в hg38 через UCSC liftOver.
    Внешние наборы GWAS, GWAS ∩ QTL и OMIM появятся
    здесь после подготовки локальных BED-файлов по источникам Z-DNABERT.
    """)
    return


@app.cell
def _(CANONICAL_CHROMOSOMES, mo, primary_drnh, primary_s96):
    from pathlib import Path

    from rloops_llm_research.data.sources import ANNOTATION_PATHS
    from rloops_llm_research.intervals import covered_bp, read_bed

    annotation_paths = {
        {"z_dna": "Z-DNA", "gq": "GQ"}.get(key, key): path
        for key, path in ANNOTATION_PATHS.items()
    }
    annotation_paths.update({
        "GWAS": Path("data/annotations/gwas.bed"),
        "GWAS ∩ eQTL": Path("data/annotations/gwas_eqtl.bed"),
        "GWAS ∩ sQTL": Path("data/annotations/gwas_sqtl.bed"),
        "GWAS ∩ edQTL": Path("data/annotations/gwas_edqtl.bed"),
        "OMIM": Path("data/annotations/omim.bed"),
    })
    available = {name: path for name, path in annotation_paths.items() if path.is_file()}
    missing = [name for name in annotation_paths if name not in available]
    _labels = {
        "promoter": "Promoter", "5utr": "5′UTR", "exon": "Exon",
        "intron": "Intron", "3utr": "3′UTR", "downstream": "Downstream",
        "distal_intergenic": "Distal intergenic",
        "pELS": "Proximal enhancer-like (pELS)",
        "dELS": "Distal enhancer-like (dELS)", "GWAS": "GWAS",
        "Z-DNA": "Z-DNABERT: Z-DNA", "GQ": "GQ-DNABERT: GQ",
        "GWAS ∩ eQTL": "GWAS ∩ eQTL", "GWAS ∩ sQTL": "GWAS ∩ sQTL",
        "GWAS ∩ edQTL": "GWAS ∩ edQTL", "OMIM": "OMIM",
    }
    _lines = ["| Категория | S9.6 | dRNH |", "| --- | ---: | ---: |"]
    for _key, _path in available.items():
        _bed = read_bed(_path, chromosomes=CANONICAL_CHROMOSOMES)
        _s96 = 100 * (covered_bp(primary_s96, _bed) > 0).mean()
        _drnh = 100 * (covered_bp(primary_drnh, _bed) > 0).mean()
        _lines.append(f"| {_labels[_key]} | {_s96:.2f}% | {_drnh:.2f}% |")
    _note = ("\n\nПока нет локальных данных: " + ", ".join(_labels[_key] for _key in missing) + ".") if missing else ""
    mo.md("\n".join(_lines) + _note)
    return


if __name__ == "__main__":
    app.run()
