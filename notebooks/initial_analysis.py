import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from rloops_llm_research.intervals import CANONICAL_CHROMOSOMES, read_narrowpeak

    plt.style.use({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#20303d", "axes.titlecolor": "#20303d",
        "axes.labelcolor": "#20303d", "xtick.color": "#20303d",
        "ytick.color": "#20303d", "legend.labelcolor": "#20303d",
    })

    return CANONICAL_CHROMOSOMES, mo, np, pd, plt, read_narrowpeak


@app.cell
def _(mo):
    selection = mo.ui.dropdown(["S9.6", "dRNH"], value="S9.6", label="Консенсус")
    mo.vstack([mo.md("# Первичный анализ пиков RLBase"), selection])
    return (selection,)


@app.cell
def _(CANONICAL_CHROMOSOMES, read_narrowpeak, selection):
    stem = {"S9.6": "S96", "dRNH": "dRNH"}[selection.value]
    raw = read_narrowpeak(f"data/rlregions_{stem}.narrowPeak")
    data = raw.assign(length=raw.end - raw.start)
    primary = data[data.chrom.isin(CANONICAL_CHROMOSOMES)]
    return data, primary, raw


@app.cell
def _(data, mo, pd, primary, raw):
    summary = pd.DataFrame([
        {"Контиги": "Все", "Пики": len(data), "Суммарная длина, bp": data.length.sum()},
        {"Контиги": "chr1–22, chrX и chrY", "Пики": len(primary), "Суммарная длина, bp": primary.length.sum()},
    ])
    mo.vstack([mo.ui.table(raw.head()), mo.ui.table(summary), mo.md(", ".join(data.chrom.unique()))])
    return


@app.cell
def _(data, mo, raw, selection):
    if selection.value == "dRNH":
        _checks = [f"- `{column}` — {raw[column].eq(0).all()}"
                   for column in ("signalValue", "pValue", "qValue")]
        _checks.append(f"- `strand` везде `.` — {raw.strand.eq('.').all()}")
        mo.output.append(mo.md("Нулевые значения во всех строках\n\n" + "\n".join(_checks)))
    reference_length = 2560
    short_count = data.length.le(reference_length).sum()
    mo.output.append(mo.md(
        f"Длина до {reference_length} bp включительно у {short_count:,} пиков "
        f"({short_count / len(data):.2%}). 2560 bp — исторический ориентир для сравнения.  \n"
        f"Summit не указан у {data.peak.eq(-1).sum():,} пиков."
    ))
    return (reference_length,)


@app.cell
def _(data, plt, reference_length):
    q95 = data.length.quantile(0.95)
    fig, axis = plt.subplots(figsize=(8, 4), facecolor="white", layout="constrained")
    axis.hist(data.length[data.length <= q95], bins=20)
    axis.axvline(reference_length, color="firebrick", label="Условный порог 2560 bp")
    axis.set(title="Длины до 95-го перцентиля", xlabel="Длина, bp", ylabel="Число пиков")
    axis.legend()
    fig
    return


@app.cell
def _(data, np, plt, reference_length):
    fig_log, ax_log = plt.subplots(figsize=(8, 4), facecolor="white", layout="constrained")
    ax_log.hist(data.length, bins=np.logspace(2, 5, 60))
    ax_log.axvline(reference_length, color="firebrick", label="Условный порог 2560 bp")
    ax_log.set(xscale="log", title="Распределение длин", xlabel="Длина, bp", ylabel="Число пиков")
    ax_log.legend()
    fig_log
    return


@app.cell
def _(data, np, plt):
    fig_summit, ax_summit = plt.subplots(figsize=(8, 4), facecolor="white", layout="constrained")
    ax_summit.hist(data.peak / data.length, bins=np.linspace(0, 1, 50))
    ax_summit.set(title="Положение summit внутри пика", xlabel="Доля длины от начала пика", ylabel="Число пиков")
    fig_summit
    return


@app.cell
def _(data, plt):
    fig_ecdf, ax_ecdf = plt.subplots(figsize=(8, 4), facecolor="white", layout="constrained")
    ax_ecdf.ecdf(data.length)
    ax_ecdf.set(title="ECDF длин пиков", xscale="log", xlabel="Длина, bp", ylabel="Доля пиков")
    fig_ecdf
    return


@app.cell
def _(CANONICAL_CHROMOSOMES, plt, primary):
    fig_chrom, ax_chrom = plt.subplots(figsize=(8, 6), facecolor="white", layout="constrained")
    primary.chrom.value_counts().reindex(CANONICAL_CHROMOSOMES, fill_value=0).plot.barh(ax=ax_chrom)
    ax_chrom.set(title="Пики по основным хромосомам", xlabel="Число пиков", ylabel="Хромосома")
    fig_chrom
    return


@app.cell
def _(data, plt):
    fig_score, ax_score = plt.subplots(figsize=(8, 4), facecolor="white", layout="constrained")
    ax_score.hist(data.score, bins=20)
    ax_score.set(title="Распределение score", xlabel="score", ylabel="Число пиков")
    fig_score
    return


if __name__ == "__main__":
    app.run()
