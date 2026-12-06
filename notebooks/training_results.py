import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd

    return Path, json, mo, pd, plt


@app.cell
def _(Path, mo):
    run_dir = Path("artifacts/segmentation/drnh_chr14")
    refresh = mo.ui.run_button(label="Обновить результаты")
    mo.vstack([mo.md("# Дообучение DNABERT-2 на chr14"), mo.md(f"Данные из `{run_dir}`."), refresh])
    return refresh, run_dir


@app.cell
def _(json, pd, refresh, run_dir):
    refresh.value
    histories = {}
    evaluations = {}
    for _folder in sorted(run_dir.glob("fold_*")):
        _fold = int(_folder.name.removeprefix("fold_"))
        if (_folder / "history.csv").exists():
            histories[_fold] = pd.read_csv(_folder / "history.csv")
        if (_folder / "metrics.json").exists():
            evaluations[_fold] = json.loads((_folder / "metrics.json").read_text())
    return evaluations, histories


@app.cell
def _(histories, mo):
    mo.stop(not histories, mo.md("Здесь появятся кривые обучения после первой завершённой эпохи."))
    fold = mo.ui.dropdown(list(map(str, histories)), value=str(min(histories)), label="Тестовый фолд")
    fold
    return (fold,)


@app.cell
def _(fold, histories, mo, plt):
    _history = histories[int(fold.value)]
    _best = _history.loc[_history.validation_ap.idxmax()]
    _ink = "#20303d"
    with plt.rc_context({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": _ink,
        "axes.labelcolor": _ink, "text.color": _ink, "xtick.color": _ink,
        "ytick.color": _ink, "legend.labelcolor": _ink, "axes.titlecolor": _ink,
    }):
        _fig, (_loss, _ap) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
        for _name, _color in [("train", "#2963a1"), ("validation", "#b95128")]:
            _loss.plot(_history.epoch, _history[f"{_name}_loss"], "o-", color=_color, label=_name)
        _loss.legend(frameon=False)
        _loss.set_title("BCE на центральных позициях")
        _ap.plot(_history.epoch, _history.validation_ap, "o-", color="#12796c")
        _ap.set_title("Average Precision на validation")
        for _ax in (_loss, _ap):
            _ax.axvline(_best.epoch, color=_ink, linestyle=":", linewidth=1)
            _ax.set(xlabel="Эпоха", xticks=_history.epoch)
            _ax.spines[["top", "right"]].set_visible(False)
        plt.close(_fig)
    mo.vstack([
        mo.md(f"Лучшая эпоха среди завершённых — **{int(_best.epoch)}**, AP **{_best.validation_ap:.4f}**."),
        _fig, mo.ui.table(_history, pagination=False),
    ])
    return


@app.cell
def _(evaluations, mo, pd):
    mo.stop(not evaluations, mo.md("Тестовые метрики появятся после отдельного запуска оценки."))
    _rows = []
    _thresholds = []
    for _fold, _result in evaluations.items():
        _thresholds.append(dict(fold=_fold, epoch=_result["best_epoch"], **_result["validation"]["threshold"]))
        for _sample in ("main", "full"):
            for _model in ("model", "gc_baseline"):
                _rows.append(dict(fold=_fold, sample=_sample, model=_model,
                                  **_result["test"][_sample][_model]))
    _table = pd.DataFrame(_rows)
    _summary = _table.drop(columns="fold").groupby(["sample", "model"]).agg(["mean", "std"])
    _summary.columns = ["_".join(pair) for pair in _summary.columns]
    mo.vstack([
        mo.md(f"""## Оценка по нуклеотидам

        Доступно фолдов — {len(evaluations)} из 5. В main отношение позитивных окон к
        негативным равно 1:2. Full охватывает все пригодные окна тестового фолда.
        Метки соответствуют консенсусу dRNH. В сводке каждый фолд имеет одинаковый вес.
        Выборочное стандартное отклонение определено от двух фолдов.
        """),
        mo.ui.table(_table.round(5), pagination=False),
        mo.ui.table(_summary.reset_index().round(5), pagination=False),
        mo.md("### Порог максимального F1 на validation"),
        mo.md("В таблице f1 — максимум на validation выбранной эпохи, f1_gain — выигрыш относительно порога 0,5. Для тестовых метрик используем 0,5."),
        mo.ui.table(pd.DataFrame(_thresholds).round(5), pagination=False),
    ])
    return


if __name__ == "__main__":
    app.run()
