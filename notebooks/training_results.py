import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import json
    import tomllib

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd

    from rloops_llm_research.finetuning.provenance import DEFAULT_CONFIG, load_config

    return DEFAULT_CONFIG, json, load_config, mo, pd, plt, tomllib


@app.cell
def _(DEFAULT_CONFIG, load_config, mo):
    _, _experiment_config, run_dir = load_config(DEFAULT_CONFIG)
    expected_folds = _experiment_config["split"]["n_folds"]
    refresh = mo.ui.run_button(label="Обновить результаты")
    mo.vstack([mo.md("# Дообучение DNABERT-2 на chr14"), mo.md(f"Данные из `{run_dir}`."), refresh])
    return expected_folds, refresh, run_dir


@app.cell
def _(json, mo, pd, refresh, run_dir, tomllib):
    refresh.value
    _summary_path = run_dir / "dataset_summary.json"
    _config_path = run_dir / "config.toml"
    mo.stop(not (_summary_path.is_file() and _config_path.is_file()),
            mo.md("Сводка подготовки выборки появится после стадии `prepare`."))
    _summary = json.loads(_summary_path.read_text())
    _config = tomllib.loads(_config_path.read_text())
    _window, _training = _config["window"], _config["training"]
    mo.vstack([
        mo.md(f"**{_summary['chrom']}** · вход {_window['input_bp']} bp, центр {_window['center_bp']} bp "
              f"· {_summary['retained_windows']:,} пригодных окон после зазоров "
              f"· {_summary['selected_windows']:,} в выборке 1:{_config['split']['negative_ratio']}"),
        mo.md(f"DNABERT-2 `{_config['model']['revision'][:10]}` · "
              f"{_training['epochs']} эпох · LR энкодера {_training['encoder_lr']:g}, "
              f"LR головы {_training['head_lr']:g}"),
        mo.ui.table(pd.DataFrame(_summary["folds"])),
    ])
    return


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
def _(evaluations, expected_folds, mo, pd):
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

        Доступно фолдов — {len(evaluations)} из {expected_folds}. В main отношение позитивных окон к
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


@app.cell
def _(evaluations, expected_folds, histories, mo, pd):
    _states = []
    for _fold in range(1, expected_folds + 1):
        _history = histories.get(_fold)
        _states.append({
            "Фолд": _fold,
            "Эпохи с результатами": len(_history) if _history is not None else 0,
            "Тестовая оценка": "Есть" if _fold in evaluations else "Ожидается",
        })
    mo.vstack([
        mo.md("## Локальные результаты по фолдам"),
        mo.ui.table(pd.DataFrame(_states), selection=None),
    ])
    return


@app.cell
def _(evaluations, fold, mo, pd):
    _result = evaluations.get(int(fold.value))
    mo.stop(_result is None)
    _errors = _result.get("peak_errors")
    mo.stop(_errors is None)
    _labels = {
        "most_confident_missed_peak": "Пик с наименьшим максимальным скором среди пропущенных",
        "most_covered_peak": "Пик с наибольшей долей предсказанных позитивных bp",
        "highest_scoring_negative_window": "Негативное окно с наибольшим средним скором",
    }
    _examples = [
        {"Пример": _labels[key], **row}
        for key, row in _errors["examples"].items()
        if row is not None
    ]
    mo.vstack([
        mo.md("## Ошибки на тестовом фолде"),
        mo.ui.table(pd.DataFrame(_errors["length_quartiles"]).round(4), selection=None),
        mo.ui.table(pd.DataFrame(_examples).round(4), selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()
