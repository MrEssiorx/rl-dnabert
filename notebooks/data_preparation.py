import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    from rloops_llm_research.data.fetch import FETCH_GROUPS, fetch_sources, prepare_reference, verify_rlbase_table
    from rloops_llm_research.data.flipons import prepare_flipons
    from rloops_llm_research.data.gencode import prepare_gencode
    from rloops_llm_research.data.sources import (
        ANNOTATION_PATHS, CONSENSUS_MANIFEST, REFERENCE, REFERENCE_INDEX, RLBASE_TABLE, SOURCE_GROUPS,
    )
    from rloops_llm_research.dnabert2 import MODEL_DIR

    return (
        ANNOTATION_PATHS, CONSENSUS_MANIFEST, FETCH_GROUPS, MODEL_DIR, REFERENCE,
        REFERENCE_INDEX, RLBASE_TABLE, SOURCE_GROUPS, fetch_sources, mo, pd,
        prepare_flipons, prepare_gencode, prepare_reference, verify_rlbase_table,
    )


@app.cell
def _(FETCH_GROUPS, mo):
    mo.output.append(mo.md("# Подготовка данных hg38"))
    fetch_form = mo.ui.dictionary({
        "group": mo.ui.dropdown(FETCH_GROUPS, value="peaks", label="Группа входов"),
        "verify_only": mo.ui.checkbox(value=True, label="Только проверить контрольные суммы"),
    }).form(submit_button_label="Выполнить")
    mo.output.append(fetch_form)
    return (fetch_form,)


@app.cell
def _(fetch_form, fetch_sources, mo, pd):
    mo.stop(fetch_form.value is None)
    _result = fetch_sources((fetch_form.value["group"],), verify_only=fetch_form.value["verify_only"])
    mo.ui.table(pd.DataFrame([
        {"Файл": str(path), "Результат": {"Verified": "Проверен", "Downloaded": "Скачан"}[status]}
        for path, status in _result.items()
    ]), selection=None)
    return ()


@app.cell
def _(mo):
    mo.output.append(mo.md("## Подготовленные входы"))
    transform_form = mo.ui.dropdown({
        "Распаковать и индексировать hg38": "reference",
        "Построить семь BED из GENCODE GTF": "gencode",
        "Перенести карты Z-DNA и GQ в hg38": "flipons",
        "Проверить локальную R-таблицу": "r-table",
    }, value="Проверить локальную R-таблицу", label="Операция").form(submit_button_label="Выполнить")
    mo.output.append(transform_form)
    return (transform_form,)


@app.cell
def _(mo, prepare_flipons, prepare_gencode, prepare_reference, transform_form, verify_rlbase_table):
    mo.stop(transform_form.value is None)
    _actions = {
        "reference": prepare_reference,
        "gencode": prepare_gencode,
        "flipons": prepare_flipons,
        "r-table": lambda: (verify_rlbase_table(),),
    }
    _outputs = _actions[transform_form.value]()
    mo.md("\n".join(f"- `{path}`" for path in _outputs))
    return


@app.cell
def _(mo):
    refresh = mo.ui.run_button(label="Обновить список файлов")
    refresh
    return (refresh,)


@app.cell
def _(
    ANNOTATION_PATHS, CONSENSUS_MANIFEST, MODEL_DIR, REFERENCE, REFERENCE_INDEX, RLBASE_TABLE,
    SOURCE_GROUPS, fetch_form, mo, pd, refresh, transform_form,
):
    refresh.value
    fetch_form.value
    transform_form.value
    _inputs = {path: f"fetch {group}" for group, files in SOURCE_GROUPS.items() for path in files}
    _inputs.update({
        MODEL_DIR / "pytorch_model.bin": "fetch model",
        REFERENCE: "reference",
        REFERENCE_INDEX: "reference",
        RLBASE_TABLE: "Локальная версия R-таблицы",
        CONSENSUS_MANIFEST: "Манифест RLBase и отдельные broadPeak",
        **{
            path: "flipons" if key in ("z_dna", "gq") else "gencode"
            for key, path in ANNOTATION_PATHS.items() if path not in _inputs
        },
    })
    mo.ui.table(pd.DataFrame([
        {"Файл": str(path), "Подготовка": source, "Локально": "Есть" if path.is_file() else "Отсутствует"}
        for path, source in _inputs.items()
    ]), selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Запуск из терминала

    Для первичного анализа достаточно двух narrowPeak из группы `peaks`.
    Для остальных исследований выбирайте нужные группы и преобразования.

    ```fish
    uv run python scripts/prepare_data.py fetch peaks genome gencode enhancers blacklist flipons model
    uv run python scripts/prepare_data.py reference
    uv run python scripts/prepare_data.py gencode
    uv run python scripts/prepare_data.py flipons
    ```

    GTF соответствует [GENCODE v50 Basic](https://www.gencodegenes.org/human/release_50.html).
    R-таблица нужна для отдельного просмотра метаданных. Манифест и соответствующие broadPeak нужны для анализа ширины консенсусов.
    """)
    return


if __name__ == "__main__":
    app.run()
