from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (  # noqa: E402
    FEATURES_TABLE,
    ID_COLUMN,
    MODEL_DIR,
    RAW_TARGET_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    quote_table_name,
)
from app.database.database import engine  # noqa: E402


METADATA_COLUMNS = {
    ID_COLUMN,
    TIMESTAMP_COLUMN,
    TARGET_COLUMN,
    RAW_TARGET_COLUMN,
    "wellbeing_score",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Створити звіти моніторингу Evidently для лабораторної роботи 5.")
    parser.add_argument(
        "--run-id",
        help="Ідентифікатор запуску тренування. За замовчуванням використовується останній запуск із source='train'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Папка для HTML-звітів.",
    )
    return parser.parse_args()


def choose_run_id(connection, requested_run_id: str | None) -> str:
    if requested_run_id:
        return requested_run_id
    result = connection.execute(text(
        """
        SELECT run_id
        FROM public.predictions
        WHERE source = 'train'
        GROUP BY run_id
        ORDER BY MAX(created_at) DESC
        LIMIT 1
        """
    )).scalar_one_or_none()
    if result is None:
        raise RuntimeError(
            "У public.predictions не знайдено прогнозів для навчальних даних. "
            "Спочатку викличте POST /train-model."
        )
    return str(result)


def load_feature_table(connection) -> pd.DataFrame:
    data = pd.read_sql(text(f"SELECT * FROM {quote_table_name(FEATURES_TABLE)}"), connection)
    if data.empty:
        raise RuntimeError(f"Таблиця ознак {FEATURES_TABLE} порожня.")
    if ID_COLUMN not in data.columns:
        raise RuntimeError(f"Таблиця ознак має містити колонку {ID_COLUMN!r}.")
    if TIMESTAMP_COLUMN not in data.columns:
        raise RuntimeError(f"Таблиця ознак має містити колонку {TIMESTAMP_COLUMN!r}.")
    data[ID_COLUMN] = data[ID_COLUMN].astype(str)
    return data


def load_training_source_ids(connection, run_id: str) -> set[str]:
    ids = pd.read_sql(
        text(
            "SELECT DISTINCT source_id FROM public.predictions "
            "WHERE source = 'train' AND run_id = :run_id"
        ),
        connection,
        params={"run_id": run_id},
    )
    return set(ids["source_id"].dropna().astype(str))


def _payload_as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def load_current_rows(connection, run_id: str) -> pd.DataFrame:
    rows = pd.read_sql(
        text(
            """
            SELECT
                p.source_id,
                p.source_timestamp,
                p.actual_label,
                p.predicted_label,
                p.predicted_category,
                p.predicted_probability,
                ii.received_at,
                ii.parameters
            FROM public.predictions AS p
            JOIN public.inference_inputs AS ii ON ii.prediction_id = p.id
            WHERE p.source = 'inference' AND p.run_id = :run_id
            ORDER BY ii.received_at, ii.id
            """
        ),
        connection,
        params={"run_id": run_id},
    )
    if rows.empty:
        return pd.DataFrame()

    flattened: list[dict[str, Any]] = []
    for record in rows.to_dict(orient="records"):
        payload = _payload_as_dict(record.get("parameters"))
        input_features = payload.get("features")
        if not isinstance(input_features, dict):
            input_features = {}
        timestamp = payload.get("timestamp") or record.get("source_timestamp") or record.get("received_at")
        flattened.append({
            ID_COLUMN: str(record.get("source_id") or payload.get("source_id") or ""),
            TIMESTAMP_COLUMN: timestamp,
            "__actual_label": record.get("actual_label"),
            "__predicted_label": record.get("predicted_label"),
            "__predicted_category": record.get("predicted_category"),
            "__predicted_probability": record.get("predicted_probability"),
            **input_features,
        })
    return pd.DataFrame(flattened)


def target_column_name(data: pd.DataFrame) -> str | None:
    if TARGET_COLUMN in data.columns:
        return TARGET_COLUMN
    if RAW_TARGET_COLUMN in data.columns:
        return RAW_TARGET_COLUMN
    return None


def _target_value(value: Any, target_name: str | None) -> Any:
    if value is None or pd.isna(value):
        return None
    if target_name == TARGET_COLUMN:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return str(value)


def add_ground_truth(
    current: pd.DataFrame,
    all_features: pd.DataFrame,
    target_name: str | None,
    run_id: str,
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Використати збережені мітки або знайти їх у таблиці за ID джерела."""
    if current.empty or target_name is None:
        return current, {}

    target_lookup = dict(zip(
        all_features[ID_COLUMN].astype(str),
        all_features[target_name],
    ))
    current = current.copy()
    values: list[Any] = []
    for record in current.to_dict(orient="records"):
        from_table = target_lookup.get(str(record[ID_COLUMN]))
        actual = from_table if from_table is not None and not pd.isna(from_table) else record.get("__actual_label")
        values.append(_target_value(actual, target_name))
    current["__ground_truth"] = values

    # When only the original category text is available, the saved artifact can
    # map encoded model labels back to those category names for performance checks.
    label_to_code: dict[str, int] = {}
    artifact_path = MODEL_DIR / f"digital_wellbeing_{run_id}.joblib"
    if target_name == RAW_TARGET_COLUMN and artifact_path.exists():
        try:
            import joblib
            artifact = joblib.load(artifact_path)
            mapping = artifact.get("target_label_mapping", {})
            label_to_code = {str(label): int(code) for code, label in mapping.items()}
        except Exception:
            label_to_code = {}
    current["__ground_truth_code"] = current["__ground_truth"].map(
        lambda value: label_to_code.get(str(value)) if value is not None and label_to_code else (
            int(value) if value is not None and target_name == TARGET_COLUMN else None
        )
    )
    return current, label_to_code


def convert_clock_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ("first_screen_time", "last_screen_time"):
        if column in frame.columns:
            values = frame[column]
            numeric = pd.to_numeric(values, errors="coerce")
            non_null_count = int(values.notna().sum())
            if int(numeric.notna().sum()) == non_null_count:
                # Some dataset versions store these fields as numeric values
                # (for example, 0); parsing those as timedeltas turns them NaN.
                frame[column] = numeric
            else:
                parsed = pd.to_timedelta(values.astype("string"), errors="coerce")
                frame[column] = parsed.dt.total_seconds() / 60
    return frame


def align_feature_frames(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    excluded = set(METADATA_COLUMNS)
    excluded.update(
        column for column in reference.columns
        if column.endswith("__wellbeing_score")
    )
    excluded.update(column for column in current.columns if column.startswith("__"))

    feature_columns = [column for column in reference.columns if column not in excluded]
    feature_columns = [column for column in feature_columns if column in current.columns]
    if not feature_columns:
        raise RuntimeError("Не знайдено спільних ознак моделі в еталонній і поточній вибірках.")

    reference_aligned = convert_clock_columns(reference[feature_columns])
    current_aligned = convert_clock_columns(current[feature_columns])
    for column in feature_columns:
        ref_dtype = reference_aligned[column].dtype
        if pd.api.types.is_bool_dtype(ref_dtype):
            reference_aligned[column] = reference_aligned[column].astype("string")
            current_aligned[column] = current_aligned[column].astype("string")
        elif pd.api.types.is_numeric_dtype(ref_dtype):
            reference_aligned[column] = pd.to_numeric(reference_aligned[column], errors="coerce")
            current_aligned[column] = pd.to_numeric(current_aligned[column], errors="coerce")
        else:
            reference_aligned[column] = reference_aligned[column].astype("string")
            current_aligned[column] = current_aligned[column].astype("string")
    usable_columns = [
        column for column in feature_columns
        if reference_aligned[column].notna().any() and current_aligned[column].notna().any()
    ]
    dropped_columns = sorted(set(feature_columns) - set(usable_columns))
    if dropped_columns:
        print("Пропущено ознаки, порожні в еталонній або поточній вибірці: " + ", ".join(dropped_columns))
    reference_aligned = reference_aligned[usable_columns]
    current_aligned = current_aligned[usable_columns]
    if not usable_columns:
        raise RuntimeError("Для моніторингу не залишилося непорожніх спільних ознак.")
    return reference_aligned, current_aligned, usable_columns


def build_analysis_markdown(
    run_id: str,
    reference_count: int,
    current_count: int,
    feature_columns: list[str],
    target_name: str | None,
    labeled_count: int,
    output_paths: list[Path],
) -> str:
    lines = [
        "# Звіт про моніторинг моделі",
        "",
        f"- Ідентифікатор запуску: `{run_id}`",
        f"- Рядків в еталонному наборі: **{reference_count}**",
        f"- Рядків у поточному наборі: **{current_count}**",
        f"- Кількість ознак для порівняння: **{len(feature_columns)}**",
        "- Timestamp включено до обох наборів і нормалізовано до UTC.",
        f"- Цільова колонка: `{target_name or 'не знайдена'}`",
        f"- Записів поточного набору зі справжньою міткою: **{labeled_count}**",
        "",
        "## HTML-звіти",
        "",
    ]
    lines.extend(f"- `{path}`" for path in output_paths)
    lines.extend([
        "",
        "## Аналіз результатів",
        "",
        "- Виявлено дрейф даних: **[так/ні — заповнити за звітом про дрейф]**.",
        "- Ознаки з найбільшими змінами: **[вказати ознаки зі звіту]**.",
        "- Примітки щодо якості даних: **[вказати пропуски, сталі значення або інші проблеми]**.",
        "",
        "## Висновок",
        "",
        "[Опишіть, що показали звіти. Дрейф даних є приводом для перевірки, але сам по собі не доводить погіршення моделі.]",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with engine.connect() as connection:
        run_id = choose_run_id(connection, args.run_id)
        all_features = load_feature_table(connection)
        target_name = target_column_name(all_features)
        train_ids = load_training_source_ids(connection, run_id)
        reference = all_features[all_features[ID_COLUMN].isin(train_ids)].copy()
        if reference.empty:
            raise RuntimeError(f"Не знайдено рядків ознак для запуску тренування {run_id}.")
        reference = reference.drop_duplicates(subset=[ID_COLUMN], keep="last")
        current = load_current_rows(connection, run_id)

    if current.empty:
        raise RuntimeError(
            f"Не знайдено рядків прогнозування для run_id {run_id}. "
            "Після тренування надішліть один або кілька запитів до POST /predict і запустіть скрипт повторно."
        )
    if len(current) < 30:
        warnings.warn(
            f"Доступно лише {len(current)} запис(ів) у поточній вибірці. Оцінки дрейфу можуть бути нестабільними; "
            "зіберіть більше запитів прогнозування, перш ніж робити висновки.",
            stacklevel=1,
        )

    current, label_to_code = add_ground_truth(current, all_features, target_name, run_id)
    reference_aligned, current_aligned, feature_columns = align_feature_frames(reference, current)

    reference_report = reference_aligned.copy()
    current_report = current_aligned.copy()
    reference_report[TIMESTAMP_COLUMN] = pd.to_datetime(
        reference.loc[reference_report.index, TIMESTAMP_COLUMN],
        errors="coerce",
        utc=True,
    ).dt.tz_localize(None)
    current_report[TIMESTAMP_COLUMN] = pd.to_datetime(
        current.loc[current_report.index, TIMESTAMP_COLUMN],
        errors="coerce",
        utc=True,
    ).dt.tz_localize(None)
    if target_name:
        reference_target = reference[target_name].map(lambda value: _target_value(value, target_name))
        current_target = current.get("__ground_truth")
        if current_target is not None and current_target.notna().all():
            reference_report["target"] = reference_target.to_numpy()
            current_report["target"] = current_target.to_numpy()

    from evidently import Report
    from evidently.presets import DataDriftPreset, DataSummaryPreset

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
    short_run_id = run_id[:8]
    drift_path = args.output_dir / f"lab5_drijf_danyh_{short_run_id}_{stamp}.html"
    quality_path = args.output_dir / f"lab5_yakist_danyh_{short_run_id}_{stamp}.html"
    analysis_path = args.output_dir / f"lab5_pidsumok_{short_run_id}_{stamp}.md"

    if len(current_report) >= 30:
        drift_snapshot = Report([DataDriftPreset()]).run(
            current_data=current_report,
            reference_data=reference_report,
        )
        drift_snapshot.save_html(str(drift_path))
    else:
        drift_path.write_text(
            "<!doctype html><html lang=\"uk\"><meta charset=\"utf-8\"><title>Дрейф даних — недостатньо записів</title>"
            "<body><h1>Звіт про дрейф даних не розраховано</h1>"
            f"<p>Для поточної вибірки є лише {len(current_report)} запис(ів). "
            "Потрібно щонайменше 30 записів, щоб скрипт розрахував дрейф даних.</p>"
            "<p>Зробіть більше запитів до POST /predict для цього запуску моделі та повторіть команду. "
            "Поки що перегляньте звіт якості даних.</p></body></html>",
            encoding="utf-8",
        )

    quality_snapshot = Report([DataSummaryPreset()]).run(
        current_data=current_report,
        reference_data=None,
    )
    quality_snapshot.save_html(str(quality_path))

    current.attrs["reference_class_distribution"] = {}
    if target_name:
        ref_target = reference[target_name].dropna()
        cur_target = current.get("__ground_truth", pd.Series(dtype=object)).dropna()
        if not ref_target.empty and not cur_target.empty:
            print("Розподіл цільових класів в еталонній вибірці:")
            print(ref_target.value_counts(normalize=True).sort_index().round(4).to_string())
            print("Розподіл цільових класів у поточній вибірці:")
            print(cur_target.value_counts(normalize=True).sort_index().round(4).to_string())

    if "__ground_truth_code" in current.columns:
        labeled = current["__ground_truth_code"].notna()
        if labeled.any() and current.loc[labeled, "__predicted_label"].notna().all():
            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
            y_true = current.loc[labeled, "__ground_truth_code"].astype(int)
            y_pred = current.loc[labeled, "__predicted_label"].astype(int)
            print("Метрики класифікації для поточних записів із відомими мітками:")
            print(f"Точність (Accuracy):                {accuracy_score(y_true, y_pred):.4f}")
            print(f"Макроусереднений F1 (Macro F1):     {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
            print(f"Макроусереднена повнота (Recall):    {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
            print(f"Макроусереднена точність (Precision): {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
        else:
            print("Метрики класифікації пропущено: справжні мітки відомі не для всіх поточних записів.")

    labeled_count = int(current.get("__ground_truth", pd.Series(dtype=object)).notna().sum())
    analysis_path.write_text(
        build_analysis_markdown(
            run_id=run_id,
            reference_count=len(reference_report),
            current_count=len(current_report),
            feature_columns=feature_columns,
            target_name=target_name,
            labeled_count=labeled_count,
            output_paths=[drift_path, quality_path],
        ),
        encoding="utf-8",
    )

    print(f"Моніторинг запуску run_id: {run_id}")
    print(f"Рядків в еталонній вибірці: {len(reference_report)}")
    print(f"Рядків у поточній вибірці: {len(current_report)}")
    print(f"Порівняно ознак: {len(feature_columns)}")
    print(f"Звіт про дрейф даних: {drift_path}")
    print(f"Звіт про якість даних: {quality_path}")
    print(f"Markdown-підсумок: {analysis_path}")
    if len(current_report) < 30:
        print("Примітка: поточна вибірка мала, тому висновки про дрейф слід робити обережно.")


if __name__ == "__main__":
    main()
