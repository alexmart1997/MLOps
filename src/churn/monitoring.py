"""ДЗ №4. Мониторинг CatBoost на размеченных пакетах данных о клиентах банка."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from threading import Event
from typing import Any

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from prometheus_client import CollectorRegistry, Gauge, start_http_server, write_to_textfile
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churn.config import Config
from churn.data import load_dataset, split_train_test
from churn.pipeline import build_pipeline
from churn.predict import predict

logger = logging.getLogger(__name__)

# Семь исходных признаков и параметры модели из model_card.md.
NUMERIC = ["CreditScore", "Age", "Balance"]
CATEGORICAL = ["Geography", "Gender", "NumOfProducts", "IsActiveMember"]
MODEL_PARAMS = {
    "classifier__iterations": 600,
    "classifier__depth": 4,
    "classifier__l2_leaf_reg": 2,
    "classifier__auto_class_weights": "Balanced",
}


def make_samples(test: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    """Отделить эталон, затем изменить только вторую половину test."""
    reference, control = train_test_split(
        test, test_size=0.5, stratify=test["Exited"], random_state=seed
    )
    # Меняем долю класса без подмены меток и дублирования строк.
    removed = control[control["Exited"] == 1].sample(frac=0.5, random_state=seed)
    prior = control.drop(index=removed.index)
    return {
        "reference": reference,
        "control": control,
        "age_only": control.assign(Age=control["Age"] + 5),
        "prior_only": prior,
        "current": prior.assign(Age=prior["Age"] + 5),
    }


def score(model: Pipeline, sample: pd.DataFrame) -> pd.DataFrame:
    """Прогноз тем же способом, что в churn predict. Метки не попадают в модель."""
    predictions = predict(model, sample.drop(columns="Exited"))
    return sample.assign(churn_pred=predictions["churn_pred"].to_numpy())


def quality(frame: pd.DataFrame) -> dict[str, float]:
    """Класс 1 — уход. Для сравнения TPR и FPR нужны оба фактических класса."""
    tn, fp, fn, tp = (
        confusion_matrix(frame["Exited"], frame["churn_pred"], labels=[0, 1]).ravel().tolist()
    )
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("Нужны примеры обоих классов Exited в каждой группе")
    return {
        "n": len(frame),
        "positives": tp + fn,
        "churn_rate": (tp + fn) / len(frame),
        "selection_rate": (tp + fp) / len(frame),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "fpr": fp / (tn + fp),
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def fairness(frame: pd.DataFrame) -> dict[str, Any]:
    """Сравнить охват кампанией и частоты ошибок по Gender (sex в задании)."""
    if set(frame["Gender"]) != {"Female", "Male"}:
        raise ValueError("Для сравнения нужны две группы Gender: Female и Male")
    groups = {name: quality(part) for name, part in frame.groupby("Gender", observed=True)}
    gaps = {
        metric: abs(groups["Female"][metric] - groups["Male"][metric])
        for metric in ("selection_rate", "recall", "fpr")
    }
    return {"groups": groups, "absolute_gaps": gaps}


def drift(reference: pd.DataFrame, current: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Сохранить отчёт и взять решения по колонкам из тестов Evidently."""
    os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=NUMERIC, categorical_columns=[*CATEGORICAL, "Exited", "churn_pred"]
    )
    preset = DataDriftPreset(
        method="psi",
        threshold=0.25,
        per_column_method={"Exited": "z"},
        per_column_threshold={"Exited": 0.01},
    )
    snapshot = Report([preset], include_tests=True).run(
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
        current_data=Dataset.from_pandas(current, data_definition=definition),
    )
    snapshot.save_html(str(path))
    result = snapshot.dict()
    tests = {t["metric_config"]["metric_id"]: t["status"] for t in result["tests"]}
    return {
        m["config"]["column"]: {
            "method": m["config"]["method"],
            "threshold": m["config"]["threshold"],
            "value": float(m["value"]),
            "detected": tests[m["id"]] == "FAIL",
        }
        for m in result["metrics"]
        if "column" in m["config"]
    }


def registry_for(metrics: dict[str, dict[str, float]]) -> CollectorRegistry:
    """Отдельный реестр на запуск, без технических метрик процесса и данных клиентов."""
    registry = CollectorRegistry()
    for key in ("f1", "recall", "precision", "selection_rate", "churn_rate"):
        gauge = Gauge(
            f"churn_{key}", f"Churn model {key} per sample", ["sample"], registry=registry
        )
        for name, values in metrics.items():
            gauge.labels(sample=name).set(values[key])
    return registry


def plot_comparison(
    samples: dict[str, pd.DataFrame], metrics: dict[str, dict[str, float]], path: Path
) -> None:
    """Сравнить возраст и F1 при раздельном и совместном сдвиге."""
    blue, orange, ink = "#146495", "#BD4B22", "#192F43"
    figure = Figure(figsize=(11.2, 3.8), layout="constrained")
    age, score_axis = figure.subplots(1, 2, gridspec_kw={"wspace": 0.18})
    for axis, title in [(age, "Доля клиентов по возрасту"), (score_axis, "F1 по сценариям")]:
        axis.set_title(title, loc="left", fontsize=14, color=ink, weight="bold", pad=16)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=ink, pad=7)
        axis.grid(axis="y", color="#E2E8ED")
        axis.set_axisbelow(True)
    for key, label, color in [("control", "Контроль", blue), ("current", "Оба сдвига", orange)]:
        ages = samples[key]["Age"]
        age.hist(
            ages,
            bins=range(15, 101, 5),
            weights=[1 / len(ages)] * len(ages),
            histtype="step",
            linewidth=2.2,
            color=color,
            label=label,
        )
    age.legend(frameon=False, loc="upper right")
    age.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    age.set_xlabel("Возраст, лет", color=ink, labelpad=9)
    keys = ["control", "age_only", "prior_only", "current"]
    bars = score_axis.bar(
        ["Контроль", "Возраст\n+5 лет", "Меньше\nушедших", "Оба\nсдвига"],
        [metrics[key]["f1"] for key in keys],
        width=0.65,
        color=[blue, "#70869A", "#70869A", orange],
    )
    score_axis.set_ylim(0, 0.75)
    score_axis.axhline(0.60, ls="--", color=ink, lw=1.1)
    score_axis.text(3.36, 0.62, "Порог 0,60", ha="right", color=ink)
    score_axis.bar_label(
        bars,
        labels=[f'{metrics[key]["f1"]:.3f}'.replace(".", ",") for key in keys],
        padding=-25,
        color="white",
        weight="bold",
        fontsize=11,
    )
    figure.savefig(path, dpi=160, pad_inches=0.17, bbox_inches="tight")


def run_monitoring(cfg: Config, output: Path, serve: bool = False) -> None:
    """Обучить модель в памяти, провести эксперимент и опубликовать агрегаты."""
    data = cfg.data
    columns = [*NUMERIC, *CATEGORICAL, "Exited"]
    frame = load_dataset(data.train_path, required_columns=columns)
    frame = frame.loc[:, frame.columns.isin(columns)]
    if frame.isna().any().any() or set(frame["Exited"]) != {0, 1}:
        raise ValueError("Нужны полные данные с бинарной разметкой Exited")
    x_train, x_test, y_train, y_test = split_train_test(
        frame, "Exited", data.test_size, data.random_state
    )
    model = build_pipeline("catboost", cfg.features, data.random_state, drop_low_importance=True)
    model.set_params(**MODEL_PARAMS)
    model.fit(x_train, y_train)

    samples = make_samples(x_test.assign(Exited=y_test), data.random_state)
    scored = {name: score(model, sample) for name, sample in samples.items()}
    metrics = {name: quality(sample) for name, sample in scored.items()}
    output.mkdir(parents=True, exist_ok=True)
    results = {
        "n_train": len(x_train),
        "seed": data.random_state,
        "metrics": metrics,
        "fairness": {name: fairness(scored[name]) for name in ("reference", "control", "current")},
        "drift": {
            name: drift(scored["reference"], scored[name], output / f"drift_{name}.html")
            for name in ("control", "current")
        },
    }
    (output / "summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    registry = registry_for(metrics)
    write_to_textfile(str(output / "metrics.prom"), registry)
    plot_comparison(samples, metrics, output / "comparison.png")
    logger.info(
        "F1: control=%.3f, current=%.3f. Отчёты: %s",
        metrics["control"]["f1"],
        metrics["current"]["f1"],
        output,
    )
    if serve:
        server, _ = start_http_server(8000, addr="127.0.0.1", registry=registry)
        logger.info("http://127.0.0.1:8000/metrics — остановка по Ctrl+C")
        try:
            Event().wait()
        except KeyboardInterrupt:
            server.shutdown()
            server.server_close()
