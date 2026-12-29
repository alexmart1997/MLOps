import json
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest

from churn.config import Config
from tests.conftest import make_churn_frame

pytestmark = pytest.mark.skipif(
    not all(find_spec(name) for name in ("evidently", "prometheus_client", "matplotlib")),
    reason="poetry install --with monitoring",
)


def test_samples_are_disjoint_and_do_not_relabel(churn_df: pd.DataFrame) -> None:
    from churn.monitoring import make_samples

    original = churn_df.copy()
    samples = make_samples(churn_df, seed=42)
    reference, control = samples["reference"], samples["control"]
    current = samples["current"]
    assert reference.index.intersection(control.index).empty
    assert len(reference) + len(control) == len(original)
    assert current.index.is_unique and current.index.isin(control.index).all()
    assert current["Exited"].mean() < control["Exited"].mean()
    pd.testing.assert_frame_equal(churn_df, original)
    pd.testing.assert_frame_equal(samples["prior_only"], control.loc[current.index])
    pd.testing.assert_frame_equal(current, samples["age_only"].loc[current.index])
    pd.testing.assert_frame_equal(current.assign(Age=current["Age"] - 5), samples["prior_only"])


def test_fairness_gaps_and_missing_groups() -> None:
    from churn.monitoring import fairness

    frame = pd.DataFrame(
        {
            "Gender": ["Female"] * 4 + ["Male"] * 4,
            "Exited": [1, 1, 0, 0, 1, 1, 0, 0],
            "churn_pred": [1, 1, 1, 0, 1, 0, 0, 0],
        }
    )
    result = fairness(frame)
    assert result["groups"]["Female"]["f1"] == pytest.approx(0.8)
    assert result["groups"]["Male"]["precision"] == 1.0
    assert result["absolute_gaps"] == {"recall": 0.5, "selection_rate": 0.5, "fpr": 0.5}
    with pytest.raises(ValueError, match="Gender"):
        fairness(frame.iloc[:4])
    with pytest.raises(ValueError, match="Exited"):
        fairness(frame[frame["Exited"] == 1])


def test_detect_both_shifts_but_not_an_identical_batch(tmp_path: Path) -> None:
    from churn.monitoring import CATEGORICAL, NUMERIC, drift

    reference = make_churn_frame(2000)[[*NUMERIC, *CATEGORICAL, "Exited"]]
    reference["churn_pred"] = (reference["Age"] >= 40).astype(int)
    current = reference.assign(Age=reference["Age"] + 25)
    current.loc[current.index % 2 == 0, "Exited"] = 0

    clean = drift(reference, reference.copy(), tmp_path / "control.html")
    shifted = drift(reference, current, tmp_path / "current.html")
    assert len(clean) == 9
    assert not any(metric["detected"] for metric in clean.values())
    assert {name for name, metric in shifted.items() if metric["detected"]} == {"Age", "Exited"}


def test_monitor_cli_writes_aggregates_only(config: Config, tmp_path: Path) -> None:
    from dataclasses import asdict

    import yaml
    from prometheus_client.parser import text_string_to_metric_families

    from churn.cli import main

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
    output = tmp_path / "monitoring"
    main(["-c", str(path), "monitor", "-o", str(output)])
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_train"] == 320
    assert summary["metrics"]["control"]["n"] == 40
    assert not Path(config.artifacts.model_path).exists()
    assert not Path(config.artifacts.metrics_path).exists()
    assert (output / "drift_current.html").stat().st_size > 0
    assert (output / "comparison.png").stat().st_size > 0
    text = (output / "metrics.prom").read_text(encoding="utf-8")
    assert "CustomerId" not in text and "Surname" not in text
    gauges = {family.name: family for family in text_string_to_metric_families(text)}
    for metric in ("f1", "recall"):
        values = {s.labels["sample"]: s.value for s in gauges[f"churn_{metric}"].samples}
        assert values == {name: v[metric] for name, v in summary["metrics"].items()}
