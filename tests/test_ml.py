import pandas as pd
import pytest

from backend.ml import ml_tool
from backend.ml.train_model import parse_data, sample_data, train


def test_predictions(tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(ml_tool, "MODEL_PATH", path)
    csv = tmp_path / "sample.csv"
    sample_data().to_csv(csv, index=False)
    train(pd.read_csv(csv), path, synthetic=True)
    with pytest.warns(UserWarning, match="Synthetic"):
        results = ml_tool.predict_disease_ml(["FEVER", "body_aches", "unknown"], 20)
        assert ml_tool.predict_disease_ml(["fever", "body aches"]) == results[:5]
    scores = [item["probability"] for item in results]
    assert len(scores) == 6
    assert scores == sorted(scores, reverse=True)
    assert sum(scores) == pytest.approx(1)
    with pytest.raises(ValueError):
        ml_tool.predict_disease_ml(["unknown"])
    with pytest.raises(ValueError):
        ml_tool.predict_disease_ml(["fever"], 0)


def test_csv_formats():
    for features in ({"Symptom_1": ["dry_skin", "cough"], "Symptom_2": [None, None]},
                     {"dry_skin": [1, 0], "cough": [0, 1]}):
        rows, _ = parse_data(pd.DataFrame(features).assign(Prognosis=["A", "B"]))
        assert rows == [{"dry skin"}, {"cough"}]
