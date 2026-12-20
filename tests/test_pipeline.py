import json

import pytest

from ore_grade import data, predict, train


def test_dataset_is_clean():
    df = data.load()
    assert len(df) == 200
    assert set(df.rock_type) == set(data.ROCK_TYPES)


def test_missing_column_is_reported(tmp_path):
    bad = tmp_path / "bad.csv"
    data.load().drop(columns=["depth_m"]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="depth_m"):
        data.load(bad)


def test_training_beats_the_baseline_and_saves_a_model(tmp_path):
    model_path = tmp_path / "model.joblib"
    report = train.run(model_path=model_path, reports=tmp_path, plots=False)
    assert report["test"]["mae"] < report["baseline_mean"]["mae"]
    assert report["best_model"] in report["cross_validation"]
    assert json.loads((tmp_path / "metrics.json").read_text())["n_test"] == 40
    sample = {"rock_type": "granite", "density": 2.7, "sio2_pct": 61, "fe2o3_pct": 8, "al2o3_pct": 12, "depth_m": 190}
    value = predict.predict([sample], model_path)[0]
    assert 5 < value < 18
