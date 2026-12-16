"""Offline tests for #55 TextCNN. Tiny synthetic data; these are not project results."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import train_baseline as base
from defense import train_textcnn as tc


@pytest.fixture
def config():
    return base.read_json(ROOT / "configs/textcnn_balanced.json")


def test_project_configs_are_valid_and_differ_only_where_expected():
    balanced = base.read_json(ROOT / "configs/textcnn_balanced.json")
    none = base.read_json(ROOT / "configs/textcnn_none.json")
    tc.validate_config(balanced)
    tc.validate_config(none)
    differing = {k for k in balanced if balanced[k] != none[k]}
    assert differing == {"class_weight_mode", "report_dir", "model_dir"}


def test_validate_config_rejects_bad_values(config):
    for key, value in (("kernel_sizes", []), ("dropout", 1.0), ("max_length", 2),
                       ("class_weight_mode", "auto"), ("report_dir", config["model_dir"])):
        broken = {**config, key: value}
        with pytest.raises(ValueError):
            tc.validate_config(broken)


def test_tokenize_lowercases_and_keeps_punctuation(config):
    assert tc.tokenize("Фильм ОТЛИЧНЫЙ!!! ))", config) == ["фильм", "отличный", "!", "!", "!", ")", ")"]


def test_build_vocab_uses_min_freq_and_frequency_order(config):
    texts = ["хороший фильм", "плохой фильм", "фильм хороший", "редкое"]
    vocab = tc.build_vocab(texts, {**config, "min_freq": 2})
    assert vocab[:2] == tc.SPECIAL_TOKENS
    assert vocab[2:] == ["фильм", "хороший"]


def test_encode_truncates_and_maps_unknown(config):
    index = {t: i for i, t in enumerate(tc.SPECIAL_TOKENS + ["фильм"])}
    small = {**config, "max_length": 5}
    assert tc.encode("фильм неизвестно " * 10, index, small) == [2, 1, 2, 1, 2]
    assert tc.encode("   ", index, small) == [tc.UNK_ID]


def test_make_batches_covers_every_row_once_with_similar_lengths():
    lengths = [((i * 37) % 200) + 1 for i in range(1000)]
    batches = tc.make_batches(lengths, 16, torch.Generator().manual_seed(42))
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(1000))
    assert all(len(batch) <= 16 for batch in batches)
    spread = np.mean([max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches])
    assert spread < 50  # random batches would span almost the whole 1..200 range
    again = tc.make_batches(lengths, 16, torch.Generator().manual_seed(42))
    assert again == batches


def test_prediction_order_matches_input_order(config):
    torch.manual_seed(0)
    small = {**config, "embedding_dim": 8, "num_filters": 4, "batch_size": 2}
    model = tc.build_model(20, small).eval()
    index = {t: i for i, t in enumerate(tc.SPECIAL_TOKENS + ["а", "б", "в"])}
    texts = ["а б в а б в а б в", "а", "б в", "в в в в в"]
    together = tc.predict_texts(model, index, small, texts)["probabilities"]
    one_by_one = [tc.predict_texts(model, index, small, [t])["probabilities"][0] for t in texts]
    assert np.allclose(together, one_by_one)


def test_single_and_batch_predictions_agree(config):
    torch.manual_seed(0)
    model = tc.build_model(50, {**config, "embedding_dim": 8, "num_filters": 4}).eval()
    short = [3, 4]
    long = list(range(2, 40))
    ids_single, len_single = tc.make_batch([short], 5)
    ids_batch, len_batch = tc.make_batch([short, long], 5)
    with torch.inference_mode():
        alone = model(ids_single, len_single)[0]
        together = model(ids_batch, len_batch)[0]
    assert torch.allclose(alone, together)


def _frames():
    rows = []
    texts = {0: "ужасный скучный фильм", 1: "обычный фильм так себе", 2: "отличный яркий фильм"}
    for split, n in (("train", 30), ("validation", 9)):
        frame = pd.DataFrame({
            "record_id": [f"{split}-{i}" for i in range(n)],
            "review_text": [f"{texts[i % 3]} {i}" for i in range(n)],
            "label_id": [i % 3 for i in range(n)],
        })
        rows.append(frame)
    return rows


def test_training_selects_best_epoch_and_roundtrip(tmp_path, config, monkeypatch):
    import src.train_transformer as tt

    train, validation = _frames()
    version = {"baseline_validation_macro_f1": 0.5, "final_test_used": False}
    monkeypatch.setattr(tt, "load_data", lambda cfg, root: (train, validation, version))
    small = {**config, "embedding_dim": 8, "num_filters": 4, "batch_size": 8, "min_freq": 1,
             "max_epochs": 4, "patience": 2, "report_dir": "reports/tc", "model_dir": "models/tc"}
    path = tmp_path / "config.json"
    base.write_json(path, small)
    result = tc.run_training(path, root=tmp_path)

    report = tmp_path / "reports/tc"
    rows = pd.read_csv(report / "validation_results.csv")
    assert result["epochs_completed"] == len(rows) <= 4
    assert result["selected_epoch"] == int(rows.loc[rows["macro_f1"].idxmax(), "epoch"])
    assert result["stop_reason"] in ("early_stopping", "max_epochs")
    assert set(result["bundle_files_sha256"]) == tc.BUNDLE_FILES
    roundtrip = base.read_json(report / "bundle_roundtrip.json")
    assert roundtrip["validation_predictions_identical_after_load"]
    assert roundtrip["fixed_texts_single_equals_batch"]

    model, index, cfg = tc.load_bundle(tmp_path / "models/tc")
    probs = np.asarray(tc.predict_texts(model, index, cfg, ["отличный яркий фильм"])["probabilities"])
    assert probs.shape == (1, 3) and np.isclose(probs.sum(), 1.0)
    with pytest.raises(FileExistsError):
        tc.run_training(path, root=tmp_path)
