"""#55: TextCNN on PyTorch with the same train/validation IDs; select the epoch by validation.

Run as ``python -m src.train_textcnn --config configs/textcnn_balanced.json``.
No test data loader or test evaluation is provided by this module.

Architecture: tokens -> trainable Embedding -> parallel Conv1D (kernels 3, 4, 5) ->
masked global max pooling -> concatenation -> Dropout -> linear layer on three classes.
The vocabulary is built on train only. Validation is evaluated after every epoch;
training stops after ``patience`` epochs without macro-F1 growth or at ``max_epochs``.
The weights of the best validation epoch are saved and reloaded for every later use.

Inference (``load_bundle`` and ``predict_texts``) needs only torch and safetensors;
transformers is imported lazily, for the shared data checks during training.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from src import train_baseline as base

MAPPING = base.EXPECTED_LABEL_MAPPING
ID2LABEL = {v: k for k, v in MAPPING.items()}
PAD_ID, UNK_ID = 0, 1
SPECIAL_TOKENS = ["<pad>", "<unk>"]
FIXED_TEXTS = base._smoke_texts()
CONFIG_KEYS = {
    "seed", "train_path", "validation_path", "data_prep_audit_path",
    "data_prep_split_ids_path", "baseline_metadata_path", "baseline_train_ids_path",
    "report_dir", "model_dir", "label_mapping", "device", "num_threads",
    "lowercase", "token_pattern", "min_freq", "max_vocab_size", "max_length",
    "embedding_dim", "kernel_sizes", "num_filters", "dropout", "batch_size",
    "learning_rate", "weight_decay", "max_epochs", "patience", "class_weight_mode",
}
BUNDLE_FILES = {"model.safetensors", "vocab.json", "training_config.json",
                "label_mapping.json", "metadata.json"}


def validate_config(config: dict) -> None:
    base._reject_test_keys(config)
    base._check_keys("textcnn", config, CONFIG_KEYS, set())
    if config["label_mapping"] != MAPPING:
        raise ValueError(f"Required label mapping: {MAPPING}")
    for key in ("seed", "num_threads", "min_freq", "max_vocab_size", "max_length",
                "embedding_dim", "num_filters", "batch_size", "max_epochs", "patience"):
        minimum = 0 if key == "seed" else 1
        if not base._is_int(config[key]) or config[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    kernels = config["kernel_sizes"]
    if (not isinstance(kernels, list) or not kernels
            or not all(base._is_int(k) and k >= 1 for k in kernels)):
        raise ValueError("kernel_sizes must be a non-empty list of positive integers")
    if config["max_length"] < max(kernels):
        raise ValueError("max_length must be at least the largest kernel size")
    if config["max_epochs"] > 50:
        raise ValueError("Budget: max_epochs <= 50")
    if not base._is_number(config["dropout"]) or not 0 <= config["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1)")
    for key in ("learning_rate", "weight_decay"):
        value = config[key]
        if not base._is_number(value) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config["learning_rate"] == 0:
        raise ValueError("learning_rate must be positive")
    if config["class_weight_mode"] not in ("none", "balanced_train"):
        raise ValueError("class_weight_mode must be none or balanced_train")
    if config["device"] not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if not isinstance(config["lowercase"], bool):
        raise ValueError("lowercase must be a boolean")
    if not isinstance(config["token_pattern"], str) or not config["token_pattern"]:
        raise ValueError("token_pattern must be a non-empty string")
    re.compile(config["token_pattern"])
    path_keys = [key for key in CONFIG_KEYS if key.endswith("_path") or key.endswith("_dir")]
    for key in path_keys:
        base._check_relative_path(key, config[key], is_input=key.endswith("_path"))
    if config["train_path"] == config["validation_path"]:
        raise ValueError("train and validation paths must differ")
    outputs = [config["model_dir"], config["report_dir"]]
    if outputs[0] == outputs[1] or any(a.startswith(b + "/") for a in outputs for b in outputs if a != b):
        raise ValueError("model_dir and report_dir must be separate")


# --- Text processing: identical in training, validation and bot inference -------------

def tokenize(text: str, config: dict) -> list[str]:
    if config["lowercase"]:
        text = text.lower()
    return re.findall(config["token_pattern"], text)


def build_vocab(texts: Sequence[str], config: dict) -> list[str]:
    """Tokens from train only: frequency >= min_freq, most frequent first, ties by token."""
    counts = Counter(token for text in texts for token in tokenize(text, config))
    kept = sorted((t for t, c in counts.items() if c >= config["min_freq"]),
                  key=lambda t: (-counts[t], t))
    return SPECIAL_TOKENS + kept[:config["max_vocab_size"]]


def encode(text: str, index: dict[str, int], config: dict) -> list[int]:
    ids = [index.get(token, UNK_ID) for token in tokenize(text, config)][:config["max_length"]]
    if not ids:
        ids = [UNK_ID]
    return ids


def make_batch(encoded: Sequence[list[int]], min_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(min_length, max(len(ids) for ids in encoded))
    batch = torch.full((len(encoded), width), PAD_ID, dtype=torch.long)
    for row, ids in enumerate(encoded):
        batch[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    lengths = torch.tensor([len(ids) for ids in encoded], dtype=torch.long)
    return batch, lengths


BUCKET_BATCHES = 50  # пакетов в блоке, внутри которого отзывы сортируются по длине


def make_batches(lengths: Sequence[int], batch_size: int, generator: torch.Generator) -> list[list[int]]:
    """Training batches of reviews with similar length, for speed.

    Rows are shuffled, cut into blocks of ``BUCKET_BATCHES`` batches, sorted by length
    inside each block, and the resulting batches are shuffled again. Padding then stays
    close to the real length instead of the longest review in a random batch.
    """
    order = torch.randperm(len(lengths), generator=generator).tolist()
    block = batch_size * BUCKET_BATCHES
    batches = []
    for start in range(0, len(order), block):
        part = sorted(order[start:start + block], key=lambda i: lengths[i])
        batches.extend(part[j:j + batch_size] for j in range(0, len(part), batch_size))
    shuffle = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[i] for i in shuffle]


# --- Model --------------------------------------------------------------------------

class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, kernel_sizes: Sequence[int],
                 num_filters: int, dropout: float, num_classes: int = 3):
        super().__init__()
        self.kernel_sizes = list(kernel_sizes)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.convs = nn.ModuleList(nn.Conv1d(embedding_dim, num_filters, k) for k in self.kernel_sizes)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(self.kernel_sizes), num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids).transpose(1, 2)  # (batch, embedding_dim, width)
        pooled = []
        for kernel, conv in zip(self.kernel_sizes, self.convs):
            h = torch.relu(conv(x))  # (batch, filters, width - kernel + 1)
            # Only windows that start inside the real text: the result does not depend
            # on how much padding the batch adds, so batch and single predictions agree.
            valid = torch.clamp(lengths - kernel + 1, min=1).to(h.device)
            positions = torch.arange(h.size(2), device=h.device)
            mask = positions.unsqueeze(0) < valid.unsqueeze(1)
            h = h.masked_fill(~mask.unsqueeze(1), float("-inf"))
            pooled.append(h.max(dim=2).values)
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


def build_model(vocab_size: int, config: dict) -> TextCNN:
    return TextCNN(vocab_size, config["embedding_dim"], config["kernel_sizes"],
                   config["num_filters"], config["dropout"])


def setup(config: dict) -> None:
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["num_threads"])
    torch.use_deterministic_algorithms(True)
    if config["device"] == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; choose a CPU config")
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cudnn.benchmark = False


def predict_texts(model: TextCNN, index: dict[str, int], config: dict,
                  texts: Sequence[str]) -> dict[str, Any]:
    if not texts:
        raise ValueError("At least one text is required")
    model.eval()
    encoded = [encode(t, index, config) for t in texts]
    # Sorting by length only speeds up padding; masked pooling keeps each text independent.
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    probs = np.empty((len(texts), 3))
    with torch.inference_mode():
        for offset in range(0, len(order), config["batch_size"]):
            rows = order[offset:offset + config["batch_size"]]
            ids, lengths = make_batch([encoded[i] for i in rows], max(config["kernel_sizes"]))
            logits = model(ids.to(config["device"]), lengths)
            probs[rows] = logits.softmax(-1).cpu().numpy()
    if probs.shape != (len(texts), 3) or not np.isfinite(probs).all():
        raise RuntimeError("Expected three finite probabilities per text")
    label_ids = probs.argmax(-1).tolist()
    return {"label_ids": label_ids, "labels": [ID2LABEL[i] for i in label_ids],
            "probability_class_ids": [0, 1, 2], "probability_labels": base.CLASS_NAMES,
            "probabilities": probs.tolist()}


def evaluate(model, index, frame, config) -> tuple[dict, np.ndarray]:
    start = time.perf_counter()
    predictions = predict_texts(model, index, config, frame["review_text"].tolist())
    y, pred = frame["label_id"].to_numpy(), np.asarray(predictions["label_ids"])
    return {**base.validation_metrics(y, pred),
            "confusion_matrix": base.validation_confusion_matrix(y, pred),
            "validation_seconds": time.perf_counter() - start}, pred


def select_epoch(rows: list[dict]) -> dict:
    if not rows or any(not math.isfinite(r["macro_f1"]) for r in rows):
        raise ValueError("Non-empty finite validation results required")
    return max(rows, key=lambda row: (row["macro_f1"], -row["epoch"]))


# --- Bundle -------------------------------------------------------------------------

def save_bundle(path: Path, model: TextCNN, vocab: list[str], config: dict, metadata: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path / "model.safetensors"))
    base.write_json(path / "vocab.json", vocab)
    base.write_json(path / "training_config.json", config)
    base.write_json(path / "label_mapping.json", MAPPING)
    base.write_json(path / "metadata.json", metadata)


def load_bundle(path: Path, device: str = "cpu") -> tuple[TextCNN, dict[str, int], dict]:
    """Self-contained offline load: weights, vocabulary and the same text processing."""
    path = Path(path)
    missing = BUNDLE_FILES - {p.name for p in path.iterdir()}
    if missing:
        raise FileNotFoundError(f"TextCNN bundle is incomplete: {sorted(missing)}")
    config = base.read_json(path / "training_config.json")
    validate_config(config)
    if base.read_json(path / "label_mapping.json") != MAPPING:
        raise ValueError("Bundle label mapping mismatch")
    vocab = base.read_json(path / "vocab.json")
    if not isinstance(vocab, list) or vocab[:2] != SPECIAL_TOKENS or len(set(vocab)) != len(vocab):
        raise ValueError("Invalid TextCNN vocabulary")
    model = build_model(len(vocab), config)
    model.load_state_dict(load_file(str(path / "model.safetensors")))
    config = {**config, "device": device}
    return model.to(device).eval(), {t: i for i, t in enumerate(vocab)}, config


def write_validation(report: Path, rows: list[dict]) -> None:
    flat = [{k: v for k, v in row.items() if k != "confusion_matrix"} for row in rows]
    with (report / "validation_results.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)


# --- Training -----------------------------------------------------------------------

def run_training(config_path: Path, root: Path | None = None) -> dict:
    # Same data checks as RuBERT (#56): accepted Parquet checksums, T03 IDs, baseline train IDs.
    from src.train_transformer import load_data

    root = (root or Path(__file__).resolve().parents[1]).resolve()
    config = base.read_json(config_path)
    validate_config(config)
    train, validation, version = load_data(config, root)
    setup(config)
    report = base.resolve_path(root, config["report_dir"])
    bundle = base.resolve_path(root, config["model_dir"])
    if report.exists() and any(report.iterdir()):
        raise FileExistsError(f"Report directory is not empty: {report}")
    if bundle.exists() and any(bundle.iterdir()):
        raise FileExistsError(f"Bundle directory is not empty: {bundle}")
    if base.git_ignore_status(bundle / "model.safetensors", root) is False:
        raise ValueError("Weights must be Git ignored")
    report.mkdir(parents=True, exist_ok=True)
    log_path = report / "training_log.jsonl"

    def log(event, **fields):
        row = {"event": event, **fields}
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)

    base.write_json(report / "config.json", config)
    base.write_json(report / "data_version.json", version)
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    vocab = build_vocab(train["review_text"].tolist(), config)
    index = {t: i for i, t in enumerate(vocab)}
    train_encoded = [encode(t, index, config) for t in train["review_text"].tolist()]
    train_labels = train["label_id"].astype(int).to_numpy()
    unk_share = float(np.mean([np.mean([i == UNK_ID for i in ids]) for ids in train_encoded]))
    truncated_share = float(np.mean([len(tokenize(t, config)) > config["max_length"]
                                     for t in train["review_text"].tolist()]))
    model = build_model(len(vocab), config).to(config["device"])
    weights = base.compute_train_class_weight(train_labels, config["class_weight_mode"])
    loss_fn = nn.CrossEntropyLoss(weight=None if weights is None else torch.tensor(
        [weights[i] for i in range(3)], dtype=torch.float32, device=config["device"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    versions = {**base.library_versions(), "torch": torch.__version__,
                "safetensors": base.package_version("safetensors")}
    log("start", started_at=started_at, rows_per_epoch=len(train), vocab_size=len(vocab),
        train_unk_token_share=unk_share, train_truncated_share=truncated_share,
        class_weights=weights, trainable_parameters=sum(p.numel() for p in model.parameters()),
        data_version=version, versions=versions)

    generator = torch.Generator().manual_seed(config["seed"])
    rows, best_predictions, bad_epochs, train_seconds = [], None, 0, 0.0
    stop_reason = "max_epochs"
    train_lengths = [len(ids) for ids in train_encoded]
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        tick, loss_sum, batches = time.perf_counter(), 0.0, 0
        for batch_rows in make_batches(train_lengths, config["batch_size"], generator):
            ids, lengths = make_batch([train_encoded[i] for i in batch_rows], max(config["kernel_sizes"]))
            labels = torch.tensor(train_labels[batch_rows], dtype=torch.long, device=config["device"])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(ids.to(config["device"]), lengths), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            batches += 1
        train_seconds += time.perf_counter() - tick
        metrics, predictions = evaluate(model, index, validation, config)
        row = {"epoch": epoch, "train_loss": loss_sum / batches, "train_seconds": train_seconds, **metrics}
        rows.append(row)
        selected = select_epoch(rows) is row
        log("validation", selected=selected, **row)
        write_validation(report, rows)
        if selected:
            bad_epochs = 0
            best_predictions = predictions
            save_bundle(bundle, model, vocab, config, {"data_version": version, "winner": row})
        else:
            bad_epochs += 1
            if bad_epochs >= config["patience"]:
                stop_reason = "early_stopping"
                break

    winner = select_epoch(rows)
    del optimizer, model
    loaded, loaded_index, loaded_config = load_bundle(bundle, config["device"])
    metrics_after, predictions_after = evaluate(loaded, loaded_index, validation, loaded_config)
    fixed = predict_texts(loaded, loaded_index, loaded_config, FIXED_TEXTS)
    single = [predict_texts(loaded, loaded_index, loaded_config, [t])["label_ids"][0] for t in FIXED_TEXTS]
    roundtrip = {
        "validation_predictions_identical_after_load": bool(np.array_equal(best_predictions, predictions_after)),
        "validation_macro_f1_after_load": metrics_after["macro_f1"],
        "fixed_texts_single_equals_batch": single == fixed["label_ids"],
        "fixed_texts": {"text_sha256": [base.sha256_text(t) for t in FIXED_TEXTS], **fixed},
    }
    if not roundtrip["validation_predictions_identical_after_load"]:
        raise RuntimeError("Saved epoch predictions changed after loading")
    if not roundtrip["fixed_texts_single_equals_batch"]:
        raise RuntimeError("Single-text predictions differ from batch predictions")
    base.write_json(report / "bundle_roundtrip.json", roundtrip)

    baseline_f1 = version["baseline_validation_macro_f1"]
    common = {
        "mode": "training", "started_at": started_at, "versions": versions,
        "epochs_completed": len(rows), "selected_epoch": winner["epoch"], "stop_reason": stop_reason,
        "max_epochs": config["max_epochs"], "patience": config["patience"],
        "train_seconds": train_seconds, "elapsed_seconds": time.perf_counter() - start,
        "vocab_size": len(vocab), "train_unk_token_share": unk_share,
        "train_truncated_share": truncated_share, "data_version": version,
        "class_weights": weights, "config_sha256": base.sha256_json(config),
        "script_sha256": base.sha256_file(Path(__file__)), "final_test_used": False,
        "winner": winner, "selection_metric": "validation_macro_f1",
        "selection_tie_break": "earlier_epoch", "baseline_validation_macro_f1": baseline_f1,
        "delta_vs_baseline": winner["macro_f1"] - baseline_f1,
    }
    base.write_json(bundle / "metadata.json", common)
    common["bundle_files_sha256"] = {p.name: base.sha256_file(p) for p in bundle.iterdir() if p.is_file()}
    base.write_json(report / "run_metadata.json", common)
    base.write_json(report / "winner_config.json", {"config": config, "winner": winner})
    reason = ("после двух эпох без роста validation macro-F1" if stop_reason == "early_stopping"
              else f"достигнут предел {config['max_epochs']} эпох")
    lines = [f"# #55 TextCNN — validation ({config['class_weight_mode']})", "",
             "Выбор: максимум validation macro-F1; равенство — более ранняя эпоха.",
             "Финальный test не читался.", "",
             "| эпоха | macro-F1 | negative F1 | neutral F1 | positive F1 | выбрана |",
             "|---:|---:|---:|---:|---:|:---:|"]
    for row in rows:
        lines.append(f"| {row['epoch']} | {row['macro_f1']:.6f} | {row['negative_f1']:.6f} | "
                     f"{row['neutral_f1']:.6f} | {row['positive_f1']:.6f} | {'да' if row is winner else ''} |")
    lines += ["", f"Пройдено эпох: {len(rows)}; остановка — {reason}; выбрана эпоха {winner['epoch']}.",
              f"Baseline validation macro-F1: {baseline_f1:.6f}.",
              f"TextCNN validation macro-F1: {winner['macro_f1']:.6f}; разница {common['delta_vs_baseline']:+.6f}.",
              "Это сравнение по validation, не финальная оценка на test.", ""]
    (report / "validation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    log("complete", **{k: v for k, v in common.items() if k != "data_version"})
    return common


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/textcnn_balanced.json"))
    parser.add_argument("--check-data", action="store_true", help="verify baseline IDs and data checksums; no training")
    parser.add_argument("--verify-bundle", type=Path, help="offline load and predict fixed texts, no training")
    args = parser.parse_args(argv)
    try:
        if args.verify_bundle:
            model, index, config = load_bundle(args.verify_bundle)
            setup(config)
            print(json.dumps(predict_texts(model, index, config, FIXED_TEXTS), ensure_ascii=False, indent=2))
        elif args.check_data:
            from src.train_transformer import load_data
            config = base.read_json(args.config)
            validate_config(config)
            _, _, version = load_data(config, Path(__file__).resolve().parents[1])
            print(json.dumps(version, indent=2))
        else:
            run_training(args.config)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"#55 TextCNN: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
