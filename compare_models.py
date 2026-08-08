
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import ConvertToNumpyArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_sample_weight

# XGBoost is imported lazily only when it must be trained. Loading XGBoost and
# then creating Torch tensors in the same macOS process can segfault because the
# wheels use different OpenMP runtimes. Resumed sequence runs therefore never
# load XGBoost.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import common as C
import train_neurotox_gnn as T


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "axes.unicode_minus": False,
    }
)


DEFAULT_OUT = str(Path(__file__).resolve().parent / "results")

XGB_CONFIGS = [
    {
        "config_id": "xgb_depth3",
        "n_estimators": 350,
        "max_depth": 3,
        "learning_rate": 0.06,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "min_child_weight": 1,
        "reg_lambda": 1.0,
    },
    {
        "config_id": "xgb_depth5",
        "n_estimators": 500,
        "max_depth": 5,
        "learning_rate": 0.035,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 2,
        "reg_lambda": 2.0,
    },
    {
        "config_id": "xgb_depth7",
        "n_estimators": 450,
        "max_depth": 7,
        "learning_rate": 0.03,
        "subsample": 0.80,
        "colsample_bytree": 0.75,
        "min_child_weight": 3,
        "reg_lambda": 4.0,
    },
]

RF_CONFIGS = [
    {
        "config_id": "rf_sqrt",
        "n_estimators": 700,
        "max_depth": None,
        "max_features": "sqrt",
        "min_samples_leaf": 1,
    },
    {
        "config_id": "rf_leaf2",
        "n_estimators": 700,
        "max_depth": None,
        "max_features": 0.25,
        "min_samples_leaf": 2,
    },
    {
        "config_id": "rf_depth24",
        "n_estimators": 700,
        "max_depth": 24,
        "max_features": "sqrt",
        "min_samples_leaf": 2,
    },
]

CNN_CONFIGS = [
    {
        "config_id": "cnn_small",
        "embedding_dim": 48,
        "channels": 64,
        "kernels": [3, 5],
        "dropout": 0.25,
        "learning_rate": 1.0e-3,
        "weight_decay": 1.0e-5,
    },
    {
        "config_id": "cnn_wide",
        "embedding_dim": 64,
        "channels": 96,
        "kernels": [3, 5, 7],
        "dropout": 0.35,
        "learning_rate": 7.0e-4,
        "weight_decay": 3.0e-5,
    },
]

RNN_CONFIGS = [
    {
        "config_id": "rnn_gru64",
        "embedding_dim": 48,
        "hidden_dim": 64,
        "dropout": 0.25,
        "learning_rate": 1.0e-3,
        "weight_decay": 1.0e-5,
    },
    {
        "config_id": "rnn_gru96",
        "embedding_dim": 64,
        "hidden_dim": 96,
        "dropout": 0.35,
        "learning_rate": 7.0e-4,
        "weight_decay": 3.0e-5,
    },
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--sequence-max-epochs", type=int, default=30)
    parser.add_argument("--sequence-patience", type=int, default=6)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse completed model-family CSV outputs and neural-network checkpoints.",
    )
    return parser.parse_args()


def get_split(output_dir, cleaned):
    split = pd.read_csv(output_dir / "split_assignments.csv")
    train_indices = split.loc[split["split"] == "train", "dataset_index"].to_numpy(dtype=int)
    test_indices = split.loc[split["split"] == "test", "dataset_index"].to_numpy(dtype=int)
    fold_lookup = split.set_index("dataset_index")["cv_validation_fold"]
    fold_numbers = fold_lookup.loc[train_indices].to_numpy(dtype=int)
    labels = cleaned["label"].to_numpy(dtype=int)
    return train_indices, test_indices, fold_numbers, labels


def morgan_fingerprints(smiles_values, fp_size=2048):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_size)
    matrix = np.zeros((len(smiles_values), fp_size), dtype=np.uint8)
    for index, smiles in enumerate(smiles_values):
        fingerprint = generator.GetFingerprint(Chem.MolFromSmiles(smiles))
        ConvertToNumpyArray(fingerprint, matrix[index])
    return matrix


def make_estimator(family, config):
    parameters = {key: value for key, value in config.items() if key != "config_id"}
    if family == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            **parameters,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=C.SEED,
            n_jobs=min(os.cpu_count() or 4, 8),
        )
    if family == "Random Forest":
        return RandomForestClassifier(
            **parameters,
            class_weight="balanced_subsample",
            random_state=C.SEED,
            n_jobs=min(os.cpu_count() or 4, 8),
        )
    raise ValueError(f"Unknown family: {family}")


def load_fingerprint_result(family, configs, labels, train_indices, test_indices, output_dir):
    family_slug = "xgboost" if family == "XGBoost" else "random_forest"
    required = {
        "summary": output_dir / f"{family_slug}_tuning_results.csv",
        "oof": output_dir / f"{family_slug}_oof_predictions.csv",
        "test": output_dir / f"{family_slug}_test_predictions.csv",
        "folds": output_dir / f"{family_slug}_cv_fold_results.csv",
    }
    if not all(path.exists() for path in required.values()):
        return None

    summary = pd.read_csv(required["summary"]).sort_values("mean_roc_auc", ascending=False)
    oof_table = pd.read_csv(required["oof"])
    test_table = pd.read_csv(required["test"])
    if len(oof_table) != len(train_indices) or len(test_table) != len(test_indices):
        return None

    selected_id = str(summary.iloc[0]["config_id"])
    selected_config = next((config for config in configs if config["config_id"] == selected_id), None)
    if selected_config is None:
        return None
    threshold, _ = T.select_threshold(oof_table["label"].to_numpy(), oof_table["probability"].to_numpy())
    print(f"{family}: reusing completed five-fold results ({selected_id})", flush=True)
    return {
        "model": family,
        "category": "Traditional ML",
        "input": "Morgan fingerprint (radius 2, 2048 bits)",
        "selected_config": selected_config,
        "cv_mean_roc_auc": float(summary.iloc[0]["mean_roc_auc"]),
        "cv_std_roc_auc": float(summary.iloc[0]["std_roc_auc"]),
        "threshold": threshold,
        "oof_metrics": T.metric_dict(oof_table["label"], oof_table["probability"], threshold),
        "test_metrics": T.metric_dict(test_table["label"], test_table["probability"], threshold),
        "oof_table": oof_table,
        "test_table": test_table,
    }


def ensure_fingerprint_results(
    output_dir, labels, train_indices, test_indices, resume
):
    families = [("XGBoost", XGB_CONFIGS), ("Random Forest", RF_CONFIGS)]
    completed = [
        load_fingerprint_result(
            family, configs, labels, train_indices, test_indices, output_dir
        )
        for family, configs in families
    ]
    if resume and all(result is not None for result in completed):
        return completed

    command = [
        sys.executable,
        str(Path(__file__).resolve().with_name("compare_fingerprints.py")),
        "--out",
        str(output_dir),
    ]
    if not resume:
        command.append("--no-resume")
    subprocess.run(command, check=True)

    completed = [
        load_fingerprint_result(
            family, configs, labels, train_indices, test_indices, output_dir
        )
        for family, configs in families
    ]
    if any(result is None for result in completed):
        raise RuntimeError("Fingerprint model stage did not produce complete outputs.")
    return completed


def run_fingerprint_family(
    family,
    configs,
    features,
    labels,
    train_indices,
    test_indices,
    fold_numbers,
    output_dir,
    resume=True,
):
    if resume:
        completed = load_fingerprint_result(
            family, configs, labels, train_indices, test_indices, output_dir
        )
        if completed is not None:
            return completed

    family_slug = "xgboost" if family == "XGBoost" else "random_forest"
    fold_rows = []
    oof_by_config = {}
    for config in configs:
        print(f"{family} config={config['config_id']}", flush=True)
        oof = np.full(len(train_indices), np.nan, dtype=float)
        for fold in range(1, 6):
            validation_positions = np.where(fold_numbers == fold)[0]
            fit_positions = np.where(fold_numbers != fold)[0]
            fit_indices = train_indices[fit_positions]
            validation_indices = train_indices[validation_positions]
            estimator = make_estimator(family, config)
            if family == "XGBoost":
                sample_weight = compute_sample_weight("balanced", labels[fit_indices])
                estimator.fit(features[fit_indices], labels[fit_indices], sample_weight=sample_weight)
            else:
                estimator.fit(features[fit_indices], labels[fit_indices])
            probabilities = estimator.predict_proba(features[validation_indices])[:, 1]
            oof[validation_positions] = probabilities
            fold_rows.append(
                {
                    "model": family,
                    "config_id": config["config_id"],
                    "fold": fold,
                    "roc_auc": roc_auc_score(labels[validation_indices], probabilities),
                }
            )
        oof_by_config[config["config_id"]] = oof

    fold_table = pd.DataFrame(fold_rows)
    summary = (
        fold_table.groupby(["model", "config_id"], as_index=False)
        .agg(mean_roc_auc=("roc_auc", "mean"), std_roc_auc=("roc_auc", "std"))
        .sort_values("mean_roc_auc", ascending=False)
    )
    selected_id = str(summary.iloc[0]["config_id"])
    selected_config = next(config for config in configs if config["config_id"] == selected_id)
    selected_oof = oof_by_config[selected_id]
    threshold, _ = T.select_threshold(labels[train_indices], selected_oof)

    test_fold_probabilities = []
    model_directory = output_dir / "baseline_models" / family_slug
    model_directory.mkdir(parents=True, exist_ok=True)
    for fold in range(1, 6):
        fit_positions = np.where(fold_numbers != fold)[0]
        fit_indices = train_indices[fit_positions]
        estimator = make_estimator(family, selected_config)
        if family == "XGBoost":
            sample_weight = compute_sample_weight("balanced", labels[fit_indices])
            estimator.fit(features[fit_indices], labels[fit_indices], sample_weight=sample_weight)
        else:
            estimator.fit(features[fit_indices], labels[fit_indices])
        test_fold_probabilities.append(estimator.predict_proba(features[test_indices])[:, 1])
        joblib.dump(estimator, model_directory / f"fold_{fold}.joblib")
        print(f"  final fold={fold} saved", flush=True)
        del estimator
    test_probabilities = np.mean(test_fold_probabilities, axis=0)

    oof_table = pd.DataFrame(
        {
            "dataset_index": train_indices,
            "label": labels[train_indices],
            "cv_fold": fold_numbers,
            "probability": selected_oof,
        }
    )
    test_table = pd.DataFrame(
        {
            "dataset_index": test_indices,
            "label": labels[test_indices],
            "probability": test_probabilities,
        }
    )
    oof_table.to_csv(output_dir / f"{family_slug}_oof_predictions.csv", index=False, encoding="utf-8-sig")
    test_table.to_csv(output_dir / f"{family_slug}_test_predictions.csv", index=False, encoding="utf-8-sig")
    fold_table.to_csv(output_dir / f"{family_slug}_cv_fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / f"{family_slug}_tuning_results.csv", index=False, encoding="utf-8-sig")
    return {
        "model": family,
        "category": "Traditional ML",
        "input": "Morgan fingerprint (radius 2, 2048 bits)",
        "selected_config": selected_config,
        "cv_mean_roc_auc": float(summary.iloc[0]["mean_roc_auc"]),
        "cv_std_roc_auc": float(summary.iloc[0]["std_roc_auc"]),
        "threshold": threshold,
        "oof_metrics": T.metric_dict(labels[train_indices], selected_oof, threshold),
        "test_metrics": T.metric_dict(labels[test_indices], test_probabilities, threshold),
        "oof_table": oof_table,
        "test_table": test_table,
    }


def build_vocabulary(training_smiles):
    characters = sorted(set("".join(training_smiles)))
    return {character: index + 2 for index, character in enumerate(characters)}


def encode_smiles(smiles_values, vocabulary, max_length):
    tokens = np.zeros((len(smiles_values), max_length), dtype=np.int64)
    lengths = np.zeros(len(smiles_values), dtype=np.int64)
    for row, smiles in enumerate(smiles_values):
        encoded = [vocabulary.get(character, 1) for character in smiles[:max_length]]
        lengths[row] = max(len(encoded), 1)
        tokens[row, : len(encoded)] = encoded
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


class SmilesCNN(nn.Module):
    def __init__(self, vocabulary_size, config):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, int(config["embedding_dim"]), padding_idx=0)
        self.convolutions = nn.ModuleList(
            [
                nn.Conv1d(
                    int(config["embedding_dim"]),
                    int(config["channels"]),
                    kernel_size=int(kernel),
                    padding=int(kernel) // 2,
                )
                for kernel in config["kernels"]
            ]
        )
        self.dropout = nn.Dropout(float(config["dropout"]))
        self.output = nn.Linear(int(config["channels"]) * len(config["kernels"]), 2)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens).transpose(1, 2)
        mask = torch.arange(tokens.size(1), device=tokens.device)[None, :] < lengths[:, None]
        pooled = []
        for convolution in self.convolutions:
            hidden = F.relu(convolution(embedded))
            hidden = hidden.masked_fill(~mask[:, None, :], torch.finfo(hidden.dtype).min)
            pooled.append(hidden.max(dim=2).values)
        return self.output(self.dropout(torch.cat(pooled, dim=1)))


class SmilesRNN(nn.Module):
    def __init__(self, vocabulary_size, config):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, int(config["embedding_dim"]), padding_idx=0)
        self.gru = nn.GRU(
            input_size=int(config["embedding_dim"]),
            hidden_size=int(config["hidden_dim"]),
            batch_first=True,
        )
        self.dropout = nn.Dropout(float(config["dropout"]))
        self.output = nn.Linear(int(config["hidden_dim"]), 2)

    def forward(self, tokens, lengths):
        hidden, _ = self.gru(self.embedding(tokens))
        row_indices = torch.arange(tokens.size(0), device=tokens.device)
        final_hidden = hidden[row_indices, lengths - 1]
        return self.output(self.dropout(final_hidden))


def create_sequence_model(family, vocabulary_size, config, device):
    model = SmilesCNN(vocabulary_size, config) if family == "SMILES-CNN" else SmilesRNN(vocabulary_size, config)
    return model.to(device)


def sequence_loader(tokens, lengths, labels, indices, batch_size, shuffle, seed):
    index_tensor = torch.as_tensor(np.asarray(indices, dtype=np.int64).copy(), dtype=torch.long)
    dataset = TensorDataset(
        tokens[index_tensor],
        lengths[index_tensor],
        torch.tensor(labels[np.asarray(indices, dtype=np.int64)], dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)


def sequence_predict(model, loader, device):
    model.eval()
    labels_output = []
    probabilities = []
    with torch.no_grad():
        for tokens, lengths, labels in loader:
            tokens = tokens.to(device)
            lengths = lengths.to(device)
            logits = model(tokens, lengths)
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            labels_output.extend(labels.tolist())
    return np.asarray(labels_output, dtype=int), np.asarray(probabilities, dtype=float)


def train_sequence_fold(
    family,
    config,
    tokens,
    lengths,
    labels,
    fit_indices,
    validation_indices,
    vocabulary_size,
    fold,
    device,
    checkpoint_path,
    max_epochs,
    patience,
):
    seed = C.SEED + 100 * fold + sum(ord(character) for character in config["config_id"])
    C.set_seed(seed)
    model = create_sequence_model(family, vocabulary_size, config, device)
    class_counts = np.bincount(labels[fit_indices], minlength=2).astype(float)
    class_weights = len(fit_indices) / (2.0 * np.maximum(class_counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    fit_loader = sequence_loader(tokens, lengths, labels, fit_indices, 128, True, seed)
    validation_loader = sequence_loader(tokens, lengths, labels, validation_indices, 256, False, seed)

    best_auc = -np.inf
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch_tokens, batch_lengths, batch_labels in fit_loader:
            batch_tokens = batch_tokens.to(device)
            batch_lengths = batch_lengths.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_tokens, batch_lengths)
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(batch_labels)
            total_count += len(batch_labels)
        scheduler.step()
        validation_labels, validation_probabilities = sequence_predict(model, validation_loader, device)
        validation_auc = roc_auc_score(validation_labels, validation_probabilities)
        history.append(
            {"epoch": epoch, "train_loss": total_loss / max(total_count, 1), "validation_auc": validation_auc}
        )
        if validation_auc > best_auc + 1.0e-4:
            best_auc = float(validation_auc)
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    model.load_state_dict(best_state)
    validation_labels, validation_probabilities = sequence_predict(model, validation_loader, device)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "family": family,
            "config": dict(config),
            "vocabulary_size": vocabulary_size,
            "best_epoch": best_epoch,
        },
        checkpoint_path,
    )
    pd.DataFrame(history).to_csv(checkpoint_path.with_suffix(".history.csv"), index=False, encoding="utf-8-sig")
    return validation_probabilities, best_auc, best_epoch


def load_sequence_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = create_sequence_model(
        checkpoint["family"], checkpoint["vocabulary_size"], checkpoint["config"], device
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def run_sequence_family(
    family,
    configs,
    tokens,
    lengths,
    vocabulary_size,
    labels,
    train_indices,
    test_indices,
    fold_numbers,
    output_dir,
    device,
    max_epochs,
    patience,
):
    slug = "smiles_cnn" if family == "SMILES-CNN" else "smiles_rnn"
    fold_rows = []
    oof_by_config = {}
    for config in configs:
        print(f"{family} config={config['config_id']}", flush=True)
        oof = np.full(len(train_indices), np.nan, dtype=float)
        for fold in range(1, 6):
            validation_positions = np.where(fold_numbers == fold)[0]
            fit_positions = np.where(fold_numbers != fold)[0]
            checkpoint_path = output_dir / "baseline_models" / slug / config["config_id"] / f"fold_{fold}.pt"
            if checkpoint_path.exists():
                model, checkpoint = load_sequence_model(checkpoint_path, device)
                loader = sequence_loader(
                    tokens, lengths, labels, train_indices[validation_positions], 256, False, C.SEED + fold
                )
                _, validation_probabilities = sequence_predict(model, loader, device)
                best_auc = roc_auc_score(labels[train_indices[validation_positions]], validation_probabilities)
                best_epoch = int(checkpoint["best_epoch"])
                del model
            else:
                validation_probabilities, best_auc, best_epoch = train_sequence_fold(
                    family,
                    config,
                    tokens,
                    lengths,
                    labels,
                    train_indices[fit_positions],
                    train_indices[validation_positions],
                    vocabulary_size,
                    fold,
                    device,
                    checkpoint_path,
                    max_epochs,
                    patience,
                )
            oof[validation_positions] = validation_probabilities
            fold_rows.append(
                {
                    "model": family,
                    "config_id": config["config_id"],
                    "fold": fold,
                    "roc_auc": best_auc,
                    "best_epoch": best_epoch,
                }
            )
            print(f"  fold={fold} epoch={best_epoch} auc={best_auc:.4f}", flush=True)
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
        oof_by_config[config["config_id"]] = oof

    fold_table = pd.DataFrame(fold_rows)
    summary = (
        fold_table.groupby(["model", "config_id"], as_index=False)
        .agg(mean_roc_auc=("roc_auc", "mean"), std_roc_auc=("roc_auc", "std"))
        .sort_values("mean_roc_auc", ascending=False)
    )
    selected_id = str(summary.iloc[0]["config_id"])
    selected_config = next(config for config in configs if config["config_id"] == selected_id)
    selected_oof = oof_by_config[selected_id]
    threshold, _ = T.select_threshold(labels[train_indices], selected_oof)

    test_fold_probabilities = []
    for fold in range(1, 6):
        path = output_dir / "baseline_models" / slug / selected_id / f"fold_{fold}.pt"
        model, _ = load_sequence_model(path, device)
        loader = sequence_loader(tokens, lengths, labels, test_indices, 256, False, C.SEED + 50 + fold)
        test_labels, probabilities = sequence_predict(model, loader, device)
        test_fold_probabilities.append(probabilities)
        del model
    test_probabilities = np.mean(test_fold_probabilities, axis=0)
    oof_table = pd.DataFrame(
        {
            "dataset_index": train_indices,
            "label": labels[train_indices],
            "cv_fold": fold_numbers,
            "probability": selected_oof,
        }
    )
    test_table = pd.DataFrame(
        {"dataset_index": test_indices, "label": test_labels, "probability": test_probabilities}
    )
    fold_table.to_csv(output_dir / f"{slug}_cv_fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / f"{slug}_tuning_results.csv", index=False, encoding="utf-8-sig")
    oof_table.to_csv(output_dir / f"{slug}_oof_predictions.csv", index=False, encoding="utf-8-sig")
    test_table.to_csv(output_dir / f"{slug}_test_predictions.csv", index=False, encoding="utf-8-sig")
    return {
        "model": family,
        "category": "Sequence neural network",
        "input": "Canonical SMILES character sequence",
        "selected_config": selected_config,
        "cv_mean_roc_auc": float(summary.iloc[0]["mean_roc_auc"]),
        "cv_std_roc_auc": float(summary.iloc[0]["std_roc_auc"]),
        "threshold": threshold,
        "oof_metrics": T.metric_dict(labels[train_indices], selected_oof, threshold),
        "test_metrics": T.metric_dict(test_labels, test_probabilities, threshold),
        "oof_table": oof_table,
        "test_table": test_table,
    }


def gnn_result(output_dir):
    with open(output_dir / "tuned_run_summary.json", encoding="utf-8") as handle:
        summary = json.load(handle)
    oof_source = pd.read_csv(output_dir / "tuned_oof_predictions.csv")
    test_source = pd.read_csv(output_dir / "tuned_test_predictions.csv")
    oof_probability_column = "oof_probability" if "oof_probability" in oof_source else "probability"
    test_label_column = "label" if "label" in test_source else "true_label"
    test_probability_column = (
        "pred_probability" if "pred_probability" in test_source else "probability"
    )
    oof_table = pd.DataFrame(
        {
            "dataset_index": oof_source["dataset_index"],
            "label": oof_source["label"],
            "cv_fold": oof_source["cv_fold"],
            "probability": oof_source[oof_probability_column],
        }
    )
    test_table = pd.DataFrame(
        {
            "dataset_index": test_source["dataset_index"],
            "label": test_source[test_label_column],
            "probability": test_source[test_probability_column],
        }
    )
    tuned_table = pd.read_csv(output_dir / "extended_cv_hyperparameter_results.csv")
    selected = tuned_table[tuned_table["config_id"] == summary["selected_config_id"]].iloc[0]
    return {
        "model": "GINE",
        "category": "Graph neural network",
        "input": "Molecular graph (47 node + 12 edge features)",
        "selected_config": summary["selected_config"],
        "cv_mean_roc_auc": float(selected["mean_roc_auc"]),
        "cv_std_roc_auc": float(selected["std_roc_auc"]),
        "threshold": float(summary["threshold_from_training_oof"]),
        "oof_metrics": summary["training_oof_metrics"],
        "test_metrics": summary["independent_test_metrics"],
        "oof_table": oof_table,
        "test_table": test_table,
    }


def serialize_result(result):
    return {
        key: value
        for key, value in result.items()
        if key not in {"oof_table", "test_table"}
    }


def comparison_outputs(results, output_dir):
    rows = []
    for result in results:
        metrics = result["test_metrics"]
        rows.append(
            {
                "model": result["model"],
                "category": result["category"],
                "input": result["input"],
                "selected_config": json.dumps(result["selected_config"], ensure_ascii=False),
                "cv_mean_roc_auc": result["cv_mean_roc_auc"],
                "cv_std_roc_auc": result["cv_std_roc_auc"],
                "threshold": result["threshold"],
                "test_roc_auc": metrics["roc_auc"],
                "test_pr_auc": metrics["pr_auc"],
                "test_accuracy": metrics["accuracy"],
                "test_balanced_accuracy": metrics["balanced_accuracy"],
                "test_precision": metrics["precision"],
                "test_recall": metrics["recall_sensitivity"],
                "test_specificity": metrics["specificity"],
                "test_f1": metrics["f1"],
                "test_mcc": metrics["mcc"],
            }
        )
    table = pd.DataFrame(rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    table.to_csv(output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")

    metrics_to_plot = [
        ("test_roc_auc", "ROC-AUC"),
        ("test_pr_auc", "PR-AUC"),
        ("test_balanced_accuracy", "Balanced Accuracy"),
        ("test_f1", "F1"),
    ]
    model_colors = {
        "GINE": "#4C78A8",
        "XGBoost": "#F28E2B",
        "Random Forest": "#59A14F",
        "SMILES-CNN": "#E15759",
        "SMILES-RNN": "#B07AA1",
    }
    x = np.arange(len(metrics_to_plot))
    width = 0.15
    fig, axis = plt.subplots(figsize=(11.5, 6.3), facecolor="white")
    for model_index, row in table.iterrows():
        values = [float(row[column]) for column, _ in metrics_to_plot]
        offsets = x + (model_index - (len(table) - 1) / 2) * width
        bars = axis.bar(
            offsets,
            values,
            width=width,
            label=row["model"],
            color=model_colors[row["model"]],
        )
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], fontsize=7, padding=2, rotation=90)
    axis.set_xticks(x, [label for _, label in metrics_to_plot])
    axis.set_ylim(0.45, 1.02)
    axis.set_ylabel("Independent test score")
    axis.set_title("Neurotoxicity Model Comparison on the Same Independent Test Set")
    axis.grid(axis="y", alpha=0.22)
    axis.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_metrics.png", dpi=300, facecolor="white")
    fig.savefig(output_dir / "model_comparison_metrics.pdf", facecolor="white")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.0, 6.5), facecolor="white")
    for result in results:
        test_table = result["test_table"]
        fpr, tpr, _ = roc_curve(test_table["label"], test_table["probability"])
        auc = roc_auc_score(test_table["label"], test_table["probability"])
        axis.plot(
            fpr,
            tpr,
            linewidth=2.0,
            color=model_colors[result["model"]],
            label=f"{result['model']} (AUC={auc:.3f})",
        )
    axis.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1.2)
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("Independent Test ROC Comparison")
    axis.grid(alpha=0.22)
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_roc.png", dpi=300, facecolor="white")
    fig.savefig(output_dir / "model_comparison_roc.pdf", facecolor="white")
    plt.close(fig)
    return table


def main():
    args = parse_args()
    start_time = time.time()
    output_dir = Path(args.out).resolve()
    device = T.choose_device(args.device)
    torch.set_num_threads(min(os.cpu_count() or 4, 8))
    C.set_seed(C.SEED)

    cleaned = pd.read_csv(output_dir / "cleaned_dataset.csv")
    train_indices, test_indices, fold_numbers, labels = get_split(output_dir, cleaned)
    results = [gnn_result(output_dir)]
    results.extend(
        ensure_fingerprint_results(
            output_dir, labels, train_indices, test_indices, args.resume
        )
    )

    vocabulary = build_vocabulary(cleaned.iloc[train_indices]["SMILES"].tolist())
    max_length = 128
    tokens, lengths = encode_smiles(cleaned["SMILES"].tolist(), vocabulary, max_length)
    with open(output_dir / "smiles_vocabulary.json", "w", encoding="utf-8") as handle:
        json.dump(
            {"padding_index": 0, "unknown_index": 1, "max_length": max_length, "characters": vocabulary},
            handle,
            ensure_ascii=False,
            indent=2,
        )
    results.append(
        run_sequence_family(
            "SMILES-CNN",
            CNN_CONFIGS,
            tokens,
            lengths,
            len(vocabulary) + 2,
            labels,
            train_indices,
            test_indices,
            fold_numbers,
            output_dir,
            device,
            args.sequence_max_epochs,
            args.sequence_patience,
        )
    )
    results.append(
        run_sequence_family(
            "SMILES-RNN",
            RNN_CONFIGS,
            tokens,
            lengths,
            len(vocabulary) + 2,
            labels,
            train_indices,
            test_indices,
            fold_numbers,
            output_dir,
            device,
            args.sequence_max_epochs,
            args.sequence_patience,
        )
    )

    table = comparison_outputs(results, output_dir)
    summary = {
        "protocol": "same cleaned data, same 80/20 split, same five CV folds",
        "sequence_max_length": max_length,
        "results": [serialize_result(result) for result in results],
        "elapsed_seconds": float(time.time() - start_time),
    }
    with open(output_dir / "model_comparison_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(table[["model", "cv_mean_roc_auc", "test_roc_auc", "test_balanced_accuracy", "test_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
