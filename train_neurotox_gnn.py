
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch_geometric.loader import DataLoader

import common as C


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "axes.unicode_minus": False,
    }
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = str(PROJECT_ROOT / "data" / "in_vivo.csv")
DEFAULT_OUT = str(PROJECT_ROOT / "results")

CONFIGS = [
    {
        "config_id": "compact",
        "hidden_dim": 96,
        "num_layers": 3,
        "dropout": 0.15,
        "learning_rate": 1.0e-3,
        "weight_decay": 1.0e-5,
    },
    {
        "config_id": "original",
        "hidden_dim": 160,
        "num_layers": 5,
        "dropout": 0.20,
        "learning_rate": 1.0e-3,
        "weight_decay": 1.0e-5,
    },
    {
        "config_id": "regularized",
        "hidden_dim": 160,
        "num_layers": 5,
        "dropout": 0.35,
        "learning_rate": 5.0e-4,
        "weight_decay": 5.0e-5,
    },
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clean_dataset(path, output_dir):
    raw = pd.read_csv(path)
    if raw.shape[1] < 2:
        raise ValueError("The input CSV must contain at least two columns.")

    work = raw.iloc[:, :2].copy()
    work.columns = ["raw_smiles", "raw_label"]
    work.insert(0, "source_row", np.arange(2, len(work) + 2))
    work["label"] = pd.to_numeric(work["raw_label"], errors="coerce")
    work["SMILES"] = work["raw_smiles"].apply(C.canonicalize_smiles)
    work["exclusion_reason"] = ""
    work.loc[~work["label"].isin([0, 1]), "exclusion_reason"] = "invalid_label"
    work.loc[work["SMILES"].isna(), "exclusion_reason"] = "invalid_smiles"

    initially_valid = work[work["exclusion_reason"] == ""].copy()
    conflicting = (
        initially_valid.groupby("SMILES")["label"].nunique().loc[lambda values: values > 1].index
    )
    work.loc[work["SMILES"].isin(conflicting), "exclusion_reason"] = "conflicting_label"

    non_conflicting = work[work["exclusion_reason"] == ""].copy()
    duplicate_mask = non_conflicting.duplicated("SMILES", keep="first")
    duplicate_rows = non_conflicting.loc[duplicate_mask, "source_row"]
    work.loc[work["source_row"].isin(duplicate_rows), "exclusion_reason"] = "duplicate_structure"

    cleaned = work[work["exclusion_reason"] == ""].copy()
    cleaned = cleaned[["source_row", "SMILES", "label"]].reset_index(drop=True)
    cleaned["label"] = cleaned["label"].astype(int)
    cleaned.insert(0, "dataset_index", np.arange(len(cleaned)))

    excluded = work[work["exclusion_reason"] != ""].copy()
    excluded.to_csv(output_dir / "excluded_rows.csv", index=False, encoding="utf-8-sig")
    cleaned.to_csv(output_dir / "cleaned_dataset.csv", index=False, encoding="utf-8-sig")

    summary = {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(cleaned)),
        "class_0": int((cleaned["label"] == 0).sum()),
        "class_1": int((cleaned["label"] == 1).sum()),
        "invalid_smiles_rows": int((work["exclusion_reason"] == "invalid_smiles").sum()),
        "invalid_label_rows": int((work["exclusion_reason"] == "invalid_label").sum()),
        "conflicting_label_rows": int((work["exclusion_reason"] == "conflicting_label").sum()),
        "duplicate_structure_rows": int((work["exclusion_reason"] == "duplicate_structure").sum()),
        "conflicting_unique_structures": int(len(conflicting)),
    }
    with open(output_dir / "data_cleaning_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return cleaned, summary


def build_graphs(cleaned):
    graphs = []
    for row in cleaned.itertuples(index=False):
        graph = C.smiles_to_graph(row.SMILES, row.label, row.dataset_index)
        if graph is None:
            raise ValueError(f"Unexpected graph construction failure: {row.SMILES}")
        graphs.append(graph)
    return graphs


def subset_loader(graphs, indices, batch_size, shuffle, seed):
    subset = [graphs[int(index)] for index in indices]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def predict(model, loader, device):
    model.eval()
    probabilities = []
    labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist())
            labels.extend(batch.y.detach().cpu().tolist())
    return np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)


def metric_dict(labels, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold(labels, probabilities):
    rows = []
    for threshold in np.linspace(0.10, 0.90, 161):
        metrics = metric_dict(labels, probabilities, threshold)
        rows.append(metrics)
    rows.sort(
        key=lambda row: (
            row["balanced_accuracy"],
            row["f1"],
            -abs(row["threshold"] - 0.5),
        ),
        reverse=True,
    )
    return float(rows[0]["threshold"]), pd.DataFrame(rows)


def create_model(config, device):
    return C.GINEClassifier(
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
    ).to(device)


def train_fold(
    graphs,
    train_indices,
    validation_indices,
    config,
    fold_number,
    device,
    checkpoint_path,
    max_epochs,
    patience,
    batch_size,
):
    fold_seed = C.SEED + 100 * fold_number + sum(ord(char) for char in config["config_id"])
    C.set_seed(fold_seed)
    model = create_model(config, device)

    train_labels = np.array([int(graphs[int(index)].y.item()) for index in train_indices])
    counts = np.bincount(train_labels, minlength=2).astype(float)
    class_weights = len(train_labels) / (2.0 * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    train_loader = subset_loader(graphs, train_indices, batch_size, True, fold_seed)
    validation_loader = subset_loader(
        graphs, validation_indices, batch_size * 2, False, fold_seed
    )

    best_auc = -np.inf
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * batch.num_graphs
            total_count += batch.num_graphs
        scheduler.step()

        validation_labels, validation_probabilities = predict(model, validation_loader, device)
        validation_auc = roc_auc_score(validation_labels, validation_probabilities)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(total_count, 1),
                "validation_auc": float(validation_auc),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if validation_auc > best_auc + 1.0e-4:
            best_auc = float(validation_auc)
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    model.load_state_dict(best_state)
    validation_labels, validation_probabilities = predict(model, validation_loader, device)
    fold_metrics = metric_dict(validation_labels, validation_probabilities, threshold=0.5)
    fold_metrics.update(
        {
            "config_id": config["config_id"],
            "fold": fold_number,
            "best_epoch": best_epoch,
            "epochs_run": len(history),
        }
    )

    checkpoint = {
        "model_state_dict": best_state,
        "config": dict(config),
        "fold": fold_number,
        "best_epoch": best_epoch,
        "validation_auc": best_auc,
        "seed": fold_seed,
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    pd.DataFrame(history).to_csv(
        checkpoint_path.with_suffix(".history.csv"), index=False, encoding="utf-8-sig"
    )
    return validation_probabilities, fold_metrics


def load_checkpoint_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = create_model(checkpoint["config"], device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def plot_performance(cv_summary, labels, probabilities, threshold, output_path):
    predictions = (probabilities >= threshold).astype(int)
    confusion = confusion_matrix(labels, predictions, labels=[0, 1])
    fpr, tpr, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    test_metrics = metric_dict(labels, probabilities, threshold)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), facecolor="white")
    x = np.arange(len(cv_summary))
    axes[0, 0].bar(
        x,
        cv_summary["mean_roc_auc"],
        yerr=cv_summary["std_roc_auc"],
        color=["#4C78A8", "#59A14F", "#E15759"],
        capsize=4,
    )
    axes[0, 0].set_xticks(x, cv_summary["config_id"])
    axes[0, 0].set_ylim(0.5, 1.0)
    axes[0, 0].set_ylabel("Mean validation ROC-AUC")
    axes[0, 0].set_title("Five-fold hyperparameter comparison")
    axes[0, 0].grid(axis="y", alpha=0.20)

    axes[0, 1].plot(fpr, tpr, color="#C23B33", linewidth=2.2)
    axes[0, 1].plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
    axes[0, 1].set_xlabel("False positive rate")
    axes[0, 1].set_ylabel("True positive rate")
    axes[0, 1].set_title(f"Independent test ROC (AUC={test_metrics['roc_auc']:.3f})")
    axes[0, 1].grid(alpha=0.20)

    prevalence = float(np.mean(labels))
    axes[1, 0].plot(recall, precision, color="#2A6F97", linewidth=2.2)
    axes[1, 0].axhline(prevalence, linestyle="--", color="#888888", linewidth=1)
    axes[1, 0].set_xlabel("Recall")
    axes[1, 0].set_ylabel("Precision")
    axes[1, 0].set_title(f"Independent test PR (AP={test_metrics['pr_auc']:.3f})")
    axes[1, 0].grid(alpha=0.20)

    image = axes[1, 1].imshow(confusion, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axes[1, 1].text(
                column,
                row,
                str(confusion[row, column]),
                ha="center",
                va="center",
                fontsize=15,
                color="white" if confusion[row, column] > confusion.max() / 2 else "#111111",
            )
    axes[1, 1].set_xticks([0, 1], ["Predicted 0", "Predicted 1"])
    axes[1, 1].set_yticks([0, 1], ["True 0", "True 1"])
    axes[1, 1].set_title(
        f"Test confusion matrix (threshold={threshold:.3f}, bACC={test_metrics['balanced_accuracy']:.3f})"
    )

    fig.suptitle("In-vivo neurotoxicity GINE model", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=300, facecolor="white")
    fig.savefig(output_path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    start_time = time.time()
    output_dir = Path(args.out).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    search_dir = output_dir / "cv_checkpoints"
    selected_dir = output_dir / "selected_models"
    device = choose_device(args.device)
    torch.set_num_threads(min(os.cpu_count() or 4, 8))
    C.set_seed(C.SEED)

    print(f"device={device}", flush=True)
    cleaned, cleaning_summary = clean_dataset(args.data, output_dir)
    graphs = build_graphs(cleaned)
    labels = cleaned["label"].to_numpy(dtype=int)
    all_indices = np.arange(len(cleaned))
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.20,
        random_state=C.SEED,
        stratify=labels,
    )
    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    print(
        f"clean={len(cleaned)} train={len(train_indices)} test={len(test_indices)} "
        f"train_positive={labels[train_indices].mean():.3f} "
        f"test_positive={labels[test_indices].mean():.3f}",
        flush=True,
    )

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    folds = list(splitter.split(train_indices, labels[train_indices]))
    fold_assignment = np.full(len(cleaned), -1, dtype=int)
    for fold_number, (_, validation_positions) in enumerate(folds, start=1):
        fold_assignment[train_indices[validation_positions]] = fold_number

    split_table = cleaned.copy()
    split_table["split"] = "test"
    split_table.loc[train_indices, "split"] = "train"
    split_table["cv_validation_fold"] = fold_assignment
    split_table.to_csv(output_dir / "split_assignments.csv", index=False, encoding="utf-8-sig")

    fold_rows = []
    config_oof = {}
    for config in CONFIGS:
        print(f"config={config['config_id']}", flush=True)
        oof_probabilities = np.full(len(train_indices), np.nan, dtype=float)
        for fold_number, (fit_positions, validation_positions) in enumerate(folds, start=1):
            fit_indices = train_indices[fit_positions]
            validation_indices = train_indices[validation_positions]
            checkpoint_path = search_dir / config["config_id"] / f"fold_{fold_number}.pt"
            validation_probabilities, fold_metrics = train_fold(
                graphs,
                fit_indices,
                validation_indices,
                config,
                fold_number,
                device,
                checkpoint_path,
                args.max_epochs,
                args.patience,
                args.batch_size,
            )
            oof_probabilities[validation_positions] = validation_probabilities
            fold_rows.append(fold_metrics)
            print(
                f"  fold={fold_number} epoch={fold_metrics['best_epoch']} "
                f"auc={fold_metrics['roc_auc']:.4f} pr_auc={fold_metrics['pr_auc']:.4f}",
                flush=True,
            )
            if device.type == "mps":
                torch.mps.empty_cache()
        config_oof[config["config_id"]] = oof_probabilities

    fold_results = pd.DataFrame(fold_rows)
    fold_results.to_csv(output_dir / "cv_fold_results.csv", index=False, encoding="utf-8-sig")
    cv_summary = (
        fold_results.groupby("config_id", as_index=False)
        .agg(
            mean_roc_auc=("roc_auc", "mean"),
            std_roc_auc=("roc_auc", "std"),
            mean_pr_auc=("pr_auc", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            mean_best_epoch=("best_epoch", "mean"),
        )
        .sort_values(["mean_roc_auc", "mean_pr_auc"], ascending=False)
        .reset_index(drop=True)
    )
    cv_summary.to_csv(output_dir / "cv_hyperparameter_results.csv", index=False, encoding="utf-8-sig")
    selected_id = str(cv_summary.iloc[0]["config_id"])
    selected_config = next(config for config in CONFIGS if config["config_id"] == selected_id)
    selected_oof = config_oof[selected_id]
    threshold, threshold_table = select_threshold(labels[train_indices], selected_oof)
    threshold_table.to_csv(output_dir / "threshold_search.csv", index=False, encoding="utf-8-sig")

    oof_table = cleaned.iloc[train_indices].copy()
    oof_table["cv_fold"] = fold_assignment[train_indices]
    oof_table["oof_probability"] = selected_oof
    oof_table["oof_prediction"] = (selected_oof >= threshold).astype(int)
    oof_table.to_csv(output_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")

    selected_dir.mkdir(parents=True, exist_ok=True)
    test_fold_probabilities = []
    for fold_number in range(1, 6):
        source_checkpoint = search_dir / selected_id / f"fold_{fold_number}.pt"
        selected_checkpoint = selected_dir / f"fold_{fold_number}.pt"
        shutil.copy2(source_checkpoint, selected_checkpoint)
        model, _ = load_checkpoint_model(selected_checkpoint, device)
        test_loader = subset_loader(
            graphs, test_indices, args.batch_size * 2, False, C.SEED + fold_number
        )
        test_labels, fold_probabilities = predict(model, test_loader, device)
        test_fold_probabilities.append(fold_probabilities)
        del model
    test_probabilities = np.mean(np.vstack(test_fold_probabilities), axis=0)
    test_predictions = (test_probabilities >= threshold).astype(int)
    test_table = cleaned.iloc[test_indices].copy()
    test_table["true_label"] = test_labels
    test_table["pred_probability"] = test_probabilities
    test_table["pred_label"] = test_predictions
    test_table["correct"] = test_table["true_label"] == test_table["pred_label"]
    for fold_number, fold_probabilities in enumerate(test_fold_probabilities, start=1):
        test_table[f"fold_{fold_number}_probability"] = fold_probabilities
    test_table.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    oof_metrics = metric_dict(labels[train_indices], selected_oof, threshold)
    test_metrics = metric_dict(test_labels, test_probabilities, threshold)
    metric_rows = []
    for data_split, values in [("training_oof", oof_metrics), ("independent_test", test_metrics)]:
        row = {"split": data_split}
        row.update(values)
        metric_rows.append(row)
    pd.DataFrame(metric_rows).to_csv(
        output_dir / "model_metrics.csv", index=False, encoding="utf-8-sig"
    )

    run_summary = {
        "data_path": str(Path(args.data).resolve()),
        "output_dir": str(output_dir),
        "device": str(device),
        "seed": C.SEED,
        "split_protocol": "stratified 80% train / 20% untouched test",
        "cv_protocol": "five-fold stratified CV within the 80% training set",
        "ensemble_protocol": "mean probability from the five selected CV fold models",
        "selected_config": selected_config,
        "selected_threshold_from_training_oof": threshold,
        "data_cleaning": cleaning_summary,
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "training_oof_metrics": oof_metrics,
        "independent_test_metrics": test_metrics,
        "elapsed_seconds": float(time.time() - start_time),
    }
    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, ensure_ascii=False, indent=2)

    plot_performance(
        cv_summary,
        test_labels,
        test_probabilities,
        threshold,
        output_dir / "model_performance.png",
    )
    print(
        f"selected={selected_id} threshold={threshold:.3f} "
        f"test_auc={test_metrics['roc_auc']:.4f} "
        f"test_bacc={test_metrics['balanced_accuracy']:.4f} "
        f"test_f1={test_metrics['f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
