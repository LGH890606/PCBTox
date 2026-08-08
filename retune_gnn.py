
import argparse
import gc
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
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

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

NEW_CONFIGS = [
    {
        "config_id": "light_2layer",
        "hidden_dim": 96,
        "num_layers": 2,
        "dropout": 0.10,
        "learning_rate": 1.5e-3,
        "weight_decay": 1.0e-6,
        "batch_size": 128,
    },
    {
        "config_id": "compact_4layer",
        "hidden_dim": 96,
        "num_layers": 4,
        "dropout": 0.20,
        "learning_rate": 7.0e-4,
        "weight_decay": 1.0e-5,
        "batch_size": 64,
    },
    {
        "config_id": "wide_3layer",
        "hidden_dim": 128,
        "num_layers": 3,
        "dropout": 0.20,
        "learning_rate": 7.0e-4,
        "weight_decay": 1.0e-5,
        "batch_size": 64,
    },
    {
        "config_id": "balanced_4layer",
        "hidden_dim": 128,
        "num_layers": 4,
        "dropout": 0.30,
        "learning_rate": 5.0e-4,
        "weight_decay": 5.0e-5,
        "batch_size": 128,
    },
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    return parser.parse_args()


def fold_indices(split_table):
    train_indices = split_table.loc[split_table["split"] == "train", "dataset_index"].to_numpy(dtype=int)
    test_indices = split_table.loc[split_table["split"] == "test", "dataset_index"].to_numpy(dtype=int)
    fold_numbers = split_table.set_index("dataset_index").loc[train_indices, "cv_validation_fold"].to_numpy(dtype=int)
    folds = []
    for fold in range(1, 6):
        validation_positions = np.where(fold_numbers == fold)[0]
        fit_positions = np.where(fold_numbers != fold)[0]
        folds.append((fit_positions, validation_positions))
    return train_indices, test_indices, fold_numbers, folds


def checkpoint_directory(output_dir, config_id):
    old_directory = output_dir / "cv_checkpoints" / config_id
    if old_directory.exists():
        return old_directory
    return output_dir / "extended_cv_checkpoints" / config_id


def evaluate_selected_checkpoints(
    output_dir, config_id, graphs, labels, train_indices, test_indices, fold_numbers, device
):
    directory = checkpoint_directory(output_dir, config_id)
    oof_probabilities = np.full(len(train_indices), np.nan, dtype=float)
    test_fold_probabilities = []
    selected_directory = output_dir / "tuned_selected_models"
    selected_directory.mkdir(parents=True, exist_ok=True)

    for fold in range(1, 6):
        checkpoint_path = directory / f"fold_{fold}.pt"
        model, checkpoint = T.load_checkpoint_model(checkpoint_path, device)
        validation_positions = np.where(fold_numbers == fold)[0]
        validation_indices = train_indices[validation_positions]
        validation_loader = T.subset_loader(
            graphs, validation_indices, 128, False, C.SEED + fold
        )
        validation_labels, validation_probabilities = T.predict(model, validation_loader, device)
        if not np.array_equal(validation_labels, labels[validation_indices]):
            raise AssertionError("Validation prediction order mismatch.")
        oof_probabilities[validation_positions] = validation_probabilities

        test_loader = T.subset_loader(graphs, test_indices, 128, False, C.SEED + 50 + fold)
        test_labels, test_probabilities = T.predict(model, test_loader, device)
        test_fold_probabilities.append(test_probabilities)

        shutil.copy2(checkpoint_path, selected_directory / f"fold_{fold}.pt")
        history_path = checkpoint_path.with_suffix(".history.csv")
        shutil.copy2(history_path, selected_directory / f"fold_{fold}.history.csv")
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    return oof_probabilities, test_labels, np.mean(np.vstack(test_fold_probabilities), axis=0)


def plot_confusion_matrix(oof_labels, oof_probabilities, test_labels, test_probabilities, threshold, path):
    cv_predictions = (oof_probabilities >= threshold).astype(int)
    test_predictions = (test_probabilities >= threshold).astype(int)
    cv_matrix = confusion_matrix(oof_labels, cv_predictions, labels=[0, 1])
    test_matrix = confusion_matrix(test_labels, test_predictions, labels=[0, 1])
    color_matrix = cv_matrix + test_matrix

    fig, axis = plt.subplots(figsize=(6.4, 5.6), facecolor="white", layout="constrained")
    image = axis.imshow(color_matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            color = "white" if color_matrix[row, column] > color_matrix.max() * 0.56 else "#333333"
            axis.text(
                column,
                row,
                f"CV: {cv_matrix[row, column]}\nTest: {test_matrix[row, column]}",
                ha="center",
                va="center",
                fontsize=11,
                color=color,
            )
    axis.set_xticks([0, 1], ["Negative", "Positive"])
    axis.set_yticks([0, 1], ["Negative", "Positive"])
    axis.tick_params(axis="y", labelrotation=90, pad=12)
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")
    axis.set_title("In Vivo Dataset Confusion Matrix (CV & Test)")
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(path.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return cv_matrix, test_matrix


def plot_mean_loss(selected_directory, path):
    fold_histories = []
    for fold in range(1, 6):
        history = pd.read_csv(selected_directory / f"fold_{fold}.history.csv")
        fold_histories.append(history.set_index("epoch")["train_loss"].rename(f"fold_{fold}"))
    loss_table = pd.concat(fold_histories, axis=1)
    mean_loss = loss_table.mean(axis=1, skipna=True)
    loss_table.assign(mean_loss=mean_loss).to_csv(
        path.with_name("fivefold_training_loss_values.csv"), encoding="utf-8-sig"
    )

    fig, axis = plt.subplots(figsize=(6.4, 5.0), facecolor="white")
    axis.plot(mean_loss.index, mean_loss.values, color="#2457FF", linewidth=1.8, label="Mean Loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("Training Loss Curve")
    axis.grid(alpha=0.28)
    axis.set_xlim(1, int(mean_loss.index.max()))
    axis.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_roc(oof_table, test_table, path):
    mean_fpr = np.linspace(0, 1, 300)
    fold_tprs = []
    fold_aucs = []
    for fold in range(1, 6):
        fold_table = oof_table[oof_table["cv_fold"] == fold]
        fpr, tpr, _ = roc_curve(fold_table["label"], fold_table["oof_probability"])
        interpolated = np.interp(mean_fpr, fpr, tpr)
        interpolated[0] = 0.0
        fold_tprs.append(interpolated)
        fold_aucs.append(roc_auc_score(fold_table["label"], fold_table["oof_probability"]))
    mean_tpr = np.mean(fold_tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(fold_tprs, axis=0)
    mean_auc = float(np.mean(fold_aucs))

    test_fpr, test_tpr, _ = roc_curve(test_table["true_label"], test_table["pred_probability"])
    test_auc = roc_auc_score(test_table["true_label"], test_table["pred_probability"])

    fig, axis = plt.subplots(figsize=(6.4, 6.4), facecolor="white")
    axis.plot(mean_fpr, mean_tpr, color="#2457FF", linewidth=2.2, label=f"5-Fold Mean AUC = {mean_auc:.2f}")
    axis.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - std_tpr, 0),
        np.minimum(mean_tpr + std_tpr, 1),
        color="#6F8CFF",
        alpha=0.24,
        linewidth=0,
    )
    axis.plot(test_fpr, test_tpr, color="#FF8C1A", linewidth=2.0, label=f"Test AUC = {test_auc:.2f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1.2)
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("ROC Curve (5-Fold CV vs Test Set)")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_tuning(summary, path):
    ordered = summary.sort_values("mean_roc_auc", ascending=True)
    fig, axis = plt.subplots(figsize=(8.5, 5.8), facecolor="white")
    axis.barh(ordered["config_id"], ordered["mean_roc_auc"], color="#4C78A8")
    for index, value in enumerate(ordered["mean_roc_auc"]):
        axis.text(value + 0.001, index, f"{value:.4f}", va="center", fontsize=9)
    axis.set_xlim(max(0.70, ordered["mean_roc_auc"].min() - 0.02), ordered["mean_roc_auc"].max() + 0.02)
    axis.set_xlabel("Mean five-fold ROC-AUC")
    axis.set_title("Extended GINE Hyperparameter Search")
    axis.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    start_time = time.time()
    output_dir = Path(args.out).resolve()
    device = T.choose_device(args.device)
    torch.set_num_threads(min(os.cpu_count() or 4, 8))
    C.set_seed(C.SEED)

    cleaned = pd.read_csv(output_dir / "cleaned_dataset.csv")
    split_table = pd.read_csv(output_dir / "split_assignments.csv")
    graphs = T.build_graphs(cleaned)
    labels = cleaned["label"].to_numpy(dtype=int)
    train_indices, test_indices, fold_numbers, folds = fold_indices(split_table)

    old_fold_results = pd.read_csv(output_dir / "cv_fold_results.csv")
    new_fold_rows = []
    new_oof_directory = output_dir / "extended_oof"
    new_oof_directory.mkdir(parents=True, exist_ok=True)
    for config in NEW_CONFIGS:
        print(f"config={config['config_id']}", flush=True)
        oof_probabilities = np.full(len(train_indices), np.nan, dtype=float)
        for fold, (fit_positions, validation_positions) in enumerate(folds, start=1):
            checkpoint_path = output_dir / "extended_cv_checkpoints" / config["config_id"] / f"fold_{fold}.pt"
            if checkpoint_path.exists():
                model, checkpoint = T.load_checkpoint_model(checkpoint_path, device)
                validation_loader = T.subset_loader(
                    graphs, train_indices[validation_positions], 128, False, C.SEED + fold
                )
                validation_labels, validation_probabilities = T.predict(model, validation_loader, device)
                metrics = T.metric_dict(validation_labels, validation_probabilities, 0.5)
                metrics.update(
                    {
                        "config_id": config["config_id"],
                        "fold": fold,
                        "best_epoch": int(checkpoint["best_epoch"]),
                        "epochs_run": len(pd.read_csv(checkpoint_path.with_suffix(".history.csv"))),
                    }
                )
                del model
            else:
                validation_probabilities, metrics = T.train_fold(
                    graphs,
                    train_indices[fit_positions],
                    train_indices[validation_positions],
                    config,
                    fold,
                    device,
                    checkpoint_path,
                    args.max_epochs,
                    args.patience,
                    int(config["batch_size"]),
                )
            oof_probabilities[validation_positions] = validation_probabilities
            new_fold_rows.append(metrics)
            print(
                f"  fold={fold} epoch={metrics['best_epoch']} auc={metrics['roc_auc']:.4f} pr_auc={metrics['pr_auc']:.4f}",
                flush=True,
            )
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
        pd.DataFrame(
            {
                "dataset_index": train_indices,
                "cv_fold": fold_numbers,
                "label": labels[train_indices],
                "oof_probability": oof_probabilities,
            }
        ).to_csv(new_oof_directory / f"{config['config_id']}.csv", index=False, encoding="utf-8-sig")

    all_fold_results = pd.concat([old_fold_results, pd.DataFrame(new_fold_rows)], ignore_index=True)
    all_fold_results.to_csv(output_dir / "extended_cv_fold_results.csv", index=False, encoding="utf-8-sig")
    summary = (
        all_fold_results.groupby("config_id", as_index=False)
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
    summary.to_csv(output_dir / "extended_cv_hyperparameter_results.csv", index=False, encoding="utf-8-sig")
    selected_id = str(summary.iloc[0]["config_id"])
    selected_directory = checkpoint_directory(output_dir, selected_id)
    selected_checkpoint = torch.load(selected_directory / "fold_1.pt", map_location="cpu", weights_only=False)
    selected_config = dict(selected_checkpoint["config"])

    oof_probabilities, test_labels, test_probabilities = evaluate_selected_checkpoints(
        output_dir,
        selected_id,
        graphs,
        labels,
        train_indices,
        test_indices,
        fold_numbers,
        device,
    )
    threshold, threshold_table = T.select_threshold(labels[train_indices], oof_probabilities)
    threshold_table.to_csv(output_dir / "tuned_threshold_search.csv", index=False, encoding="utf-8-sig")

    oof_table = cleaned.iloc[train_indices].copy()
    oof_table["cv_fold"] = fold_numbers
    oof_table["oof_probability"] = oof_probabilities
    oof_table["oof_prediction"] = (oof_probabilities >= threshold).astype(int)
    oof_table.to_csv(output_dir / "tuned_oof_predictions.csv", index=False, encoding="utf-8-sig")

    test_table = cleaned.iloc[test_indices].copy()
    test_table["true_label"] = test_labels
    test_table["pred_probability"] = test_probabilities
    test_table["pred_label"] = (test_probabilities >= threshold).astype(int)
    test_table["correct"] = test_table["true_label"] == test_table["pred_label"]
    test_table.to_csv(output_dir / "tuned_test_predictions.csv", index=False, encoding="utf-8-sig")

    oof_metrics = T.metric_dict(labels[train_indices], oof_probabilities, threshold)
    test_metrics = T.metric_dict(test_labels, test_probabilities, threshold)
    pd.DataFrame(
        [{"split": "training_oof", **oof_metrics}, {"split": "independent_test", **test_metrics}]
    ).to_csv(output_dir / "tuned_model_metrics.csv", index=False, encoding="utf-8-sig")

    cv_matrix, test_matrix = plot_confusion_matrix(
        labels[train_indices],
        oof_probabilities,
        test_labels,
        test_probabilities,
        threshold,
        output_dir / "fivefold_confusion_matrix.png",
    )
    plot_mean_loss(output_dir / "tuned_selected_models", output_dir / "fivefold_training_loss.png")
    plot_roc(oof_table, test_table, output_dir / "fivefold_roc_vs_test.png")
    plot_tuning(summary, output_dir / "extended_gnn_tuning.png")

    result = {
        "selected_config_id": selected_id,
        "selected_config": selected_config,
        "selection_metric": "mean five-fold validation ROC-AUC",
        "threshold_from_training_oof": threshold,
        "training_oof_metrics": oof_metrics,
        "independent_test_metrics": test_metrics,
        "cv_confusion_matrix": cv_matrix.tolist(),
        "test_confusion_matrix": test_matrix.tolist(),
        "elapsed_seconds": float(time.time() - start_time),
    }
    with open(output_dir / "tuned_run_summary.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(
        f"selected={selected_id} threshold={threshold:.3f} test_auc={test_metrics['roc_auc']:.4f} "
        f"test_bacc={test_metrics['balanced_accuracy']:.4f} test_f1={test_metrics['f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
