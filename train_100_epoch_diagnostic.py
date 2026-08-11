# -*- coding: utf-8 -*-
"""Run a 100-epoch diagnostic continuation of the selected GINE configuration.

The data cleaning, 80/20 split, and five CV folds are read from the existing
workflow outputs. The selected ``wide_3layer`` configuration is retrained from
the same fold partitions with early stopping disabled for this diagnostic run,
so the loss curve contains all 100 epochs.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import common as C
import retune_gnn as R
import train_neurotox_gnn as T


DEFAULT_OUT = str(Path(__file__).resolve().parent / "results")

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    }
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Retrain all folds even when complete diagnostic checkpoints exist.",
    )
    return parser.parse_args()


def get_split(split_table):
    train_indices = split_table.loc[
        split_table["split"] == "train", "dataset_index"
    ].to_numpy(dtype=int)
    test_indices = split_table.loc[
        split_table["split"] == "test", "dataset_index"
    ].to_numpy(dtype=int)
    fold_numbers = (
        split_table.set_index("dataset_index")
        .loc[train_indices, "cv_validation_fold"]
        .to_numpy(dtype=int)
    )
    folds = []
    for fold in range(1, 6):
        validation_positions = np.where(fold_numbers == fold)[0]
        fit_positions = np.where(fold_numbers != fold)[0]
        folds.append((fit_positions, validation_positions))
    return train_indices, test_indices, fold_numbers, folds


def load_selected_config(output_dir):
    summary_path = output_dir / "tuned_run_summary.json"
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    return summary["selected_config_id"], dict(summary["selected_config"])


def train_longrun(output_dir, graphs, labels, train_indices, test_indices, fold_numbers, folds, config, device, max_epochs, batch_size, force_retrain):
    config_id = str(config["config_id"])
    checkpoint_dir = output_dir / "longrun_100_cv_checkpoints" / config_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    oof_probabilities = np.full(len(train_indices), np.nan, dtype=float)
    test_fold_probabilities = []
    fold_rows = []

    for fold, (fit_positions, validation_positions) in enumerate(folds, start=1):
        checkpoint_path = checkpoint_dir / f"fold_{fold}.pt"
        history_path = checkpoint_path.with_suffix(".history.csv")
        # A complete diagnostic fold is reusable; partial or old files are retrained.
        if (
            not force_retrain
            and checkpoint_path.exists()
            and history_path.exists()
            and len(pd.read_csv(history_path)) >= max_epochs
        ):
            model, checkpoint = T.load_checkpoint_model(checkpoint_path, device)
            validation_loader = T.subset_loader(
                graphs, train_indices[validation_positions], batch_size, False, C.SEED + fold
            )
            validation_labels, validation_probabilities = T.predict(model, validation_loader, device)
            best_epoch = int(checkpoint["best_epoch"])
            epochs_run = len(pd.read_csv(history_path))
            fold_metrics = T.metric_dict(validation_labels, validation_probabilities, 0.5)
            fold_metrics.update({"fold": fold, "best_epoch": best_epoch, "epochs_run": epochs_run})
        else:
            validation_probabilities, fold_metrics = T.train_fold(
                graphs,
                train_indices[fit_positions],
                train_indices[validation_positions],
                config,
                fold,
                device,
                checkpoint_path,
                max_epochs=max_epochs,
                patience=max_epochs,
                batch_size=batch_size,
            )
            model, _ = T.load_checkpoint_model(checkpoint_path, device)

        oof_probabilities[validation_positions] = validation_probabilities
        test_loader = T.subset_loader(
            graphs, test_indices, batch_size, False, C.SEED + 50 + fold
        )
        test_labels, test_probabilities = T.predict(model, test_loader, device)
        test_fold_probabilities.append(test_probabilities)
        fold_rows.append(fold_metrics)
        print(
            f"fold={fold} epochs={fold_metrics['epochs_run']} best_epoch={fold_metrics['best_epoch']} "
            f"val_auc={fold_metrics['roc_auc']:.4f}",
            flush=True,
        )
        del model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    return oof_probabilities, test_labels, np.mean(np.vstack(test_fold_probabilities), axis=0), fold_rows


def plot_loss(output_dir, checkpoint_dir, max_epochs):
    histories = []
    for fold in range(1, 6):
        history_path = checkpoint_dir / f"fold_{fold}.history.csv"
        history = pd.read_csv(history_path).set_index("epoch")
        histories.append(history["train_loss"].rename(f"fold_{fold}"))
    loss_table = pd.concat(histories, axis=1)
    mean_loss = loss_table.mean(axis=1, skipna=True)
    loss_table.assign(mean_loss=mean_loss).to_csv(
        output_dir / "fivefold_training_loss_100epoch_values.csv",
        encoding="utf-8-sig",
    )

    fig, axis = plt.subplots(figsize=(6.4, 5.0), facecolor="white")
    axis.plot(
        mean_loss.index,
        mean_loss.values,
        color="#2457FF",
        linewidth=1.9,
        label="Mean Loss",
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("Training Loss Curve (100 Epochs)")
    axis.grid(alpha=0.28)
    axis.set_xlim(1, max_epochs)
    axis.set_ylim(bottom=0)
    fig.tight_layout()
    png_path = output_dir / "fivefold_training_loss_100epoch.png"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(png_path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return mean_loss


def main():
    args = parse_args()
    start = time.time()
    output_dir = Path(args.out).resolve()
    device = T.choose_device(args.device)
    torch.set_num_threads(min(os.cpu_count() or 4, 8))
    C.set_seed(C.SEED)

    cleaned = pd.read_csv(output_dir / "cleaned_dataset.csv")
    split_table = pd.read_csv(output_dir / "split_assignments.csv")
    graphs = T.build_graphs(cleaned)
    labels = cleaned["label"].to_numpy(dtype=int)
    train_indices, test_indices, fold_numbers, folds = get_split(split_table)
    selected_id, selected_config = load_selected_config(output_dir)

    print(
        f"device={device} config={selected_id} max_epochs={args.max_epochs} "
        "patience=max_epochs (full diagnostic curve)",
        flush=True,
    )
    oof_probabilities, test_labels, test_probabilities, fold_rows = train_longrun(
        output_dir,
        graphs,
        labels,
        train_indices,
        test_indices,
        fold_numbers,
        folds,
        selected_config,
        device,
        args.max_epochs,
        args.batch_size,
        args.force_retrain,
    )

    threshold, threshold_table = T.select_threshold(labels[train_indices], oof_probabilities)
    threshold_table.to_csv(
        output_dir / "longrun_100_threshold_search.csv", index=False, encoding="utf-8-sig"
    )
    oof_metrics = T.metric_dict(labels[train_indices], oof_probabilities, threshold)
    test_metrics = T.metric_dict(test_labels, test_probabilities, threshold)
    pd.DataFrame(
        [{"split": "training_oof", **oof_metrics}, {"split": "independent_test", **test_metrics}]
    ).to_csv(output_dir / "longrun_100_model_metrics.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(fold_rows).to_csv(
        output_dir / "longrun_100_cv_fold_results.csv", index=False, encoding="utf-8-sig"
    )

    oof_table = cleaned.iloc[train_indices].copy()
    oof_table["cv_fold"] = fold_numbers
    oof_table["oof_probability"] = oof_probabilities
    oof_table["oof_prediction"] = (oof_probabilities >= threshold).astype(int)
    oof_table.to_csv(
        output_dir / "final_gnn_oof_predictions.csv", index=False, encoding="utf-8-sig"
    )

    test_table = cleaned.iloc[test_indices].copy()
    test_table["true_label"] = test_labels
    test_table["pred_probability"] = test_probabilities
    test_table["pred_label"] = (test_probabilities >= threshold).astype(int)
    test_table["correct"] = test_table["true_label"] == test_table["pred_label"]
    test_table.to_csv(
        output_dir / "final_gnn_test_predictions.csv", index=False, encoding="utf-8-sig"
    )

    R.plot_confusion_matrix(
        labels[train_indices],
        oof_probabilities,
        test_labels,
        test_probabilities,
        threshold,
        output_dir / "final_gnn_confusion_matrix.png",
    )
    R.plot_roc(oof_table, test_table, output_dir / "final_gnn_roc_vs_test.png")
    mean_loss = plot_loss(
        output_dir,
        output_dir / "longrun_100_cv_checkpoints" / selected_id,
        args.max_epochs,
    )
    summary = {
        "selected_config_id": selected_id,
        "selected_config": selected_config,
        "max_epochs": args.max_epochs,
        "patience": args.max_epochs,
        "training_device": str(device),
        "threshold_from_training_oof": float(threshold),
        "training_oof_metrics": oof_metrics,
        "independent_test_metrics": test_metrics,
        "final_mean_train_loss": float(mean_loss.iloc[-1]),
        "fold_best_epochs": [int(row["best_epoch"]) for row in fold_rows],
        "fold_epochs_run": [int(row["epochs_run"]) for row in fold_rows],
        "model_dir": str(
            output_dir / "longrun_100_cv_checkpoints" / selected_id
        ),
        "selection_note": (
            "Final GINE selected using training OOF performance. It is compared with "
            "all baselines on the untouched independent test split."
        ),
        "elapsed_seconds": float(time.time() - start),
    }
    with (output_dir / "longrun_100_run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    with (output_dir / "final_gnn_run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    comparison_path = output_dir / "model_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        comparison = comparison[comparison["model"] != "GINE"].copy()
        final_row = {
            "model": "GINE (100 epoch)",
            "category": "Graph neural network",
            "input": "Molecular graph (47 node + 12 edge features)",
            "selected_config": json.dumps(selected_config, ensure_ascii=False),
            "cv_mean_roc_auc": float(np.mean([row["roc_auc"] for row in fold_rows])),
            "cv_std_roc_auc": float(np.std([row["roc_auc"] for row in fold_rows], ddof=1)),
            "threshold": float(threshold),
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_accuracy": test_metrics["accuracy"],
            "test_balanced_accuracy": test_metrics["balanced_accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall_sensitivity"],
            "test_specificity": test_metrics["specificity"],
            "test_f1": test_metrics["f1"],
            "test_mcc": test_metrics["mcc"],
        }
        pd.concat([pd.DataFrame([final_row]), comparison], ignore_index=True).to_csv(
            output_dir / "final_model_comparison.csv",
            index=False,
            encoding="utf-8-sig",
        )
    print(
        f"saved 100-epoch loss; final_mean_loss={mean_loss.iloc[-1]:.4f} "
        f"test_auc={test_metrics['roc_auc']:.4f} test_pr_auc={test_metrics['pr_auc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
