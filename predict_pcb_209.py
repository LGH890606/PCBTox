
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

import common as C
import train_neurotox_gnn as T


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = str(PROJECT_ROOT / "data" / "PCB_209_congener_dataset.xlsx")
DEFAULT_OUT = str(PROJECT_ROOT / "results")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_INPUT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return parser.parse_args()


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict_one_fold(graphs, checkpoint_path, config, device):
    model = T.create_model(config, device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    loader = DataLoader(
        graphs,
        batch_size=int(config.get("batch_size", 64)),
        shuffle=False,
        num_workers=0,
    )
    probabilities = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist())
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return np.asarray(probabilities, dtype=float), int(checkpoint.get("best_epoch", -1))


def main():
    args = parse_args()
    output_dir = Path(args.out).resolve()
    device = choose_device(args.device)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    C.set_seed(C.SEED)

    source = pd.read_excel(args.data, sheet_name="PCB_209_Data", engine="openpyxl")
    if "Connectivity_SMILES" not in source.columns:
        raise ValueError("The workbook must contain a Connectivity_SMILES column.")
    if len(source) != 209:
        raise ValueError(f"Expected 209 compounds, found {len(source)} rows.")

    source = source.copy()
    source.insert(0, "Source_Row", np.arange(2, len(source) + 2))
    source["Canonical_SMILES"] = source["Connectivity_SMILES"].map(C.canonicalize_smiles)
    valid_mask = source["Canonical_SMILES"].notna()
    valid = source.loc[valid_mask].copy().reset_index(drop=True)
    graphs = [
        C.smiles_to_graph(smiles, 0, index)
        for index, smiles in enumerate(valid["Canonical_SMILES"])
    ]
    if any(graph is None for graph in graphs):
        raise ValueError("At least one canonical SMILES failed graph construction.")

    final_summary = output_dir / "final_gnn_run_summary.json"
    summary_path = final_summary if final_summary.exists() else output_dir / "tuned_run_summary.json"
    with open(summary_path, encoding="utf-8") as handle:
        run_summary = json.load(handle)
    config = run_summary["selected_config"]
    threshold = float(run_summary["threshold_from_training_oof"])
    fold_probabilities = []
    best_epochs = []
    model_dir = Path(run_summary.get("model_dir", output_dir / "tuned_selected_models"))
    if not model_dir.exists():
        model_dir = (
            output_dir
            / "longrun_100_cv_checkpoints"
            / run_summary["selected_config_id"]
        )
    for fold in range(1, 6):
        checkpoint_path = model_dir / f"fold_{fold}.pt"
        probabilities, best_epoch = predict_one_fold(graphs, checkpoint_path, config, device)
        fold_probabilities.append(probabilities)
        best_epochs.append(best_epoch)

    valid["GINE_fold1_toxic_probability"] = fold_probabilities[0]
    valid["GINE_fold2_toxic_probability"] = fold_probabilities[1]
    valid["GINE_fold3_toxic_probability"] = fold_probabilities[2]
    valid["GINE_fold4_toxic_probability"] = fold_probabilities[3]
    valid["GINE_fold5_toxic_probability"] = fold_probabilities[4]
    valid["GINE_toxic_probability"] = np.mean(np.vstack(fold_probabilities), axis=0)
    valid["GINE_predicted_label"] = (valid["GINE_toxic_probability"] >= threshold).astype(int)
    valid["GINE_prediction"] = valid["GINE_predicted_label"].map({0: "无毒 / Non-toxic", 1: "有毒 / Toxic"})

    invalid = source.loc[~valid_mask].copy()
    for column in [
        "GINE_fold1_toxic_probability",
        "GINE_fold2_toxic_probability",
        "GINE_fold3_toxic_probability",
        "GINE_fold4_toxic_probability",
        "GINE_fold5_toxic_probability",
        "GINE_toxic_probability",
        "GINE_predicted_label",
        "GINE_prediction",
    ]:
        invalid[column] = np.nan
    predictions = pd.concat([valid, invalid], ignore_index=True).sort_values("Source_Row").reset_index(drop=True)

    train_smiles = set(pd.read_csv(output_dir / "cleaned_dataset.csv")["SMILES"])
    overlap = int(predictions["Canonical_SMILES"].isin(train_smiles).sum())
    toxic_count = int((predictions["GINE_predicted_label"] == 1).sum())
    non_toxic_count = int((predictions["GINE_predicted_label"] == 0).sum())
    summary = {
        "input_file": str(Path(args.data).resolve()),
        "input_sheet": "PCB_209_Data",
        "input_rows": int(len(source)),
        "valid_smiles_rows": int(valid_mask.sum()),
        "invalid_smiles_rows": int((~valid_mask).sum()),
        "model": "GINE",
        "model_input": "47-dimensional atom features + 12-dimensional bond features",
        "selected_config": config,
        "model_dir": str(model_dir),
        "fold_checkpoint_epochs": best_epochs,
        "threshold": threshold,
        "predicted_toxic": toxic_count,
        "predicted_non_toxic": non_toxic_count,
        "canonical_smiles_overlap_with_training_set": overlap,
        "note": "These are model predictions, not observed toxicity labels. The threshold was selected from the original training OOF predictions.",
    }
    predictions.to_csv(output_dir / "PCB_209_GINE_predictions.csv", index=False, encoding="utf-8-sig")
    with open(output_dir / "PCB_209_GINE_prediction_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(predictions[["PCB_No", "PCB_ID", "GINE_toxic_probability", "GINE_predicted_label", "GINE_prediction"]].to_string(index=False))


if __name__ == "__main__":
    main()
