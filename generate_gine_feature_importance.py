
import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

import common as C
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

ELEMENT_SYMBOLS = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
]
ATOM_FEATURE_NAMES = [
    *(f"element_{symbol}" for symbol in ELEMENT_SYMBOLS),
    "atomic_number_scaled",
    "total_degree_scaled",
    "formal_charge_scaled",
    "total_hydrogens_scaled",
    "implicit_valence_scaled",
    "hybridization_SP",
    "hybridization_SP2",
    "hybridization_SP3",
    "hybridization_SP3D",
    "hybridization_SP3D2",
    "chirality_unspecified",
    "chirality_tetrahedral_CW",
    "chirality_tetrahedral_CCW",
    "chirality_other",
    "is_aromatic",
    "is_in_ring",
    "atomic_mass_scaled",
]
BOND_FEATURE_NAMES = [
    "bond_single", "bond_double", "bond_triple", "bond_aromatic",
    "is_conjugated", "is_in_ring",
    "stereo_none", "stereo_any", "stereo_Z", "stereo_E", "stereo_cis", "stereo_trans",
]
ATOM_GROUPS = {
    "element_identity": list(range(0, 30)),
    "atomic_number": [30],
    "total_degree": [31],
    "formal_charge": [32],
    "total_hydrogens": [33],
    "implicit_valence": [34],
    "hybridization": list(range(35, 40)),
    "chirality": list(range(40, 44)),
    "aromaticity": [44],
    "ring_membership": [45],
    "atomic_mass": [46],
}
BOND_GROUPS = {
    "bond_type": list(range(0, 4)),
    "conjugation": [4],
    "bond_ring_membership": [5],
    "stereochemistry": list(range(6, 12)),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--model-dir", default="", help="Folder containing fold_1.pt ... fold_5.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def choose_model_dir(output_dir, requested):
    if requested:
        return Path(requested).resolve()
    summary_path = output_dir / "final_gnn_run_summary.json"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        model_dir = Path(summary["model_dir"])
        if not model_dir.exists():
            model_dir = (
                output_dir
                / "longrun_100_cv_checkpoints"
                / summary["selected_config_id"]
            )
        if all((model_dir / f"fold_{fold}.pt").exists() for fold in range(1, 6)):
            return model_dir
    return output_dir / "tuned_selected_models"


def load_test_graphs(output_dir):
    cleaned = pd.read_csv(output_dir / "cleaned_dataset.csv")
    split_table = pd.read_csv(output_dir / "split_assignments.csv")
    test_indices = split_table.loc[split_table["split"] == "test", "dataset_index"].to_numpy(dtype=int)
    graphs = T.build_graphs(cleaned)
    test_graphs = [graphs[int(index)] for index in test_indices]
    return cleaned.iloc[test_indices].reset_index(drop=True), test_graphs


def load_models(model_dir, device):
    paths = [model_dir / f"fold_{fold}.pt" for fold in range(1, 6)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing fold checkpoints: " + ", ".join(missing))
    models = []
    for path in paths:
        model, _ = T.load_checkpoint_model(path, device)
        models.append(model)
    return models


def compute_ensemble_gradient_input(models, graphs, device, batch_size):
    atom_abs = torch.zeros(len(ATOM_FEATURE_NAMES), dtype=torch.float64)
    atom_signed = torch.zeros(len(ATOM_FEATURE_NAMES), dtype=torch.float64)
    bond_abs = torch.zeros(len(BOND_FEATURE_NAMES), dtype=torch.float64)
    bond_signed = torch.zeros(len(BOND_FEATURE_NAMES), dtype=torch.float64)
    atom_count = 0
    bond_count = 0

    for model in models:
        loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
        model.eval()
        for batch in loader:
            batch = batch.to(device)
            node_values = batch.x.detach().clone().requires_grad_(True)
            edge_values = batch.edge_attr.detach().clone().requires_grad_(True)
            batch.x = node_values
            batch.edge_attr = edge_values
            model.zero_grad(set_to_none=True)
            logits = model(batch)
            toxic_margin = (logits[:, 1] - logits[:, 0]).sum()
            node_grad, edge_grad = torch.autograd.grad(
                toxic_margin,
                (node_values, edge_values),
                allow_unused=True,
            )
            if node_grad is not None:
                node_attr = node_grad * node_values
                atom_abs += node_attr.detach().abs().sum(dim=0).cpu().double()
                atom_signed += node_attr.detach().sum(dim=0).cpu().double()
                atom_count += int(node_values.size(0))
            if edge_grad is not None and edge_values.numel() > 0:
                edge_attr = edge_grad * edge_values
                bond_abs += edge_attr.detach().abs().sum(dim=0).cpu().double()
                bond_signed += edge_attr.detach().sum(dim=0).cpu().double()
                bond_count += int(edge_values.size(0))

    # Average across the five ensemble members before normalization.
    n_models = max(len(models), 1)
    atom_abs /= n_models
    atom_signed /= n_models
    bond_abs /= n_models
    bond_signed /= n_models
    total_abs = max(float(atom_abs.sum() + bond_abs.sum()), 1.0e-12)

    channel_rows = []
    for kind, names, abs_values, signed_values, count in [
        ("atom", ATOM_FEATURE_NAMES, atom_abs, atom_signed, atom_count),
        ("bond", BOND_FEATURE_NAMES, bond_abs, bond_signed, bond_count),
    ]:
        groups = ATOM_GROUPS if kind == "atom" else BOND_GROUPS
        for index, name in enumerate(names):
            group = next(group_name for group_name, indices in groups.items() if index in indices)
            signed = float(signed_values[index] / max(count, 1))
            channel_rows.append(
                {
                    "feature_type": kind,
                    "feature_index": index,
                    "feature_name": name,
                    "feature_group": group,
                    "mean_abs_gradient_x_input": float(abs_values[index] / max(count, 1)),
                    "signed_mean_gradient_x_input": signed,
                    "relative_importance_pct": float(abs_values[index] / total_abs * 100.0),
                    "direction_for_toxic_class": "positive" if signed >= 0 else "negative",
                }
            )

    group_rows = []
    for kind, groups, values in [
        ("atom", ATOM_GROUPS, atom_abs),
        ("bond", BOND_GROUPS, bond_abs),
    ]:
        for group_name, indices in groups.items():
            group_abs = float(values[indices].sum())
            group_signed = float(
                (atom_signed if kind == "atom" else bond_signed)[indices].sum()
            )
            group_rows.append(
                {
                    "feature_type": kind,
                    "feature_group": group_name,
                    "n_channels": len(indices),
                    "mean_abs_gradient_x_input": group_abs / max(atom_count if kind == "atom" else bond_count, 1),
                    "signed_gradient_x_input": group_signed / max(atom_count if kind == "atom" else bond_count, 1),
                    "relative_importance_pct": group_abs / total_abs * 100.0,
                    "direction_for_toxic_class": "positive" if group_signed >= 0 else "negative",
                }
            )

    return pd.DataFrame(group_rows).sort_values("relative_importance_pct", ascending=False).reset_index(drop=True), pd.DataFrame(channel_rows).sort_values("relative_importance_pct", ascending=False).reset_index(drop=True)


def plot_group_importance(group_table, output_dir):
    plot_table = group_table.sort_values("relative_importance_pct", ascending=True)
    colors = ["#EF8A2F" if value == plot_table["relative_importance_pct"].max() else "#4895B5" for value in plot_table["relative_importance_pct"]]
    fig, axis = plt.subplots(figsize=(9.5, 7.0), facecolor="white")
    bars = axis.barh(plot_table["feature_group"], plot_table["relative_importance_pct"], color=colors, height=0.72)
    max_value = float(plot_table["relative_importance_pct"].max())
    for bar, value in zip(bars, plot_table["relative_importance_pct"]):
        axis.text(value + max_value * 0.012, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", ha="left", fontsize=11)
    axis.set_xlabel("Relative absolute contribution to toxic-class prediction (%)")
    axis.set_ylabel("")
    axis.set_xlim(0, max_value * 1.14)
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    for spine in ["top", "right"]:
        axis.spines[spine].set_visible(False)
    fig.tight_layout()
    path = output_dir / "gine_feature_importance.png"
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    args = parse_args()
    output_dir = Path(args.out).resolve()
    device = T.choose_device(args.device)
    torch.set_num_threads(min(os.cpu_count() or 4, 8))
    C.set_seed(C.SEED)
    model_dir = choose_model_dir(output_dir, args.model_dir)
    predictions, graphs = load_test_graphs(output_dir)
    models = load_models(model_dir, device)
    group_table, channel_table = compute_ensemble_gradient_input(models, graphs, device, args.batch_size)
    group_table.insert(0, "rank", np.arange(1, len(group_table) + 1))
    channel_table.insert(0, "rank", np.arange(1, len(channel_table) + 1))
    group_table.to_csv(output_dir / "gine_feature_group_importance.csv", index=False, encoding="utf-8-sig")
    channel_table.to_csv(output_dir / "gine_feature_channel_importance.csv", index=False, encoding="utf-8-sig")
    plot_path = plot_group_importance(group_table, output_dir)
    with (output_dir / "gine_feature_importance_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "method": "ensemble Gradient x Input",
                "target": "toxic logit minus non-toxic logit",
                "molecules": int(len(predictions)),
                "model_dir": str(model_dir),
                "input_dimensions": {"atom_features": 47, "bond_features": 12},
                "plot": str(plot_path),
                "interpretation": "Positive signed contribution pushes toward toxic; relative percentages are normalized absolute attribution, not causal effects.",
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(group_table[["rank", "feature_type", "feature_group", "relative_importance_pct", "direction_for_toxic_class"]].to_string(index=False))
    print(f"saved={plot_path}")


if __name__ == "__main__":
    main()
