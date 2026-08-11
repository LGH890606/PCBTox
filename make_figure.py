
import argparse
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import gaussian_kde
import torch
from torch_geometric.loader import DataLoader

import common as C
import figures_lib as F


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "axes.unicode_minus": False,
    }
)


DEFAULT_OUT = str(Path(__file__).resolve().parent / "results")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--predictions", default="")
    return parser.parse_args()


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = C.GINEClassifier(
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_test_graphs(output_dir, requested_predictions=""):
    if requested_predictions:
        predictions_path = Path(requested_predictions).resolve()
    else:
        final_predictions = output_dir / "final_gnn_test_predictions.csv"
        tuned_predictions = output_dir / "tuned_test_predictions.csv"
        predictions_path = (
            final_predictions
            if final_predictions.exists()
            else tuned_predictions
            if tuned_predictions.exists()
            else output_dir / "test_predictions.csv"
        )
    predictions = pd.read_csv(predictions_path)
    graphs = []
    for row in predictions.itertuples(index=False):
        graph = C.smiles_to_graph(row.SMILES, row.true_label, row.dataset_index)
        if graph is None:
            raise ValueError(f"Cannot build test graph: {row.SMILES}")
        graphs.append(graph)
    return predictions, graphs


def compute_ensemble_attributions(models, graphs, device, batch_size):
    """Signed Gradient x Input for ensemble toxic-logit minus non-toxic-logit."""
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    smiles_output = []
    score_output = []

    for batch in loader:
        batch = batch.to(device)
        original_features = batch.x.detach()
        ensemble_scores = torch.zeros(
            original_features.size(0), dtype=torch.float32, device=device
        )
        for model in models:
            node_features = original_features.clone().requires_grad_(True)
            batch.x = node_features
            model.zero_grad(set_to_none=True)
            logits = model(batch)
            toxic_margin = (logits[:, 1] - logits[:, 0]).sum()
            gradient = torch.autograd.grad(toxic_margin, node_features)[0]
            ensemble_scores += (gradient * node_features).sum(dim=1).detach()
        ensemble_scores = (ensemble_scores / len(models)).cpu().numpy()
        pointers = batch.ptr.detach().cpu().numpy()
        for graph_index, smiles in enumerate(batch.smiles):
            values = ensemble_scores[pointers[graph_index] : pointers[graph_index + 1]]
            scale = max(float(np.max(np.abs(values))), 1.0e-12)
            smiles_output.append(smiles)
            score_output.append((values / scale).astype(np.float32))
        batch.x = original_features
    return smiles_output, score_output


def functional_group_table(predictions, score_by_smiles):
    rows = []
    for row in predictions.itertuples(index=False):
        mol = Chem.MolFromSmiles(row.SMILES)
        scores = np.asarray(score_by_smiles[row.SMILES], dtype=float)
        for group_name, atom_indices in C.functional_group_matches(mol):
            rows.append(
                {
                    "dataset_index": int(row.dataset_index),
                    "SMILES": row.SMILES,
                    "true_label": int(row.true_label),
                    "pred_probability": float(row.pred_probability),
                    "functional_group": group_name,
                    "atom_count": len(atom_indices),
                    "attribution": float(scores[list(atom_indices)].sum()),
                }
            )
    return pd.DataFrame(rows)


def suitable_for_display(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return (
        8 <= mol.GetNumAtoms() <= 36
        and len(Chem.GetMolFrags(mol)) == 1
        and len(C.brics_fragment_atoms(mol)) >= 2
    )


def choose_representatives(predictions, score_by_smiles):
    candidates = predictions.copy()
    candidates["attribution_sum"] = candidates["SMILES"].map(
        lambda smiles: float(np.sum(score_by_smiles[smiles]))
    )
    toxic = candidates[
        (candidates["true_label"] == 1)
        & (candidates["pred_label"] == 1)
        & (candidates["attribution_sum"] > 0)
        & candidates["SMILES"].map(suitable_for_display)
    ].sort_values("pred_probability", ascending=False)
    non_toxic = candidates[
        (candidates["true_label"] == 0)
        & (candidates["pred_label"] == 0)
        & (candidates["attribution_sum"] < 0)
        & candidates["SMILES"].map(suitable_for_display)
    ].sort_values("pred_probability", ascending=True)
    if toxic.empty:
        toxic = candidates[
            (candidates["true_label"] == 1) & (candidates["pred_label"] == 1)
        ].sort_values("pred_probability", ascending=False)
    if non_toxic.empty:
        non_toxic = candidates[
            (candidates["true_label"] == 0) & (candidates["pred_label"] == 0)
        ].sort_values("pred_probability", ascending=True)
    if toxic.empty or non_toxic.empty:
        raise ValueError("No correctly predicted toxic/non-toxic representatives are available.")
    return toxic.iloc[0], non_toxic.iloc[0]


def draw_cell(ax, image, title):
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=10.5, pad=3)


PANEL_LAYOUT = [
    (0, 0, "atom", "Atom"),
    (0, 1, "brics", "BRICS substructure"),
    (0, 2, "most_toxic", "Most toxic\nsubstructure combination"),
    (1, 0, "functional_group", "Functional group"),
    (1, 1, "murcko", "Murcko substructure"),
    (1, 2, "most_protective", "Most protective\nsubstructure combination"),
]


def draw_molecule_panel(fig, grid_cell, row, score_by_smiles, tag):
    smiles = str(row["SMILES"])
    mol = Chem.MolFromSmiles(smiles)
    images = F.build_views(mol, score_by_smiles[smiles])
    inner = grid_cell.subgridspec(
        2, 3, wspace=0.05, hspace=0.28, width_ratios=[1, 1, 1.15]
    )
    for grid_row, grid_column, key, title in PANEL_LAYOUT:
        axis = fig.add_subplot(inner[grid_row, grid_column])
        draw_cell(axis, images[key], title)
    overlay = fig.add_subplot(grid_cell)
    overlay.axis("off")
    overlay.text(
        -0.02,
        1.0,
        tag,
        transform=overlay.transAxes,
        fontsize=20,
        fontweight="bold",
        ha="right",
        va="top",
    )
    class_name = "Toxic" if int(row["true_label"]) == 1 else "Non-toxic"
    overlay.text(
        0.01,
        1.0,
        f"{class_name} test compound | predicted P(toxic)={float(row['pred_probability']):.3f}",
        transform=overlay.transAxes,
        fontsize=10,
        ha="left",
        va="top",
    )


def selected_group_distributions(group_table, min_count=10, max_groups=16):
    statistics = (
        group_table.groupby("functional_group")["attribution"]
        .agg(["count", "mean"])
        .reset_index()
    )
    eligible = statistics[statistics["count"] >= min_count].copy()
    eligible["absolute_mean"] = eligible["mean"].abs()
    selected_names = eligible.nlargest(max_groups, "absolute_mean")[
        "functional_group"
    ].tolist()
    distributions = {
        name: group_table.loc[
            group_table["functional_group"] == name, "attribution"
        ].to_numpy(dtype=float)
        for name in selected_names
    }
    order = sorted(distributions, key=lambda name: float(np.mean(distributions[name])))
    return distributions, order


def draw_panel_c(axis, group_table):
    distributions, order = selected_group_distributions(group_table)
    all_values = np.concatenate([distributions[name] for name in order])
    data_min = float(np.min(all_values))
    data_max = float(np.max(all_values))
    data_range = max(data_max - data_min, 0.5)
    padding = 0.10 * data_range
    x_min = min(data_min - padding, -0.15)
    x_max = max(data_max + padding, 0.15)
    x_grid = np.linspace(x_min, x_max, 700)

    number_of_groups = len(order)
    for index, name in enumerate(order):
        baseline = number_of_groups - 1 - index
        values = distributions[name]
        if len(values) < 2 or float(np.std(values)) < 1.0e-5:
            bandwidth = max(0.02 * data_range, 0.02)
            density = np.exp(-0.5 * ((x_grid - float(np.mean(values))) / bandwidth) ** 2)
        else:
            density = gaussian_kde(values, bw_method=0.32)(x_grid)
        density = density / max(float(np.max(density)), 1.0e-12) * 0.78
        negative = x_grid <= 0
        positive = x_grid >= 0
        axis.fill_between(
            x_grid[negative],
            baseline,
            baseline + density[negative],
            color="#2E6FB0",
            alpha=0.90,
            linewidth=0,
            interpolate=True,
        )
        axis.fill_between(
            x_grid[positive],
            baseline,
            baseline + density[positive],
            color="#D65F4A",
            alpha=0.90,
            linewidth=0,
            interpolate=True,
        )
        axis.plot(x_grid, baseline + density, color="#3F3F3F", linewidth=0.7)
        axis.hlines(baseline, x_min, x_max, color="#B8B8B8", linewidth=0.6)
        mean_value = float(np.mean(values))
        label_x = x_min - 0.045 * (x_max - x_min)
        axis.text(
            label_x,
            baseline + 0.34,
            f"{mean_value:+.3f}\n{name}",
            ha="right",
            va="center",
            fontsize=9.3,
            clip_on=False,
        )

    axis.axvline(0, color="#D62728", linewidth=1.2)
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(-0.15, number_of_groups + 0.95)
    axis.set_yticks([])
    axis.xaxis.set_major_locator(MaxNLocator(nbins=7))
    axis.set_xlabel("Attribution to toxic prediction", fontsize=13)
    axis.text(
        -0.20,
        0.50,
        " ",
        transform=axis.transAxes,
        rotation=90,
        ha="center",
        va="center",
        fontsize=13,
    )
    axis.text(
        -0.065,
        1.005,
        " ",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
    for spine in ["top", "right", "left"]:
        axis.spines[spine].set_visible(False)


def draw_colorbar(fig, rectangle):
    axis = fig.add_axes(rectangle)
    gradient = np.linspace(-1, 1, 256).reshape(1, -1)
    axis.imshow(gradient, aspect="auto", cmap="RdBu_r", extent=[-1, 1, 0, 1])
    axis.set_yticks([])
    axis.set_xticks(np.arange(-1, 1.01, 0.2))
    axis.set_xticklabels([f"{value:.1f}" for value in np.arange(-1, 1.01, 0.2)], fontsize=8)
    axis.set_xlabel("Attribution (normalized within molecule)", fontsize=9)
    axis.text(
        -1.12,
        0.5,
        "Non-toxic",
        ha="right",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
    axis.text(
        1.12,
        0.5,
        "Toxic",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
    )


def save_figure(fig, output_dir, stem):
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)


def create_composite(output_dir, toxic, non_toxic, score_by_smiles, group_table):
    fig = plt.figure(figsize=(19, 11.5), facecolor="white")
    grid = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.55, 1.0],
        height_ratios=[1, 1],
        wspace=0.08,
        hspace=0.14,
        left=0.035,
        right=0.985,
        top=0.965,
        bottom=0.075,
    )
    draw_molecule_panel(fig, grid[0, 0], toxic, score_by_smiles, "a.")
    draw_molecule_panel(fig, grid[1, 0], non_toxic, score_by_smiles, "b.")
    panel_c_axis = fig.add_subplot(grid[:, 1])
    panel_c_axis.text(
        -0.25,
        1.01,
        "c.",
        transform=panel_c_axis.transAxes,
        fontsize=20,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    position = panel_c_axis.get_position()
    panel_c_axis.set_position(
        [position.x0 + 0.07, position.y0 + 0.02, position.width - 0.08, position.height - 0.05]
    )
    draw_panel_c(panel_c_axis, group_table)
    draw_colorbar(fig, [0.10, 0.02, 0.30, 0.018])
    save_figure(fig, output_dir, "neurotox_attribution_abc")


def create_separate_panels(output_dir, toxic, non_toxic, score_by_smiles, group_table):
    for stem, row, title in [
        ("panel_a_toxic", toxic, "a. Toxic test compound"),
        ("panel_b_non_toxic", non_toxic, "b. Non-toxic test compound"),
    ]:
        fig = plt.figure(figsize=(11, 7), facecolor="white")
        grid = GridSpec(
            2,
            3,
            figure=fig,
            wspace=0.05,
            hspace=0.22,
            width_ratios=[1, 1, 1.15],
            left=0.02,
            right=0.98,
            top=0.89,
            bottom=0.14,
        )
        mol = Chem.MolFromSmiles(str(row["SMILES"]))
        images = F.build_views(mol, score_by_smiles[str(row["SMILES"])])
        for grid_row, grid_column, key, caption in PANEL_LAYOUT:
            draw_cell(fig.add_subplot(grid[grid_row, grid_column]), images[key], caption)
        fig.suptitle(
            f" ",
            fontsize=14,
            fontweight="bold",
            y=0.965,
        )
        draw_colorbar(fig, [0.30, 0.065, 0.40, 0.025])
        save_figure(fig, output_dir, stem)

    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    axis = fig.add_axes([0.27, 0.07, 0.68, 0.87])
    draw_panel_c(axis, group_table)
    save_figure(fig, output_dir, "panel_c_functional_group_attribution")


def main():
    args = parse_args()
    output_dir = Path(args.out).resolve()
    device = choose_device(args.device)
    predictions, graphs = load_test_graphs(output_dir, args.predictions)
    if args.model_dir:
        model_dir = Path(args.model_dir).resolve()
    else:
        final_summary = output_dir / "final_gnn_run_summary.json"
        if final_summary.exists():
            with final_summary.open("r", encoding="utf-8") as handle:
                summary = __import__("json").load(handle)
            model_dir = Path(summary["model_dir"])
            if not model_dir.exists():
                model_dir = (
                    output_dir
                    / "longrun_100_cv_checkpoints"
                    / summary["selected_config_id"]
                )
        else:
            tuned_model_dir = output_dir / "tuned_selected_models"
            model_dir = tuned_model_dir if (tuned_model_dir / "fold_1.pt").exists() else output_dir / "selected_models"
    model_paths = [model_dir / f"fold_{fold}.pt" for fold in range(1, 6)]
    models = [load_model(path, device) for path in model_paths]
    smiles, scores = compute_ensemble_attributions(
        models, graphs, device, args.batch_size
    )
    score_by_smiles = dict(zip(smiles, scores))
    object_scores = np.empty(len(scores), dtype=object)
    object_scores[:] = scores
    np.savez_compressed(
        output_dir / "attributions.npz",
        smiles=np.asarray(smiles, dtype=object),
        labels=predictions["true_label"].to_numpy(dtype=np.int64),
        probabilities=predictions["pred_probability"].to_numpy(dtype=np.float32),
        scores=object_scores,
    )

    group_table = functional_group_table(predictions, score_by_smiles)
    group_table.to_csv(
        output_dir / "functional_group_attributions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    toxic, non_toxic = choose_representatives(predictions, score_by_smiles)
    representative_table = pd.DataFrame([toxic, non_toxic])
    representative_table.insert(0, "panel", ["a_toxic", "b_non_toxic"])
    representative_table.to_csv(
        output_dir / "figure_representatives.csv", index=False, encoding="utf-8-sig"
    )
    create_composite(output_dir, toxic, non_toxic, score_by_smiles, group_table)
    create_separate_panels(output_dir, toxic, non_toxic, score_by_smiles, group_table)
    print(f"saved attribution figures in {output_dir}")


if __name__ == "__main__":
    main()
