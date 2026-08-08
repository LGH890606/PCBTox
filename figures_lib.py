
import io

import matplotlib
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

import common as C


COLOR_MAP = matplotlib.colormaps["RdBu_r"]


def color_for(value):
    red, green, blue, _ = COLOR_MAP((float(np.clip(value, -1.0, 1.0)) + 1.0) / 2.0)
    return float(red), float(green), float(blue)


def prepare_molecule(mol):
    drawable = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(drawable)
    return drawable


def draw(
    mol,
    highlighted_atoms,
    atom_colors,
    highlighted_bonds,
    bond_colors,
    notes=None,
    size=(460, 350),
):
    drawable = prepare_molecule(mol)
    if notes:
        for atom_index, text in notes.items():
            drawable.GetAtomWithIdx(int(atom_index)).SetProp("atomNote", str(text))

    atom_radii = {int(index): 0.44 for index in highlighted_atoms}
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    options = drawer.drawOptions()
    options.fillHighlights = True
    options.continuousHighlight = True
    options.highlightBondWidthMultiplier = 18
    options.bondLineWidth = 2.0
    options.fixedFontSize = 15
    options.annotationFontScale = 0.9
    options.padding = 0.12
    options.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
    drawer.DrawMolecule(
        drawable,
        highlightAtoms=[int(index) for index in highlighted_atoms],
        highlightBonds=[int(index) for index in highlighted_bonds],
        highlightAtomColors={int(key): value for key, value in atom_colors.items()},
        highlightBondColors={int(key): value for key, value in bond_colors.items()},
        highlightAtomRadii=atom_radii,
    )
    drawer.FinishDrawing()
    return np.asarray(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB"))


def draw_atoms(mol, atom_scores):
    scores = np.asarray(atom_scores, dtype=float)
    scale = max(float(np.max(np.abs(scores))), 1.0e-12)
    normalized = scores / scale
    atoms = list(range(mol.GetNumAtoms()))
    atom_colors = {index: color_for(normalized[index]) for index in atoms}
    bonds = []
    bond_colors = {}
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        bonds.append(bond.GetIdx())
        bond_colors[bond.GetIdx()] = color_for(
            0.5 * (normalized[begin] + normalized[end])
        )
    ranked = np.argsort(np.abs(normalized))[::-1][: min(4, len(normalized))]
    notes = {int(index): f"{normalized[index]:+.2f}" for index in ranked}
    return draw(mol, atoms, atom_colors, bonds, bond_colors, notes=notes)


def group_value(atom_scores, atom_group):
    indices = list(atom_group)
    return float(np.asarray(atom_scores, dtype=float)[indices].sum()) if indices else 0.0


def draw_groups(mol, groups, values, scale, only_group=None):
    highlighted_atoms = []
    atom_colors = {}
    atom_group_index = {}
    notes = {}
    for group_index, (group, value) in enumerate(zip(groups, values)):
        selected = only_group is None or group_index == only_group
        normalized_value = float(value) / scale if selected else 0.0
        color = color_for(normalized_value) if selected else (0.93, 0.93, 0.93)
        for atom_index in group:
            highlighted_atoms.append(int(atom_index))
            atom_colors[int(atom_index)] = color
            atom_group_index[int(atom_index)] = group_index
        if selected and group:
            anchor = max(group, key=lambda index: mol.GetAtomWithIdx(int(index)).GetDegree())
            notes[int(anchor)] = f"{normalized_value:+.3f}"

    highlighted_bonds = []
    bond_colors = {}
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if begin not in atom_group_index or end not in atom_group_index:
            continue
        if atom_group_index[begin] != atom_group_index[end]:
            continue
        group_index = atom_group_index[begin]
        selected = only_group is None or group_index == only_group
        normalized_value = float(values[group_index]) / scale if selected else 0.0
        highlighted_bonds.append(bond.GetIdx())
        bond_colors[bond.GetIdx()] = (
            color_for(normalized_value) if selected else (0.93, 0.93, 0.93)
        )
    return draw(
        mol,
        highlighted_atoms,
        atom_colors,
        highlighted_bonds,
        bond_colors,
        notes=notes,
    )


def build_views(mol, atom_scores):
    """Build Atom, functional-group, BRICS, Murcko, and extreme-fragment views."""
    scores = np.asarray(atom_scores, dtype=float)
    atom_scale = max(float(np.max(np.abs(scores))), 1.0e-12)
    scores = scores / atom_scale

    functional_matches = list(C.functional_group_matches(mol))
    functional_groups = [frozenset(match) for _, match in functional_matches]
    brics_groups = C.brics_fragment_atoms(mol)
    murcko_groups = C.murcko_groups(mol)

    functional_values = [group_value(scores, group) for group in functional_groups]
    brics_values = [group_value(scores, group) for group in brics_groups]
    murcko_values = [group_value(scores, group) for group in murcko_groups]
    candidate_values = functional_values + brics_values + murcko_values
    group_scale = max([abs(value) for value in candidate_values] + [1.0e-12])

    if functional_groups:
        functional_image = draw_groups(
            mol, functional_groups, functional_values, group_scale
        )
    else:
        functional_image = draw_atoms(mol, scores)

    most_toxic = int(np.argmax(brics_values))
    most_protective = int(np.argmin(brics_values))
    return {
        "atom": draw_atoms(mol, scores),
        "functional_group": functional_image,
        "brics": draw_groups(mol, brics_groups, brics_values, group_scale),
        "murcko": draw_groups(mol, murcko_groups, murcko_values, group_scale),
        "most_toxic": draw_groups(
            mol, brics_groups, brics_values, group_scale, only_group=most_toxic
        ),
        "most_protective": draw_groups(
            mol, brics_groups, brics_values, group_scale, only_group=most_protective
        ),
    }
