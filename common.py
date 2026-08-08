import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool


RDLogger.DisableLog("rdApp.*")

SEED = 42

ATOM_LIST = list(range(1, 119))
HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
CHIRALITY_LIST = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]

ATOM_FDIM = 47
BOND_FDIM = 12


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def one_hot(value, choices):
    return [1.0 if value == choice else 0.0 for choice in choices]


def atom_features(atom):
    features = []
    features += one_hot(atom.GetAtomicNum(), ATOM_LIST[:30])
    features += [
        atom.GetAtomicNum() / 100.0,
        atom.GetTotalDegree() / 8.0,
        atom.GetFormalCharge() / 8.0,
        atom.GetTotalNumHs(includeNeighbors=True) / 8.0,
        atom.GetImplicitValence() / 8.0,
    ]
    features += one_hot(atom.GetHybridization(), HYBRIDIZATION_LIST)
    features += one_hot(atom.GetChiralTag(), CHIRALITY_LIST)
    features += [
        1.0 if atom.GetIsAromatic() else 0.0,
        1.0 if atom.IsInRing() else 0.0,
        atom.GetMass() / 200.0,
    ]
    return features


def bond_features(bond):
    features = []
    features += one_hot(bond.GetBondType(), BOND_TYPES)
    features += [
        1.0 if bond.GetIsConjugated() else 0.0,
        1.0 if bond.IsInRing() else 0.0,
    ]
    features += one_hot(bond.GetStereo(), BOND_STEREO)
    return features


def canonicalize_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def smiles_to_graph(smiles, label, dataset_index):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor(
        [atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32
    )
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        features = bond_features(bond)
        edge_index.extend([[begin, end], [end, begin]])
        edge_attr.extend([features, features])

    if edge_index:
        edge_index_tensor = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float32)
    else:
        edge_index_tensor = torch.empty((2, 0), dtype=torch.long)
        edge_attr_tensor = torch.empty((0, BOND_FDIM), dtype=torch.float32)

    graph = Data(
        x=x,
        edge_index=edge_index_tensor,
        edge_attr=edge_attr_tensor,
        y=torch.tensor([int(label)], dtype=torch.long),
    )
    graph.smiles = smiles
    graph.dataset_index = torch.tensor([int(dataset_index)], dtype=torch.long)
    return graph


class GINEBlock(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.conv = GINEConv(nn=mlp, edge_dim=hidden_dim)
        self.batch_norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        hidden = self.conv(x, edge_index, edge_attr)
        hidden = self.batch_norm(hidden)
        hidden = F.relu(hidden)
        return self.dropout(hidden)


class GINEClassifier(nn.Module):
    """The same mean/max-pooled GINE classification logic used in gnn.py."""

    def __init__(self, hidden_dim=160, num_layers=5, dropout=0.20):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_encoder = nn.Linear(ATOM_FDIM, hidden_dim)
        self.edge_encoder = nn.Linear(BOND_FDIM, hidden_dim)
        self.layers = nn.ModuleList(
            [GINEBlock(hidden_dim, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, data):
        hidden = self.node_encoder(data.x)
        edge_hidden = self.edge_encoder(data.edge_attr)
        for layer in self.layers:
            hidden = hidden + layer(hidden, data.edge_index, edge_hidden)
        pooled = torch.cat(
            [
                global_mean_pool(hidden, data.batch),
                global_max_pool(hidden, data.batch),
            ],
            dim=1,
        )
        logits = self.classifier(self.norm(pooled))
        return logits


FUNCTIONAL_GROUPS = [
    ("-tBu", "[CX4]([CH3])([CH3])[CH3]"),
    ("=S", "[#6]=[SX1]"),
    ("-CF3", "[CX4](F)(F)F"),
    ("-SCH3", "[SX2][CH3]"),
    ("-C#CH", "[CX2]#[CX2H1]"),
    ("-X", "[F,Cl,Br,I;$([*][#6])]"),
    ("-OEt", "[OX2]([CH2][CH3])[#6]"),
    ("-C#N", "[NX1]#[CX2]"),
    ("-NO2", "[NX3+](=O)[O-]"),
    ("-N=N-", "[NX2]=[NX2]"),
    ("-OMe", "[OX2]([CH3])[#6;!$([CX3]=O)]"),
    ("-C(=O)OMe", "[CX3](=O)[OX2][CH3]"),
    ("=O", "[#6]=[OX1]"),
    ("-C(=O)N", "[CX3](=[OX1])[NX3]"),
    ("-N", "[NX3;!$([NX3][CX3]=O);!$([NX3+]);!$(N=*)]"),
    ("-C(=O)CH3", "[CX3](=O)[CH3]"),
    ("-SO2NH2", "[SX4](=O)(=O)[NX3H2]"),
    ("-SO3", "[SX4](=O)(=O)[OX1-,OX2H]"),
    ("-OH", "[OX2H]"),
    ("-O", "[OX2H0;!$([OX2][CX3]=O);!$([OX2][CH3])]"),
]
COMPILED_FUNCTIONAL_GROUPS = [
    (name, Chem.MolFromSmarts(smarts)) for name, smarts in FUNCTIONAL_GROUPS
]


def functional_group_matches(mol):
    for name, pattern in COMPILED_FUNCTIONAL_GROUPS:
        if pattern is None:
            continue
        for match in mol.GetSubstructMatches(pattern, uniquify=True):
            yield name, tuple(match)


def brics_fragment_atoms(mol):
    from rdkit.Chem import BRICS

    bond_indices = []
    for (begin, end), _ in BRICS.FindBRICSBonds(mol):
        bond = mol.GetBondBetweenAtoms(int(begin), int(end))
        if bond is not None:
            bond_indices.append(bond.GetIdx())
    if not bond_indices:
        return [frozenset(range(mol.GetNumAtoms()))]
    fragmented = Chem.FragmentOnBonds(mol, bond_indices, addDummies=False)
    return [frozenset(group) for group in Chem.GetMolFrags(fragmented, asMols=False)]


def murcko_groups(mol):
    scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold_match = (
        mol.GetSubstructMatch(scaffold_mol)
        if scaffold_mol is not None and scaffold_mol.GetNumAtoms()
        else ()
    )
    scaffold = frozenset(scaffold_match)
    remaining = set(range(mol.GetNumAtoms())) - scaffold
    sidechains = []
    seen = set()
    for start in remaining:
        if start in seen:
            continue
        stack = [start]
        component = set()
        while stack:
            atom_index = stack.pop()
            if atom_index in seen:
                continue
            seen.add(atom_index)
            component.add(atom_index)
            for neighbor in mol.GetAtomWithIdx(atom_index).GetNeighbors():
                neighbor_index = neighbor.GetIdx()
                if neighbor_index in remaining and neighbor_index not in seen:
                    stack.append(neighbor_index)
        if component:
            sidechains.append(frozenset(component))
    groups = ([scaffold] if scaffold else []) + sidechains
    return groups or [frozenset(range(mol.GetNumAtoms()))]
