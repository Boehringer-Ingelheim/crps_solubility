import os
import torch
import numpy as np
import pandas as pd
import datamol as dm
from tqdm import tqdm
from rdkit import Chem, RDLogger
from rdkit.Chem.SaltRemover import SaltRemover
from molfeat.calc.atom import AtomCalculator
from molfeat.calc.bond import EdgeMatCalculator
from molfeat.trans.graph import AdjGraphTransformer
from torch_geometric.utils import dense_to_sparse
from torch_geometric.data import Dataset, Data

RDLogger.DisableLog("rdApp.*")

TARGETS = [
    "log_sol_mol_per_l",
    "log_sol_mg_per_g",
    "cosmo_log_sol_rel",
    "k_log_sol_mol_per_l",
]


class MoleculeDataset(Dataset):
    def __init__(
        self,
        root,
        filename,
        recreate=False,
        transform=None,
        pre_transform=None,
        pre_filter=None,
        processed_path=None,
        dft_features=None,
        dft_data_file=None,
        norm_temp=False,
        bins=None,
    ):
        self.filename = filename
        self.data_table = None
        self.filename_no_ext = str(filename).split(".")[0]
        self.processed_path = (
            root / f"data_table_{self.filename_no_ext}.parquet"
            if processed_path == None
            else processed_path
        )
        self.graph_data_dir = root / f"graphs_{self.filename_no_ext}"
        self.dft_features = dft_features
        self.dft_data_file = dft_data_file
        self.norm_temp = norm_temp
        self.bins = bins
        if recreate and os.path.isfile(self.processed_path):
            os.remove(self.processed_path)
        self.featurizer = AdjGraphTransformer(
            atom_featurizer=AtomCalculator(),
            bond_featurizer=EdgeMatCalculator(),
            explicit_hydrogens=True,
            self_loop=False,
            canonical_atom_order=False,
            dtype=torch.float,
        )

        os.makedirs(self.graph_data_dir, exist_ok=True)
        super().__init__(root, transform, pre_transform, pre_filter)
        print("Loading processed data: ", self.processed_path)
        self.data_table = pd.read_parquet(self.processed_path)
        for target in TARGETS:
            if target not in self.data_table.columns:
                self.data_table[target] = np.nan
        if dft_features:
            self.dft_data = pd.read_parquet(self.dft_data_file)

    @property
    def raw_file_names(self):
        return [self.file]

    @property
    def processed_file_names(self):
        return [self.processed_path]

    def standardize_mol(self, mol, remove_salts=False) -> str:
        mol = dm.fix_mol(mol)
        mol = dm.sanitize_mol(mol, sanifix=True, charge_neutral=False)
        mol = dm.standardize_mol(
            mol,
            disconnect_metals=False,
            normalize=True,
            reionize=False,
            uncharge=False,
            stereo=False,
        )
        if remove_salts:
            remover = SaltRemover()
            mol = remover.StripMol(mol)
        return dm.standardize_smiles(Chem.MolToSmiles(mol))

    def featurize_molecule(self, smiles):
        feats = self.featurizer(self.featurizer.preprocess([smiles])[0][0])
        graph, atom_x, bond_x = feats[0]
        edge_index = dense_to_sparse(torch.Tensor(graph))[0]

        return Data(
            edge_index=edge_index.int(),
            x=torch.Tensor(atom_x),
            edge_attr=torch.Tensor(bond_x[edge_index[0], edge_index[1], :]),
        )

    def featurize_molecule_if_new(self, smiles, map):
        # Convert to clean smiles
        mol = Chem.MolFromSmiles(smiles)
        if len(self.dft_features) > 0:
            self.logger.warn(
                "Standardization is currently not possible when DFT features are used as it leads to a mismatch in atom counts e.g. when salts are removed."
            )
        else:
            mol_smiles = self.standardize_mol(mol)
        mol_smiles = "O" if smiles == "O" else mol_smiles

        if mol_smiles not in map:
            graph = self.featurize_molecule(smiles)
            idx = len(map.keys())
            torch.save(graph, self.graph_data_dir / f"data_{idx}")
            map[mol_smiles] = idx
        else:
            idx = list(map.keys()).index(mol_smiles)
        return idx, mol_smiles

    def process(self):
        dataset = pd.read_csv(self.root / self.filename)

        # Placeholders to map back the cached graphs
        dataset["solute_graph_idx"] = np.nan
        dataset["solvent_graph_idx"] = np.nan

        mol_to_graph_map = {}
        skipped_count = 0
        for index, row in tqdm(dataset.iterrows(), total=dataset.shape[0]):
            try:
                solute_smiles = row["solute"]
                solvent_smiles = row["solvent"]

                # Featurize all unique molecules
                graph_idx, solute_mol_smiles = self.featurize_molecule_if_new(
                    solute_smiles, mol_to_graph_map
                )
                dataset.loc[index, "solute_graph_idx"] = graph_idx
                graph_idx, solvent_mol_smiles = self.featurize_molecule_if_new(
                    solvent_smiles, mol_to_graph_map
                )
                dataset.loc[index, "solvent_graph_idx"] = graph_idx

                # Update smiles columns
                dataset.loc[index, "solute"] = solute_mol_smiles
                dataset.loc[index, "solvent"] = solvent_mol_smiles
            except ValueError:
                skipped_count += 1

        print(f"Completed processing. Skipped {skipped_count} molecules due to errors.")
        dataset = dataset[
            (~dataset["solute_graph_idx"].isna())
            & (~dataset["solvent_graph_idx"].isna())
        ].reset_index(drop=True)
        dataset["solute_graph_idx"] = dataset["solute_graph_idx"].astype(int)
        dataset["solvent_graph_idx"] = dataset["solvent_graph_idx"].astype(int)
        dataset.to_parquet(self.processed_file_names[0])

    def len(self):
        return self.data_table.shape[0]

    def get(self, idx):
        if hasattr(self, "_cached_data") and idx in self._cached_data:
            return self._cached_data[idx]

        solute_graph_idx = self.data_table.loc[idx, "solute_graph_idx"]
        solvent_graph_idx = self.data_table.loc[idx, "solvent_graph_idx"]
        solute_data = torch.load(
            self.graph_data_dir / f"data_{solute_graph_idx}", weights_only=False
        )
        solvent_data = torch.load(
            self.graph_data_dir / f"data_{solvent_graph_idx}", weights_only=False
        )

        # Add solvent data to solute object
        for property in solvent_data._store.keys():
            solute_data[f"{property}_solv"] = solvent_data[property]

        # Add data from table and fill missing values
        temp_selector = "temp_norm" if self.norm_temp else "temp"
        solute_data.temp = torch.nan_to_num(
            torch.Tensor([self.data_table.loc[idx, temp_selector]]), 0
        )
        for target in TARGETS:
            solute_data[target] = torch.Tensor([self.data_table.loc[idx, target]])
        solute_data.solvent_smiles = self.data_table.loc[idx, "solvent"]
        solute_data.solute_smiles = self.data_table.loc[idx, "solute"]
        solute_data.origin = (
            self.data_table.loc[idx, "origin"]
            if "origin" in self.data_table.columns
            else "undefined"
        )
        solute_data.index = self.data_table.loc[idx, "old_index"]
        solute_data.scaffold_reindex = (
            self.data_table.loc[idx, "scaffold_reindex"]
            if "scaffold_reindex" in self.data_table.columns
            else np.nan
        )

        if self.bins:
            for col in [f"{target}_bins" for target in TARGETS]:
                if col in self.data_table.columns:
                    solute_data[col] = torch.Tensor([self.data_table.loc[idx, col]])

        # Add DFT data if available and apply zero-imputation
        if self.dft_features:
            if (
                self.dft_data[
                    self.dft_data["smiles"] == solute_data.solute_smiles
                ].shape[0]
                > 0
            ):
                data = self.dft_data[
                    self.dft_data["smiles"] == solute_data.solute_smiles
                ].iloc[0]
            else:
                data = (
                    pd
                    .DataFrame()
                    .from_dict({v: [np.nan] for v in self.dft_features})
                    .iloc[0]
                )
            for feature in self.dft_features:
                feature_val = data[feature]
                if str(feature_val) == "nan":
                    if feature.startswith("node"):
                        solute_data[feature] = torch.Tensor(
                            [0] * solute_data.x.shape[0]
                        )
                    elif feature.startswith("edge"):
                        solute_data[feature] = torch.Tensor(
                            [0] * solute_data.edge_attr.shape[0]
                        )
                    elif feature.startswith("global"):
                        solute_data[feature] = torch.Tensor([0])
                else:
                    feature_val = (
                        [feature_val] if isinstance(feature_val, float) else feature_val
                    )
                    solute_data[feature] = torch.Tensor(feature_val)
                    if feature.startswith("node"):
                        assert solute_data.x.shape[0] == solute_data[feature].shape[0]
                    elif feature.startswith("edge"):
                        if (
                            solute_data[feature].shape[0] * 2
                            == solute_data.edge_attr.shape[0]
                        ):
                            solute_data[feature] = torch.from_numpy(
                                np.repeat(feature_val, 2)
                            ).float()
                        assert (
                            solute_data.edge_attr.shape[0]
                            == solute_data[feature].shape[0]
                        )
        data_obj = CustomData(solute_data)

        if not hasattr(self, "_cached_data"):
            self._cached_data = {}

        # Only if dict is not larger than 100k
        if len(self._cached_data) < 100000:
            self._cached_data[idx] = data_obj
        return data_obj


class CustomData(Data):
    """
    A Custom Data object that can contain up to n graphs.
    """

    def __init__(self, data: Data):
        super().__init__()
        if not data:
            return
        attribute_list = [(attr, val) for (attr, val) in data]

        for attr, val in attribute_list:
            self.__dict__[attr] = val
            setattr(self, attr, val)

    def __inc__(self, key, value, *args, **kwargs):
        if key == "edge_index":
            return self.x.shape[0]
        elif key == "edge_index_solv":
            return self.x_solv.shape[0]
        else:
            return super().__inc__(key, value, *args, **kwargs)
