import os
import yaml
import pandas as pd
import numpy as np
import bblean
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.model_selection import GroupKFold, KFold, GroupShuffleSplit, ShuffleSplit

from dataset_single import MoleculeDataset


class DatasetTransformer:
    def __init__(self, recreate_data, seed, test_size=0.1) -> None:
        self.test_size = test_size
        self.recreate_data = recreate_data
        self.seed = seed

    def _get_keep_test_indices(self, dataset):
        if "keep_test" not in dataset.data_table.columns:
            return np.array([], dtype=int)

        mask = dataset.data_table["keep_test"].fillna(False)
        return np.where(mask.values)[0]

    def _apply_keep_test_constraint(self, dataset, train_idx, test_idx, smiles_col):
        """This function can be used to add new data for testing and assumes that all SMILES
         in the keep test have been removed from the remaining data. If not, it will raise an error.

        This function currently only works for SMILES i.e. it does not check if a
        scaffold in the keep test is present in the train set.
        """
        keep_test_idx = self._get_keep_test_indices(dataset)
        print(
            f"Applying keep_test constraint: {len(keep_test_idx)} samples will be moved to the test set."
        )
        if len(keep_test_idx) == 0:
            return train_idx, test_idx

        keep_test_idx = np.unique(keep_test_idx.astype(int))
        train_idx = np.asarray(train_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)

        train_idx = np.setdiff1d(train_idx, keep_test_idx, assume_unique=False)
        print("Test index length before applying keep_test constraint: ", len(test_idx))
        test_idx = np.union1d(test_idx, keep_test_idx).astype(int)
        print(
            "New test index length after applying keep_test constraint: ", len(test_idx)
        )

        overlap_idx = np.intersect1d(train_idx, keep_test_idx)
        if len(overlap_idx) > 0:
            raise ValueError("Found keep_test rows still present in train split.")

        if smiles_col in dataset.data_table.columns:
            keep_test_smiles = set(
                dataset.data_table.iloc[keep_test_idx][smiles_col].dropna().astype(str)
            )
            train_smiles = set(
                dataset.data_table.iloc[train_idx][smiles_col].dropna().astype(str)
            )
            overlap_smiles = sorted(keep_test_smiles.intersection(train_smiles))
            if overlap_smiles:
                raise ValueError(
                    "Found keep_test smiles still present in train split, e.g. "
                    f"{overlap_smiles[:5]}"
                )

        return train_idx, test_idx

    def _cap_grouped_test_split(self, train_idx, test_idx, groups, max_test, seed):
        """Cap a grouped test split without breaking groups or using hash order."""
        train_idx = np.asarray(train_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)
        if len(test_idx) <= max_test:
            return train_idx, test_idx

        test_group_values = groups.iloc[test_idx].to_numpy()
        print(f"{test_group_values[:5]=} ... {test_group_values[-5:]=}")
        unique_groups, group_sizes = np.unique(test_group_values, return_counts=True)
        group_order = np.random.default_rng(seed).permutation(len(unique_groups))
        print(f"{group_order[:5]=} ... {group_order[-5:]=}")

        selected_groups = []
        selected_count = 0
        for group_idx in group_order:
            group_size = int(group_sizes[group_idx])
            if selected_count + group_size <= max_test:
                selected_groups.append(unique_groups[group_idx])
                selected_count += group_size

        selected_mask = np.isin(test_group_values, selected_groups)
        selected_test = test_idx[selected_mask]
        print(f"{selected_test[:5]=} ... {selected_test[-5:]=}")
        remaining_test = test_idx[~selected_mask]
        print(f"{remaining_test[:5]=} ... {remaining_test[-5:]=}")
        train_idx = np.concatenate([train_idx, remaining_test])
        return train_idx, selected_test

    @staticmethod
    def _write_parquet_atomic(data_table, file_name):
        """Publish a complete parquet file so concurrent runs cannot read a partial one."""
        temporary_file = file_name.with_name(f".{file_name.name}.{os.getpid()}.tmp")
        try:
            data_table.to_parquet(temporary_file)
            os.replace(temporary_file, file_name)
        finally:
            if os.path.exists(temporary_file):
                os.remove(temporary_file)

    @staticmethod
    def _assign_bins(values, bin_edges):
        """Assign every finite label to a bin, clipping out-of-range labels."""
        values = np.asarray(values, dtype=float)
        bin_edges = np.asarray(bin_edges, dtype=float)
        if len(bin_edges) < 2 or np.any(np.diff(bin_edges) <= 0):
            raise ValueError("Bin edges must be finite and strictly increasing.")

        result = np.full(values.shape, np.nan, dtype=float)
        valid_mask = np.isfinite(values)
        bin_indices = np.searchsorted(bin_edges, values[valid_mask], side="right") - 1
        result[valid_mask] = np.clip(bin_indices, 0, len(bin_edges) - 2)
        return result

    def random_split(
        self,
        dataset,
        seed,
        folds,
        fold_idx=None,
        test_size=None,
        max_test=30000,
        smiles_col="solute",
    ):
        print("Randomly splitting the data.")
        indices = np.arange(dataset.data_table.shape[0])

        # Case 1: Split into train and test
        if test_size is not None:
            ss = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            train_idx, test_idx = list(ss.split(indices))[0]

        # Case 2: Split for cross-validation
        elif fold_idx is not None:
            kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
            train_idx, test_idx = list(kf.split(indices))[fold_idx]

        # Move some of the test samples back if the test set is too large
        if len(test_idx) > max_test:
            rng = np.random.default_rng(seed)
            selected_test = rng.choice(test_idx, size=max_test, replace=False)
            remaining_test = np.setdiff1d(test_idx, selected_test, assume_unique=True)
            test_idx = selected_test
            train_idx = np.concatenate([train_idx, remaining_test])

        train_idx, test_idx = self._apply_keep_test_constraint(
            dataset, train_idx, test_idx, smiles_col
        )

        return train_idx, test_idx

    def smiles_split(
        self,
        dataset,
        smiles_col,
        seed,
        folds,
        fold_idx=None,
        test_size=None,
        max_test=30000,
    ):
        groups = dataset.data_table[smiles_col]
        print("Smiles splitting the data.")
        if test_size is not None:
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            train_idx, test_idx = list(
                gss.split(dataset.data_table, y=None, groups=groups)
            )[0]

        elif fold_idx is not None:
            gkf = GroupKFold(n_splits=folds)
            train_idx, test_idx = list(
                gkf.split(dataset.data_table, y=None, groups=groups)
            )[fold_idx]

        train_idx, test_idx = self._cap_grouped_test_split(
            train_idx, test_idx, groups, max_test, seed
        )

        train_idx, test_idx = self._apply_keep_test_constraint(
            dataset, train_idx, test_idx, smiles_col
        )

        return train_idx, test_idx

    def scaffold_split(
        self,
        dataset,
        smiles_col,
        seed,
        folds,
        fold_idx=None,
        test_size=None,
        max_test=30000,
    ):

        def safe_scaffold(smiles):
            try:
                return MurckoScaffoldSmiles(smiles, includeChirality=False)
            except Exception:
                return None

        print("Scaffold splitting the data.")
        murcko_scaffold = dataset.data_table.apply(
            lambda x: safe_scaffold(x[smiles_col]), axis=1
        )

        print(
            f"Unable to compute scaffolds for {murcko_scaffold.isna().sum()} samples. Removing them."
        )
        if murcko_scaffold.isna().sum() > 0:
            dataset.data_table = dataset.data_table[
                murcko_scaffold.notna()
            ].reset_index(drop=False, names=["scaffold_reindex"])
        murcko_scaffold = murcko_scaffold[murcko_scaffold.notna()]
        if test_size is not None:
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            train_idx, test_idx = list(
                gss.split(dataset.data_table, y=None, groups=murcko_scaffold)
            )[0]
        elif fold_idx is not None:
            gkf = GroupKFold(n_splits=folds)
            train_idx, test_idx = list(
                gkf.split(dataset.data_table, y=None, groups=murcko_scaffold)
            )[fold_idx]

        train_idx, test_idx = self._cap_grouped_test_split(
            train_idx, test_idx, murcko_scaffold, max_test, seed
        )

        train_idx, test_idx = self._apply_keep_test_constraint(
            dataset, train_idx, test_idx, smiles_col
        )

        return train_idx, test_idx

    def cluster_split(
        self,
        dataset,
        smiles_col,
        seed,
        folds,
        fold_idx=None,
        test_size=None,
        max_test=30000,
    ):
        print("Cluster splitting the data (BitBIRCH).")
        smiles = dataset.data_table[smiles_col].astype(str)

        unique_smiles = np.unique(smiles.to_numpy())
        fps, invalid_idx = bblean.fps_from_smiles(
            unique_smiles, kind="rdkit", pack=True, skip_invalid=True
        )
        valid_smiles = np.delete(unique_smiles, invalid_idx)
        tree = bblean.BitBirch(
            branching_factor=50, threshold=0.65, merge_criterion="diameter"
        )
        tree.fit(fps)
        cluster_labels = tree.get_assignments(n_mols=len(valid_smiles))
        clusters = smiles.map(dict(zip(valid_smiles, cluster_labels)))
        print(
            f"Found {len(np.unique(cluster_labels))} clusters for {len(valid_smiles)} unique SMILES."
        )

        print(
            f"Unable to compute fingerprints for {clusters.isna().sum()} samples. Removing them."
        )
        if clusters.isna().sum() > 0:
            dataset.data_table = dataset.data_table[clusters.notna()].reset_index(
                drop=False, names=["cluster_reindex"]
            )
        clusters = clusters[clusters.notna()].reset_index(drop=True)

        if test_size is not None:
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            train_idx, test_idx = list(
                gss.split(dataset.data_table, y=None, groups=clusters)
            )[0]
        elif fold_idx is not None:
            gkf = GroupKFold(n_splits=folds)
            train_idx, test_idx = list(
                gkf.split(dataset.data_table, y=None, groups=clusters)
            )[fold_idx]

        train_idx, test_idx = self._cap_grouped_test_split(
            train_idx, test_idx, clusters, max_test, seed
        )

        train_idx, test_idx = self._apply_keep_test_constraint(
            dataset, train_idx, test_idx, smiles_col
        )

        return train_idx, test_idx

    def split_dataset(
        self,
        dataset,
        split_method="smiles",
        smiles_col="solute",
        seed=None,
        folds=None,
        fold_idx=None,
        test_size=None,
        max_test=30000,
    ):
        if split_method == "random":
            split_indices = self.random_split(
                dataset, seed, folds, fold_idx, test_size, max_test, smiles_col
            )
        if split_method == "smiles":
            split_indices = self.smiles_split(
                dataset, smiles_col, seed, folds, fold_idx, test_size, max_test
            )
        if split_method == "scaffold":
            split_indices = self.scaffold_split(
                dataset, smiles_col, seed, folds, fold_idx, test_size, max_test
            )
        if split_method == "cluster":
            split_indices = self.cluster_split(
                dataset, smiles_col, seed, folds, fold_idx, test_size, max_test
            )
        return split_indices

    def train_val_test_split(
        self,
        dataset,
        split_method="smiles",
        smiles_col="solute",
        seed=None,
        fold_idx=None,
        folds=None,
        norm_temp=False,
    ):
        save_dir = dataset.root / "transformed"
        os.makedirs(save_dir, exist_ok=True)
        train_file_name = (
            save_dir
            / f"train_{split_method}_{seed}_{dataset.filename_no_ext}_{fold_idx}.parquet"
        )
        test_file_name = (
            save_dir
            / f"test_{split_method}_{seed}_{dataset.filename_no_ext}_{fold_idx}.parquet"
        )
        val_file_name = (
            save_dir
            / f"val_{split_method}_{seed}_{dataset.filename_no_ext}_{fold_idx}.parquet"
        )
        print("Data will be saved to: ", train_file_name)

        files_exist = (
            os.path.exists(train_file_name)
            and os.path.exists(test_file_name)
            and (fold_idx == folds or os.path.exists(val_file_name))
        )

        recreate = self.recreate_data or (not files_exist)

        if recreate:
            # Split into train and test
            split_indices = self.split_dataset(
                dataset,
                split_method=split_method,
                smiles_col=smiles_col,
                seed=seed,
                test_size=self.test_size,
                max_test=30000,
            )

            # Make sure the test sets don't become too large
            train_idx, test_idx = split_indices

            # Save data to disc
            train_data_table = dataset.data_table.iloc[train_idx].reset_index(
                names=["old_index"]
            )
            test_data_table = dataset.data_table.iloc[test_idx].reset_index(
                names=["old_index"]
            )
            self._write_parquet_atomic(train_data_table, train_file_name)
            self._write_parquet_atomic(test_data_table, test_file_name)

        # Create new datasets
        train_dataset = MoleculeDataset(
            dataset.root,
            dataset.filename,
            processed_path=train_file_name,
            dft_features=dataset.dft_features,
            dft_data_file=dataset.dft_data_file,
            norm_temp=norm_temp,
        )
        test_dataset = MoleculeDataset(
            dataset.root,
            dataset.filename,
            processed_path=test_file_name,
            dft_features=dataset.dft_features,
            dft_data_file=dataset.dft_data_file,
            norm_temp=norm_temp,
        )

        # Perform cross validation for [0, 1, 2, 3, 4] and train on all data when fold_idx = 5
        if fold_idx != folds:
            if recreate:
                # Split into train and validation and select the index provided in the config
                split_indices = self.split_dataset(
                    train_dataset,
                    split_method=split_method,
                    smiles_col=smiles_col,
                    seed=seed,
                    fold_idx=fold_idx,
                    folds=folds,
                    max_test=30000,
                )

                # Make sure the test sets don't become too large
                train_idx, val_idx = split_indices

                # Save data to disk and overwrite with new splits
                train_data_table = train_dataset.data_table.iloc[
                    train_idx
                ].reset_index()
                val_data_table = train_dataset.data_table.iloc[val_idx].reset_index()
                self._write_parquet_atomic(train_data_table, train_file_name)
                self._write_parquet_atomic(val_data_table, val_file_name)

            # Create new datasets
            train_dataset = MoleculeDataset(
                dataset.root,
                dataset.filename,
                processed_path=train_file_name,
                dft_features=dataset.dft_features,
                dft_data_file=dataset.dft_data_file,
                norm_temp=norm_temp,
            )
            val_dataset = MoleculeDataset(
                dataset.root,
                dataset.filename,
                processed_path=val_file_name,
                dft_features=dataset.dft_features,
                dft_data_file=dataset.dft_data_file,
                norm_temp=norm_temp,
            )
        else:
            # Use test dataset as validation set and don't do CV
            val_dataset = MoleculeDataset(
                dataset.root,
                dataset.filename,
                processed_path=test_file_name,
                dft_features=dataset.dft_features,
                dft_data_file=dataset.dft_data_file,
                norm_temp=norm_temp,
            )

        print(
            "Train/Val/Test: ",
            (len(train_dataset), len(val_dataset), len(test_dataset)),
        )
        return train_dataset, val_dataset, test_dataset

    def prepare_binned_labels(
        self,
        datasets,
        targets,
        bins,
        strategy,
        bin_dir,
        precomputed_bins,
        original_scale_loss,
    ):

        suffix = "_log" if not original_scale_loss else ""
        strategy = strategy + suffix

        for target in targets:
            labels = datasets[0].data_table[target].values

            if np.isnan(labels).all():
                print(f"All labels are NaN for target {target}, skipping CRPS binning.")

                # Fallback to use val
                print(
                    f"No labels in train to compute bins for target {target}, checking test set for labels."
                )
                labels = datasets[2].data_table[target].values
                if np.isnan(labels).all():
                    print(
                        f"All labels are also NaN in test for target {target}, skipping CRPS binning."
                    )
                    for dataset in datasets:
                        dataset.data_table[f"{target}_bins"] = np.nan
                    continue

            calc_labels = np.pow(10, labels) if original_scale_loss else labels
            real_labels = calc_labels[~np.isnan(calc_labels)]

            if not precomputed_bins:
                if strategy == f"uniform{suffix}":
                    _, bin_edges = pd.cut(
                        real_labels, bins=bins, labels=False, retbins=True
                    )

                elif strategy == f"quantile{suffix}":
                    bin_edges = np.unique(
                        np.percentile(real_labels, np.linspace(0, 100, bins + 1))
                    )
                    if len(bin_edges) - 1 < bins:
                        print(f"Warning: Duplicate edges reduced bins for {target}")

                print(f"Edges for {target} ({strategy}): {bin_edges}")

                for dataset in datasets:
                    y_values = (
                        np.pow(10, dataset.data_table[target].values)
                        if original_scale_loss
                        else dataset.data_table[target].values
                    )
                    outside_count = np.sum(
                        np.isfinite(y_values)
                        & ((y_values < bin_edges[0]) | (y_values > bin_edges[-1]))
                    )
                    if outside_count:
                        print(
                            f"Clipping {outside_count} labels for {target} to "
                            "the nearest outer bin."
                        )
                    dataset.data_table[f"{target}_bins"] = self._assign_bins(
                        y_values, bin_edges
                    )
                    dataset.bins = bins

            else:
                with open(bin_dir, "r") as file:
                    bins_data = yaml.safe_load(file)

                target_key = target.replace("log_sol_", "")
                bin_edges = np.array(bins_data.get(strategy).get(target_key).get(bins))

                for dataset in datasets:
                    y_values = (
                        np.pow(10, dataset.data_table[target].values)
                        if original_scale_loss
                        else dataset.data_table[target].values
                    )
                    outside_count = np.sum(
                        np.isfinite(y_values)
                        & ((y_values < bin_edges[0]) | (y_values > bin_edges[-1]))
                    )
                    if outside_count:
                        print(
                            f"Clipping {outside_count} labels for {target} to "
                            "the nearest outer bin."
                        )
                    dataset.data_table[f"{target}_bins"] = self._assign_bins(
                        y_values, bin_edges
                    )
                    dataset.bins = bins
