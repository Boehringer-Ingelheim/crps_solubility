import lightning as L
import numpy as np
import random
import torch
from pathlib import Path, PurePath
from torch_geometric.loader import DataLoader

from dataset_single import MoleculeDataset
from dataset_transformer import DatasetTransformer


class SolubilityDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir,
        solubility_file,
        recreate_data,
        shuffle,
        seed,
        split_method,
        batch_size,
        dft_features,
        dft_data_file,
        loss,
        precomputed_bins,
        bins,
        targets,
        bin_strategy,
        bin_dir,
        original_scale_loss,
        norm_temp=False,
        fold_idx=0,
        cv_folds=5,
    ):
        super().__init__()
        self.data_dir = Path(data_dir).resolve()
        self.solubility_file = PurePath(solubility_file)
        self.recreate_data = recreate_data
        self.shuffle = shuffle
        self.seed = seed
        self.split_method = split_method
        self.batch_size = batch_size
        self.follow_batch = ["x", "x_solv"]
        self.train_dataset = None
        self.test_dataset = None
        self.val_dataset = None
        self.dft_features = dft_features
        self.dft_data_file = dft_data_file
        self.fold_idx = fold_idx
        self.cv_folds = cv_folds
        self.original_scale_loss = original_scale_loss
        self.norm_temp = norm_temp
        self.loss = loss
        self.bins = bins
        self.bin_strategy = bin_strategy
        self.precomputed_bins = precomputed_bins
        self.bin_dir = bin_dir
        self.targets = targets

    def prepare_data(self):
        pass

    def setup(self, stage: str):
        if torch.distributed.is_initialized():
            print("Waiting for previous rank to finish.")
            torch.distributed.barrier()

        dataset_transformer = DatasetTransformer(self.recreate_data, self.seed)
        dataset = MoleculeDataset(
            self.data_dir,
            self.solubility_file,
            recreate=self.recreate_data,
            dft_features=self.dft_features,
            dft_data_file=self.dft_data_file,
            norm_temp=self.norm_temp,
        )

        datasets = dataset_transformer.train_val_test_split(
            dataset,
            split_method=self.split_method,
            smiles_col="solute",
            seed=self.seed,
            fold_idx=self.fold_idx,
            folds=self.cv_folds,
            norm_temp=self.norm_temp,
        )

        if self.loss == "crps" or self.loss == "cross_entropy":
            dataset_transformer.prepare_binned_labels(
                datasets,
                self.targets,
                self.bins,
                self.bin_strategy,
                self.bin_dir,
                self.precomputed_bins,
                self.original_scale_loss,
            )

        self.train_dataset = datasets[0]
        self.val_dataset = datasets[1]
        self.test_dataset = datasets[2]

    def seed_worker(self, worker_id):
        np.random.seed(self.seed)
        random.seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.manual_seed(self.seed)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            follow_batch=self.follow_batch,
            num_workers=8,
            pin_memory=False,
            worker_init_fn=self.seed_worker,
            persistent_workers=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            follow_batch=self.follow_batch,
            num_workers=8,
            pin_memory=False,
            worker_init_fn=self.seed_worker,
            persistent_workers=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            follow_batch=self.follow_batch,
            num_workers=8,
            pin_memory=False,
            worker_init_fn=self.seed_worker,
            persistent_workers=True,
        )

    def predict_dataloader(self):
        raise NotImplementedError()
