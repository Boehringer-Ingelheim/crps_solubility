import warnings
import torch
import lightning as L
import numpy as np
import pandas as pd
from torch import Tensor
from lightning.pytorch.cli import OptimizerCallable
from model_layers import GraphEncoder


class SolubilityModel(L.LightningModule):
    def __init__(
        self,
        layers: int,
        embedding_size: int,
        dropout: float,
        x_dim: int,
        edge_dim: int,
        attn_heads: int,
        residual_interval: int,
        gnn_layer: str,
        targets: list,
        pooling_module: torch.nn.Module,
        readout_module: torch.nn.Module,
        dft_features: list,
        embedding_transformer: torch.nn.Module = None,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        store_predictions: bool = False,
        original_scale_loss: bool = False,
        checkpoint_path: str = None,
        weighted_loss: bool = False,
        loss: str = "l1",
        bins: int = None,
        runmode: str = "train",
    ):
        super().__init__()
        self.optimizer = optimizer
        self.layers = layers
        self.embedding_size = embedding_size
        self.attn_heads = attn_heads
        self.dropout = dropout
        self.x_dim = x_dim
        self.edge_dim = edge_dim
        self.residual_interval = residual_interval
        self.gnn_layer = gnn_layer
        self.targets = targets
        self.pooling_module = pooling_module
        self.readout_module = readout_module
        self.embedding_transformer = embedding_transformer
        self.dft_features = dft_features
        self.store_predictions = store_predictions
        self.original_scale_loss = original_scale_loss
        self.weighted_loss = weighted_loss
        self.loss = loss
        self.bins = bins
        self.checkpoint_path = checkpoint_path
        self.runmode = runmode
        self.initialize_modules()
        self.save_hyperparameters()
        self.best_loss = None
        self.epoch_data = {}
        if self.loss == "crps":
            warnings.filterwarnings(
                "ignore",
                message=".*cumsum_cuda_kernel does not have a deterministic implementation.*",
                category=UserWarning,
            )

    def initialize_modules(self):
        # Graph encoding
        self.solute_encoder = GraphEncoder(
            feature_size=self.x_dim,
            embedding_size=self.embedding_size,
            attention_heads=self.attn_heads,
            layers=self.layers,
            dropout_rate=self.dropout,
            edge_dim=self.edge_dim,
            residual_interval=self.residual_interval,
            layer_type=self.gnn_layer,
            dft_features=self.dft_features,
        )
        self.solvent_encoder = GraphEncoder(
            feature_size=self.x_dim,
            embedding_size=self.embedding_size,
            attention_heads=self.attn_heads,
            layers=self.layers,
            dropout_rate=self.dropout,
            edge_dim=self.edge_dim,
            residual_interval=self.residual_interval,
            layer_type=self.gnn_layer,
            dft_features=None,
        )

    def forward(self, batch):
        # Embeddings
        h_solute = self.solute_encoder(batch)
        h_solvent = self.solvent_encoder(batch, selector="_solv")

        # Transform embeddings (on solutes)
        if self.embedding_transformer is not None:
            h_solute = self.embedding_transformer(h_solute, batch)

        # Readout
        h_agg = self.pooling_module(h_solute, h_solvent, batch)
        pred = self.readout_module(h_agg)
        return pred

    def training_step(self, batch, batch_idx):
        return self._forward_pass(batch, stage="train")

    def validation_step(self, batch, batch_idx):
        return self._forward_pass(batch, stage="val")

    def test_step(self, batch, batch_idx):
        return self._forward_pass(batch, stage="test")

    @staticmethod
    def _prediction_file(key):
        if "k_log_sol_mol_per_l" in key:
            return "k_mol_l"
        if "mg_per_g" in key:
            return "mg_g"
        if "mol_per_l" in key:
            return "mol_l"
        return None

    def save_epoch_data(self, mode="train"):
        print(self.metrics)
        if "log_sol_mol_per_l_loss" in self.metrics:
            selector = "log_sol_mol_per_l_loss"
            if not self.best_loss:
                self.best_loss = self.metrics["log_sol_mol_per_l_loss"]
        # Fallback
        elif "log_sol_mg_per_g_loss" in self.metrics:
            selector = "log_sol_mg_per_g_loss"
            if not self.best_loss:
                self.best_loss = self.metrics["log_sol_mg_per_g_loss"]
        elif "k_log_sol_mol_per_l_loss" in self.metrics:
            selector = "k_log_sol_mol_per_l_loss"
            if not self.best_loss:
                self.best_loss = self.metrics["k_log_sol_mol_per_l_loss"]
        elif "cosmo_log_sol_rel_loss" in self.metrics:
            selector = "cosmo_log_sol_rel_loss"
            if not self.best_loss:
                self.best_loss = self.metrics["cosmo_log_sol_rel_loss"]
        else:
            raise ValueError("No valid target found for saving predictions.")

        if self.store_predictions and self.metrics[selector] <= self.best_loss:
            self.best_loss = self.metrics[selector]
            df_dicts = {"mol_l": {}, "mg_g": {}, "k_mol_l": {}}
            for key, values in self.epoch_data.items():
                if isinstance(values, dict):
                    # Shared attributes (temp, smiles, ...) are stored per target
                    for nested_key, nested_values in values.items():
                        file = self._prediction_file(nested_key)
                        if file:
                            df_dicts[file][key] = np.concatenate(nested_values)
                else:
                    file = self._prediction_file(key)
                    if file:
                        payload = np.concatenate(values)
                        if len(payload.shape) > 1:
                            payload = payload.tolist()
                        df_dicts[file][key] = payload

            # Save to log dir
            log_dir = self.logger.log_dir
            print("Saved data shape: ", pd.DataFrame(df_dicts["mol_l"]))
            for file, df_dict in df_dicts.items():
                pd.DataFrame(df_dict).to_csv(
                    log_dir + f"/predictions_{file}_{mode}.csv"
                )
            with open(log_dir + f"/epoch_{mode}.txt", "w") as f:
                f.write(f"{self.current_epoch}\n")

        # Reset epoch data
        self.epoch_data = {}

    def on_test_epoch_end(self):
        self.save_epoch_data(mode="test")

    def on_validation_epoch_end(self) -> None:
        self.save_epoch_data()

    def _forward_pass(self, batch, stage):
        # Compute loss
        preds = self(batch)
        if (self.loss == "crps" or self.loss == "cross_entropy") and preds.shape[
            1
        ] != self.bins * len(self.targets):
            raise ValueError(
                "Prediction head width does not match model.bins * len(targets). "
                f"Got preds.shape[1]={preds.shape[1]}, bins={self.bins}, "
                f"targets={len(self.targets)}. When overriding bins from the CLI, "
                "also override data.bins and model.readout_module.init_args.bins."
            )
        metrics = self.compute_batch_metrics(preds, batch)
        self.metrics = metrics

        if metrics is None:
            return None

        # Logging
        for k, v in metrics.items():
            metric = f"{stage}/{k}"
            if isinstance(v, (int, float, Tensor, np.float32)):
                self.log(
                    metric,
                    v.to(batch.x.device) if isinstance(v, Tensor) else v,
                    prog_bar=(k == "loss"),
                    on_step=False,
                    on_epoch=True,
                    logger=True,
                    sync_dist=True,
                    rank_zero_only=True,
                    batch_size=batch.ptr.shape[0] - 1,
                )
        return metrics["loss"]

    def configure_optimizers(self):
        return self.optimizer(self.parameters())

    def compute_crps_loss(
        self, y_pred, y_true, nan_mask, reverse_log=False, weights=None, beta=2
    ):
        # Reverse log is happening already in dataset_transformer!
        nan_mask = nan_mask | torch.isnan(y_true)
        y_pred_vals = y_pred[~nan_mask]
        y_true_vals = y_true[~nan_mask]
        y_pred_softmax = torch.nn.functional.softmax(y_pred_vals, dim=1)
        pred_cdf = torch.cumsum(y_pred_softmax, dim=1)

        target_one_hot = torch.zeros_like(y_pred_vals)
        target_one_hot.scatter_(1, y_true_vals.unsqueeze(1).long(), 1.0)
        target_cdf = torch.cumsum(target_one_hot, dim=1)

        cdf_diff = pred_cdf - target_cdf
        if weights is not None:
            crps_loss = torch.sum(cdf_diff**beta, dim=1) * weights[~nan_mask]
            return torch.mean(crps_loss)  # torch.log(1 + crps_loss**0.5)
        else:
            crps_loss = torch.sum(cdf_diff**beta, dim=1)
            return torch.mean(crps_loss)

    def compute_l1_loss(
        self, y_pred, y_true, nan_mask, reverse_log=False, weights=None
    ):
        y_pred_vals = y_pred[~nan_mask]
        y_true_vals = (
            y_true[~nan_mask] if not reverse_log else torch.pow(10, y_true[~nan_mask])
        )
        loss = torch.nn.functional.l1_loss(y_pred_vals, y_true_vals, reduction="none")
        if weights is not None:
            return (loss * weights[~nan_mask]).mean()
        else:
            return loss.mean()

    def compute_cross_entropy_loss(
        self, y_pred, y_true, nan_mask, reverse_log=False, weights=None
    ):
        y_pred_vals = y_pred[~nan_mask]
        y_true_vals = y_true[~nan_mask].long()
        loss = torch.nn.functional.cross_entropy(
            y_pred_vals, y_true_vals, reduction="none"
        )
        if weights is not None:
            return (loss * weights[~nan_mask]).mean()
        else:
            return loss.mean()

    def compute_loss(self, y_pred, y_true, weights, nan_mask, target):
        if self.loss == "crps":
            loss_func = self.compute_crps_loss
        elif self.loss == "l1":
            loss_func = self.compute_l1_loss
        elif self.loss == "cross_entropy":
            loss_func = self.compute_cross_entropy_loss

        # Compute different variants of loss
        loss_dict = {}
        loss_dict[f"{target}_loss"] = loss_func(y_pred, y_true, nan_mask)
        loss_dict[f"{target}_weighted_loss"] = loss_func(
            y_pred, y_true, nan_mask, weights=weights
        )
        loss_dict[f"{target}_exp_loss"] = loss_func(
            y_pred, y_true, nan_mask, reverse_log=True
        )
        loss_dict[f"{target}_weighted_exp_loss"] = loss_func(
            y_pred, y_true, nan_mask, reverse_log=True, weights=weights
        )
        return loss_dict

    def store_data(self, target, y_true, y_pred, batch, nan_mask):
        bin_loss = self.loss == "crps" or self.loss == "cross_entropy"
        if target not in self.epoch_data:
            self.epoch_data[target] = []
            self.epoch_data["pred_" + target] = []
            if bin_loss:
                self.epoch_data[target + "_raw"] = []

        # Add data
        self.epoch_data[target].append(y_true[~nan_mask].cpu().detach().numpy())
        self.epoch_data["pred_" + target].append(
            y_pred[~nan_mask].cpu().detach().numpy()
        )

        if bin_loss:
            # y_true now refers to bins, so here we add the original target
            self.epoch_data[target + "_raw"].append(
                batch[target][~nan_mask].cpu().detach().numpy()
            )

        # Add other attributes
        for attr in [
            "temp",
            "solvent_smiles",
            "solute_smiles",
            "origin",
            "train_split",
            "index",
        ]:
            if attr not in self.epoch_data:
                self.epoch_data[attr] = {f"{target}": []}
            elif target not in self.epoch_data[attr]:
                self.epoch_data[attr][target] = []

            if attr == "train_split":
                self.epoch_data[attr][target].append(
                    np.array([self.training] * (~nan_mask).sum())
                )
                continue

            if isinstance(batch[attr], list):
                self.epoch_data[attr][target].append(
                    np.array(batch[attr])[~nan_mask.cpu().numpy()]
                )
            else:
                self.epoch_data[attr][target].append(
                    batch[attr][~nan_mask].cpu().detach().numpy()
                )

    def compute_batch_metrics(self, y_pred, batch):
        metrics = {}
        losses = []

        # For weighted loss
        unique, counts = np.unique(np.array(batch.origin), return_counts=True)
        frequency = dict(zip(unique.tolist(), counts.tolist()))
        inverse_frequency = {k: 1 / v for k, v in frequency.items()}
        weights = torch.tensor([inverse_frequency[o] for o in batch.origin]).to(
            self.device
        )

        for i, target in enumerate(self.targets):
            # Filter nans
            bin_loss = self.loss == "crps" or self.loss == "cross_entropy"
            raw_y_true = batch[target]
            y_true = raw_y_true if not bin_loss else batch[f"{target}_bins"]
            nan_mask = torch.isnan(raw_y_true)
            if bin_loss:
                failed_binning = torch.isnan(y_true) & ~nan_mask
                if torch.any(failed_binning):
                    raise ValueError(
                        f"Found {failed_binning.sum().item()} valid {target} labels "
                        "without a bin assignment."
                    )
                nan_mask = nan_mask | torch.isnan(y_true)
            if all(nan_mask):
                continue

            y_pred_target = (
                y_pred[:, (i * self.bins) : ((i + 1) * self.bins)]
                if bin_loss
                else y_pred[:, i]
            )
            loss_dict = self.compute_loss(
                y_pred_target, y_true, weights, nan_mask, target
            )

            if self.original_scale_loss and self.weighted_loss:
                losses.append(loss_dict[f"{target}_weighted_exp_loss"])
            elif self.original_scale_loss:
                losses.append(loss_dict[f"{target}_exp_loss"])
            elif self.weighted_loss:
                losses.append(loss_dict[f"{target}_weighted_loss"])
            else:
                losses.append(loss_dict[f"{target}_loss"])
            metrics.update(loss_dict)

            # Compute error per origin
            for origin in np.unique(np.array(batch.origin)):
                mask = (
                    torch
                    .Tensor(np.array(batch.origin) == origin)
                    .to(batch.x.device)
                    .bool()
                )
                all_mask = ~torch.logical_and(~nan_mask, mask)
                if all(all_mask):
                    continue

                loss_dict = self.compute_loss(
                    y_pred_target, y_true, weights, all_mask, target
                )
                metrics[f"{origin}/{target}_loss"] = loss_dict[f"{target}_loss"]

            if self.store_predictions:
                self.store_data(target, y_true, y_pred_target, batch, nan_mask)

        if len(losses) == 0:
            print("Warning: A batch was skipped because all targets were NaN.")
            return None
        stacked_loss = torch.stack(losses).mean()
        metrics["loss"] = stacked_loss
        return metrics
