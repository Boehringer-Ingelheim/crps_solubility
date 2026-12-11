import os
import re
import torch
import numpy as np
from typing import Optional
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.loggers.tensorboard import TensorBoardLogger
from lightning.pytorch.loggers.mlflow import MLFlowLogger
from mlflow.utils.mlflow_tags import MLFLOW_RUN_NAME



class HyperbandResultWriter(Callback):
    def __init__(
        self,
        hyperband_metric: Optional[str] = None,
        hyperband_mode: Optional[str] = "max",
        hyperband_config_folder: Optional[str] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.metric = hyperband_metric
        self.mode = hyperband_mode
        self.best_score = None
        self.config_folder = hyperband_config_folder
        self.validation_scores = []
        self.enabled = True
 
    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        if not self.config_folder:
            self.config_folder = trainer.default_root_dir
        if self.metric is not None and not self.config_folder:
            self._print("WARNING - metric given without config folder; no score will be saved")
 
        if isinstance(pl_module.logger, MLFlowLogger) and pl_module.logger.run_id is not None:
            match = re.search(r"bracket-(\d+)/stage-(\d+)/config-(\d+)", self.config_folder)
 
            if match is not None:
                b, s, c = match.groups()
                pl_module.logger._mlflow_client.set_tag(
                    pl_module.logger.run_id, MLFLOW_RUN_NAME, match.group(0)
                )
                pl_module.logger._mlflow_client.set_tag(
                    pl_module.logger.run_id, "hyperband.bracket", b
                )
                pl_module.logger._mlflow_client.set_tag(
                    pl_module.logger.run_id, "hyperband.stage", s
                )
                pl_module.logger._mlflow_client.set_tag(
                    pl_module.logger.run_id, "hyperband.config", c
                )

                # Log to backtrack which run led to which result
                run = pl_module.logger.run_id
                print("Active run_id: {}".format(run))
        elif isinstance(pl_module.logger, TensorBoardLogger):
            match = re.search(r"bracket-(\d+)/stage-(\d+)/config-(\d+)", self.config_folder)
 
            if match is not None:
                b, s, c = match.groups()
                run_name = f"b{b}_s{s}_c{c}_f{trainer.datamodule.fold_idx}"
                pl_module.logger.experiment.add_text("run_name", run_name)
 
        self.wrap_module_log(pl_module)
 
    def wrap_module_log(self, module):
        original_log = module.log
 
        def _wrapper(k, v, *args, **kwargs):
            # in case of distributed training: module.log should be called with sync_dist=True
            # then here we receive the value already reduced from all processes
            # (nb: this wrapper is only invoked on rank 0)
            if k == self.metric:
                self.validation_scores.append(v.item() if isinstance(v, torch.Tensor) else v)
            return original_log(k, v, *args, **kwargs)
 
        module.log = _wrapper
 
    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.validation_scores.clear()
 
    def on_fit_end(self, trainer: Trainer, module: LightningModule) -> None:
        if self.best_score is None:
            raise RuntimeError("no hyperband score logged")
        folder = self.config_folder or trainer.default_root_dir

        if trainer.datamodule.fold_idx < trainer.datamodule.cv_folds:
            res_file = os.path.join(folder, f"result_{str(trainer.datamodule.fold_idx)}")
        else:
            res_file = os.path.join(folder, f"result_test")
        with open(res_file, "w") as f:
            if str(self.best_score) == "":
                self._print(f"Encountered empty score, setting it to nan.")
                self.best_score = np.nan
            f.write(str(self.best_score))
        self._print(f"saved best score {self.best_score} to {res_file}")
 
    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.metric is None or not self.validation_scores or not self.enabled:
            return
        latest_score = sum(self.validation_scores) / len(self.validation_scores)
        if self.mode == "max":
            # for hyperband library, lower is better
            latest_score = -latest_score
  
        if self.best_score is None or latest_score < self.best_score:
            self.best_score = latest_score
            self._print(f"best hyperband score updated to {self.best_score}")
        else:
            self._print(f"score {latest_score} does not beat best score {self.best_score}")
        
        if hasattr(self, "log"):
            # for tensorboard, higher is better
            self.log("hp_metric", latest_score, rank_zero_only=True)  # type: ignore
            self.log("best_score", self.best_score, rank_zero_only=True)  # type: ignore
 
    def _print(self, msg: str) -> None:
        print(f"[{self.__class__.__name__}] {msg}")



class TensorBoardEpochLogger(Callback):
    # Callback to ensure TensorBoard metrics are logged by epoch (epoch = x-axis)
    def __init__(self, metrics_prefix=None):
        super().__init__()
        self.metrics_prefix = metrics_prefix or []
        if not isinstance(self.metrics_prefix, list):
            self.metrics_prefix = [self.metrics_prefix]
   
    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.logger:
            return
           
        metrics = trainer.callback_metrics
        self._log_metrics(trainer, pl_module, metrics, "train")
   
    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.logger:
            return
           
        metrics = trainer.callback_metrics
        self._log_metrics(trainer, pl_module, metrics, "val")
   
    def on_test_epoch_end(self, trainer, pl_module):
        if not trainer.logger:
            return
           
        metrics = trainer.callback_metrics
        self._log_metrics(trainer, pl_module, metrics, "test")
   
    def _log_metrics(self, trainer, pl_module, metrics, stage):
        # log metrics to TensorBoard with epoch as the x-axis
        for key, value in metrics.items():
            # Check if this is a metric we want to log
            should_log = False
            if f"{stage}/" in key:
                should_log = True
            else:
                for prefix in self.metrics_prefix:
                    if key.startswith(prefix):
                        should_log = True
                        break
           
            if should_log:
                # Log directly to TensorBoard with epoch as step
                if hasattr(trainer.logger, "experiment"):
                    # Extract the value if it's a tensor
                    if hasattr(value, "detach"):
                        value = value.detach().cpu().item()
                   
                    # Log to TensorBoard
                    trainer.logger.experiment.add_scalar(
                        f"{key}_by_epoch",
                        value,
                        global_step=pl_module.current_epoch
                    )
 