import subprocess
import torch
from model_layers import FeedForwardReadout
from loguru import logger
from lightning.pytorch.cli import LightningCLI
from ruamel import yaml

from data_module import SolubilityDataModule
from model_single import SolubilityModel


def print_nvidia_smi() -> None:
    result = subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, text=True)
    print(result.stdout)


def add_missing_targets(model, targets, expand_readout=True) -> None:
    """Append config targets missing in a checkpoint (e.g. a new target head).

    Existing output rows are kept, new rows are appended, so the head order
    always follows model.targets.
    """
    new_targets = [t for t in targets if t not in model.targets]
    if not new_targets:
        return
    logger.info("Adding output heads for targets: {}", new_targets)
    if expand_readout:
        width = model.bins if model.loss in ("crps", "cross_entropy") else 1
        old = model.readout_module.out[-1]
        new = torch.nn.Linear(
            old.in_features, old.out_features + width * len(new_targets)
        )
        with torch.no_grad():
            new.weight[: old.out_features] = old.weight
            new.bias[: old.out_features] = old.bias
        model.readout_module.out[-1] = new
    model.targets = model.targets + new_targets
    model.hparams["targets"] = model.targets


def run() -> None:
    cli = LightningCLI(
        SolubilityModel,
        SolubilityDataModule,
        parser_kwargs={"parser_mode": "omegaconf"},
        auto_configure_optimizers=False,
        save_config_callback=False,
        subclass_mode_model=True,
        run=False,
    )

    runmode = cli.model.runmode
    weighted_loss = cli.model.weighted_loss
    original_scale_loss = cli.model.original_scale_loss
    # dropout_rate = cli.model.mcdropout_rate

    ckpt_path = cli.model.checkpoint_path
    config_targets = list(cli.config.model.init_args.targets)
    if cli.config.model.init_args.loss == "l1" and ckpt_path:
        # this is essentially a hack to have reg finetuning with the crps-pretrained model
        # we basically load the crps checkpoint and replace the crps head with a l1 head
        logger.info("Loading model weights from: {}", ckpt_path)
        if runmode == "test":
            logger.info("Testing regression model finetuned from CRPS checkpoint")
            # FIXME this is a hack to load the finetuned checkpoint for regression
            cli.model = SolubilityModel.load_from_checkpoint(
                ckpt_path,
                weights_only=False,
                store_predictions=True,
                weighted_loss=weighted_loss,
                original_scale_loss=original_scale_loss,
                # mcdropout_rate=dropout_rate,
                loss="l1",
                # here we specify the correct readout module before the finetuned checkpoint is loaded
                # since this checkpoint still contains the configuration for the crps readout module
                # but has parameters for the regression readout module (which are incompatible)
                readout_module=FeedForwardReadout(
                    input_size=128,
                    targets=torch.load(
                        ckpt_path, map_location="cpu", weights_only=False
                    )["hyper_parameters"]["targets"],
                    loss="l1",
                    bins=50,
                    dropout_rate=0.0,
                    layers=5,
                    activation_func="relu",
                    embedding_size=128,
                ),
            )
        else:
            logger.info("Finetuning regression model from CRPS checkpoint")
            cli.model = SolubilityModel.load_from_checkpoint(
                ckpt_path, weights_only=False
            )
            # Readout is replaced below anyway, only extend the target list
            add_missing_targets(cli.model, config_targets, expand_readout=False)
            # here we overwrite/replace the readout module from crps to regression
            # after the pretrained checkpoint is loaded
            cli.model.readout_module = FeedForwardReadout(
                input_size=cli.model.embedding_size,
                targets=cli.model.targets,
                loss="l1",
                bins=cli.model.bins,
                dropout_rate=cli.model.dropout,
                layers=5,
                activation_func="relu",
                embedding_size=128,
            )
            cli.model.loss = "l1"
            cli.model.store_predictions = True
            cli.model.weighted_loss = weighted_loss
            cli.model.original_scale_loss = original_scale_loss
            # cli.model.mcdropout_rate = dropout_rate
    else:
        # Overwrite model if checkpoint is provided. IMPORTANT: This overwrites all configuration in cli.model!!
        if ckpt_path:
            logger.info("Loading model weights from: {}", ckpt_path)
            # crps and cross_entropy share the bins * targets head, so a crps
            # checkpoint can be finetuned as classifier by overriding the loss
            cli.model = SolubilityModel.load_from_checkpoint(
                ckpt_path,
                weights_only=False,
                loss=cli.config.model.init_args.loss,
            )
            cli.model.store_predictions = True
            cli.model.weighted_loss = weighted_loss
            cli.model.original_scale_loss = original_scale_loss
            add_missing_targets(cli.model, config_targets)

    if runmode == "train" or runmode == "finetune":
        cli.trainer.fit(cli.model, cli.datamodule)
    elif runmode == "test":
        cli.trainer.test(cli.model, cli.datamodule)


if __name__ == "__main__":
    print_nvidia_smi()
    run()
