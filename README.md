Training code for the paper "Beyond Point Estimates: Distributional Regression with Physics-Based Pretraining for Solubility Prediction".

The model is a GNN (solute + solvent encoder) that predicts a histogram over log solubility and is trained with a CRPS loss. Regression (L1) and classification (cross entropy) variants are included as baselines.

## Layout

```
src/
  trainer.py              entry point (Lightning CLI)
  model_single.py         model + CRPS / L1 / cross entropy losses
  model_layers.py         GNN encoder, pooling and readout modules
  data_module.py          Lightning data module
  dataset_single.py       featurization and graph caching
  dataset_transformer.py  random / smiles / scaffold / cluster splits and binning
  callbacks.py            logging callbacks
  bins.yaml               precomputed bin edges
configs/
  crps_pretrain.yaml      pretraining on COSMO-RS data
  crps.yaml               CRPS model
  reg.yaml                regression baseline
  classi.yaml             classification baseline
hyperband/                hyperparameter search
data/
  solubility_public.csv   public solubility data used in the paper
```

## Setup

We used [uv](https://docs.astral.sh/uv/) with Python 3.11:

```
uv sync
source .venv/bin/activate
```

## Training

Run everything from the repo root. The configs point to `data/solubility_public.csv`, which contains the public data from BigSolDB 2.0, OCHEM, AqSolDB, SolProp, ESOL and BNNLabs. Graphs and splits are cached in `data/` on the first run.

Pretraining:

```
python src/trainer.py --config configs/crps_pretrain.yaml
```

Training from scratch:

```
python src/trainer.py --config configs/crps.yaml --data.fold_idx 5
```

Finetuning from the COSMO-RS pretraining checkpoint (50 completed epochs):

The checkpoint is stored with Git LFS. With Git LFS installed, run `git lfs pull` from the repository root to download it before finetuning.

```
python src/trainer.py --config configs/crps.yaml --data.fold_idx 5 \
    --model.runmode finetune --model.checkpoint_path ckpt/pretrain.ckpt
```

Testing:

```
python src/trainer.py --config configs/crps.yaml --data.fold_idx 5 \
    --model.runmode test --model.checkpoint_path <path/to/model.ckpt>
```

For the baselines swap `crps.yaml` for `reg.yaml` or `classi.yaml`. The regression model can also be finetuned from the CRPS pretraining checkpoint, the readout head is replaced automatically.

Some useful options:

- `--data.split_method` one of `random`, `smiles`, `scaffold`, `cluster`
- `--data.seed` / `--seed_everything` (we used 42, 192 and 2025)
- `--data.fold_idx` 0-4 runs one cross validation fold, 5 trains on the full training set and uses the test set for validation
- `--data.recreate_data True` rebuilds the cached splits

Logs, checkpoints and test predictions are written to `logs/lightning_logs/<version>/`, use `--trainer.logger.version <name>` to name a run.

## Hyperparameter search

The search uses hyband (hyperband + snakemake). The search space is defined in `hyperband/templates/config`.

```
bash hyperband/generate.sh
bash hyperband/run.sh
```

`hyperband/templates/run.sh` runs the 5 CV folds for each sampled config locally. If you are on a cluster you probably want to wrap the `python` calls with your scheduler.

## License

MIT, see [LICENSE](LICENSE).
