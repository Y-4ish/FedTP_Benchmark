# FedTP Benchmark

Federated traffic forecasting baselines for PeMS road sensors and TaxiBJ, TaxiNYC, and BikeNYC grids. The main prediction results report MAE, RMSE, and WAPE in the original target units.

## Install

Use Bash on Linux or WSL. The reference environment uses Python 3.9, PyTorch 2.4.0, and a CUDA 12.1 PyTorch build. Activate your environment before launching the benchmark.

```bash
conda create -n fedtp python=3.9
conda activate fedtp
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 torch-sparse==0.6.18 --only-binary=:all: -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
python -m pip install -r requirements.txt
```

Use matching PyTorch and PyG wheels when selecting another CUDA build. See the [PyTorch installation matrix](https://docs.pytorch.org/get-started/previous-versions/) and [PyG wheel instructions](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html). The source tree supplies FATE. The benchmark launcher uses the active environment's Python by default. Use `--python` or `PYTHON_BIN` to select a different interpreter.

## Prepare data

From the repository root, retrieve archive contents with `git lfs pull` if the checkout contains Git LFS pointers. Extract each dataset you intend to use into `data/`.

```bash
for dataset in PeMS03 PeMS04 PeMSD7 PeMS08 TaxiBJ TaxiNYC BikeNYC; do
  tar -xzf "data/${dataset}.tar.gz" -C data
done
```

Each archive contains its dataset directory. PeMS loaders expect the `.npz` file and `distance.csv` under that directory. PeMS03 also uses `data/PeMS03/PEMS03.txt` to map sensor IDs to data columns. Grid datasets use `meta.json` and `records.parquet` and should be run with `--features flow`.

PeMS04 and TaxiBJ partition files are generated locally. The unified launcher verifies or generates the selected partition before training. When calling the Python entry directly, prepare the partition once for the dataset, strategy, and client count.

```bash
python preprocess_partitions.py --dataset PeMS04 --strategy auto --num-clients 4
python preprocess_partitions.py --dataset TaxiBJ --strategy auto --num-clients 4
```

PeMS04 partition generation reads `data/PeMS04/distance.csv`. Generated JSON and node CSV files are written beneath `partition/` and can be rebuilt after cloning.

## Run an experiment

```bash
bash run_benchmark.sh --list-models
bash run_benchmark.sh --model FedGRU --datasets PeMS03 --features occ --dry-run
bash run_benchmark.sh --model FedGRU --datasets PeMS03 --features occ
bash run_benchmark.sh --model FedTSE --datasets PeMS03 --features flow --node-clients
```

The launcher uses a batch size of 64, 12 input steps, 3 forecast steps, 1000 rounds at most, 50-round early stopping, one local epoch per round, and Adam with learning rate 0.01. For supported methods, `--node-clients` assigns one logical client per sensor and runs those clients on four FATE workers.

Federated logs are written beneath `logs/benchmark/in12_out3/`. New prediction results use `benchmark_results_wape_acc_eff.csv` and the corresponding summary CSV. `Client_WAPE` averages client WAPEs equally. `Sample_WAPE` pools absolute errors and absolute target magnitudes across clients. Zero targets are included in absolute error, and WAPE is reported as `N/A` when the total absolute target magnitude is zero.


## FedSTN checkpoints

Each run saves its client checkpoints under a separate run directory. The
default parent is `checkpoints/FedSTN/<dataset>/<feature>/seed<seed>`; use
`--fedstn_checkpoint_dir` to choose another parent. The training log prints the
full path when saving each checkpoint.

To warm-start from a specific run, pass `--fedstn_resume` together with
`--fedstn_resume_dir` pointing to the directory containing `client0_best.pt` and
the other client files. New checkpoints are written to a separate run
directory. For existing commands, `--fedstn_resume` with `--fedstn_checkpoint_dir`
alone also accepts a source directory with client files directly inside it.

## Optional learning-rate search

Start with a small validation-only run:

```bash
python run/lr_search.py --model FedGRU,FedTSE --datasets PeMS08 --features flow \
  --candidates 0.001,0.01 --rounds 5 --coarse-only
```

Omit `--coarse-only` for the full search. The default grid is
`1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2`. The runner evaluates the coarse grid,
adds log-spaced candidates around the best coarse result, and confirms the top
three configurations with three matched seeds. Each setting is selected by its
validation client-equal MAE in the original units. Choose `--model all` to
search every model in the benchmark launcher. Add `--node-clients` to search
one logical client per PeMS sensor using four FATE workers. With this flag,
`--model all` selects the methods that support node clients.

Each trial has an isolated directory beneath `logs/lr_search/`, with its
console log and per-round validation scores. The runner saves the candidate
table in `trials.csv` and selection in `selected.json`. Test targets are
reserved for an optional `--final-test` run after selection. Legacy protocol
finalization can reuse the validation split to finish message exchange.
