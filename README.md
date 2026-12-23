# Hold PGR and pull-off force prediction

This source-only pipeline predicts PDMS surface motion through the end of Hold and four-tip pull-off force at specified retraction speeds. Supply your own Abaqus data and force labels. No weights or simulation files are included.

- [Preprocessing](main/preprocess.py) converts Abaqus surfaces into graphs and prepares force tables.
- [Training](main/train.py) runs Base (50 epochs), PRG (25) and joint refinement L (100), or fits the force model.
- [Evaluation](main/evaluate.py) runs held-out fold prediction, FE-only leave-one-parent-out validation and single-design inference.
- [PGR](main/core/pgr.py) and [GPR](main/core/gpr.py) contain the model implementations. The [parent splits](main/core/config/folds_rf3_v2.json) define folds A, B and C and the fixed exclusions.

## Environment

Use Python 3.10. The following commands target CUDA 12.1. For CPU, replace both occurrences of `cu121` with `cpu` and use `--device cpu`. Load only trusted local checkpoints, graph files and joblib models.

```sh
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt --find-links https://data.pyg.org/whl/torch-2.1.0+cu121.html
```

## Data

Run commands from the repository root. Prepared datasets can skip preprocessing. The default paths are

```text
data_files/PNAS_dataset_v2/dataset_manifest.json
data_files/PNAS_dataset_v2/cases/<parent>/{raw_manifest.json,raw_surface.npz,graphs_coarse.pt}
data_files/gpr/v2/{pnas_gpr_data.csv,pnas_parent_features.csv}
```

For raw inputs, use Abaqus Python for `extract` and optional `extend`. Each extraction JSON supplies `case_id`, `input`, `odb`, `instance`, `output` (the case directory), `tip_base_z_mm`, `tip_height_um`, `preload_total_mN`, `preload_ramp_numerical_s`, `symmetry_factor` (4) and `scale_factor_s`. The extractor expects the project's three-step deck and matching solver status file. Restart extensions also require `extension_input` and `extension_odb`.

```sh
abaqus python main/preprocess.py extract --config case.json
python main/preprocess.py graphs --dataset data_files/PNAS_dataset_v2 --parents H10p6_P0p2_s10
```

Repeat for every parent in the split. Then validate the complete trajectories and build both tables.

```sh
python main/preprocess.py manifest --dataset data_files/PNAS_dataset_v2
python main/preprocess.py tables --dataset data_files/PNAS_dataset_v2 --labels labels.csv --output data_files/gpr/v2
```

The label CSV needs one row per parent and speed with these columns

```text
sample_id,split_group,tip_height_um,preload_total_mN,physical_retract_speed_um_s,target_pull_off_four_tip_mN
```

Use the case directory name as `split_group`. Blank force targets are excluded from fitting. To extend an approved dataset, pass `--parent-features path/to/pnas_parent_features.csv` to preserve existing parent features. Otherwise the builder computes features from final FE coordinates and slipping or sticking CSTATUS labels. Use a fresh output directory.

## Train and evaluate

```sh
python main/train.py --data data_files/PNAS_dataset_v2 --output runs/pgr --folds A --device cuda:0 --seed 11
python main/evaluate.py --run runs/pgr --fold A --device cuda:0
python main/evaluate.py gpr --output runs/fe_lopo.json
python main/train.py gpr --output runs/force.joblib
```

Omit `--folds A` to train all folds sequentially. Use a separate output directory per seed. A short `--smoke` run checks training only. Repeating a training command reuses completed stages and resumes interrupted L training from `last.pt`. The fold's `best.pt` contains the final L epoch. Evaluation writes `region_heads.json`, `positions.npz` and `protocol.json` under `runs/pgr/A_force`. Use a new `--output` for each report.

Fold evaluation fits the contact classifiers, force split, isotonic area curve and two GPs on training parents only. The standalone GPR export uses all labeled parents outside the fixed test set. Use fold evaluation for held-out scores.

## Predict

```sh
python main/evaluate.py force --model runs/force.joblib --run runs/pgr --fold A --graph data_files/PNAS_dataset_v2/cases/H10p6_P0p2_s10/graphs_coarse.pt --speed 200 500 750
```

The rollout starts at the initial graph and stops at Hold. FE supervision retains the final pre-activation surface after Settle. For precomputed PGR features replace `--run`, `--fold` and `--graph` with `--height` (µm), `--preload` (total mN), `--down` (mean middle displacement in µm, positive down) and `--collapse` (fractional tip relief loss).

The G0 model (`tip_collapse`) selects the GP using preload divided by nominal tip height. It estimates area from that ratio by isotonic regression. The regional contact classifiers report area accuracy separately. Force predictions are in µN and speeds in µm/s.
