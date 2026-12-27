# Full-band complex reflection from metallic strip patterns

This repository contains the code, frozen split, reference predictions and numerical checks for a geometry-based surrogate over 2–18 GHz. It predicts two diagonal reflection coefficients at 33 fixed frequencies. Only geometry and derived topology enter inference. Field records supply training targets for the spatial encoders.

[中文使用说明](README_zh.md) · [Data and model protocol](PROTOCOL.md)

## What can be reproduced

| Evaluation | Designs | Joint complex R² | Complex MAE | Circular phase MAE |
|---|---:|---:|---:|---:|
| Historical test, 2–18 GHz | 1,308 | 0.821399 | 0.112285 | 7.9230° |
| 2–11.5 GHz | 1,308 | 0.729954 | 0.119399 | 8.2005° |
| 12–18 GHz | 1,308 | 0.907313 | 0.101341 | 7.4961° |

The test set has been evaluated during prior development. The 95% interval for full-band R² is 0.80324–0.83856 from 10,000 geometry-group bootstrap draws. The v1.0.0 downloads cover the original full-band study. Earlier experiments using different cohorts have separate protocols.

## Sensitivity to the train–test split

We compared the same 47 spectral branches on the original split and one new split of the 8,808 designs. This comparison excluded the field-supervised encoders. Each split contained 6,163 training, 1,337 validation and 1,308 test designs. Rotations and reflections of a pattern stayed together. The two test sets shared 206 designs.

| Split | Joint complex R², 2–18 GHz | R², 2–11.5 GHz | R², 12–18 GHz | Complex MAE | Circular phase MAE |
|---|---:|---:|---:|---:|---:|
| Original | 0.8188 | 0.7264 | 0.9055 | 0.1129 | 7.965° |
| New | 0.8184 | 0.7336 | 0.8979 | 0.1127 | 8.061° |

The full-band R² changed by −0.0004. R² rose by 0.0072 in the lower band and fell by 0.0076 in the upper band. In a separate two-fold check, refitting the low-frequency branches while holding the upstream models and high-frequency predictions fixed changed the released model’s full-band R² from 0.8214 to 0.8193.

See [Split sensitivity experiments](PROTOCOL.md#split-sensitivity-experiments) for the training scope, split seed and paired confidence intervals.

## Setup and downloads

Use Python 3.11 or later. Extract Code.zip or clone this repository, then extract the required release assets **in the folder containing run.py**. Keep the supplied directory names. Training_Database.zip creates data/ and Pretrained_Weights.zip creates weights/. Use the assets from the same release. The two folders are ignored by Git.

| Task | Required release assets |
|---|---|
| Recompute metrics from archived predictions, evaluate field maps, or refit individual components | Training_Database.zip |
| Predict spectra for the example or for new geometries | Pretrained_Weights.zip |
| Verify all assets, replay the full test set or evaluate refitted weights | Both |

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python run.py score
    python run.py field-score

On Linux activate with `source .venv/bin/activate`. Score uses NumPy. For inference and training install the appropriate PyTorch build first, then check dependencies with `python -m pip install -r requirements-training.txt`. Use a CUDA build for training. For plots install requirements-figures.txt. The packaging checks used Python 3.14.3, NumPy 1.26.4 and PyTorch 2.11.0+cu128 on Windows. The original run recorded NumPy 2.5.1 and PyTorch 2.14.1+cu130. Software versions and hardware can affect retraining.

    python run.py verify
    python run.py predict --device cpu
    python run.py replay
    python run.py figures

The example writes runs/predict.npz. Without --device the default is CUDA. The launcher reconstructs the deployment tree in a temporary folder, restoring an identical shared encoder to both expected paths. Replay runs the frozen ensemble on shuffled test designs plus eight validation controls, restores row order and evaluates the test designs only. The figures command generates diagnostic plots from the original pipeline. The manuscript's edited artwork is distributed separately.

## Prediction on new designs

Prepare a NumPy NPZ with a single gene array shaped N × 20 in mm. Each row stores five groups (x1,y1,x2,y2). The two points define a line in the 9 mm window. Coincident points indicate an inactive strip. Use four or five distinct active lines. Do not change the cell or material configuration when interpreting the output. The reference grid has 0.5 mm increments in the stored coordinates.

    python run.py topology --input genes.npz --output geometry.npz
    python run.py predict --input geometry.npz --output spectra.npz

The topology command generates the required N × 11 descriptors. The input to deployment must contain exactly gene and topology in the same row order. Outputs are prediction[N,2,33] (complex, stored x/y channel order) and frequency_GHz[33]. CPU inference may be much slower. For a complete check of the archived topology inputs run `python evaluation/topology_check.py`.

## Refit the response extension

    python run.py train --check --work check11
    python run.py train
    python run.py predict --trained runs/train --work check_model
    python run.py replay --trained runs/train --work check_replay

The training runner creates an isolated workspace, verifies hashes and fits the 12 candidates from the 6,163 training designs. It selects checkpoints and the blend on 678 validation designs and confirms on 659. The results are in runs/train/outputs/fullband_v11. Always use a fresh --work path for a new training run. The --trained option overlays the newly fitted low-band weights on the packaged base model in a separate deployment folder.

## Optional component experiments

    python run.py high --check --work check10
    python run.py high --work high_fit
    python run.py field --check --work field_check
    python run.py field --work field_fit

The high-band code refits the spectral readouts from cached inputs. The field code fits the dynamic and depth arms using the supplied embeddings and processed targets. The field check executes one forward pass on CPU. These jobs are separate component experiments. They do not replace upstream features in a frozen response run. The standard V11 fit reuses the fixed earlier ensembles. The archive does not recreate historical pretraining from the original HFSS projects. Plan for several GB of additional disk space, especially for high-band features. A CUDA GPU with bfloat16 support is required for field training.

For file semantics, split construction, model selection, and phase and field metrics see PROTOCOL.md.
