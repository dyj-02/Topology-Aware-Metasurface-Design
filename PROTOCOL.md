# Data and measurement protocol

## Cohort

The ledger in data/cohort.csv has one row per candidate physical design. The columns sample_id and uid link a row to the frozen data. row0 is the zero-based row of the retained design. A blank row0 indicates exclusion. d4_group is the physical line-set identity after square rotations and reflections. No input uses these identifiers.

| Step | Excluded | Retained |
|---|---:|---:|
| Four or five distinct active strip lines with a stored response | — | 15,226 |
| Missing paired y phase record | 2 | 15,224 |
| No numerical response first recorded in 2026 | 1,645 | 13,579 |
| Inconsistent 2026 response versions | 3,196 | 10,383 |
| Native 161-point grid outside the frozen protocol | 1,575 | 8,808 |

Copies of the same numerical content inherit its first recorded complete export. A design with multiple 2026 response versions was retained only if the largest pairwise mean absolute complex discrepancy was at most 0.01. The 161-point exclusion is a cohort decision, not evidence of inaccurate simulation. The 3,133 native 33-point responses were preserved. For the 5,675 native 81-point responses the real and imaginary parts were linearly interpolated separately, without extrapolation, to 2–18 GHz in 0.5 GHz steps.

D4 groups were originally stratified by active strip count, field association and native grid, with seed 20261208. The original allocation was retained after exclusions. The final training, validation and historical test sets contain 6,163, 1,337 and 1,308 designs in 6,152, 1,336 and 1,306 disjoint groups. Within validation, even parity of the integer represented by the first eight hexadecimal digits of the group ID selects 678 designs, the other 659 serve for confirmation. No response error or smoothness criterion was applied to the test set. Nine designs had at least one stored 33-point magnitude above 1.01 (5 train, 1 validation, 3 test). All are retained. The two diagonal coefficients alone do not establish total power balance.

## Data files

- data/canonical_all.npz stores gene, sample_id, units (UID), split (0/1/2), split_group, physical_sha256, native_frequency_count, freqs (GHz), a_x and a_y (dB), p_x and p_y (degrees), and provenance fields. has_exact_gene_field is a metadata flag. Field availability does not imply eligibility for field training.
- data/topology_all.npz and evaluation/topology_keys.json define geometric descriptors and their order. Only geometric quantities reach inference. The target grid is fixed, with two diagonal channels x then y. No off-diagonal or transmission prediction is provided.
- data/test.npz and rebuilt.npz contain ordered deployed predictions for the full and reference ensembles. data/validation.npz contains the predictions, split flags, groups and targets for validation. data/lock.json records the response model selection and weights. data/replay.json and assets.json bind the files to SHA-256 hashes. The raw audit and retraining JSON files summarize checks on the original project.
- data/development/ stores the shared development rows and frozen validation predictions. The three low-band geometric caches have shape (7500,3,20,16) and retain the original training/outputs/fullband_v11/inputs.json checksums. For the high band the original localfit.token transform is applied before distribution to local, fine and deep. All seven arrays are stored as complex64 with shape (7500,3,13,12). The spatial array retains columns 2816:5888 of the frozen embeddings in the original float16 format (8,7500,3072). high/outputs/spectral_v10/assets.json lists the high-band inputs. No samples are removed by this storage change.
- Field_training.npz contains the 1,103 aligned training designs, including the geometry embeddings in eight orientations, four normalized map targets, scalar targets and the multitask targets for the 905 active entries of the height mask. Field_evaluation.npz contains 273 held-out field records, with frozen row indices, UID, centered log maps, prediction, frequency-dependent training scale and mean map. These are derived tensors. Raw field exports and HFSS projects are not distributed.

## Training and model choice

The released full-band predictor concatenates a 20-point low/mid-frequency extension and the 13-point frozen high-frequency ensemble. The extension trains on all 6,163 training rows. It uses directional projections from the 32, 48 and 64 grids with complex ridge calibration and neural residuals. Four scale configurations combine with three readouts (global, interleaved and attention). AdamW uses seed 73, batch size 256, weight decay 0.02, peak learning rate 0.0017, gradient clipping at 1 and 48 epochs. Checkpoints are compared every third epoch. Fusion regularization and frequency smoothing are selected by grouped fivefold validation on the 678-design subset. The selected combination uses the low-frequency reference and six new branches. Weights at each frequency sum to one. The selected branch set is checked on 659 other validation designs before replay.

The inherited high-frequency ensemble includes earlier branches trained on all designs, on 2,936 quality-pass training designs, or with relative training weights 1 and 0.5. The pass rule required a complete same-source modal record, native modal power gain at most 1.01, reciprocity residual at most 0.001, and alternating-frequency rational interpolation error at most 0.02 per diagonal channel. legacy_branch documents this training-only distinction. These policies do not filter evaluation data.

Spatial encoders were trained from frozen geometry embeddings with seeds 73, 311 and 903 for 48 epochs per arm. The two arms differ by auxiliary multi-plane supervision. The code uses frozen encoder features upstream of field prediction. The comparison between the full and reference spectra estimates the effect of the low-band extension with the rest fixed. It does not isolate the effect of field supervision.

## Metrics

Convert the stored coefficients using S = 10^(a/20) exp(i π φ /180). The predictor projects each final complex output onto the closed unit disk. True coefficients are unchanged.

- Joint complex R² = 1 − Σ|P−S|² / Σ|S−mean(S)|². The mean is over all test designs, channels and frequencies of the reported band. Per-channel R² uses the channel mean. The optional frequency-and-channel-centered calculation instead uses the mean across designs at each frequency and channel.
- Complex MAE = mean(|P−S|). Magnitude MAE = mean(||P|−|S||) in linear units. Circular phase error = |((arg(P)−arg(S)+180°) mod 360°)−180°|. All 86,328 coefficients enter. No magnitude weighting or phase mask is used.
- Intervals use 10,000 paired bootstrap resamples of 1,306 D4 groups with seed 3471. All observations within a sampled group move together. The mean is recomputed in each draw. Percentile endpoints quantify sampling variability conditional on the fitted models.
- Field-map skill at each frequency is 1 − Σ(L−P)² / Σ(L−M)². L is the spatially centered logarithm of relative tangential intensity with 0.001 added before the logarithm. M is its training mean map. Summation runs over all 273 evaluated designs and 16 × 16 positions. Frequency-dependent skill removes the per-pixel average across the 33 points from each map collection first. The pooled map score uses training scales by frequency. These are map scores and convey no absolute field calibration.

## Split sensitivity experiments

### One new split of 8,808 designs

We shuffled the original split assignments among D₄ groups within strata defined by group size, active strip count, field-record availability, native frequency grid and the parity used to subdivide validation groups. We used NumPy’s default random generator with seed 20261227. Each split had 6,163 training designs, 678 validation designs for selection, 659 for confirmation and 1,308 for testing. The new test set contained 925 former training designs, 177 former validation designs and 206 original test designs.

We used 12 standalone low-frequency branches and 35 high-frequency branches without spatial inputs. This kept the field-supervised encoders and their dependent models out of both runs. For the original split we reused branch checkpoints and recomputed the blend and predictions. For the new split we refitted all 47 branches. Both runs used training seed 73 and the same validation and grouped five-fold blending procedures. All test designs contributed both channels at all 33 frequencies. We computed full-band R² over all 33 points and used each band’s own complex mean for its band-specific R².

Full-band joint complex R² changed from 0.8188 to 0.8184. This comparison includes a change in test composition. On the 206 designs tested in both runs, R² changed from 0.8391 to 0.8420. The paired change was +0.00296 (95% CI −0.00146 to +0.00778).

### Two-fold check with fixed upstream models

We held the validation set, upstream models and high-frequency predictions fixed. We divided the original test set into two folds of 654 designs each, keeping D₄ groups intact. In each run, one fold replaced 654 low-frequency training designs, keeping the training count at 6,163. We refitted the 12 low-frequency candidates, selected the blend on validation data and predicted the other fold. Pooling the two held-out folds gave full-band R² of 0.8193 versus 0.8214 for the released model. The paired change was −0.00213 (95% CI −0.00433 to +0.00002).

Both paired intervals use 10,000 bootstrap draws of the shared evaluation groups with seed 3471. We recomputed the complex mean in each draw and calculated differences before rounding. The intervals describe sampling variation for the fitted predictors. Estimating variability across random splits of the entire training pipeline would require additional independent fits.

The v1.0.0 download contains the original evaluation. These supplementary experiments are documented here as summary results.
