# Domain-adaptive masked autoencoder pre-training for microscopic rice variety classification

This repository contains the experiment notebook, the grain-level data split and the results of a study on the PRBD dataset of microscopic rice grain images (ten Bangladeshi varieties). The study asks whether continued masked autoencoder (MAE) pre-training on unlabelled PRBD images improves on ImageNet initialisation when only a few labels are available. It also measures how much published PRBD evaluation protocols inflate accuracy.

A manuscript describing this work is in preparation.

## Main findings

All results are on a held-out test split of 399 grains that was never used for any decision. Values are mean ± standard deviation over three seeds.

- **Published protocols inflate accuracy.** Placing augmented copies of test grains in the training data raised accuracy by 1.2 to 4.1 percentage points. A supervised ViT-B/16 reached 99.16 ± 0.38% under the protocol of Tabassum and Nunavath (2026) and 98.29 ± 0.71% under the augmented-pool split of the dataset article, against 95.07 ± 0.52% on the clean grain-level split. Of the clean test grains, 76.2% are closer to an image in the supplied augmented pool than to any training original.
- **In-domain pre-training gives better frozen features.** PRBD-MAE had the highest linear-probe accuracy at every label fraction, and the difference was significant against all four baselines (paired Wilcoxon signed-rank tests, Holm-corrected, p ≤ 0.018). Linear-probe accuracy at 10% labels rose steadily with pre-training length, from 86.72% (0 epochs) to 89.72% (300 epochs).
- **Under full fine-tuning the advantage disappears.** No fine-tuning comparison was significant after correction, and ImageNet ConvNeXt-T was the most accurate model with all labels.

Test accuracy (%) at three label fractions (1% is 10 labelled images; 100% is 1,201):

| Protocol | Model | 1% | 10% | 100% |
|---|---|---|---|---|
| Linear probe | **PRBD-MAE** | **56.98 ± 1.59** | **89.72 ± 1.00** | **96.24** |
| | ImageNet-MAE | 53.72 ± 5.80 | 86.72 ± 0.43 | 95.74 |
| | Supervised ViT-B/16 | 44.36 ± 9.70 | 80.28 ± 2.66 | 92.48 |
| | ResNet-50 | 35.09 ± 2.79 | 77.28 ± 1.51 | 91.73 |
| | ConvNeXt-T | 52.80 ± 11.04 | 85.80 ± 2.99 | 95.24 |
| Full fine-tuning | PRBD-MAE | **65.33 ± 5.16** | 90.56 ± 0.77 | 95.66 ± 0.77 |
| | ImageNet-MAE | 59.31 ± 11.87 | 89.06 ± 0.29 | 95.91 ± 1.47 |
| | Supervised ViT-B/16 | 59.23 ± 6.61 | 89.22 ± 0.66 | 95.82 ± 0.72 |
| | ResNet-50 | 61.74 ± 7.13 | 90.89 ± 0.63 | 96.16 ± 0.88 |
| | ConvNeXt-T | 63.83 ± 3.90 | **92.31 ± 1.43** | **98.33 ± 0.38** |

With all labels the linear probe is deterministic, so it has no spread across seeds. The full results for all six label fractions, the $k$-NN protocol, macro-F1, calibration and the statistical tests are in [`results/tables`](results/tables).

## Workflow

![Workflow of the study](docs/workflow.png)

## Model architecture

![Continued MAE pre-training and downstream evaluation](docs/architecture.png)

## Repository contents

```
.
├── ssl_rice_mae_final.ipynb          Final experiment notebook (Kaggle run with outputs)
├── results/
│   ├── splits/prbd_grain_split_seed42.csv   Grain-level train/val/test split of the 2,000 originals
│   ├── tables/                       All result tables (CSV)
│   └── figures/                      Main figures produced by the notebook
├── docs/                             Workflow and architecture diagrams
├── legacy/ssl_rice_mae_original_v4.ipynb    First version of the notebook (superseded, see below)
├── requirements.txt
└── LICENSE
```

## Experimental protocol

1. **Data.** Only the 2,000 original images are used for the supervised splits. The 8,000 supplied augmented images are rotations, shears and flips of the same grains, so they are excluded from all clean splits and used only to reproduce the published protocols.
2. **Duplicate audit and grain grouping.** Byte-level (MD5) and pixel-level checks found no duplicates. Repeated photographs of one kernel were then searched for with an orientation-invariant ResNet-50 similarity (16 orientations) and complete-linkage clustering at a threshold of 0.975. Two pairs were linked, giving 1,998 grain groups.
3. **Split.** A stratified group split assigns the groups to training (1,201 images), validation (400) and test (399) sets. The split is fixed for all experiments and is provided in [`results/splits`](results/splits).
4. **Continued pre-training.** The ImageNet-1k MAE ViT-B/16 (`facebook/vit-mae-base`) is further pre-trained on the unlabelled training images only, with 75% masking for 300 epochs.
5. **Compared encoders.** PRBD-MAE, ImageNet-MAE (the same model without the PRBD step), a supervised ViT-B/16 (`google/vit-base-patch16-224`), ResNet-50 and ConvNeXt-T.
6. **Evaluation.** Each encoder is evaluated with a linear probe, a weighted $k$-NN classifier ($k = 20$) and full fine-tuning. This is done on nested labelled subsets of 1, 5, 10, 25, 50 and 100% of the training split, with three seeds. Learning rates and checkpoints are chosen on the validation split.
7. **Statistics.** Paired Wilcoxon signed-rank tests over (label fraction, seed) pairs and image-level McNemar tests, both Holm-corrected.
8. **Ablations.** Pre-training length (0, 50, 100, 200 and 300 epochs) and mask ratio (0.50, 0.75 and 0.90), at 10% labels.

## Running the notebook

### On Kaggle (as used for the reported results)

1. Create a notebook from `ssl_rice_mae_final.ipynb`.
2. Add the PRBD dataset as an input. The notebook searches `/kaggle/input` for a folder named `Original_Images`.
3. Select the **GPU T4 x2** accelerator and enable Internet access (the pre-trained weights are downloaded from the Hugging Face Hub and torchvision).
4. Run all cells.

The full experiment takes about 6 to 8 GPU hours and may need more than one 12-hour session. The notebook is resumable. Every completed run is stored in a results registry and skipped when the notebook is re-run, and a time guard stops new work before the session limit. To continue in a new session, add the output of the previous version as an input. The notebook finds it and copies it back.

When the run finishes, all outputs (tables, figures, splits, logs and per-run results) are packaged in `prbd_mae_results.zip`.

### Quick dry run

Set the environment variable `PRBD_DEBUG=1`, or set `DEBUG = True` in the configuration cell. Debug mode uses tiny randomly initialised models and, if PRBD is not available, a synthetic stand-in dataset. It runs in a few minutes on a CPU. **Its results are meaningless and only check that the code runs.**

### Locally

Install the requirements (`pip install -r requirements.txt`) and place the PRBD folder, which contains `Original_Images` and `Augmented_images`, under `./data`. Outputs are written to `./outputs`. The reported results were obtained with PyTorch 2.11.0 (CUDA 12.8), torchvision 0.26 and Transformers 5.16.1 on two NVIDIA T4 GPUs.

## Using the released split

[`results/splits/prbd_grain_split_seed42.csv`](results/splits/prbd_grain_split_seed42.csv) lists every original image with its path relative to the PRBD root, variety, label index, grain group and split (`train`, `val` or `test`). To compare a new method with these results, train only on the `train` images (and transforms of them), select settings on `val`, and report accuracy on `test`. Do not use the supplied augmented images, because they include transformed copies of validation and test grains.

## Legacy notebook

[`legacy/ssl_rice_mae_original_v4.ipynb`](legacy/ssl_rice_mae_original_v4.ipynb) is the first version of this experiment and is kept for reference only. Its results are not valid, for two reasons:

- **Masking bug.** The Hugging Face `ViTMAEModel` masks patches in every forward pass, including in evaluation mode. The classifier therefore saw only about 25% of each image. The final notebook sets the mask ratio to zero with a fixed patch order for all downstream use.
- **Leakage.** It pre-trained on all original images and then fine-tuned and evaluated on a random image-level split of the augmented images. The evaluation images were therefore transforms of grains seen during pre-training, and other transforms of the same grains were in the training set. There was no separate test split.

## Dataset

The PRBD dataset is not included in this repository. Cite the dataset and its article if you use it:

- Tahsin, M. et al. (2025). Grain by grain: A microscopic image dataset of rice varieties from Bangladeshi rice markets. *Data in Brief*, 63, 112058. https://doi.org/10.1016/j.dib.2025.112058
- Tahsin, M., Mahazabin, K. I., Nuha, M. B. R., Efad, A. R., Momo, M. R. and Niloy, N. T. (2025). PRBD: Microscopic Image of Different Processed Rice Varieties of Bangladesh. Mendeley Data, V1. https://doi.org/10.17632/sfp9s96prh.1

The leakage study reproduces the protocol of:

- Tabassum, I. and Nunavath, V. (2026). Transformer-based multi-class classification of Bangladeshi rice varieties using image data. *Applied Sciences*, 16(3), 1279. https://doi.org/10.3390/app16031279

## Licence

The code is released under the MIT Licence (see [`LICENSE`](LICENSE)). The PRBD images remain under the licence of their original authors.

## Contact

Pretom Chandra Roy, American International University-Bangladesh (AIUB). GitHub: [@PretomChandraRoy](https://github.com/PretomChandraRoy)
