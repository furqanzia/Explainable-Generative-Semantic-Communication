# An Explainable Knowledge Alignment Framework for Generalizable Generative Semantic Communication

## Simulation code

Simulation code implementing the methodology and experimental configuration of **An Explainable Knowledge Alignment Framework for Generalizable Generative Semantic Communication** by Muhammad Furqan Zia, Messaoud Ahmed Ouameur, Miloud Bagaa, Adlen Ksentini, and Daniel Massicotte.

The repository implements the proposed transmitter, wireless channel, receiver, explainable semantic knowledge base, semantic-cost-aware index coding, conditional variational autoencoder (CVAE), reliability-aware recovery, and class-incremental knowledge expansion. The default experimental configuration follows Table II of the manuscript. The training and evaluation scripts produce results directly from trained models; no manuscript result values are embedded in the evaluation or plotting scripts.

## Repository structure

```text
configs/paper.yaml       Manuscript settings
configs/test.yaml        Small CPU integration-test settings
semcom/data.py           CUB data loading, disjoint partitions and support sets
semcom/channels.py       Complex AWGN, Rayleigh, Rician and imperfect CSI
semcom/models.py         Semantic encoder, concepts, KB, index codec and CVAE
semcom/training.py       Algorithm 1 and independent evaluator training
semcom/baselines.py      Local rate-matched reference implementations
semcom/evaluation.py     Metrics, SNR/budget sweeps, adaptation and CSI tests
semcom/report.py         CSV aggregation, figures and tables
semcom/cli.py            Experiment entry point
scripts/run_paper.py    End-to-end run
scripts/test_pipeline.py CPU integration test
tests/test_core.py      Unit and shape tests
docs/implementation.md Equation mapping and implementation choices
```

## 1. Installation

Python 3.10 or 3.11 is recommended. The paper specifies PyTorch 2.4 and RTX 4090. For a CUDA 12.1 installation:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

For CPU testing, replace `cu121` with `cpu` in the PyTorch index URL. LPIPS requires pretrained AlexNet weights; the first run may download weights. The dataset and weights are not distributed in this repository.

## 2. Dataset

Obtain CUB-200-2011 from its official site: https://www.vision.caltech.edu/datasets/cub_200_2011/ . Extract it locally, for example:

```text
data/CUB_200_2011/
  images/
  images.txt
  image_class_labels.txt
  train_test_split.txt
  attributes/image_attribute_labels.txt
```

The loader uses 312 image-level binary attributes and the official train/test image split. The class partition is fixed at 150 source classes and 50 unseen classes. Ten percent of source training images are held out for validation. One-shot supports are nested within five-shot supports, and all support images are disjoint from test images. The exact class IDs and split-generation procedure were not specified in the manuscript; this implementation uses the ordered class IDs 1–150 / 151–200 and records the resulting image IDs in `split.json`.

## 3. Run experiments

Run all five seeds, the proposed method, ablations, and local reference methods:

```bash
python scripts/run_paper.py --config configs/paper.yaml --data data/CUB_200_2011 --device cuda --out runs/paper
```

Run the proposed architecture only, using all five paper seeds:

```bash
python scripts/run_paper.py --config configs/paper.yaml --data data/CUB_200_2011 --device cuda --methods proposed --out runs/proposed
```

Run one seed while checking the full-size training configuration:

```bash
python scripts/run_paper.py --config configs/paper.yaml --data data/CUB_200_2011 --device cuda --seeds 7 --methods proposed --out runs/seed7
```

Re-evaluate saved checkpoints (same config, dataset and method/seed selection as the original run):

```bash
python scripts/run_paper.py --config configs/paper.yaml --data data/CUB_200_2011 --device cuda --methods proposed --out runs/proposed --evaluate-only
```

The full experiment is computationally intensive. Do not interpret the small CPU test as an empirical result. A fresh output directory is required for each training run to prevent mixing logs. The optional `--skip-lpips` flag leaves LPIPS unavailable rather than substituting another metric. Do not use this flag when reporting Table IV.

## 4. Paper configuration

| Setting | Value |
|---|---|
| Image size | 128 × 128 × 3 |
| Semantic / explanation dimensions | 312 / 312 |
| Source / unseen classes | 150 / 50 |
| Active / total identifiers | 150 / 256 |
| Latent dimension | 480 real components |
| Index uses | 16 complex channel uses |
| Latent uses | 0, 48, 112, 240 |
| Total channel-use ratios | 1/3072, 1/768, 1/384, 1/192 |
| Channels | AWGN, Rayleigh, Rician (K = 5 dB) |
| Train SNR | Uniform [−5, 20] dB |
| Test SNR | −5, 0, 5, 10, 15, 20 dB |
| CSI error variance | 0, 0.01, 0.05, 0.1 |
| Thresholds | τ=0.1, τopen=0.65, τv=0.80, τz=0.75 |
| Optimization | AdamW, LR=1e−4, decay=1e−4 |
| Batch size / epochs / patience | 64 / 200 / 15 |
| Seeds | 7, 19, 31, 43, 55 |

All loss weights and adaptation coefficients are defined in `configs/paper.yaml`.

## 5. Output files

Each experiment writes the configuration, dataset partition, per-stage learning logs, validation-selected model checkpoints, seed-level metrics, aggregate mean and standard deviation, ROC coordinates, recovered-image samples, and plots. The main files are:

- `manifest.json`, `split.json`: configuration and split records.
- `seed_*/<method>/training.csv`, `model.pt`: logs and trained weights.
- `results.csv`, `summary.csv`: measured metrics and across-seed aggregates.
- `roc.csv`, `figures/`: open-set ROC data and figures corresponding to Figs. 2–6.
- `table3.csv`, `table4.csv`: ablation and visual-quality tables.

Receiver fallback and transmitter rejection are counted as classification failures. Image quality and semantic/explanation similarities are conditional on recovery; coverage is reported separately. Index distortion is reported as three explicitly labeled quantities (hard active-entry mean, error-only mean, and posterior-weighted mean), because the manuscript does not specify the exact averaging convention for Fig. 4.

## 6. Validation and scope

```bash
python -m pytest -q
python scripts/test_pipeline.py
```

The paper configuration preserves the reported hyperparameters. Architecture sizes, exact split IDs, pretraining schedules, and other unreported choices are specified in `docs/implementation.md`. Historical experiment provenance and numerical reproduction have not been established: the original checkpoints, source code and raw logs are unavailable here. CPU unit and integration tests validate execution; full CUB-200-2011 GPU training, LPIPS execution, and five-seed numerical verification remain outstanding.

The four external reference models are local implementations of comparable model families, not verified reproductions of the external papers' official architectures. They are deliberately labeled `*_reference` in outputs. To make a publication-level claim about comparisons with DeepJSCC, CVAE-based generative JSCC, LDM-SemCom and SKB-GenSC, replace or validate these with the corresponding published implementations and rerun with matched resources. See `docs/implementation.md` for assumptions and metric definitions.

## Citation

When using the framework, cite the manuscript under its full title and author list. Add the final publication venue, DOI, and year when available.
