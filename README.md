# Human Face Generation using DCGAN

A Deep Convolutional Generative Adversarial Network (DCGAN) that learns to generate 64×64 human face images from the CelebA dataset. The project includes a modular training pipeline, checkpointing and sample logging, and a Streamlit web app for generating faces interactively.

> **Note:** This project is a learning and prototype implementation. Generated faces from short training runs will be blurry or distorted. Quality improves with more data and epochs.

---

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Environment Setup](#environment-setup)
- [Dataset](#dataset)
- [Configuration](#configuration)
- [Training](#training)
- [Running the App](#running-the-app)
- [Development Workflow](#development-workflow)
- [Troubleshooting](#troubleshooting)
- [License and Acknowledgements](#license-and-acknowledgements)

---

## Features

- DCGAN generator and discriminator following the original architecture guidelines (weight initialization, BatchNorm, LeakyReLU, Tanh output)
- Shared model definition used by both training and inference, so the architecture cannot drift
- YAML-based configuration for all hyperparameters and paths
- Reproducible, seeded training and random subset sampling
- Per-epoch checkpoints, a generator-only file for the app, and sample image grids
- Streamlit app with cached model loading and a clear error if no trained model exists

## Project Structure

```
dcgan-face-generation/
├── configs/
│   └── config.yaml          # hyperparameters, paths, and run settings
├── data/                    # dataset (not tracked by Git)
│   └── celeba/
├── src/
│   ├── __init__.py
│   ├── models.py            # Generator and Discriminator
│   ├── dataset.py           # image dataset and transforms
│   └── train.py             # training entry point
├── checkpoints/             # saved models (not tracked by Git)
├── samples/                 # sample grids per epoch (not tracked by Git)
├── app.py                   # Streamlit inference app
├── home.html                # optional landing page
├── requirements.txt
├── .gitignore
└── README.md
```

## Requirements

- Windows 10/11 (the commands below use Windows paths; macOS and Linux work with the equivalent shell commands)
- [Anaconda](https://www.anaconda.com/download) or Miniconda, with Anaconda Navigator if you prefer a GUI
- Python 3.11 (installed inside the project environment)
- Optional: an NVIDIA GPU with CUDA for faster training. The project runs on CPU.
- Git and [VS Code](https://code.visualstudio.com/) (recommended)

## Environment Setup

The project uses its own conda environment, `dcgan_env`, so its packages do not interfere with other projects.

### 1. Fix the conda solver (only if you see a `libmambapy` / `QueryFormat` error)

If conda prints `Error while loading conda entry point: conda-libmamba-solver`, use the classic solver and remove the broken plugin from base:

```bash
conda config --set solver classic
conda remove -n base --force conda-libmamba-solver -y
```

### 2. Create the environment

Using Anaconda Prompt:

```bash
conda create -n dcgan_env python=3.11 -y
conda activate dcgan_env
```

Or in Anaconda Navigator: **Environments → Create**, name it `dcgan_env`, select Python 3.11, then open its terminal with the play button.

### 3. Install dependencies

Install PyTorch first, then the remaining packages:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

For GPU training, install the CUDA build from https://pytorch.org instead of the CPU command.

Verify the installation:

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
```

### 4. Use the environment in VS Code

1. Open the project folder in VS Code.
2. Press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `dcgan_env`.
   If it is not listed, enter the path manually: `C:\Users\<you>\an3\envs\dcgan_env\python.exe` (the path shown by `conda env list`).

## Dataset

This project uses the **CelebFaces Attributes (CelebA) Dataset**, which contains about 200,000 aligned celebrity face images.

- Source: https://www.kaggle.com/datasets/jessicali9530/celeba-dataset
- Required folder: `img_align_celeba` (the `.jpg` images)

Download the dataset from the Kaggle page and extract it so the layout is:

```
data/celeba/img_align_celeba/img_align_celeba/*.jpg
```

The attribute files (`list_attr_celeba`, `list_bbox_celeba`, and others) are not used by the DCGAN and can be kept or removed.

> **License:** CelebA is provided for non-commercial research use. Check the dataset's terms before any commercial use.

## Configuration

All settings live in `configs/config.yaml`:

```yaml
data_dir: data/celeba/img_align_celeba/img_align_celeba
max_images: 3000       # random subset size; use 100 for a smoke test
image_size: 64
batch_size: 64
nz: 100                # latent vector size
ngf: 64                # generator width
ndf: 64                # discriminator width
epochs: 30
lr: 0.0002
beta1: 0.5
seed: 42
num_workers: 0         # keep 0 on Windows
checkpoint_dir: checkpoints
sample_dir: samples
```

If you change `nz` or `ngf`, update `NZ` and `NGF` in `app.py` to match.

## Training

Run from the project root with the environment activated:

```bash
python -m src.train --config configs/config.yaml
```

Recommended settings by purpose:

| Purpose | `max_images` | `batch_size` | `epochs` |
|---|---|---|---|
| Smoke test | 100 | 16 | 2 |
| Prototype | 3000 | 64 | 30 |
| Longer run | 20000 | 64 | 15+ |

Outputs:

- `samples/epoch_XXX.png`: a grid of 64 generated faces with the same noise each epoch, to track progress
- `checkpoints/checkpoint_epoch_XXX.pt`: full state (generator, discriminator, optimizers) for each epoch
- `checkpoints/generator_latest.pt`: generator weights used by the app, written after the final epoch

To start fresh, delete `checkpoints/` and `samples/` before training.

## Running the App

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser and click **Generate a Face**.

To link from `home.html`, use a plain anchor tag:

```html
<a href="http://localhost:8501" target="_blank">Open the Face Generator</a>
```

Opening `home.html` directly does not start the Streamlit server; keep the terminal running while using the app.

## Development Workflow

Work on a feature branch and open a pull request:

```bash
git checkout -b feature/<short-description>
git add <files>
git commit -m "<clear message>"
git push -u origin feature/<short-description>
```

Then open a pull request on GitHub with `main` as the base branch.

Before opening a PR, run the smoke test (`max_images: 100`, `epochs: 2`) and confirm that training finishes and the app loads.

### .gitignore

Large and generated files are excluded from version control:

```
data/
checkpoints/
samples/
__pycache__/
*.pyc
*.pth
*.pt
```

## Troubleshooting

| Problem | Solution |
|---|---|
| `No trained model found` in the app | Run training first, then check that `checkpoints/generator_latest.pt` exists. |
| `ModuleNotFoundError: src` | Run commands from the project root. |
| `FileNotFoundError` for the dataset | Check that `data_dir` in the config matches the folder layout above. |
| `size mismatch` when loading the model | `nz` / `ngf` in the config differ from `NZ` / `NGF` in `app.py`. |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| Slow training | Lower `max_images` and `epochs`, or install the CUDA build of PyTorch. |

## License and Acknowledgements

- Model architecture based on Radford et al., *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks* (2015).
- Dataset: CelebA, Liu et al. (2015), via Kaggle (jessicali9530). Subject to its non-commercial research terms. ( https://www.kaggle.com/datasets/jessicali9530/celeba-dataset - Link for Dataset )
