# CSCM

## Beyond Hard Token Selection: Continuous Semantic Contribution Modeling for Generalized Zero-Shot Learning

CSCM (**Continuous Semantic Contribution Modeling**) is a visual–semantic learning framework for generalized zero-shot learning (GZSL). It estimates how much semantic refinement each image region needs and uses that estimate to control semantic injection. The paper evaluates CSCM on CUB-200-2011, Animals with Attributes 2 (AWA2), and the SUN Attribute Database.

## Method

CSCM uses an ImageNet-pretrained ViT-B/16 backbone. Images are resized to 224 × 224, and neighboring 2 × 2 groups of patches are aggregated into a 7 × 7 grid of regions.

[![CSCM framework overview showing patch supervision, semantic contextualization, and classification](assets/network.png)](assets/network.pdf)

[View the framework figure as a PDF](assets/network.pdf).

- **Continuous Patch Supervision (CPS)** uses attention rollout during training to derive continuous targets from regional contributions. A lightweight PatchCls predictor learns the contextualization requirement of each region.
- **Residual Semantic Contextualization (RSC)** maps the predicted requirements to continuous gates. Each gate controls how much semantic information is added to a regional feature through a residual update.
- **Attribute prediction and classification** compare the contextualized image representation with class attribute prototypes to recognize seen and unseen categories.

## Results

The table reports the paper's main results in percent. T1 is the per-class Top-1 accuracy over unseen classes in conventional zero-shot learning (CZSL). In GZSL, U and S denote unseen- and seen-class accuracy, and H is their harmonic mean.

| Dataset | CZSL T1 ↑ | GZSL U ↑ | GZSL S ↑ | GZSL H ↑ |
| :--- | :---: | :---: | :---: | :---: |
| CUB | 80.01 | 73.27 | 79.93 | **76.46** |
| AWA2 | 69.07 | 66.89 | 88.12 | **76.05** |
| SUN | 70.76 | 55.97 | 46.51 | **50.81** |

## Installation

The experiment server used **Python 3.9.23**, **PyTorch 1.10.0**, **torchvision 0.11.0**, and a **CUDA 11.3** PyTorch build on one **NVIDIA Tesla V100-SXM2 (32 GB)** with driver 550.144.03. The observed Python package versions are recorded in [requirements.txt](requirements.txt). [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/#v1100)

Run the following commands from the repository root in a Linux shell with access to an NVIDIA GPU.

```bash
conda create -n cscm python=3.9.23 -y
conda activate cscm
conda install pytorch==1.10.0 torchvision==0.11.0 cudatoolkit=11.3 -c pytorch -c conda-forge
python -m pip install -r requirements.txt
python -m pip check
```

Check the active environment before training.

```bash
which python
python --version
python -m pip show torch torchvision numpy Pillow tqdm scipy scikit-learn
nvidia-smi
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
```

## Data preparation

### Datasets and splits

Extract the images under `data/`. Put the three index files directly in `info-files/`. [Download the splits and metadata](https://drive.google.com/file/d/1j7bHCOOR6Rug106UkPFhQLirDjYBo--z/view?usp=sharing)

| Dataset | Attributes | Index file | Image layout |
| :--- | :---: | :--- | :--- |
| [CUB-200-2011](http://www.vision.caltech.edu/datasets/cub_200_2011/) | 312 | `info-files/x-CUB-data-image.pth` | `data/CUB_200_2011/CUB_200_2011/images/` |
| [AWA2](https://cvml.ist.ac.at/AwA2/) | 85 | `info-files/x-AWA2-data-image.pth` | Preserve the index's dataset-relative paths under `data/` |
| [SUN](https://groups.csail.mit.edu/vision/SUN/hierarchy.html) | 102 | `info-files/x-SUN-data-image.pth` | Preserve the index's dataset-relative paths under `data/` |

### Attribute embeddings and backbone weights

The 300-dimensional attribute embeddings are stored as `attribute/w2v/<dataset>_attribute.pkl`. The default [ViT-B/16 backbone checkpoint](pretrained_models/vit_base_patch16_224/vit_base_patch16_224.pth) initializes the model. Use `--pretrained_model` to supply a different path.

## Training

Run the command for your dataset from the repository root.

```bash
bash scripts/train.sh CUB --bs 32 --epochs 30
bash scripts/train.sh AWA2 --bs 32 --epochs 30 --patch_cls 4 --att_dec 1
bash scripts/train.sh SUN --bs 32 --epochs 50
```

The script sets the dataset's attribute dimension, uses seed 0, and enables attention rollout. The examples set the paper's batch size, epoch counts, and dataset-specific loss options. Additional options are forwarded to `main.py`. Logs and checkpoints are saved under `logs/ViT-<dataset>-<experiment>/`; the default training experiment name is `CSCM`. A checkpoint is saved when the calibrated GZSL harmonic mean improves.

## Evaluation

### Model Zoo

Download the CSCM checkpoint for your dataset and place it in `checkpoints/`.

| Dataset | Checkpoint | Download |
| :--- | :--- | :--- |
| CUB | `ckp-73.3-79.9-76.5.pth` | [Google Drive](https://drive.google.com/file/d/1VBY9RdCBCNOEbJypGFQpVMXryRBibkmv/view?usp=sharing) |
| AWA2 | `ckp-66.9-88.1-76.0.pth` | [Google Drive](https://drive.google.com/file/d/14nBr4wrKjcgMLDTnI3Z0NjkN1qNkedHe/view?usp=sharing) |
| SUN | `ckp-56.0-46.5-50.8.pth` | [Google Drive](https://drive.google.com/file/d/1J_ZEbCc_0HXiX2ZvmSZQ8gwKWEUUDqiE/view?usp=sharing) |

```bash
bash scripts/eval.sh CUB checkpoints/ckp-73.3-79.9-76.5.pth --device 0
bash scripts/eval.sh AWA2 checkpoints/ckp-66.9-88.1-76.0.pth --device 0
bash scripts/eval.sh SUN checkpoints/ckp-56.0-46.5-50.8.pth --device 0
```

Keep the dataset metadata, attribute embeddings, and ViT backbone weights available during evaluation. If a checkpoint was trained with custom model settings, pass the same settings to the evaluation script. The evaluator reports CZSL, GZSL, and calibrated GZSL scores.

## Citation

```bibtex
@misc{cscm,
  title = {Beyond Hard Token Selection: Continuous Semantic Contribution Modeling for Generalized Zero-Shot Learning}
}
```
