# STAPLE: Multi-Scale Simplicial Topology and Protein Language Model Embeddings for Protein-Protein Binding Affinity Prediction

For the latest version of STAPLE code and the link to the datasets, please refer to https://github.com/24nkulujb/STAPLE.

## Overview

STAPLE is a deep learning framework for predicting protein-protein binding affinity (ΔG) from 3D structural data. It combines **multi-scale simplicial complex topology** with **ESM2 protein language model embeddings** to achieve accurate binding free energy prediction.

## Installation

### Prerequisites

- Python ≥ 3.8
- CUDA-compatible GPU (recommended)
- ESM2 model weights (downloaded locally)

### Setup

```bash
# Clone the repository
git clone https://github.com/24nkulujb/STAPLE.git
cd STAPLE

# Install dependencies
pip install -r requirements.txt

# Download ESM2 model weights (required)
# The model expects weights at: ~/.cache/esm2_models/facebook_esm2_t33_650M_UR50D
# You can download from Hugging Face:
python -c "
from transformers import AutoTokenizer, EsmModel
model_name = 'facebook/esm2_t33_650M_UR50D'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = EsmModel.from_pretrained(model_name)
save_path = os.path.expanduser('~/.cache/esm2_models/facebook_esm2_t33_650M_UR50D')
tokenizer.save_pretrained(save_path)
model.save_pretrained(save_path)
"
```

### Dependencies

| Package | Version |
|---------|---------|
| PyTorch | ≥ 2.0.0 |
| Transformers | ≥ 4.30.0 |
| BioPython | ≥ 1.80 |
| NumPy | ≥ 1.23.0 |
| Pandas | ≥ 1.5.0 |
| SciPy | ≥ 1.9.0 |
| scikit-learn | ≥ 1.1.0 |
| LMDB | ≥ 1.4.0 |
| Matplotlib | ≥ 3.6.0 |
| Seaborn | ≥ 0.12.0 |
| tqdm | ≥ 4.60.0 |

## Usage

### Prediction on New PDB Structures

To predict binding affinity for new protein complexes:

**1. Prepare an input CSV file** with the following columns:

| Column | Description |
|--------|-------------|
| `pdb` | PDB identifier |
| `pdb_path` | Relative path to the PDB file |
| `ligand` | Ligand chain ID(s), comma-separated |
| `receptor` | Receptor chain ID(s), comma-separated |

Example (`predict.csv`):

```csv
pdb,pdb_path,ligand,receptor
1PPE,./1PPE.pdb,E,I
1PVH,./1PVH.pdb,A,B
1WEJ,./1WEJ.pdb,"H, L",F
```

**2. Run the prediction script:**

```bash
cd code

python predict.py \
    --csv ../PDB/predict.csv \
    --model_path ../model/best_model.pt \
    --pdb_dir ../PDB \
    --cache_dir ../info_cache \
    --output ../PDB/predictions.csv
```

**Optional flags:**

- `--cpu` : Force CPU-only inference (default uses CUDA if available)
- `--output` : Custom output path (default: `predictions.csv` in `pdb_dir`)

### Training

To train the model from scratch:

```bash
cd code

python training.py \
    --data-splits-dir ../data \
    --pdb-dir .. \
    --cache-dir ../info_cache \
    --output-dir ../training_results \
    --batch-size 16 \
    --epochs 200 \
    --learning-rate 1e-4 \
    --weight-decay 1e-4 \
    --dropout-rate 0.2 \
    --seed 42
```

Training details:
- Loss function: MSE
- Optimizer: Adam with weight decay (no decay on normalization layers)
- LR scheduler: ReduceLROnPlateau (factor=0.7, patience=5)
- Early stopping: patience=15 based on validation MSE loss

### Feature Caching

Pre-compute topology and ESM2 features for all samples (speeds up training/inference):

```bash
cd code

python cache.py \
    --base-dir .. \
    --cache-dir ../info_cache \
    --benchmark-csv ../benchmark_final.csv \
    --test1-csv ../data/test1.csv
```

## Citation

If you use STAPLE in your research, please cite:

```bibtex
@article{staple2026,
  title={STAPLE: Multi-Scale Simplicial Topology and Protein Language Model Embeddings for Protein-Protein Binding Affinity Prediction},
  author={},
  year={2026}
}
```

## License

This project is for academic research purposes.