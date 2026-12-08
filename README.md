# TopoGeoL: 3D Geometry and Protein Language Priors with Hierarchical Topology for Drug–Target Interaction Prediction

## Abstract

Predicting drug-target interactions (DTIs) requires both molecular descriptors and modeling and analysis of the network of known binding partners. TopoGeoL initializes drug and protein nodes with Uni-Mol 3D conformer embeddings and ProtBERT-BFD sequence embeddings, respectively. It represents consecutive propagation steps as distinct tokens, exchanges information across them via attention, and learns which scales to retain for each entity. A fusion module combines the resulting graph representations with the raw molecular features, direct binding neighbors, and contextual information from same-type entities. Training jointly optimizes binary interaction prediction and a contrastive learning objective that supports multiple positive partners per entity.

## Installation

Please use **Linux x86-64** with **uv**; dependencies are pinned in `uv.lock`. The environment uses Python 3.12 and PyTorch `2.11.0+cu128`; GPU training requires an NVIDIA driver compatible with CUDA 12.8, without requiring a system-wide CUDA toolkit installation. If running in an environment without a GPU, pass `--device cpu`.

```bash
cd TopoGeoL
uv sync
```

## Directory Structure

```text
TopoGeoL/
├── README.md
├── pyproject.toml
├── uv.lock                 # Locked dependency versions
├── train.py                # Training entry point: runs one dataset and one random seed at a time
├── model.py                # TopoGeoL model (HPTL / SARF / MPIL)
└── data/
    ├── BindingDB/
    │   ├── positives.csv        # Known positive pairs (drug_id,target_id)
    │   ├── unimol.pt            # 512-dimensional Uni-Mol drug embeddings
    │   └── protbert_bfd.pt      # 1024-dimensional ProtBERT-BFD target embeddings
    └── ... 
```

## Running

```bash
uv run python train.py --dataset BindingDB --seed 0 --device cuda:0
```

Results are written to `runs/BindingDB/seed-0/metrics.json`.
