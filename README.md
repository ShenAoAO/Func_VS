## General

This repository contains the code for **Func-VS**: *Functional Guidance for Whole-Protein Virtual Screening under Pocket-Unknown and Structural Ambiguity Conditions*.

---

## Abstract

Virtual screening (VS) for protein targets lacking well-defined binding pockets or high-resolution structures poses a significant challenge in drug discovery, while these proteins represent a vast and important class of currently hard-to-drug targets. However, whole-protein screening is particularly difficult when high-quality training data are scarce, limiting model generalization to unseen targets. To address this, we propose Func-VS, a whole-protein contrastive learning framework that incorporates functional semantics to enrich protein representations beyond primary sequence or structural features. By leveraging functional information as a semantic bridge, Func-VS enables the model to infer potential binding patterns from proteins' biological roles, even in the absence of explicit pocket definitions. The framework supports flexible protein inputs, including sequence, structure, or their combination. In dual-modality settings, an uncertainty-aware fusion strategy based on information entropy dynamically balances modality contributions without introducing additional trainable parameters. Extensive experiments on four virtual screening benchmarks demonstrate that Func-VS consistently improves screening performance for whole-protein inputs and exhibits superior generalization to previously unseen protein targets.

---

## Model and Dataset

Please download the required checkpoints and processed datasets before running:

- **Benchmark dataset**: [LigUnity](https://github.com/IDEA-XL/LigUnity.git)
- **Training dataset**: [Func_vs_train_data](https://huggingface.co/datasets/ShenAoAO727/Func_vs_train_data)
- **Pre-trained model weights**:
  - Sequence modality: [Func_vs_seq](https://huggingface.co/ShenAoAO727/Func_vs_seq)
  - Structure modality: [Func_vs_str](https://huggingface.co/ShenAoAO727/Func_vs_str)

---

## Usage

Before running, modify `Func-VS/unimol/models/__init__.py` according to the comments inside to select the appropriate model architecture.

### Training

For **single-modality** training:

```bash
# Sequence modality
bash train_seq.sh

# Structure modality
bash train_str.sh
```

### Testing

```bash
bash test.sh
```

### Multi-Modality Fusion

For dual-modality (sequence + structure) fusion:

```bash
python ronghe.py
```

---

## Acknowledgments

This project was built based on [Uni-Mol](https://github.com/deepmodeling/Uni-Mol).

Parts of our code reference the implementations from:
- [DrugCLIP](https://github.com/bowen-gao/DrugCLIP) by bowen-gao
- [LigUnity](https://github.com/IDEA-XL/LigUnity.git) by Bin Feng
