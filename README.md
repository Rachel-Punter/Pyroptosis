# Pyroptosis
By Youssef Elshamy, Machi Merkle, Rachel Punter

# EEG Motor Imagery Classification — MS1 & MS2

## Overview
This project uses EEGNet to classify four motor imagery tasks (left hand, right hand, feet, and tongue) using EEG signals from the BNCI2014_001 dataset.

- **MS1:** Within-subject, cross-session classification using Subject 1.
- **MS2:** Cross-subject classification using all nine subjects, evaluating generalization to previously unseen individuals.

## Project Structure
- `01_exploration.ipynb`: Dataset exploration and visualization.
- `02_preprocessing.ipynb`: EEG preprocessing, artifact removal, and epoch extraction.
- `03_Model.ipynb`: MS1 EEGNet training, hyperparameter experiments, and within-subject evaluation.
- `04_LOSO.ipynb`: MS2 subject-disjoint splitting, hyperparameter experiments, alternative architectures, and cross-subject evaluation.

## Dataset
The BNCI2014_001 dataset contains EEG recordings from nine subjects performing four motor imagery tasks.

Preprocessing includes notch filtering, ICA artifact removal, epoch extraction, resampling to 120 Hz, and artifact rejection.

The resulting dataset contains **5,146 epochs**, each with **22 EEG channels and 480 time points**.

The preprocessed dataset is hosted in a private Hugging Face repository. Access requires a read-only Hugging Face token.

The notebooks support loading data locally or through Hugging Face. For Google Colab, store the token in Secrets as `HF_TOKEN`. For local execution, configure the dataset path or provide the token when prompted.

**Do not commit access tokens to the repository.**

## Requirements
Install dependencies:

```bash
pip install numpy pandas matplotlib scipy scikit-learn torch braindecode huggingface_hub
```

A CUDA-enabled NVIDIA GPU is recommended for training, but CPU execution is supported.

## Running

1. Install the required dependencies.
2. Open the desired notebook in JupyterLab or Google Colab.
3. Configure the dataset source (local directory, local ZIP, or Hugging Face).
4. Run the notebook cells sequentially.

For MS2, exploratory experiments can be skipped when running the final LOSO evaluation to avoid repeating unnecessary training.

## Methodology

### MS1 — Within-Subject Classification
EEGNet is trained using five runs from Subject 1's first recording session, validated using the sixth run, and tested on the separate second session.

### MS2 — Cross-Subject Classification
Nine subject-disjoint folds are created, each containing:
- **7 training subjects**
- **1 validation subject**
- **1 test subject**

Every subject serves as the test subject exactly once.

Normalization statistics are calculated exclusively from training subjects to prevent leakage.

The final EEGNet evaluation uses **3 random seeds per fold**, producing **27 independent training runs**.

## Results

| Metric | MS1 | MS2 |
|---|---:|---:|
| Test accuracy | ~78% | **56.40%** |
| Test macro-F1 | ~78% | **53.87%** |
| Majority-class baseline accuracy | ~25% | **24.85%** |

MS2 performance varies substantially between individuals, demonstrating the difficulty of cross-subject EEG classification.

Alternative architectures, including ShallowFBCSPNet, and motor-imagery frequency filtering were also explored.

## Reproducibility
MS1 uses a fixed random seed (42). MS2 uses three seeds (42, 123, 456) with fixed subject assignments.

Deterministic cuDNN behavior is enabled where supported. Models are selected using minimum validation loss, and MS2 saves model checkpoints, hyperparameters, and evaluation results.

Pipeline verification includes dataset integrity checks, subject-leakage checks, and a one-batch overfitting test.

The one-batch test achieved **100% training accuracy**, confirming that EEGNet can memorize a small training set.

For reproducibility, use the same dependencies, configuration, dataset, and random seeds. Exact numerical results may still vary across hardware and software versions.
