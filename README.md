# Pyroptosis
By Youssef Elshamy, Machi Merkle, Rachel Punter

# EEG Motor Imagery Classification — MS1 & MS2

## Overview

This project uses EEGNet to classify four motor imagery tasks (left hand, right hand, feet, and tongue) using EEG signals from the BNCI2014_001 dataset.

- **MS1:** Within-subject, cross-session classification using Subject 1.
- **MS2:** Cross-subject classification using all nine subjects, evaluating generalization to previously unseen individuals.

MS2 also investigates hyperparameter optimization, alternative neural network architectures, frequency filtering, and reproducibility across random seeds.

## Project Structure

- `01_exploration.ipynb`: Dataset exploration and visualization.
- `02_preprocessing.ipynb`: EEG preprocessing, ICA artifact removal, epoch extraction, and dataset export.
- `03_Model.ipynb`: MS1 EEGNet training, hyperparameter experiments, and within-subject evaluation.
- `04_LOSO.ipynb`: MS2 subject-disjoint splitting, hyperparameter experiments, alternative architectures, cross-subject evaluation, and pipeline verification.

The final MS2 notebook also contains code for reconstructing predictions from saved model checkpoints and aggregating confusion matrices across all 27 runs.

## Dataset

The BNCI2014_001 dataset contains recordings from nine participants performing four motor imagery tasks.

The preprocessing pipeline includes:
- 50 Hz notch filtering.
- Per-recording ICA artifact removal using EOG correlations.
- Extraction of four-second motor imagery epochs.
- Resampling from 250 Hz to 120 Hz.
- Rejection of epochs exceeding 150 µV in maximum channel peak-to-peak amplitude.

Of the original 5,184 epochs, 38 were rejected, leaving **5,146 epochs** with dimensions `(5146, 22, 480)`.

The preprocessed files include:

| File | Description |
|---|---|
| `bnci_ica_notch50_120hz.npz` | EEG arrays `X` and labels `y` |
| `bnci_metadata.csv` | Subject, session, run, and class labels |
| `bnci_rejected_epochs.csv` | Rejected epoch information |
| `bnci_ica_log.csv` | ICA processing information |

The NPZ and metadata CSV are required for the model notebooks.

## Requirements

Install the dependencies:

```bash
pip install numpy pandas matplotlib scipy scikit-learn torch braindecode huggingface_hub moabb mne
```

A CUDA-enabled NVIDIA GPU is highly recommended for MS2. CPU execution is supported but substantially slower.

For GPU acceleration, install a CUDA-enabled PyTorch build compatible with your operating system and GPU using the official PyTorch installation instructions.

The experiments were performed locally using an NVIDIA GTX 1650.

## Running the Project

### 1. Generate the preprocessed dataset

For a completely independent reproduction, **run `02_preprocessing.ipynb` first**.

This notebook downloads the original BNCI2014_001 dataset through MOABB, performs artifact removal and epoch extraction, and produces the processed EEG arrays and metadata.

Preprocessing is computationally expensive because ICA is fitted separately to the recordings.

Once preprocessing finishes, locate the generated NPZ and CSV files.

Alternatively, if you already have the processed dataset, you can skip preprocessing and use those files directly.

### 2. Configure the dataset source

The model notebooks support loading data from a local directory, a local ZIP archive, or Hugging Face.

For local execution, open the dataset-loading cell and select:

```python
DATA_SOURCE = "local"
```

Then update the dataset directory to the actual location of the processed files on your computer:

```python
LOCAL_DATA_DIR = Path(r"D:\your_project\data\processed")
```

**This path is only an example and must be replaced with your own.**

The selected directory must contain `bnci_ica_notch50_120hz.npz` and `bnci_metadata.csv`.

If you have the preprocessed ZIP instead, select:

```python
DATA_SOURCE = "local_zip"
```

and update `LOCAL_ZIP_PATH` accordingly.

For Hugging Face loading, select:

```python
DATA_SOURCE = "huggingface"
```

The Hugging Face dataset repository is private and requires permission to access it. In Google Colab, store the access token in Secrets under `HF_TOKEN`. In local Jupyter, provide the token when prompted.

**Never include access tokens directly in notebook cells, reports, or Git commits.**

### 3. Run the notebooks

After configuring the dataset source:

1. Run `01_exploration.ipynb` to inspect the original EEG dataset, if desired.
2. Run `02_preprocessing.ipynb` if the processed dataset is not already available.
3. Run `03_Model.ipynb` for MS1 within-subject classification.
4. Run `04_LOSO.ipynb` for MS2 cross-subject classification.

The notebooks are independent and do not share variables across Jupyter sessions.

## Methodology

### MS1 — Within-Subject Classification

EEGNet is trained using the first five runs of Subject 1's first recording session, validated using the sixth run, and tested on all six runs of the separate second session.

### MS2 — Cross-Subject Classification

MS2 uses nine subject-disjoint folds, each containing:

- **7 training subjects**
- **1 validation subject**
- **1 test subject**

Every subject serves as the test subject exactly once.

Normalization statistics are calculated exclusively from training subjects in each fold to avoid leakage.

The final EEGNet evaluation uses three random seeds (42, 123, 456) per fold, resulting in **27 independent training runs**.

This is a repeated 7/1/1 subject-disjoint evaluation, rather than conventional eight-training-subject LOSO.

The final EEGNet configuration uses AdamW, learning rate 0.003, weight decay 0.0005, dropout 0.3, batch size 64, maximum 300 epochs, and early-stopping patience 50.

## Experiments and Design Decisions

### Hyperparameter optimization

Several EEGNet configurations were tested, including changes to learning rate, optimizer, weight decay, dropout, batch size, and training duration.

Batch size 64 was ultimately selected as a practical compromise between runtime and validation performance.

Most exploratory hyperparameter comparisons used one held-out validation subject. This is a limitation because EEG characteristics vary substantially between participants. Future tuning should consider multiple validation subjects.

### Alternative architecture

We also evaluated ShallowFBCSPNet, an EEG-oriented convolutional model with approximately 40,484 parameters.

After tuning several hyperparameters, its best tested configuration achieved approximately 39.55% mean validation accuracy across three seeds on the first fold.

This was worse than EEGNet under the tested conditions, so we retained EEGNet as the final architecture.

### Why we did not use band-pass filtering

We investigated several motor imagery frequency-filtering approaches:

- 8–30 Hz band-pass filtering.
- 4–40 Hz band-pass filtering.
- A five-band filter-bank representation.

The 8–30 Hz and 4–40 Hz experiments produced validation accuracies close to 25% on Fold 1, substantially below the unfiltered EEGNet configuration.

Because this was unexpected, we investigated whether the digital filter had been implemented incorrectly.

We verified the Butterworth filter's frequency response, examined power spectral density before and after filtering, and inspected filtered EEG waveforms. The filter attenuated frequencies outside its intended passband while retaining activity within it, indicating no obvious frequency-response implementation error.

However, filtering was applied separately to four-second EEG epochs rather than to continuous recordings. This may introduce boundary artifacts.

We also observed considerable spectral differences between the training subjects and the validation subject. In Fold 1, validation Subject 2 showed approximately 42% lower 8–13 Hz power and 83% higher 13–30 Hz power than the training-subject average.

These differences may contribute to poor cross-subject transfer, but they do not prove why the filtered models performed poorly.

**We therefore retained the original preprocessed EEG data for the final model.** The experiments do not establish that motor imagery band-pass filtering is generally ineffective.

## Results

| Metric | MS1 | MS2 |
|---|---:|---:|
| Test accuracy | ~78% | **56.40%** |
| Test macro-F1 | ~78% | **53.87%** |
| Majority-class baseline accuracy | ~25% | **24.85%** |

MS2 performance varied considerably between subjects, with a between-subject accuracy standard deviation of approximately 12.40 percentage points.

The standard deviation of overall mean accuracy across the three seeds was approximately 0.89 percentage points.

Subject 3 achieved the highest mean test accuracy at 77.84%, while Subjects 5 and 6 were considerably harder to classify.

## Saved Checkpoints and Aggregated Confusion Matrix

During the original MS2 evaluation, each trained model's best-validation-loss checkpoint was saved to disk.

The Jupyter session was subsequently closed, clearing the in-memory prediction arrays and other variables.

Rather than retraining all 27 models, we added a separate analysis cell that **reloads the saved checkpoints** and reconstructs predictions.

This cell:

1. Recreates the nine subject-disjoint folds.
2. Recalculates each fold's normalization statistics from its training subjects.
3. Loads the appropriate saved EEGNet checkpoint.
4. Evaluates that model on its corresponding held-out test subject.
5. Combines the 27 confusion matrices into an aggregated confusion matrix.

The reconstructed accuracies matched the original results, confirming that the saved checkpoints and preprocessing could be reused consistently.

The aggregated matrix contains 15,438 predictions, corresponding to three predictions for each of the 5,146 retained EEG epochs. These are not 15,438 independent observations.

**The checkpoint-loading cell must be run only after the dataset loading, fold creation, normalization, model construction, and evaluation functions have been defined.**

It does not require the training loop to run again, provided the checkpoints are available.

### Checkpoint location

In the original experiment, checkpoints were saved under:

```text
loso_results/eegnet_batch32_final/checkpoints/
```

Despite the directory name, the final checkpoints used **batch size 64**, as recorded in their saved training configurations.

This directory name is retained for compatibility with the original experiment. It does not indicate the actual final batch size.

When running the notebook on another computer, update `CHECKPOINT_DIR` to the location of the saved checkpoints.

If checkpoints are unavailable, the full training loop must be executed before the aggregated confusion matrix can be reconstructed.

## Reproducibility

The experiments use fixed subject assignments and random seeds. A fresh model is initialized for every fold and seed.

Deterministic cuDNN behavior is enabled where supported, and cuDNN benchmarking is disabled.

Pipeline verification includes:

- Dataset shape and label-alignment assertions.
- Subject-disjoint split integrity checks.
- One-batch overfitting verification.
- Repeated-seed reproducibility checks.
- Training and validation learning curves.

The one-batch overfitting experiment achieved **100% training accuracy** and a final cross-entropy loss of 0.0487, demonstrating that EEGNet can memorize a small training set.

Repeating the one-batch experiment with the same seed produced matching loss and accuracy curves.

### Important execution notes

For a clean run of `04_LOSO.ipynb`:

1. Ensure the required libraries and preprocessed files are available.
2. Configure `DATA_SOURCE` and local paths or Hugging Face authentication.
3. Run the imports, dataset loading, fold creation, and function-definition cells.
4. Run optional hyperparameter and architecture experiments only if you want to reproduce those exploratory results.
5. Run the final LOSO training loop to regenerate all 27 checkpoints, or skip it if the saved checkpoints are already available.
6. Run the evaluation and aggregation cells after their required variables have been created.

**Some evaluation cells depend on results stored in memory during training.** If the training loop is skipped, those cells should instead load saved results from CSV files or reconstruct predictions using the checkpoint-loading code.

The notebook therefore has two execution workflows: full retraining from scratch, or evaluation using existing saved checkpoints. Running every cell is intended for full reproduction and will repeat computationally expensive experiments unless optional cells are skipped.

The original full LOSO experiment may take several hours, depending on hardware and early stopping.

The private processed dataset, local directory paths, and previously generated checkpoints are not automatically available on another computer. They must be configured or regenerated before running the relevant cells.

Exact numerical results can vary across hardware, CUDA versions, PyTorch versions, and other software dependencies.

## Next Steps

Future work could investigate cross-subject EEG alignment, subject-balanced training, and filtering continuous EEG recordings before extracting epochs.

Further hyperparameter optimization should use multiple validation subjects rather than relying on one participant.

The main challenge remains improving generalization across individuals whose EEG characteristics differ substantially from those represented in the training data.
