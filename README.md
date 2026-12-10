# EEG Motor Imagery Classification with EEGNet (MS1 & MS2)

**Team: Pyroptosis**  
**Contributors:** Youssef Elshamy, Machi Merkle, Rachel Punter

## Overview

This project investigates how well EEGNet can classify four imagined movements (**left hand, right hand, both feet, and tongue**) from EEG recordings in the **BNCI2014_001** dataset. The work progresses from evaluation within one participant to the more challenging problem of generalizing to participants excluded from training.

- **Milestone 1 (MS1):** Within-subject, cross-session classification on Subject 1.
- **Milestone 2 (MS2):** Cross-subject classification across all nine participants using subject-disjoint training, validation, and test splits.

The main research question in MS2 is not simply whether EEGNet can classify motor imagery, but **how reliably its learned representations transfer to unseen individuals**.

## Project Structure

| File | Purpose |
|---|---|
| `01_exploration.ipynb` | Dataset exploration and visualization |
| `02_preprocessing.ipynb` | EEG preprocessing, artifact removal, and epoch extraction |
| `03_Model.ipynb` | MS1 training, hyperparameter experiments, and within-subject evaluation |
| `04_LOSO.ipynb` | MS2 subject-disjoint splits, experiments, alternative architectures, and cross-subject evaluation |

## Dataset and Preprocessing

**Dataset:** BNCI2014_001 (BCI Competition IV, Dataset 2a), containing EEG recordings from nine participants, with two recording sessions per participant. The original recordings include **22 EEG channels and three EOG channels**.

The preprocessing pipeline includes:

1. 50 Hz notch filtering.
2. ICA-based artifact removal.
3. Four-second cue-aligned epoch extraction.
4. Resampling to 120 Hz.
5. Rejection of epochs with peak-to-peak amplitudes above 150 µV.

Of 5,184 original epochs, **38 were rejected**, leaving **5,146 usable epochs**. Each processed example has shape **22 × 480** (EEG channels × time points).

### Data access

The project's prepared dataset is stored in a **private Hugging Face repository** and is **not publicly downloadable without authorization**. The notebooks also support local files (including a local ZIP). To reproduce the preprocessing independently, obtain the source BNCI2014_001 recordings through their authorized distribution and follow `02_preprocessing.ipynb`.

For an authorized Hugging Face copy:

- In **Google Colab**, provide a read-only token through Secrets under `HF_TOKEN`.
- **Locally**, configure the input dataset path or provide a token when the notebook requests one.

**Never commit access tokens, private dataset credentials, or downloaded private data to Git.** Access to the private prepared dataset is not a prerequisite for understanding the experiments, but it may be necessary to reproduce them *exactly* without regenerating the preprocessed files.

## Run Locally — Start to Finish (No Hugging Face Required)

These instructions use **local data files** and do not require a Hugging Face account or token. The examples below use Windows PowerShell, but the notebook also works on macOS and Linux if you adjust the paths.

### 1. Download the project

Clone the repository (or download it as a ZIP and extract it), then open a terminal in the project directory:

```powershell
git clone https://github.com/Y-Elshamy18/eeg-motor-imagery-classification.git
cd eeg-motor-imagery-classification
```

The project includes four notebooks, intended to be read from top to bottom:

1. `01_exploration.ipynb` — inspect the dataset.
2. `02_preprocessing.ipynb` — prepare the EEG data from source recordings.
3. `03_Model.ipynb` — MS1: within-subject, cross-session EEGNet evaluation.
4. `04_LOSO.ipynb` — MS2: nine-fold, cross-subject evaluation.

**Note:** Notebooks `03_Model.ipynb` and `04_LOSO.ipynb` use prepared data. If you already have the processed files, you can skip re-running preprocessing. If starting with raw recordings, obtain BNCI2014_001 from its authorized source and follow the data input/output paths in `01_exploration.ipynb` and `02_preprocessing.ipynb` before training. Those notebooks' exact local path settings may need adjusting to your machine.

### 2. Create a Python environment and install dependencies

Install Python, then create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install jupyterlab numpy pandas matplotlib scipy scikit-learn torch braindecode huggingface_hub
```

For macOS/Linux, activate with `source .venv/bin/activate` instead. `huggingface_hub` is listed because the MS2 notebook imports it, **even when using local data**; local mode does not contact Hugging Face. A CUDA-capable GPU is recommended for the full training workload, though CPU execution is supported.

### 3. Prepare the local preprocessed data

The MS2 notebook (`04_LOSO.ipynb`) requires **both** of these files:

```text
bnci_ica_notch50_120hz.npz
bnci_metadata.csv
```

The `.npz` file contains EEG samples (`X`) and labels (`y`). The CSV contains metadata including `subject`, `session`, and `label`. The notebook checks for 22 channels, 480 samples per epoch, nine subjects, and consistent labels/metadata.

Choose **one** of the following options:

**Option A — Already extracted files (recommended):** Arrange your files as follows:

```text
eeg-motor-imagery-classification/
├── 01_exploration.ipynb
├── 02_preprocessing.ipynb
├── 03_Model.ipynb
├── 04_LOSO.ipynb
└── data/
    └── processed/
        ├── bnci_ica_notch50_120hz.npz
        └── bnci_metadata.csv
```

In the **data-loading cell near the top** of `04_LOSO.ipynb`, set:

```python
DATA_SOURCE = "local"
LOCAL_DATA_DIR = Path("data/processed")
```

**Option B — Local ZIP archive:** Place a ZIP containing those same two files in the project folder (they may be inside a subfolder in the ZIP), for example:

```text
eeg-motor-imagery-classification/
└── bnci_preprocessed.zip
```

In the same data-loading cell, set:

```python
DATA_SOURCE = "local_zip"
LOCAL_ZIP_PATH = Path("bnci_preprocessed.zip")
```

The notebook will extract the archive to `data/processed/`. **Do not run both options at once.** If extraction creates duplicate copies of either required file, clear the old files first: the notebook expects to find exactly one matching `.npz` and one matching `.csv` under the selected folder.

**Data availability:** The project's prepared dataset is currently stored privately. These instructions assume you already have the processed files or produce them yourself from authorized source recordings; cloning the repository alone does **not** download the dataset.

### 4. Launch Jupyter and run the notebooks in order

From the project directory, with your environment activated:

```powershell
jupyter lab
```

Open each notebook and run its cells **from top to bottom** (Jupyter: **Run → Run All Cells**):

1. **`01_exploration.ipynb`** — explore raw EEG data if you are reproducing the project from source recordings.
2. **`02_preprocessing.ipynb`** — generate the processed EEG arrays and metadata if needed. Confirm that the two filenames above exist before proceeding; adjust any output paths in this notebook as required.
3. **`03_Model.ipynb`** — run the within-subject MS1 experiment. Verify its own input path points to your local prepared data before starting.
4. **`04_LOSO.ipynb`** — select `DATA_SOURCE = "local"` or `"local_zip"` as shown above, then run cells sequentially to evaluate MS2 on unseen subjects.

**If you only want to reproduce MS2**, and you already have both processed files, you can open `04_LOSO.ipynb` directly. Its loader searches recursively for the two filenames, reports the loaded shapes, and checks that the metadata matches the EEG arrays. The final evaluation uses nine folds × three random seeds = **27 training runs**. Optional exploratory experiments in the notebook can be skipped if you only need the final evaluation; otherwise they can substantially increase training time.

### 5. Confirm the results and troubleshoot

Expected reported results are **78.05% test accuracy** for MS1 (Subject 1, held-out session) and **56.40% mean test accuracy / 53.87% mean macro-F1** for MS2. Exact rerun results can differ with hardware and dependency versions.

- **`FileNotFoundError` in MS2:** Check `DATA_SOURCE`, the local folder/ZIP path, and the two exact expected filenames. The loader also rejects duplicate matching files.
- **No Hugging Face token:** No token is needed when `DATA_SOURCE` is `"local"` or `"local_zip"`.
- **Missing Python module:** Install the missing dependency into the same environment used by the Jupyter kernel.
- **Slow training:** The full MS2 evaluation runs 27 models; a CUDA-capable GPU is helpful.

Do not commit data files, private dataset credentials, or access tokens to the repository.

## Experimental Methodology

### MS1 — Within-Subject, Cross-Session Classification

EEGNet is trained using five runs from Subject 1's first session, validated using the sixth run of that session, and tested on the **separate second session**. Model selection uses validation data; normalization statistics are computed from training data rather than the test session.

### MS2 — Cross-Subject Classification

MS2 uses **nine subject-disjoint folds**. In each fold:

- **7 subjects** are used for training.
- **1 different subject** is used for validation.
- **1 different subject** is held out for testing.

Each participant serves as the test subject exactly once. Training-only normalization statistics are applied to the held-out subjects to avoid leakage. ICA is fitted independently to recordings without class labels; consequently, the evaluation represents **offline** cross-subject classification, not a real-time brain–computer interface.

The final evaluation repeats each fold with **three random seeds (42, 123, 456)**, for **27 training runs**. EEGNet is selected using minimum validation loss with early stopping.

## Results

| Metric | MS1: Subject 1, held-out session | MS2: unseen subjects, nine folds |
|---|---:|---:|
| **Test accuracy** | **78.05%** | **56.40%** (mean) |
| **Test macro-F1** | **77.82%** (0.7782) | **53.87%** (mean) |
| **Majority-class baseline accuracy** | **25.09%** | **24.85%** |

**These scores are not directly comparable as measures of model improvement:** MS1 tests a different session from a participant encountered during training, whereas MS2 tests *participants entirely unseen during training*.

### Cross-subject findings

- Accuracy differs substantially by held-out participant: **Subject 3 averaged 77.84%**, whereas **Subjects 5 and 6 averaged 39.24% and 41.18%**, respectively.
- The standard deviation of accuracy across subjects was **12.40 percentage points**, compared with **0.89 percentage points** across the three overall seed-specific accuracies. This suggests participant differences were a greater source of variation than random initialization in these runs.
- A confusion matrix for **Fold 1, seed 42** showed pronounced confusion between tongue and feet classes. This is one representative run, not an aggregate confusion matrix.

### Optimization experiments

We compared EEGNet hyperparameters, batch sizes, alternative frequency filtering and filter-bank approaches, and the larger **ShallowFBCSPNet** architecture. These alternatives did not consistently improve held-out validation performance; EEGNet was retained for the final cross-subject evaluation. Hyperparameter choices were made using **validation**, not test, performance.

## Reproducibility and Validation

- Fixed nine-fold subject assignments and three predefined MS2 seeds: **42, 123, 456**.
- Seeds applied to Python, NumPy, PyTorch, and the data loader; deterministic cuDNN behavior enabled where supported.
- Validation-based checkpoint selection, with training configuration and evaluation outputs saved by the MS2 workflow.
- Checks for EEG dimensions, label alignment, class balance, and the absence of subject overlap.
- A one-batch overfitting check reached **100% training accuracy on 16 examples**, supporting the integrity of the model training implementation; this is **not** a generalization result.

The MS2 report documents an experimental environment of **Python 3.14.6, PyTorch 2.14.1 (CUDA 12.6), and Braindecode 2.1.0**, using an **NVIDIA GTX 1650**. Record package versions and accelerator details when reproducing the runs; results may vary across environments.

## Next Steps

The main unresolved issue is the variation in generalization performance across participants. Planned investigations include:

- **Cross-subject EEG alignment** to reduce inter-participant signal distribution differences.
- **Subject-balanced training** to mitigate dominance by particular participants.
- Analysis of low-performing participants, particularly Subjects 5 and 6, to assess possible effects of signal quality and individual EEG patterns.
- Continued **subject-disjoint evaluation with multiple random seeds** to distinguish reliable gains from run-to-run variation.

These are **future directions**, not completed experiments.

## References

- Lawhern et al. (2018), *EEGNet: A Compact Convolutional Neural Network for EEG-based Brain–Computer Interfaces*.
- Schirrmeister et al. (2017), *Deep Learning with Convolutional Neural Networks for EEG Decoding and Visualization*.
- MOABB / BNCI2014_001 (BCI Competition IV, Dataset 2a).
