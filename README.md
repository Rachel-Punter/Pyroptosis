# Pyroptosis
By Youssef Elshamy, Machi Merkle, Rachel Punter

# EEG Motor Imagery Classification — MS1

## Overview
This project uses EEGNet to classify four motor imagery tasks (left hand, right hand, feet, tongue) using EEG signals from the BNCI2014_001 dataset.

MS1 focuses on **within-subject, cross-session classification**, using Subject 1.

## Project Structure
- `01_exploration.ipynb` — Data exploration and preprocessing.
- `02_preprocessing` — [Add your second notebook name].
- `03_Model.ipynb` — Data splitting, normalization, EEGNet training, hyperparameter experiments and evaluation.

## Dataset
The preprocessed dataset is hosted in a private Hugging Face repository. Access requires a Hugging Face read token, available at the end of the report.

Set the token as `HF_TOKEN` in your environment or Colab Secrets.

## Requirements
Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn torch braindecode huggingface_hub
```

## Running
1. Install the required dependencies.
2. Configure your Hugging Face token.
3. Open the notebooks and run cells sequentially.

A GPU is recommended but not required.

## Reproducibility
Experiments use a fixed random seed (42). Training and validation are performed on the first recording session, while testing uses a separate session from the same subject.
