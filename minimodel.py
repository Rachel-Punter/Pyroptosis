import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
import mne
import warnings
from mne.preprocessing import ICA
from pathlib import Path
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", message="Montage name 'standard_1005' is deprecated", category=FutureWarning)

dataset=BNCI2014_001()
subjects=list(range(1,10))
notch_freq=50
target_sfreq=120
tmin=0
tmax=4.0- 1/250
eog_threshold=0.7

X_list = []
y_list = []
metadata_rows = []
ica_log = []

data = dataset.get_data(subjects=[1])

for session_name, runs in data[1].items():
    for run_name, original_raw in runs.items():
        raw = original_raw.copy()
        #Apply 50 Hz notch filter
        raw.notch_filter(freqs=notch_freq,picks="eeg",verbose=False)

        #Create high-pass-filtered copy for ICA fitting
        raw_for_ica = raw.copy().filter(l_freq=1.0,h_freq=None,picks="eeg",verbose=False)

        #Fit ICA using EEG channels
        ica = ICA(n_components=0.99,method="fastica",random_state=42,max_iter="auto")
        ica.fit(raw_for_ica,picks="eeg",verbose=False)

        #Identify EOG-related components
        eog_components = set()
        for ch in ["EOG1", "EOG2", "EOG3"]:
            inds, scores = ica.find_bads_eog(raw_for_ica,ch_name=ch,measure="correlation",threshold=eog_threshold,verbose=False)
            eog_components.update(inds)

        ica.exclude = sorted(eog_components)

        #Record ICA results
        ica_log.append({"subject": 1,"session": session_name,"run": run_name,"n_components": ica.n_components_,"excluded": str(ica.exclude),"n_excluded": len(ica.exclude)})

        #Remove EOG-related ICA components
        raw_clean = raw.copy()
        ica.apply(raw_clean,exclude=ica.exclude,verbose=False)

        #Extract events using the given markers
        events, event_id = mne.events_from_annotations(raw_clean,event_id=dataset.event_id,verbose=False)

        #Create motor imagery epochs
        epochs = mne.Epochs(raw_clean,events,event_id=event_id,tmin=tmin,tmax=tmax,picks="eeg",baseline=None,preload=True,reject_by_annotation=True,verbose=False)

        #Resample to 120 Hz
        epochs.resample(target_sfreq,verbose=False)

        #Extract EEG and labels
        X_run = epochs.get_data().astype(np.float32)
        y_run = epochs.events[:, -1]

        X_list.append(X_run)
        y_list.append(y_run)

        #Preserve metadata for every trial
        for label in y_run:
            metadata_rows.append({"subject": 1,"session": session_name,"run": run_name,"label": int(label)})


# TODO current data leak? -- perhaps process the training and testing runs separately?

X = np.concatenate(X_list, axis=0)
y = np.concatenate(y_list, axis=0)

metadata = pd.DataFrame(metadata_rows)
ica_log = pd.DataFrame(ica_log)

print("X:", X.shape)
print("y:", y.shape)
print("Metadata:", metadata.shape)
print("ICA log:", ica_log.shape)
print("Trials per class:")
print(pd.Series(y).value_counts().sort_index())
print("\nTrials per subject/session:")
print(metadata.groupby(["subject", "session"]).size().unstack(fill_value=0))
print("\nNaN:", np.isnan(X).any())
print("Inf:", np.isinf(X).any())

# assert X.shape == (5184, 22, 480)
assert len(y) == len(metadata)
assert np.isfinite(X).all()
print("ICA components removed per recording:")
print(ica_log["n_excluded"].value_counts().sort_index())

print("\nAverage excluded components:")
print(ica_log["n_excluded"].mean())

print("\nRecordings to inspect:")
print(
    ica_log[
        (ica_log["n_excluded"] == 0) |
        (ica_log["n_excluded"] >= 4)
    ]
)
# # ICA removed at least one component ~83% of the time

# Before ICA
raw.copy().pick("eeg").plot(duration=10,n_channels=22,scalings="auto",title="Before ICA")
# After ICA
raw_clean.copy().pick("eeg").plot(duration=10,n_channels=22,scalings="auto",title="After ICA")
print("Excluded ICA components:", ica.exclude)
plt.show()
# Peak-to-peak amplitude for each channel in every epoch
ptp = np.ptp(X, axis=2) * 1e6  # Convert V to micro volt

# Maximum peak-to-peak amplitude across all 22 channels
max_ptp = ptp.max(axis=1)

print("Minimum:", max_ptp.min(), "µV")
print("Median:", np.median(max_ptp), "µV")
print("95th percentile:", np.percentile(max_ptp, 95), "µV")
print("Maximum:", max_ptp.max(), "µV")
threshold = 150  #exploratory threshold
bad_indices = np.where(max_ptp > threshold)[0]
print("Flagged epochs:", len(bad_indices))
print("Percentage:", len(bad_indices) / len(X) * 100)
print(metadata.iloc[bad_indices].head(20))
# Since only 0.73% of the epochs got flagged as abnormal, we can remove them and be left with a lot of epochs still
max_ptp = np.ptp(X, axis=2).max(axis=1) * 1e6
good_mask = max_ptp <= 150

#Save rejected epoch information
rejected_metadata = metadata.loc[~good_mask].copy()

#Keep only good epochs
X = X[good_mask]
y = y[good_mask]
metadata = metadata.loc[good_mask].reset_index(drop=True)

print("Remaining epochs:", X.shape)
print("Rejected epochs:", len(rejected_metadata))
original_metadata = pd.DataFrame(metadata_rows)

rejected_metadata = original_metadata.iloc[bad_indices].copy()

print("Rejected epochs per subject:")
print(rejected_metadata.groupby("subject").size())

print("\nRejected epochs per class:")
print(rejected_metadata.groupby("label").size())
print("\nFinal numbers for each category")
print(metadata.groupby("label").size())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
print(y_test)


# parameters C, T where C = channels and T = epochs

class EEGNet_implementation(nn.Module):
    def __init__(self, n_class, channeln, epochs, dropout_rate, kern_len, f1, d, f2, norm_rate):
        super.__init__()
        self.n_class = n_class
        self.channeln = channeln
        self.epochs = epochs
        self.dropout_rate = dropout_rate
        self.kern_len = kern_len
        self.f1 = f1
        self.d = d
        self.f2 = f2
        self.norm_rate = norm_rate

        #TODO add correct parameters
        #TODO figure out F1

        self.convNN1 = nn.Conv2d(1, f1, (1, kern_len), padding=(0, kern_len //1), bias = False)
        self.BatchNorm1 = nn.BatchNorm2d(f1)

        self.Depthwise_conv2D = nn.Conv2d(f1, d*f1, (2, kern_len), groups=f1)
        self.BatchNorm2 = nn.BatchNorm2d(d*f1)
        self.Elu = nn.ELU()
        self.AveragePool1 = nn.AvgPool2d() # TODO needs a kernel input
        self.Dropout = nn.Dropout2d(dropout_rate)

        self.SeperableConv = nn.Conv2d(d*f1, d*f1) # TODO needs a kernel input
        self.BatchNorm3 = nn.BatchNorm2d(f2)
        self.AveragePool2 = nn.AvgPool2d() # TODO needs a kernel input

        self.Flatten = nn.Flatten()
        self.Dense = nn.Linear() # TODO needs parameters
        self.Softmax = nn.Softmax(dim=1)
        # THE STEPS:
        # Input
        # Reshape
        # Conv2D
        # BatchNorm
        # Activation
        # AveragePool2D
        # Dropout

        # SeperableConv2D
        # BatchNorm
        # Activation
        # AveragePool2D
        # Droupout
        # Flatten

        # Dense Classifier


    def forward(self):
        y = self.BatchNorm1()
        # TODO actually fill this in
        y = self.softmax(y)
        


# Sample code for calulating the scores, TODO later with actual number formatting

# def scores(model, X, y, t=0.5):
#     model.eval()
#     with torch.no_grad():
#         p = torch.sigmoid(model(X))
#     pred = (p >= t).float()
#     TP = int(((pred == 1) & (y == 1)).sum())
#     FN = int(((pred == 0) & (y == 1)).sum())
#     FP = int(((pred == 1) & (y == 0)).sum())
#     TN = int(((pred == 0) & (y == 0)).sum())
#     return {"TP": TP, "FN": FN, "FP": FP, "TN": TN,
#             "accuracy": (TP + TN) / (TP + FN + FP + TN),
#             "precision": TP / (TP + FP) if TP + FP > 0 else float("nan"),
#             "recall": TP / (TP + FN) if TP + FN > 0 else float("nan")}


# def show_confusion(s, title=""):
#     print(title)
#     print("                      says survived   says died")
#     print(f"  actually survived     {s['TP']:9d}   {s['FN']:9d}")
#     print(f"  actually died         {s['FP']:9d}   {s['TN']:9d}")
#     print(f"  accuracy {s['accuracy']:.3f}   precision {s['precision']:.3f}   recall {s['recall']:.3f}")
