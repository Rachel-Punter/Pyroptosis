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
warnings.filterwarnings("ignore", message="Montage name 'standard_1005' is deprecated", category=FutureWarning)

dataset=BNCI2014_001()
subjects=list(range(1,10))
notch_freq=50
target_sfreq=120
tmin=0
tmax=4.0- 1/250
eog_threshold=0.7

#Preprocessing just one run
data = dataset.get_data(subjects=[1])
session_name = next(iter(data[1]))
run_name = next(iter(data[1][session_name]))
raw = data[1][session_name][run_name].copy()

raw = raw.copy()

#Suppress residual line noise
raw.notch_filter(freqs=notch_freq,picks="eeg",verbose=False)
#Create a separate copy for fitting ICA
raw_for_ica = raw.copy().filter(l_freq=1.0,h_freq=None,picks="eeg",verbose=False)
#Fit ICA to EEG channels only
ica = ICA(n_components=0.99,method="fastica",random_state=42,max_iter="auto")
ica.fit(raw_for_ica, picks="eeg", verbose=False)
eog_components = set()

for ch in ["EOG1", "EOG2", "EOG3"]:
    inds, scores = ica.find_bads_eog( raw_for_ica, ch_name=ch,measure='correlation',threshold=0.8,verbose=False)
    eog_components.update(inds)

ica.exclude = sorted(eog_components)

print("EOG-related components:", ica.exclude)
print("Total ICA components:", ica.n_components_)
inds, scores = ica.find_bads_eog(raw_for_ica,ch_name="EOG2",measure='correlation',threshold=0.8,verbose=False)
print("Detected components:", inds)
print("Correlation scores:", scores)
ica.plot_components()
ica.plot_scores(scores)
plt.show()
# From the correlation scores and spatial distribution, we can see that for this specific run ICA000 is most likely an EOG artifact. So it should be removed
ica.plot_properties(raw_for_ica, picks=[0])
plt.show()
ica.exclude = [0]
raw_clean = ica.apply(raw.copy())
print("Excluded components:", ica.exclude)

X_list = []
y_list = []
metadata_rows = []
ica_log = []

for subject in subjects:
    data = dataset.get_data(subjects=[subject])

    for session_name, runs in data[subject].items():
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
            ica_log.append({"subject": subject,"session": session_name,"run": run_name,"n_components": ica.n_components_,"excluded": str(ica.exclude),"n_excluded": len(ica.exclude)})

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
                metadata_rows.append({"subject": subject,"session": session_name,"run": run_name,"label": int(label)})

    print(f"Subject {subject} processed")

#Combine all runs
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

assert X.shape == (5184, 22, 480)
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
# Subject 6 and 9 appear to have the most faulty epochs

# # The class distributions are still mostly even so we don't need to change our baseline
# from pathlib import Path
# import numpy as np

# output_dir = Path("/content/processed")
# output_dir.mkdir(parents=True, exist_ok=True)

# np.savez_compressed(output_dir / "bnci_ica_notch50_120hz.npz", X=X, y=y)

# metadata.to_csv(output_dir / "bnci_metadata.csv", index=False)
# ica_log.to_csv(output_dir / "bnci_ica_log.csv", index=False)
# rejected_metadata.to_csv(output_dir / "bnci_rejected_epochs.csv", index=False)

# print("Saved files:")
# print([f.name for f in output_dir.iterdir()])
# import shutil

# # shutil.make_archive("/content/bnci_preprocessed", "zip", "/content/processed")
# # files.download("/content/bnci_preprocessed.zip")
