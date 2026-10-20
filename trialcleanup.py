import numpy as np
import mne
from moabb.datasets import BNCI2014_001

# 1. Initialize dataset
dataset = BNCI2014_001()
subject_ids = dataset.subject_list

# PUT DATA THROUGH HIGH-PASS FILTER

# TODO split data into three sections before pre-processing

# Access the dataset-specific event mapping dictionary
# {'left_hand': 1, 'right_hand': 2, 'feet': 3, 'tongue': 4}
event_id_dict = dataset.event_id

# Dictionary to hold the finalized Epochs for each subject
all_subjects_cz_epochs = {}

for subj in subject_ids:
    print(f"\n--- Processing Subject {subj} ---")
    subject_data = dataset.get_data(subjects=[subj])[subj]
    
    # Store epochs per session for the subject
    subject_epochs_list = []
    
    for session_name, runs in subject_data.items():
        print(f"Processing {session_name}...")
        
        # Concatenate runs and load to RAM
        raw_list = [raw_run for raw_run in runs.values()]
        raw = mne.concatenate_raws(raw_list) # concatenate runs for a single subject
        raw.load_data()
        
        # Pre-processing: Filter data (Crucial for ICA stability)
        raw.filter(l_freq=1.0, h_freq=40.0, fir_design='firwin', verbose=False)
        #TODO check if this is correct
        
        # Pre-processing: Artifact Rejection via ICA
        ica = mne.preprocessing.ICA(n_components=25, random_state=42, method='picard', verbose=False)
        ica.fit(raw, picks=['eeg', 'eog'], verbose=False)
        eog_indices, _ = ica.find_bads_eog(raw, ch_name='EOG1', threshold=2.5, verbose=False)
        #TODO FIGURE OUT FOR OTHER EOG CHANNELS
        ica.exclude = eog_indices
        raw_cleaned = ica.apply(raw.copy(), verbose=False)
        
        # Isolate the Cz EEG channel
        cz_raw = raw_cleaned.pick(['Cz']) # Add other channels to scale, C1 and C2
        
        # 2. Extract Events from the MOABB Annotations
        # This converts the metadata markers into an event matrix (sample timestamp, trigger, event_id)
        events, event_id = mne.events_from_annotations(cz_raw, event_id=event_id_dict, verbose=False)
        
        # 3. Define the Epoch Time Window
        # tmin=0.0 means the epoch starts exactly at the cue timestamp.
        # tmax=4.0 captures the 4 seconds of active motor imagery.
        tmin, tmax = -1.0, 4.0
        
        # 4. Create the Epochs Object
        epochs = mne.Epochs(
            cz_raw, 
            events=events, 
            event_id=event_id, 
            tmin=tmin, 
            tmax=tmax, 
            baseline=(-1.0, 0.0),       # Set to None if you do not want to baseline-correct relative to the cue window
            preload=True,        # Load segments into memory immediately
            reject=None,         # Adjust or append peak-to-peak thresholds here if needed
            verbose=False
        )
        
        subject_epochs_list.append(epochs)
        print(f"Successfully epoched {len(epochs)} motor imagery trials for {session_name}.")
    
    # Concatenate sessions to get a unified Epochs object for the entire subject
    # TODO THIS DOES NOT WORK FIX
    all_subjects_cz_epochs[f"sub-{subj}"] = mne.concatenate_epochs(subject_epochs_list)

print("\n--- Epoching Pipeline Completed for All Subjects! ---")

# To access individual subject data
subject_1_data = all_subjects_cz_epochs["sub-1"].get_data()

