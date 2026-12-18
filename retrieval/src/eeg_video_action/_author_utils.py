"""Preprocessing functions from the EEG-Video-Action author implementation."""

import numpy as np
import mne
from numpy import linalg as LA


def EEG_normalization(data, len_seg):
    """
    Normalize the EEG data.
    Subtract data of each channel by the mean of it
    Divide data into several segments, and for each segment, divide the data matrix by its Frobenius norm.
    Inputs:
    data: EEG data D x T
    len_seg: length of the segments
    Output:
    normalized_data
    """
    _, T = data.shape
    n_blocks = T // len_seg + 1
    data_blocks = np.array_split(data, n_blocks, axis=1)
    data_zeromean = [db - np.mean(db, axis=1, keepdims=True) for db in data_blocks]
    normalized_blocks = [db / LA.norm(db) for db in data_zeromean]
    normalized_data = np.concatenate(tuple(normalized_blocks), axis=1)
    return normalized_data


def extract_highfreq(
    EEG, resamp_freqs, band=[15, 20], ch_eog=None, regression=False, normalize=True
):
    """
    EEG signals -> band-pass filter -> high-frequency signals -> Hilbert transform -> signal envelope -> low-pass filter -> down-sampled envelope -> noramalized envelope
    Inputs:
    EEG: EEG signals with original sampling rate
    resamp_freqs: resampling frequency
    band: the frequency band to be kept
    Outputs:
    envelope: the envelope of high-frequency signals
    """


    EEG_band = EEG.filter(l_freq=band[0], h_freq=band[1], picks=["eeg"])

    envelope = EEG_band.copy().apply_hilbert(picks=["eeg"], envelope=True)

    if ch_eog is not None:
        type_true = ["eog"] * len(ch_eog)
        change_type_dict = dict(zip(ch_eog, type_true))
        envelope.set_channel_types(change_type_dict)

        if regression:
            EOGweights = mne.preprocessing.EOGRegression(picks="eeg", proj=False).fit(envelope)
            envelope = EOGweights.apply(envelope, copy=False)
    envelope = envelope.resample(sfreq=resamp_freqs)
    if normalize:
        eeg_channel_indices = mne.pick_types(envelope.info, eeg=True)
        eegdata, _ = envelope[eeg_channel_indices]
        envelope._data[eeg_channel_indices, :] = EEG_normalization(eegdata, resamp_freqs * 60)
    return envelope


def preprocessing(
    file_path,
    HP_cutoff=0.5,
    AC_freqs=50,
    band=None,
    resamp_freqs=None,
    bads=[],
    eog=True,
    regression=True,
    normalize=True,
):
    """
    Preprocessing of the raw signal
    Re-reference -> Highpass filter (-> downsample)
    No artifact removal technique has been applied yet
    Inputs:
    file_path: location of the eeg dataset
    HP_cutoff: cut off frequency of the high pass filter (for removing DC components and slow drifts)
    AC_freqs: AC power line frequency
    resamp_freqs: resampling frequency (if None then resampling is not needed)
    bads: list of bad channels
    eog: if contains 4 eog channels
    regression: whether regresses eog out
    Output:
    preprocessed: preprocessed eeg
    fs: the sample frequency of the EEG signal (original or down sampled)
    """
    raw_lab = mne.io.read_raw_eeglab(file_path, preload=True)
    raw_lab.info["bads"] = bads
    fsEEG = raw_lab.info["sfreq"]

    biosemi_layout = mne.channels.read_layout("biosemi")
    ch_names_map = dict(zip(raw_lab.info["ch_names"], biosemi_layout.names))
    raw_lab.rename_channels(ch_names_map)
    montage = mne.channels.make_standard_montage("biosemi64")
    raw_lab.set_montage(montage)
    if len(bads) > 0:

        raw_lab.interpolate_bads()


    raw_lab.set_eeg_reference(ref_channels="average")

    if eog:
        misc_names = [raw_lab.info.ch_names[i] for i in mne.pick_types(raw_lab.info, misc=True)]


        type_eeg = ["eeg"] * len(misc_names)
        change_type_dict = dict(zip(misc_names, type_eeg))
        raw_lab.set_channel_types(change_type_dict)


    else:
        misc_names = None

    raw_highpass = raw_lab.copy().filter(l_freq=HP_cutoff, h_freq=None)


    raw_notch = raw_highpass.copy().notch_filter(freqs=AC_freqs)




    if resamp_freqs is not None:
        if band is not None:
            highfreq = extract_highfreq(
                raw_notch.copy(), resamp_freqs, band, misc_names, regression, normalize
            )
        else:
            highfreq = None
        raw_downsampled = raw_notch.copy().resample(sfreq=resamp_freqs)

        preprocessed = raw_downsampled
        fs = resamp_freqs
    else:
        highfreq = None
        preprocessed = raw_notch
        fs = fsEEG

    if eog:
        type_true = ["eog"] * len(misc_names)
        change_type_dict = dict(zip(misc_names, type_true))
        preprocessed.set_channel_types(change_type_dict)
    if regression:
        EOGweights = mne.preprocessing.EOGRegression(picks="eeg", proj=False).fit(preprocessed)
        preprocessed = EOGweights.apply(preprocessed, copy=False)
    if normalize:
        eeg_channel_indices = mne.pick_types(preprocessed.info, eeg=True)
        eegdata, _ = preprocessed[eeg_channel_indices]
        preprocessed._data[eeg_channel_indices, :] = EEG_normalization(eegdata, fs * 60)
    return preprocessed, fs, highfreq
