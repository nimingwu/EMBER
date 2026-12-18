chan_order = ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3',
                'F1', 'F2', 'F4', 'F6', 'F8', 'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 
                'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 'C3', 'C1',
                'Cz', 'C2', 'C4', 'C6', 'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 
                'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P7', 'P5', 'P3', 'P1',
                'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
                'O1', 'Oz', 'O2']

def epoching(args, data_part, seed):
    """Build epoched EEG from the raw recordings and sort trials per image.

    Converts each session's raw EEG to MNE form, selects channels, epochs,
    applies baseline correction and resamples, then groups the repetitions of
    each session by image condition.

    Parameters
    ----------
    args : Namespace
        Input arguments.
    data_part : str
        'test' or 'training' data partitions.
    seed : int
        Random seed.

    Returns
    -------
    epoched_data : list of float
        Epoched EEG data.
    img_conditions : list of int
        Unique image conditions of the epoched and sorted EEG data.
    ch_names : list of str
        EEG channel names.
    times : float
        EEG time points.

    """

    import os
    import mne
    import numpy as np
    from sklearn.utils import shuffle


    epoched_data = []
    img_conditions = []
    for s in range(args.n_ses):


        eeg_dir = os.path.join('sub-'+ format(args.sub,'02'), 
                         'ses-'+format(s+1,'02'), 'raw_eeg_'+
                         data_part+'.npy')
        eeg_data = np.load(os.path.join(args.project_dir, eeg_dir),
            allow_pickle=True).item()
        ch_names = eeg_data['ch_names']
        sfreq = eeg_data['sfreq']
        ch_types = eeg_data['ch_types']
        eeg_data = eeg_data['raw_eeg_data']

        info = mne.create_info(ch_names, sfreq, ch_types)
        raw = mne.io.RawArray(eeg_data, info)

        del eeg_data


        events = mne.find_events(raw, stim_channel='stim')






        raw.pick_channels(chan_order, ordered=True)

        idx_target = np.where(events[:,2] == 99999)[0]
        events = np.delete(events, idx_target, 0)




        
        epochs = mne.Epochs(raw, events, tmin=-.2, tmax=1.0, baseline=(None,0),
			preload=True)
        


        del raw

        if args.sfreq < 1000:
            epochs.resample(200)
        ch_names = epochs.info['ch_names']
        times = epochs.times


        data = epochs.get_data(units='uV')
        events = epochs.events[:,2]
        img_cond = np.unique(events)
        del epochs

        if data_part == 'test':
            max_rep = 20
        else:
            max_rep = 2


        sorted_data = np.zeros((len(img_cond),max_rep,data.shape[1],
            data.shape[2]))
        for i in range(len(img_cond)):

            idx = np.where(events == img_cond[i])[0]

            idx = shuffle(idx, random_state=seed, n_samples=max_rep)
            sorted_data[i] = data[idx]
        del data
        epoched_data.append(sorted_data[:, :, :, 40:])
        img_conditions.append(img_cond)
        del sorted_data


    return epoched_data, img_conditions, ch_names, times


def mvnn(args, epoched_test, epoched_train):
    """Whiten the EEG data per session with multivariate noise normalization.

    Computes the covariance of each image condition, averages it across
    conditions and data partitions, and multiplies the data by the inverse
    square root of the resulting covariance matrix.

    Parameters
    ----------
    args : Namespace
        Input arguments.
    epoched_test : list of floats
        Epoched test EEG data.
    epoched_train : list of floats
        Epoched training EEG data.

    Returns
    -------
    whitened_test : list of float
        Whitened test EEG data.
    whitened_train : list of float
        Whitened training EEG data.

    """

    import numpy as np
    from tqdm import tqdm
    from sklearn.discriminant_analysis import _cov
    import scipy


    whitened_test = []
    whitened_train = []
    for s in range(args.n_ses):
        session_data = [epoched_test[s], epoched_train[s]]




        sigma_part = np.empty((len(session_data),session_data[0].shape[2],
            session_data[0].shape[2]))
        for p in range(sigma_part.shape[0]):


            sigma_cond = np.empty((session_data[p].shape[0],
                session_data[0].shape[2],session_data[0].shape[2]))
            for i in tqdm(range(session_data[p].shape[0])):
                cond_data = session_data[p][i]


                if args.mvnn_dim == "time":
                    sigma_cond[i] = np.mean([_cov(cond_data[:,:,t],
                        shrinkage='auto') for t in range(cond_data.shape[2])],
                        axis=0)


                elif args.mvnn_dim == "epochs":
                    sigma_cond[i] = np.mean([_cov(np.transpose(cond_data[e]),
                        shrinkage='auto') for e in range(cond_data.shape[0])],
                        axis=0)

            sigma_part[p] = sigma_cond.mean(axis=0)



        sigma_tot = sigma_part[1]

        sigma_inv = scipy.linalg.fractional_matrix_power(sigma_tot, -0.5)


        whitened_test.append(np.reshape((np.reshape(session_data[0], (-1,
            session_data[0].shape[2],session_data[0].shape[3])).swapaxes(1, 2)
            @ sigma_inv).swapaxes(1, 2), session_data[0].shape))
        whitened_train.append(np.reshape((np.reshape(session_data[1], (-1,
            session_data[1].shape[2],session_data[1].shape[3])).swapaxes(1, 2)
                @ sigma_inv).swapaxes(1, 2), session_data[1].shape))


    return whitened_test, whitened_train


def save_prepr(args, whitened_test, whitened_train, img_conditions_train,
    ch_names, times, seed, whitened):
    """Merge all sessions and save the test and training EEG partitions.

    The data is reshaped to image conditions x EEG repetitions x EEG channels x
    EEG time points, its repetitions are shuffled across sessions, and both
    partitions are pickled.

    Parameters
    ----------
    args : Namespace
        Input arguments.
    whitened_test : list of float
        Whitened test EEG data.
    whitened_train : list of float
        Whitened training EEG data.
    img_conditions_train : list of int
        Unique image conditions of the epoched and sorted train EEG data.
    ch_names : list of str
        EEG channel names.
    times : float
        EEG time points.
    seed : int
        Random seed.

    """

    import numpy as np
    from sklearn.utils import shuffle
    import os
    import pickle


    for s in range(args.n_ses):
        if s == 0:
            merged_test = whitened_test[s]
        else:
            merged_test = np.append(merged_test, whitened_test[s], 1)
    del whitened_test

    idx = shuffle(np.arange(0, merged_test.shape[1]), random_state=seed)
    merged_test = merged_test[:,idx]

    test_dict = {
        'preprocessed_eeg_data': merged_test,
        'ch_names': ch_names,
        'times': times
    }
    del merged_test

    if whitened:
        save_dir = os.path.join(args.project_dir,
            f'preprocessed_bc_whitened', 'sub-'+format(args.sub,'02'))
    else:
        save_dir = os.path.join(args.project_dir,
            f'preprocessed_bc', 'sub-'+format(args.sub,'02'))
    file_name_test = 'preprocessed_eeg_test.npy'
    file_name_train = 'preprocessed_eeg_training.npy'

    if os.path.isdir(save_dir) == False:
        os.makedirs(save_dir)

    save_pic = open(os.path.join(save_dir, file_name_test), 'wb')
    pickle.dump(test_dict, save_pic, protocol=4)
    save_pic.close()
    del test_dict


    for s in range(args.n_ses):
        if s == 0:
            white_data = whitened_train[s]
            img_cond = img_conditions_train[s]
        else:
            white_data = np.append(white_data, whitened_train[s], 0)
            img_cond = np.append(img_cond, img_conditions_train[s], 0)
    del whitened_train, img_conditions_train


    merged_train = np.zeros((len(np.unique(img_cond)), white_data.shape[1]*2,
        white_data.shape[2],white_data.shape[3]))
    for i in range(len(np.unique(img_cond))):

        idx = np.where(img_cond == i+1)[0]
        for r in range(len(idx)):
            if r == 0:
                ordered_data = white_data[idx[r]]
            else:
                ordered_data = np.append(ordered_data, white_data[idx[r]], 0)
        merged_train[i] = ordered_data

    idx = shuffle(np.arange(0, merged_train.shape[1]), random_state=seed)
    merged_train = merged_train[:,idx]

    train_dict = {
        'preprocessed_eeg_data': merged_train,
        'ch_names': ch_names,
        'times': times
    }
    del merged_train

    if os.path.isdir(save_dir) == False:
        os.makedirs(save_dir)


    save_pic = open(os.path.join(save_dir, file_name_train), 'wb')
    pickle.dump(train_dict, save_pic, protocol=4)
    save_pic.close()
    del train_dict
