# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os
import cv2
import config
import numpy as np
import zipfile
import PIL.Image
import json
import torch
import dnnlib
from tqdm import tqdm
from natsort import natsorted
from glob import glob
from torch.utils.data import Dataset
from network import EEGFeatNet, ImageFeatNet, EEGCNNFeatNet

import torchvision.transforms as transforms
from visualizations import K_means

try:
    import pyspng
except ImportError:
    pyspng = None

























































































































































































































class EEG2ImageDataset(Dataset):
    def __init__(self, path, resolution=None, **super_kwargs):
        print(super_kwargs)
        self.dataset_path = path
        self.eegs   = []
        self.images = []
        self.labels = []
        self.class_name = []
        self.eeg_feat = []
        cls_lst = [0, 1]
        self._raw_shape = [3, config.image_height, config.image_width]
        self.resolution = config.image_height
        self.has_labels  = True
        self.label_shape = [config.projection_dim]
        self.label_dim   = config.projection_dim
        self.name        = config.dataset_name
        self.image_shape = [3, config.image_height, config.image_width]
        self.num_channels = config.input_channel
        is_cnn = config.is_cnn

        if is_cnn == False:

            self.eeg_model = EEGFeatNet(n_features=config.feat_dim, projection_dim=config.projection_dim, num_layers=config.num_layers).to(config.device)
            self.eeg_model = torch.nn.DataParallel(self.eeg_model).to(config.device)
            eegckpt   = 'eegbestckpt/eegfeat_lstm_all_0.9665178571428571.pth'
            eegcheckpoint = torch.load(eegckpt, map_location=config.device)
            self.eeg_model.load_state_dict(eegcheckpoint['model_state_dict'])
            print('Loading EEG checkpoint from previous epoch: {}'.format(eegcheckpoint['epoch']))

        else:

            self.eeg_model = EEGCNNFeatNet(input_shape=config.input_shape, n_features=config.feat_dim, projection_dim=config.projection_dim).to(config.device)
            self.eeg_model = torch.nn.DataParallel(self.eeg_model).to(config.device)
            eegckpt   = 'eegbestckpt/eegfeat_cnn_all_0.9720982142857143.pth'
            eegcheckpoint = torch.load(eegckpt, map_location=config.device)
            self.eeg_model.load_state_dict(eegcheckpoint['model_state_dict'])
            print('Loading EEG CNN checkpoint from previous epoch: {}'.format(eegcheckpoint['epoch']))


        print('loading dataset...')
        for path in tqdm(natsorted(glob(self.dataset_path))):
            loaded_array = np.load(path, allow_pickle=True)

            if is_cnn == False:
                eeg = loaded_array[1].T
            else:
                eeg = np.expand_dims(loaded_array[1].T, axis=0)
            self.eegs.append(eeg)

            img = np.float32(cv2.resize(loaded_array[0], (config.image_height, config.image_width)))
            self.images.append(np.transpose(img, (2, 0, 1)))
            self.labels.append(loaded_array[2])
            self.class_name.append(loaded_array[3])
            with torch.no_grad():
                norm = np.max(eeg) / 2.0
                eeg  = (eeg - norm) / norm
                self.eeg_feat.append(self.eeg_model(torch.from_numpy(np.expand_dims(eeg, axis=0)).to(config.device)).detach().cpu().numpy()[0])

        k_means             = K_means(n_clusters=config.n_classes)
        clustering_acc_proj = k_means.transform(np.array(self.eeg_feat), np.array(self.labels))
        print("[KMeans score Proj: {}]".format(clustering_acc_proj))

        self.eegs     = torch.from_numpy(np.array(self.eegs)).to(torch.float32)
        self.images   = torch.from_numpy(np.array(self.images)).to(torch.float32)
        self.eeg_feat = torch.from_numpy(np.array(self.eeg_feat)).to(torch.float32)
        self.labels   = torch.from_numpy(np.array(self.labels)).to(torch.int32)



    def __len__(self):
        return self.eegs.shape[0]

    def __getitem__(self, idx):
        eeg   = self.eegs[idx]
        norm  = torch.max(eeg) / 2.0
        eeg   =  ( eeg - norm ) / norm
        image = self.images[idx]
        label = self.labels[idx]
        con   = self.eeg_feat[idx]





        return image, con
    
    def get_label(self, idx):









        con = self.eeg_feat[idx]
        return con

class Image2EEG2ImageDataset(Dataset):
    def __init__(self, path, resolution=None, **super_kwargs):
        print(super_kwargs)
        self.dataset_path = path
        self.eegs   = []
        self.images = []
        self.labels = []
        self.class_name = []
        self.eeg_feat = np.array([])
        temp_images   = []
        self.subject_num = []
        cls_lst = [0, 1]
        self._raw_shape = [3, config.image_height, config.image_width]
        self.resolution = config.image_height
        self.has_labels  = True
        self.label_shape = [config.projection_dim]
        self.label_dim   = config.projection_dim
        self.name        = config.dataset_name
        self.image_shape = [3, config.image_height, config.image_width]
        self.num_channels = config.input_channel

        self.preprocess = transforms.Compose([
                            transforms.ToTensor(),
                            transforms.Resize(256),
                            transforms.CenterCrop(224),
                            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                          ])











        self.image_model     = ImageFeatNet(projection_dim=config.projection_dim).to(config.device)
        self.image_model     = torch.nn.DataParallel(self.image_model).to(config.device)
        ckpt_path = 'imageckpt/eegfeat_all_0.6875.pth'
        checkpoint = torch.load(ckpt_path, map_location=config.device)
        self.image_model.load_state_dict(checkpoint['model_state_dict'])
        print('Loading Image checkpoint from previous epoch: {}'.format(checkpoint['epoch']))


        print('loading dataset...')
        for path in tqdm(natsorted(glob(self.dataset_path))):
            loaded_array = np.load(path, allow_pickle=True)

            self.eegs.append(loaded_array[1].T)

            self.images.append(np.transpose(np.float32(cv2.resize(loaded_array[0], (config.image_height, config.image_width))), (2, 0, 1)))
            self.labels.append(loaded_array[2])
            self.class_name.append(loaded_array[3])
            self.subject_num.append(loaded_array[4])

            img = np.float32(loaded_array[0])
            img = self.preprocess( img ).numpy()
            c   = np.zeros(shape=(config.n_subjects,), dtype=np.float32)
            c[loaded_array[4]-1] = 1.0
            c 	= np.expand_dims( np.expand_dims(c, axis=-1), axis=-1 )
            c 	= np.tile(c, (1, img.shape[1], img.shape[2]))
            img = np.concatenate([img, c], axis=0)
            temp_images.append(img)
        
        temp_images = torch.from_numpy(np.array(temp_images)).to(torch.float32)
        for idx in tqdm(range(0, temp_images.shape[0], 256)):
            batch_images = temp_images[idx:idx+256].to(config.device)
            with torch.no_grad():
                feat  = (self.image_model(batch_images)).detach().cpu().numpy()
            self.eeg_feat = np.concatenate((self.eeg_feat, feat), axis=0) if self.eeg_feat.size else feat
        
        print(self.eeg_feat.shape)
        
        k_means             = K_means(n_clusters=config.n_classes)
        clustering_acc_proj = k_means.transform(np.array(self.eeg_feat), np.array(self.labels))
        print("[Test KMeans score Proj: {}]".format(clustering_acc_proj))

        self.eegs        = torch.from_numpy(np.array(self.eegs)).to(torch.float32)
        self.images      = torch.from_numpy(np.array(self.images)).to(torch.float32)
        self.eeg_feat    = torch.from_numpy(np.array(self.eeg_feat)).to(torch.float32)
        self.labels      = torch.from_numpy(np.array(self.labels)).to(torch.int32)
        self.subject_num = torch.from_numpy(np.array(self.subject_num)).to(torch.int32)



    def __len__(self):
        return self.eegs.shape[0]

    def __getitem__(self, idx):
        eeg   = self.eegs[idx]
        norm  = torch.max(eeg) / 2.0
        eeg   =  ( eeg - norm ) / norm
        image = self.images[idx]
        label = self.labels[idx]
        con   = self.eeg_feat[idx]





        return image, con
    
    def get_label(self, idx):









        con = self.eeg_feat[idx]
        return con