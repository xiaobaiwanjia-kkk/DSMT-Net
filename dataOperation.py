import math
import os
import random

import scipy.io as sio
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

class HSIdata():

    def __init__(self,data_path,windowSize,device):
        # patchdata, data_spectrum, patchlabel, avg_prior_target_patch, avg_prior_target_spectrum, data_3d, gt = self.loatHSIdata(data_path,windowSize)
        data_spectrum, patchlabel, avg_prior_target_spectrum, data_3d, gt = self.loatHSIdata(data_path,windowSize)
        self.label = patchlabel
        self.data_2d = data_spectrum
        self.prior_target_spectrum = avg_prior_target_spectrum
        self.data_3d = data_3d
        self.gt = gt

        label1 = torch.IntTensor(self.label).to(device)
        data_2d1 = torch.FloatTensor(self.data_2d).to(device)
        prior_target_spectrum1 = torch.FloatTensor(self.prior_target_spectrum).to(device)
        data_3d1 = torch.FloatTensor(self.data_3d).to(device)
        gt1 = torch.IntTensor(self.gt).to(device)


        self.label_tensor = label1.to(device)
        self.data_2d_tensor = data_2d1.to(device)
        self.prior_target_spectrum_tensor = prior_target_spectrum1.to(device)
        self.data_3d_tensor = data_3d1.to(device)
        self.gt_tensor = gt1.to(device)


    def loatHSIdata(self,data_path,windowSize):
        mat_contents = sio.loadmat(data_path)
        HSI_data_origin = mat_contents['data'].astype(float)
        [h, w, bands] = HSI_data_origin.shape

        data_2d = np.reshape(HSI_data_origin, [h * w, bands])
        data_spectrum = (data_2d - np.min(data_2d)) / (np.max(data_2d) - np.min(data_2d))
        data_3d = np.reshape(data_spectrum, [h, w, bands])

        gt = mat_contents['map'].astype(int)
        index_target = np.where(gt == 1)
        target_spectrum = data_3d[index_target]
        avg_target_spectrum = np.mean(target_spectrum, axis=0)
        avg_target_spectrum = np.expand_dims(avg_target_spectrum, axis=-1)
        avg_prior_target_spectrum = avg_target_spectrum.T
        label = gt.reshape(-1)
        return data_spectrum,label,avg_prior_target_spectrum,data_3d,gt


    def createImageCubes(self,data_original, gt, windowSize=7):
        margin = int((windowSize - 1) / 2)
        zeroPadded_data = self.padWithZeros(data_original, margin=margin)

        patchesData = np.zeros(
            (data_original.shape[0] * data_original.shape[1], windowSize, windowSize, data_original.shape[2]))

        patchesLabels = np.zeros((data_original.shape[0] * data_original.shape[1]))
        patchIndex = 0
        for x in range(gt.shape[0]):
            for y in range(gt.shape[1]):
                patch = zeroPadded_data[x: x + margin + 1 + margin,
                        y: y + margin + 1 + margin]
                patchesData[patchIndex, :, :, :] = patch
                patchesLabels[patchIndex] = gt[x][y]
                patchIndex = patchIndex + 1

        return patchesData, patchesLabels


    def createTargetCubes(self, data_original, gt, windowSize=7):
        
        margin = int((windowSize - 1) / 2)
        zeroPadded_data = self.padWithZeros(data_original, margin=margin)
        # split patches
        target_nums = np.where(gt == 1)
        patchesData = np.zeros((len(target_nums[0]), windowSize, windowSize, data_original.shape[2]))
        # patchesLabels = np.ones((len(target_nums[0])))
        patchIndex = 0
        for i in range(len(target_nums[0])):
            patch = zeroPadded_data[target_nums[0][i]: target_nums[0][i] + margin + 1 + margin,
                    target_nums[1][i]: target_nums[1][i] + margin + 1 + margin]
            patchesData[patchIndex, :, :, :] = patch
            patchIndex = patchIndex + 1
        # return torch.from_numpy(patchesData), torch.from_numpy(patchesLabels)
        return torch.from_numpy(patchesData)


    def padWithZeros(self, X, margin=3):
        newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
        x_offset = margin
        y_offset = margin
        newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
        return newX


    def getCenterTargetSpectrum(self,tensor, patchSize):
        index = (patchSize - 1) // 2
        center_pixel_spectrum = tensor[:, index, index]
        return center_pixel_spectrum.unsqueeze(0)


def data_loader(prior_target, gen_target, selected_back, device):
    """
    构造 TripletDataset 用的数据对。
    入口处强制对齐 gen_target 与 selected_back 的波段数，避免上下游不一致导致 cat 失败。
    """

    # ==================== ★ 统一波段数 ====================
    def _to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    gen_arr  = _to_numpy(gen_target)
    back_arr = _to_numpy(selected_back)

    print(f"[data_loader] 输入 gen_target.shape   = {gen_arr.shape}")
    print(f"[data_loader] 输入 selected_back.shape= {back_arr.shape}")

    # 若背景是 [bands, N] 转置形态，先转回来
    if back_arr.ndim == 2 and gen_arr.ndim == 2:
        if back_arr.shape[0] != gen_arr.shape[0] and back_arr.shape[1] == gen_arr.shape[0]:
            back_arr = back_arr.T
            print(f"[data_loader] 背景已转置 -> {back_arr.shape}")

    # 统一波段数（最后一维）
    L = min(gen_arr.shape[-1], back_arr.shape[-1])
    gen_arr  = gen_arr[..., :L]
    back_arr = back_arr[..., :L]

    print(f"[data_loader] 对齐后波段数={L}, "
          f"gen={gen_arr.shape}, back={back_arr.shape}")

    prior_target  = torch.FloatTensor(np.asarray(prior_target)).to(device)
    gen_target    = torch.FloatTensor(gen_arr).to(device)
    selected_back = torch.FloatTensor(back_arr).to(device)
    # ======================================================

    sim_label   = torch.unsqueeze(
        torch.ones(gen_target.shape[0]).to(prior_target.device), dim=1)
    disim_label = torch.unsqueeze(
        torch.zeros(selected_back.shape[0]).to(prior_target.device), dim=1)

    trainLabel = torch.cat((sim_label.to(torch.int), disim_label.to(torch.int)), dim=0)

    # 兜底：确保两者都是 2D (B, L)
    if gen_target.dim() == 3 and gen_target.size(1) == 1:
        gen_target = gen_target.squeeze(1)
    if selected_back.dim() == 3 and selected_back.size(1) == 1:
        selected_back = selected_back.squeeze(1)

    assert gen_target.dim() == 2 and selected_back.dim() == 2, \
        f"cat 前必须是 2D: gen={tuple(gen_target.shape)}, back={tuple(selected_back.shape)}"
    assert gen_target.size(1) == selected_back.size(1), \
        f"波段数不一致: gen={gen_target.size(1)}, back={selected_back.size(1)}"

    trainData = torch.cat((gen_target, selected_back), dim=0)  # (N_gen+N_back, L)
    train_data = Data_set(trainData, trainLabel)

    return train_data

class Data_set(Dataset):

    def __init__(self,data,label):
        self.data = data
        self.labels = label
        assert len(self.data) == len(self.labels), "Data and labels should have the same length"

        self.data_with_label_1 = [d for d, l in zip(self.data, self.labels) if l == 1]
        self.data_with_label_0 = [d for d, l in zip(self.data, self.labels) if l == 0]

        self.num_pos = len(self.data_with_label_1)
        self.num_neg = len(self.data_with_label_0)

    def __len__(self):

        return len(self.data_with_label_1)

    def __getitem__(self, index):

        positive = self.data_with_label_1[index]
        negative_index = random.randint(0, len(self.data_with_label_0) - 1)
        negative = self.data_with_label_0[negative_index]

        return positive, negative


def mixup_generate_sample(prior_target,selected_pixel,num,alpha):
    mixed_targetes = []
    mult = int(num/selected_pixel.shape[0])

    torch.manual_seed(999)
    R = np.random.beta(alpha,alpha,mult)
    R = R.astype(np.float32)
    R = torch.from_numpy(R).to(prior_target.device)
    R = torch.unsqueeze(R, dim=1)

    for a in R:
        mixed_targetes.append(torch.add(torch.mul(a,prior_target),torch.mul((1-a),selected_pixel)))
    mixed_targetes = torch.stack(mixed_targetes,dim=0)
    mixed_targetes = torch.reshape(mixed_targetes,(-1,mixed_targetes.shape[2]))

    return mixed_targetes
