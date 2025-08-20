from .base import DataBase
import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Subset, ConcatDataset
import hydra
import numpy as np
import cv2
import os


def sharpen(img):
    kernel = np.array([[-.25,-.25,-.25], [-.25,3,-.25], [-.25,-.25,-.25]])
    img = cv2.filter2D(img, -1, kernel)
    return img


def increase_contrast(img):
    # https://stackoverflow.com/questions/39308030/how-do-i-increase-the-contrast-of-an-image-in-python-opencv
    lab= cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    # Applying CLAHE to L-channel
    # feel free to try different values for the limit and grid size:
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(3,3))
    cl = clahe.apply(l_channel)
    # merge the CLAHE enhanced L-channel with the a and b channel
    limg = cv2.merge((cl,a,b))
    # Converting image from LAB Color model to BGR color space
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return enhanced_img

kernel = np.ones((3, 3), np.uint8)
style_to_function = {
        'dilate': lambda im: cv2.dilate(im, kernel, iterations=1),
        'sharpen': sharpen,
        'contrast': increase_contrast,
        'erode': lambda im: cv2.erode(im, np.ones((2, 2), np.uint8), iterations=1),
        'gradient': lambda im: cv2.morphologyEx(im, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)),
        'identity': lambda im: im,
    }

class INRData(DataBase):
    def __init__(self, cfg, **kwargs):
        super(INRData, self).__init__(cfg, **kwargs)

        data_tfm = transforms.Compose([
            transforms.Lambda(np.array),
            transforms.Lambda(style_to_function[cfg.style]),
            transforms.ToTensor(),
            transforms.Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))
        ])

        # data path is directory of siren path
        data_path = os.path.dirname(cfg.dataset.siren_path)
        # self.dset = SirenAndOriginalDataset(self.cfg.siren_path, self.cfg.prefix, data_path, data_tfm=data_tfm)
        dset = hydra.utils.instantiate(cfg.dataset, data_path=data_path, data_tfm=data_tfm)

        total_len = len(dset)
        train_end = int(cfg.split_ratios[0] * total_len)
        val_end = train_end + int(cfg.split_ratios[1] * total_len)
        self._train_indices = range(0, train_end)
        self._val_indices = range(train_end, val_end)
        self._test_indices = range(val_end, total_len)

        self.trainset = Subset(dset, self._train_indices)
        self.valset = Subset(dset, self._val_indices)
        self.testset = Subset(dset, self._test_indices)

        if cfg.extra_aug > 0:
            aug_dsets = []
            for i in range(cfg.extra_aug):
                aug_dsets.append(hydra.utils.instantiate(cfg.dataset, data_path=data_path, data_tfm=data_tfm, siren_prefix=f"randinit_smaller_aug{i}", split="train"))
            self.trainset = ConcatDataset([self.trainset] + aug_dsets)

        # Train indices are in range(0, len(self.trainset)), excluding val and test indices
        self._train_indices = list(set(range(0, len(self.trainset))) - set(self._val_indices) - set(self._test_indices))

        print(f"Train dataset size: {len(self._train_indices)}")
        print(f"Validation dataset size: {len(self._val_indices)}")
        print(f"Test dataset size: {len(self._test_indices)}")

    @property
    def train_dataset(self):
        return self.trainset

    @property
    def val_dataset(self):
        return self.valset

    @property
    def test_dataset(self):
        return self.testset
