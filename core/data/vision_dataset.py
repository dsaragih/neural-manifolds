import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import TensorDataset, Dataset

from .base import DataBase
import torch
from os.path import join
import numpy as np
from wilds.datasets.camelyon17_dataset import Camelyon17Dataset
import os.path
from typing import Union, Tuple

def split_dataset_fn(dataset: Dataset, num_samples: int, random_seed: int = 42) -> Tuple[Dataset, Dataset]:
    # noinspection PyTypeChecker
    return torch.utils.data.random_split(dataset, [num_samples, len(dataset) - num_samples],
                        generator=torch.Generator().manual_seed(random_seed))

class QuantizedCamelyonDataset(Dataset):
    def __init__(self, root_dir, split, transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.labels = torch.load(os.path.join(root_dir, split, 'labels.pt'))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        data = torch.load(os.path.join(self.root_dir, self.split, f'{index}.pt'))
        img = torch.dequantize(data) / 255

        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[index]


def download_camelyon(root_dir):
    Camelyon17Dataset(root_dir=root_dir, download=True)

class VisionData(DataBase):
    def __init__(self, cfg, **kwargs):
        super(VisionData, self).__init__(cfg, **kwargs)

        """
        init data for classification task
        we firstly load the dataset and then define the transform for the dataset
        args:
            cfg: the config file
        
        cfg args:
            data_root: the root path of the dataset
            dataset: the dataset name
            batch_size: the batch size
            num_workers: the number of workers
            
        """
        self.root = getattr(self.cfg, 'data_root', './data')
        self.val_data_root = getattr(self.cfg, 'valid_data_root', None)
        if self.val_data_root is None:
            self.val_data_root = self.root
        self.dataset = getattr(self.cfg, 'dataset', 'cifar10')
        self.model_for_data = self.cfg["model"]
        self.corruption_level = getattr(self.cfg, 'corruption_level', 0)

        # For detectron experiments
        self.n_Q_samples = getattr(self.cfg, 'n_Q_samples', None)
        self.seed = getattr(self.cfg, 'seed', 42)

        # Define corruption transforms based on corruption_level
        if self.corruption_level == 0:
            self.corruption_transform = transforms.Lambda(lambda x: x)
        elif self.corruption_level == 1:
            self.corruption_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
            ])
        elif self.corruption_level == 2:
            self.corruption_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ])
        elif self.corruption_level >= 3:
            self.corruption_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                transforms.RandomErasing(p=0.5, scale=(0.2, 0.5), ratio=(0.3, 3.3)),
            ])
        else:
            raise ValueError(f"Invalid corruption level: {self.corruption_level}")
        print(f"Corruption level set to {self.corruption_level} with transform: {self.corruption_transform}")

    @property
    def train_transform(self):
        train_transform = {

            'resnet18':{
                'cifar10': transforms.Compose(
                                                 [
                                                     transforms.RandomCrop(32, padding=4),
                                                     transforms.RandomHorizontalFlip(),
                                                     transforms.ToTensor(),
                                                     transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                                          (0.2023, 0.1994, 0.2010)),
                                                 ]),
                'cifar100': transforms.Compose([
                        transforms.RandomCrop(32, padding=4),
                        transforms.RandomHorizontalFlip(),
                        transforms.RandomRotation(15),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                                            (0.2673342858792401, 0.2564384629170883, 0.27615047132568404))
                    ]),
                'stl': transforms.Compose(
                            [
                                transforms.RandomCrop(96, padding=4),
                                transforms.RandomHorizontalFlip(),
                                transforms.ToTensor(),
                                transforms.Normalize((0.5, 0.5, 0.5),
                                                    (0.5, 0.5, 0.5)),
                            ]),
                'mnist': transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307), (0.3081))
                ]),
                'fashionmnist': transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.2860,), (0.3530,))
                ]),
            },

            'vit-base':
            {
                'cifar10': transforms.Compose([
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                ]),
                'cifar100': transforms.Compose([
                        transforms.RandomResizedCrop(224),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                    ]),
                'stl':transforms.Compose([
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]),
                'mnist': transforms.Compose([
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307), (0.3081))
                ]),
                'fashionmnist': transforms.Compose([
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.2860,), (0.3530,))
                ]),
            },
            'convnext-tiny':
            {
                'cifar10': transforms.Compose([
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                ]),
                'cifar100': transforms.Compose([
                        transforms.RandomResizedCrop(224),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                    ]),
                'stl':transforms.Compose([
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]),
                'mnist': transforms.Compose([
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307), (0.3081))
                ]),
                'fashionmnist': transforms.Compose([
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.2860,), (0.3530,))
                ]),
            },
            'cnn1':
            {
                'mnist': transforms.Compose([
                        # transforms.RandomResizedCrop(28),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307), (0.3081))
                    ]),
                'fashionmnist': transforms.Compose([
                        # transforms.RandomResizedCrop(28),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.2860,), (0.3530,))
                    ]),
            },
            'cnn2':
            {
                'mnist': transforms.Compose([
                        # transforms.RandomResizedCrop(28),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307), (0.3081))
                    ]),
                'fashionmnist': transforms.Compose([
                        # transforms.RandomResizedCrop(28),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.2860,), (0.3530,))
                    ]),
            },
            'cnn3':
            {
                'cifar10': transforms.Compose([
                    transforms.RandomResizedCrop(32),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                ]),

                'mnist': transforms.Compose([
                        transforms.Resize(32),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307), (0.3081))
                    ]),
                'fashionmnist': transforms.Compose([
                        transforms.Resize(32),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.2860,), (0.3530,))
                    ]),
                'stl': transforms.Compose([
                        transforms.RandomResizedCrop(32),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                    ]),
                'cifar100': transforms.Compose([
                transforms.RandomResizedCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                ]),
            }
        }
        return train_transform[self.model_for_data][self.dataset]

    @property
    def val_transform(self):
        test_transform = {
            
            'resnet18':{
                'cifar10': transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                ]),
                'cifar100': transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                                            (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)),
                    ]),
                'stl': transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]),
                'mnist': transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307), (0.3081))
                ]),
                'fashionmnist': transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.2860,), (0.3530,))
                ]),
            },

            'vit-base':
                {
                'cifar10': transforms.Compose([
                            transforms.Resize(256),
                            transforms.CenterCrop(224),
                            transforms.ToTensor(),
                            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                        ]),
                'cifar100': transforms.Compose([
                            transforms.Resize(256),
                            transforms.CenterCrop(224),
                            transforms.ToTensor(),
                            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                        ]),
                'mnist': transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307), (0.3081))
                    ]),
                'fashionmnist': transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize((0.2860,), (0.3530,))
                    ]),
                'stl':transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                    ])

                },
            'convnext-tiny':
                {
                'cifar10': transforms.Compose([
                            transforms.Resize(256),
                            transforms.CenterCrop(224),
                            transforms.ToTensor(),
                            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                        ]),
                'cifar100': transforms.Compose([
                            transforms.Resize(256),
                            transforms.CenterCrop(224),
                            transforms.ToTensor(),
                            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                        ]),
                'mnist': transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307), (0.3081))
                    ]),
                'fashionmnist': transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize((0.2860,), (0.3530,))
                    ]),
                'stl':transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                    ])

                },
            'cnn1':
                {
                'mnist': transforms.Compose([
                        # transforms.Resize(28),
                        # transforms.CenterCrop(28),
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307), (0.3081))
                        ]),
                'fashionmnist': transforms.Compose([
                        # transforms.Resize(28),
                        # transforms.CenterCrop(28),
                        transforms.ToTensor(),
                        transforms.Normalize((0.2860,), (0.3530,))
                        ]),
                },
            'cnn2':
                {
                'mnist': transforms.Compose([
                        transforms.Resize(28),
                        # transforms.CenterCrop(28),
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307), (0.3081))
                    ]),
                'fashionmnist': transforms.Compose([
                        transforms.Resize(28),
                        # transforms.CenterCrop(28),
                        transforms.ToTensor(),
                        transforms.Normalize((0.2860,), (0.3530,))
                    ]),
                },
            'cnn3':
                {
                    'stl': transforms.Compose([
                            transforms.Resize(32),
                            transforms.CenterCrop(32),
                            transforms.ToTensor(),
                            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                    ]),
                    'cifar10': transforms.Compose([
                        transforms.Resize(32),
                        transforms.CenterCrop(32),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                    ]),
                    'mnist': transforms.Compose([
                        transforms.Resize(32),
                        transforms.CenterCrop(32),
                        transforms.ToTensor(),
                        transforms.Normalize((0.1307), (0.3081))
                    ]),
                    'fashionmnist': transforms.Compose([
                        transforms.Resize(32),
                        transforms.CenterCrop(32),
                        transforms.ToTensor(),
                        transforms.Normalize((0.2860,), (0.3530,))
                    ]),
                    'cifar100': transforms.Compose([
                        transforms.Resize(32),
                        transforms.CenterCrop(32),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                    ])
                }
            
            
        }
        return test_transform[self.model_for_data][self.dataset]
    
    def cifar10_1(self, normalize=True, format_spec='list'):
        MEAN, STD = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        root = self.root
        data = torch.from_numpy(np.load(join(root, 'cifar10.1_v6_data.npy'), allow_pickle=False)) / 255
        data = data.permute(0, 3, 1, 2)
        if normalize:
            data = data.sub(torch.tensor(MEAN).view(3, 1, 1)).div(torch.tensor(STD).view(3, 1, 1))
        labels = np.load(join(root, 'cifar10.1_v6_labels.npy'))
        labels = torch.from_numpy(labels).long()
        if format_spec == 'tensor_dataset':
            return TensorDataset(data, labels)
        if format_spec == 'list':
            return [(d, l.item()) for d, l in zip(data, labels)]
        
    def camelyon(self, split='train', num_samples: Union[int, str] = 'all', quantized=True):
        H, W = 48, 48
        transform = transforms.Compose([transforms.Resize((H, W)), transforms.ToTensor()])
        if quantized:
            # if you've run quantize_camelyon()
            ds = QuantizedCamelyonDataset(root_dir=self.root, split=split, transform=transforms.Compose([transforms.Resize((H, W))]))
        else:
            # otherwise
            splits = {'train': 'train',
                    'val': 'id_val',
                    'harmful': 'test',
                    'not_harmful': 'val',
                    'test': 'id_val'}
            split_mapped = splits[split]
            try:
                dataset = Camelyon17Dataset(root_dir=self.root, download=False)
            except FileNotFoundError:
                download_camelyon(self.root)
                dataset = Camelyon17Dataset(root_dir=self.root, download=False)
                
            ds = dataset.get_subset(split_mapped, transform=transform)

            if split == 'val' or split == 'test':
                val, test = split_dataset_fn(ds, random_seed=0, num_samples=int(len(ds) * 0.5))
                if split == 'val':
                    ds = val
                else:
                    ds = test

        if num_samples != 'all':
            assert isinstance(num_samples, int)
            ds, _ = split_dataset_fn(ds, num_samples=num_samples, random_seed=0)

        return ds
    
    @property
    def data_cls(self):
        data_cls = {
            'cifar10': datasets.CIFAR10,
            'cifar100': datasets.CIFAR100,
            'mnist': datasets.MNIST,
            'stl': datasets.STL10,
            'fashionmnist': datasets.FashionMNIST,
            'cifar10.1': None,  # handled separately
        }
        return data_cls[self.dataset]

    @property
    def train_dataset(self):
        if self.dataset == 'cifar10.1':
            assert self.n_Q_samples is not None, "n_Q_samples must be set for cifar10.1"
            full_dataset = self.cifar10_1(normalize=True, format_spec='tensor_dataset')
            train_set, _ = split_dataset_fn(full_dataset, self.n_Q_samples, self.seed)
            return train_set
        if self.dataset == 'camelyon17':
            return self.camelyon(split='train', num_samples=50000, quantized=True)
        if self.dataset == 'camelyon17_Q':
            assert self.n_Q_samples is not None, "n_Q_samples must be set for camelyon17_Q"
            return self.camelyon(split='not_harmful', num_samples=self.n_Q_samples, quantized=True)
        
        train_transform = transforms.Compose([
            self.train_transform,
            self.corruption_transform
        ])
        if self.dataset == 'stl':
            return self.data_cls(self.root, split='train', download=True, transform=train_transform)
        return self.data_cls(self.root, train=True, download=True, transform=train_transform)

    @property
    def val_dataset(self):
        if self.dataset == 'cifar10.1':
            assert self.n_Q_samples is not None, "n_Q_samples must be set for cifar10.1"
            full_dataset = self.cifar10_1(normalize=True, format_spec='tensor_dataset')
            train_set, _ = split_dataset_fn(full_dataset, self.n_Q_samples, self.seed)
            return train_set
        if self.dataset == 'camelyon17':
            return self.camelyon(split='val', num_samples=5000, quantized=True)
        if self.dataset == 'camelyon17_Q':
            assert self.n_Q_samples is not None, "n_Q_samples must be set for camelyon17_Q"
            return self.camelyon(split='not_harmful', num_samples=self.n_Q_samples, quantized=True)
        
        val_transform = transforms.Compose([
            self.val_transform,
            self.corruption_transform
        ])
        if self.dataset == 'stl':
            return self.data_cls(self.root, split='test', download=True, transform=val_transform)
        return self.data_cls(self.val_data_root, train=False, download=True, transform=val_transform)

    @property
    def test_dataset(self):
        if self.dataset == 'cifar10.1':
            assert self.n_Q_samples is not None, "n_Q_samples must be set for cifar10.1"
            full_dataset = self.cifar10_1(normalize=True, format_spec='tensor_dataset')
            train_set, _ = split_dataset_fn(full_dataset, self.n_Q_samples, self.seed)
            return train_set
        if self.dataset == 'camelyon17':
            return self.camelyon(split='test', num_samples=1000, quantized=True)
        if self.dataset == 'camelyon17_Q':
            assert self.n_Q_samples is not None, "n_Q_samples must be set for camelyon17_Q"
            return self.camelyon(split='not_harmful', num_samples=self.n_Q_samples, quantized=True)
        
        val_transform = transforms.Compose([
            self.val_transform,
            self.corruption_transform
        ])
        if self.dataset == 'stl':
            return self.data_cls(self.root, split='test', download=True, transform=val_transform)
        return self.data_cls(self.val_data_root, train=False, download=True, transform=val_transform)