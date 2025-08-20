import torchvision.transforms as transforms
import torchvision.datasets as datasets
from .base import DataBase


class VisionData(DataBase):
    def __init__(self, cfg, transform: transforms.Compose | None = None, **kwargs):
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
        super(VisionData, self).__init__(cfg, **kwargs)
        self.root = getattr(self.cfg, "data_root", "./data")
        self.dataset = getattr(self.cfg, "dataset", "cifar10")
        self.custom_transform = transform
        self.corruption = kwargs.get("corruption", False)
        print(f"The corruption config is set to {self.corruption}.")

    @property
    def train_transform(self):
        train_transform = {
            "cifar10": transforms.Compose(
                [
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                ]
            ),
            "cifar100": transforms.Compose(
                [
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(15),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        (0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                        (0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
                    ),
                ]
            ),
            # The transforms are taken from the model zoo paper codebase (https://github.com/ModelZoos/ModelZooDataset/blob/main/code/zoo_generators/)
            # These are not used in the model retrieval setting. Added only to avoid errors
            "mnist": transforms.Compose(
                [transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.1307), (0.3081))]
            ),
            "fashionmnist": transforms.Compose(
                [transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))]
            ),
            "usps": transforms.Compose(
                [
                    # resize to expected size of small cnn
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,)),
                ]
            ),
            "svhn": transforms.Compose(
                [
                    transforms.Grayscale(num_output_channels=1),
                    transforms.CenterCrop(size=32),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,)),
                ]
            ),
            "stl": transforms.Compose(
                [
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            ),
            "kmnist": transforms.Compose(
                [transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.1307), (0.3081))]
            ),
            "emnist": transforms.Compose(
                [transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.5), (0.5))]
            ),
        }
        return self.custom_transform or train_transform[self.dataset]

    @property
    def val_transform(self):
        test_transform = {
            "cifar10": transforms.Compose(
                [
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
                ]
            ),
            "cifar100": transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(
                        (0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                        (0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
                    ),
                ]
            ),
            # The transforms are taken from the model zoo paper codebase (https://github.com/ModelZoos/ModelZooDataset/blob/main/code/zoo_generators/)
            "mnist": transforms.Compose(
                [transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.1307), (0.3081))]
            ),
            "fashionmnist": transforms.Compose(
                [transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))]
            ),
            "usps": transforms.Compose(
                [
                    # resize to expected size of small cnn
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,)),
                ]
            ),
            "svhn": transforms.Compose(
                [
                    transforms.Grayscale(num_output_channels=1),
                    transforms.CenterCrop(size=32),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,)),
                ]
            ),
            "stl": transforms.Compose(
                [
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            ),
            "kmnist": transforms.Compose(
                [transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.1307), (0.3081))]
            ),
            "emnist": transforms.Compose(
                [transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.5), (0.5))]
            ),
        }
        return self.custom_transform or test_transform[self.dataset]

    @property
    def data_cls(self):
        data_cls = {
            "cifar10": datasets.CIFAR10,
            "cifar100": datasets.CIFAR100,
            "mnist": datasets.MNIST,
            "fashionmnist": datasets.FashionMNIST,
            "usps": datasets.USPS,
            "svhn": datasets.SVHN,
            "stl": datasets.STL10,
            "kmnist": datasets.KMNIST,
            "emnist": datasets.EMNIST,
        }
        return data_cls[self.dataset]

    @property
    def train_dataset(self):
        transform = self.train_transform
        if getattr(self, "corruption", False):
            corruption_transforms = transforms.Compose([
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ])
            transform = transforms.Compose([corruption_transforms, transform])

        if self.dataset == "svhn" or self.dataset == "stl":
            return self.data_cls(
            self.root, split="train", download=True, transform=transform
            )
        elif self.dataset == "emnist":
            return self.data_cls(
            self.root, split="digits", download=True, train=True, transform=transform
            )
        else:
            return self.data_cls(
            self.root, train=True, download=True, transform=transform
            )

    @property
    def val_dataset(self):
        transform = self.val_transform
        if getattr(self, "corruption", False):
            corruption_transforms = transforms.Compose([
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ])
            transform = transforms.Compose([corruption_transforms, transform])

        if self.dataset == "svhn" or self.dataset == "stl":
            return self.data_cls(
            self.root, split="test", download=True, transform=transform
            )
        elif self.dataset == "emnist":
            return self.data_cls(
            self.root, split="digits", download=True, train=False, transform=transform
            )
        else:
            return self.data_cls(
            self.root, train=False, download=True, transform=transform
            )

    @property
    def test_dataset(self):
        transform = self.val_transform
        if getattr(self, "corruption", False):
            corruption_transforms = transforms.Compose([
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ])
            transform = transforms.Compose([corruption_transforms, transform])

        if self.dataset == "svhn" or self.dataset == "stl":
            return self.data_cls(
            self.root, split="test", download=True, transform=transform
            )
        elif self.dataset == "emnist":
            return self.data_cls(
            self.root, split="digits", download=True, train=False, transform=transform
            )
        else:
            return self.data_cls(
            self.root, train=False, download=True, transform=transform
            )