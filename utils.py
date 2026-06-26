from torchvision.datasets import CIFAR10
from torchvision import transforms as T
from torch.utils.data import DataLoader
import torch
from tqdm import tqdm


def mean_std(loader):
    mean , std = torch.zeros(3), torch.zeros(3)
    for img, _ in tqdm(loader):
        mean += img.mean(dim=[0, 2, 3])
        std += img.std(dim=[0, 2, 3])

    mean /= len(loader)
    std /= len(loader)
    return mean, std


