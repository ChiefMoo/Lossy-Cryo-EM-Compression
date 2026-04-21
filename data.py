import torch
from torch.utils.data.dataset import Dataset


class VolumeDataset(Dataset):
    def __init__(self, volume, sample_size=64):
        self.volume = volume
        self.sample_size = sample_size
        self.n_voxels = torch.numel(volume)
        self.shape = volume.shape

    def __len__(self):
        return self.n_voxels

    def __getitem__(self, index):
        points = torch.stack([
            torch.randint(0, self.shape[0], (self.sample_size,)),
            torch.randint(0, self.shape[1], (self.sample_size,)),
            torch.randint(0, self.shape[2], (self.sample_size,)),
        ])
        values = self.volume[points[0], points[1], points[2]]
        return points.transpose(1, 0).float(), values



