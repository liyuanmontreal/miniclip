import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class ToySymbolDataset(Dataset):
    def __init__(self, n_samples=1000, img_dim=512, txt_dim=300, seed=42):
        rng = np.random.default_rng(seed)
        self.img_feats = rng.normal(size=(n_samples, img_dim)).astype('float32')
        self.txt_feats = rng.normal(size=(n_samples, txt_dim)).astype('float32')
        self.txt_feats += self.img_feats[:, :txt_dim] * 0.3

    def __len__(self):
        return len(self.img_feats)

    def __getitem__(self, idx):
        return torch.from_numpy(self.img_feats[idx]), torch.from_numpy(self.txt_feats[idx])

def get_dataloader(batch_size=128, **kwargs):
    ds = ToySymbolDataset(**kwargs)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)
