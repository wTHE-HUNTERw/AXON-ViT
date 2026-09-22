"""
data_pipeline/loader.py
Carga limpia y eficiente de datos para alimentar al Transformer.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader

class BrainDataset(Dataset):
    def __init__(self, src_tensors, tgt_tensors, augment=False):
        self.src = src_tensors
        self.tgt = tgt_tensors
        self.augment = augment

    def __len__(self):
        return self.src.size(0)

    def __getitem__(self, idx):
        x = self.src[idx]
        y = self.tgt[idx]

        if self.augment:
            # 1. Volteo horizontal aleatorio
            if torch.rand(1).item() > 0.5:
                x = torch.flip(x, dims=[-1])
                y = torch.flip(y, dims=[-1])
            # 2. Variación de contraste (+/- 15%)
            gamma = 0.85 + torch.rand(1).item() * 0.3
            x = torch.clamp(x * gamma, 0.0, 1.0)

        return x, y

def get_dataloaders(dataset_path=None, batch_size=16, augment=True, num_workers=0):
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    if dataset_path is None:
        multi_path = os.path.join(script_dir, "data", "brain_dti_multisubject.pt")
        single_path = os.path.join(script_dir, "data", "brain_dti_dataset.pt")
        dataset_path = multi_path if os.path.exists(multi_path) else single_path

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"No se encontró el dataset en: {dataset_path}")

    print(f"-> Cargando dataset: {os.path.basename(dataset_path)}")
    data = torch.load(dataset_path, weights_only=True)
    
    train_ds = BrainDataset(data['train_src'], data['train_tgt'], augment=augment)
    val_ds = BrainDataset(data['val_src'], data['val_tgt'], augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    print(f"   Muestras de entrenamiento: {len(train_ds):,} | Validación: {len(val_ds):,}")
    return train_loader, val_loader
