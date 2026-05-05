"""
src/dataset.py
Dataset PyTorch para el proyecto de reconstruccion de fibra optica.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path


class FibraDataset(Dataset):
    """
    Dataset de pares (entrada_con_gap, target_completo) de imagenes
    de infraestructura de fibra optica rasterizadas.

    Cada muestra es un par de tensores float32 de forma (3, 128, 128)
    con valores normalizados en [0, 1].

    Parameters
    ----------
    dataset_dir : Path o str, directorio con subcarpetas images/ e images_gap/
    split       : "train", "val" o "test"
    transform   : transformacion adicional de torchvision (opcional)

    Uso
    ---
    from src.dataset import FibraDataset
    from torch.utils.data import DataLoader

    train_ds = FibraDataset(dataset_dir="data/processed/dataset", split="train")
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)

    for entrada, target in train_dl:
        # entrada: (B, 3, 128, 128) con gap
        # target : (B, 3, 128, 128) completo
        pass
    """

    def __init__(self, dataset_dir, split="train", transform=None):
        self.images_dir     = Path(dataset_dir) / "images"
        self.images_gap_dir = Path(dataset_dir) / "images_gap"
        self.transform      = transform

        split_csv = Path(dataset_dir) / "split.csv"
        df = pd.read_csv(split_csv)
        self.filenames = df[df["split"] == split]["filename"].tolist()

        if len(self.filenames) == 0:
            raise ValueError(f"No se encontraron imagenes para split='{split}'. "
                             f"Verifica split.csv en {dataset_dir}")

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]

        # Cargar target (imagen completa)
        target_path = self.images_dir / fname
        target_pil  = Image.open(target_path).convert("RGB")
        target_np   = np.array(target_pil, dtype=np.float32) / 255.0
        target      = torch.from_numpy(target_np).permute(2, 0, 1)  # CHW

        # Cargar entrada (imagen con gap)
        entrada_path = self.images_gap_dir / fname
        entrada_pil  = Image.open(entrada_path).convert("RGB")
        entrada_np   = np.array(entrada_pil, dtype=np.float32) / 255.0
        entrada      = torch.from_numpy(entrada_np).permute(2, 0, 1)  # CHW

        if self.transform:
            target  = self.transform(target)
            entrada = self.transform(entrada)

        return entrada, target

    def __repr__(self):
        return (f"FibraDataset | {len(self)} muestras | "
                f"shape=(3, 128, 128) | valores=[0,1]")