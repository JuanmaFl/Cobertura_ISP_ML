"""src/dataset.py"""
import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from pathlib import Path

class FibraDataset(Dataset):
    def __init__(self, dataset_dir, split='train'):
        self.targets_dir  = Path(dataset_dir)/'targets'
        self.entradas_dir = Path(dataset_dir)/'entradas'
        df = pd.read_csv(Path(dataset_dir)/'split.csv')
        df = df[df['split']==split].reset_index(drop=True)
        if len(df)==0: raise ValueError(f'No hay imagenes para split={split}')
        self.filenames   = df['filename'].tolist()
        self.lat_centros = df['lat_centro'].tolist()
        self.lon_centros = df['lon_centro'].tolist()
        self.tile_ids    = df['tile_id'].tolist()
    def __len__(self): return len(self.filenames)
    def __getitem__(self, idx):
        fname = self.filenames[idx]
        target  = torch.from_numpy(np.load(self.targets_dir/fname))
        entrada = torch.from_numpy(np.load(self.entradas_dir/fname))
        return entrada, target
    def get_coords(self, idx): return self.lat_centros[idx], self.lon_centros[idx]
    def __repr__(self): return f'FibraDataset | {len(self)} muestras | entrada=(8,128,128) | target=(7,128,128)'

def precision_fibra(pred, target, threshold=0.5):
    """TP/(TP+FP) — detecta alucinaciones. Solo canales 0-2 (fibra)."""
    pred_bin   = (pred[:,:3]>threshold).float()
    target_bin = (target[:,:3]>threshold).float()
    TP = (pred_bin*target_bin).sum()
    FP = (pred_bin*(1-target_bin)).sum()
    return (TP/(TP+FP+1e-8)).item()

def recall_fibra(pred, target, threshold=0.5):
    """TP/(TP+FN) — detecta pixeles faltantes. Solo canales 0-2."""
    pred_bin   = (pred[:,:3]>threshold).float()
    target_bin = (target[:,:3]>threshold).float()
    TP = (pred_bin*target_bin).sum()
    FN = ((1-pred_bin)*target_bin).sum()
    return (TP/(TP+FN+1e-8)).item()

def f1_fibra(pred, target, threshold=0.5):
    """F1 = 2*P*R/(P+R). Ignora fondo negro. Equivalente al Dice Score."""
    p=precision_fibra(pred,target,threshold); r=recall_fibra(pred,target,threshold)
    return 2*p*r/(p+r+1e-8)