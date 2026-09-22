"""
prepare_dti_data.py
Descarga el dataset Stanford HARDI (dMRI) y extrae pares de cortes axiales 2D:
- Entrada (src): Imagen anatómica b0 (1 canal, escala de grises, 128x128)
- Objetivo (tgt): Mapa de Tensor de Difusión Color FA (3 canales RGB, 128x128)
Guarda los datos procesados en data/brain_dti_dataset.pt
"""

import os
import torch
import numpy as np
import torch.nn.functional as F
from dipy.data import fetch_stanford_hardi, read_stanford_hardi
import dipy.reconst.dti as dti

def prepare_data(target_size=(128, 128), save_dir="data"):
    print("1. Descargando / Verificando dataset Stanford HARDI...")
    fetch_stanford_hardi()
    img, gtab = read_stanford_hardi()
    data = img.get_fdata()
    print(f"   Dimensiones de los datos dMRI: {data.shape}") # (X, Y, Z, Direcciones de gradiente)
    
    # 2. Extraer volumen anatómico b0 (imagen sin difusión ponderada)
    print("2. Extrayendo volumen anatómico b0 de referencia...")
    b0_vol = data[..., 0] # Primera adquisición es típicamente b=0
    
    # Normalizar b0 a rango [0, 1]
    b0_vol = np.nan_to_num(b0_vol)
    p99 = np.percentile(b0_vol, 99.5)
    if p99 > 0:
        b0_vol = np.clip(b0_vol / p99, 0.0, 1.0)
    
    # 3. Ajustar TensorModel para calcular el tensor de difusión en cada vóxel
    print("3. Ajustando TensorModel (DTI) para calcular FA y Color FA...")
    tenmodel = dti.TensorModel(gtab)
    tenfit = tenmodel.fit(data)
    
    # Calcular Anisotropía Fraccional (FA) y Color FA (RGB ponderado por vectores propios)
    fa = dti.fractional_anisotropy(tenfit.evals)
    fa = np.clip(fa, 0.0, 1.0)
    fa = np.nan_to_num(fa)
    
    cfa = dti.color_fa(fa, tenfit.evecs)
    cfa = np.clip(cfa, 0.0, 1.0)
    cfa = np.nan_to_num(cfa)
    print(f"   Forma de Color FA (X, Y, Z, 3): {cfa.shape}")
    
    # 4. Extraer cortes axiales 2D (plano Z)
    # Seleccionar cortes cerebrales centrales donde haya tejido cerebral visible
    n_slices = data.shape[2]
    print(f"   Total de cortes axiales disponibles: {n_slices}")
    
    src_slices = []
    tgt_slices = []
    
    for z in range(n_slices):
        slice_b0 = b0_vol[:, :, z]       # (X, Y)
        slice_cfa = cfa[:, :, z, :]      # (X, Y, 3)
        
        # Filtrar cortes vacíos o con muy poca señal de cerebro
        if np.mean(slice_b0) < 0.03:
            continue
            
        # Convertir a Tensores de PyTorch
        # b0: (1, 1, X, Y)
        t_b0 = torch.from_numpy(slice_b0).float().unsqueeze(0).unsqueeze(0)
        # cfa: (1, 3, X, Y)
        t_cfa = torch.from_numpy(slice_cfa).float().permute(2, 0, 1).unsqueeze(0)
        
        # Redimensionar al tamaño deseado (ej. 128x128)
        t_b0 = F.interpolate(t_b0, size=target_size, mode='bilinear', align_corners=False).squeeze(0) # (1, H, W)
        t_cfa = F.interpolate(t_cfa, size=target_size, mode='bilinear', align_corners=False).squeeze(0) # (3, H, W)
        
        src_slices.append(t_b0)
        tgt_slices.append(t_cfa)
        
    src_tensor = torch.stack(src_slices) # (N, 1, 128, 128)
    tgt_tensor = torch.stack(tgt_slices) # (N, 3, 128, 128)
    
    print(f"5. Cortes válidos seleccionados: {src_tensor.shape[0]}")
    print(f"   Forma final de Entrada anatómica (src): {src_tensor.shape}")
    print(f"   Forma final de Salida DTI Color (tgt):  {tgt_tensor.shape}")
    
    # 5. División Entrenamiento (80%) y Validación (20%)
    indices = torch.randperm(src_tensor.size(0))
    train_size = int(0.8 * len(indices))
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]
    
    dataset = {
        'all_src': src_tensor,
        'all_tgt': tgt_tensor,
        'train_src': src_tensor[train_idx],
        'train_tgt': tgt_tensor[train_idx],
        'val_src': src_tensor[val_idx],
        'val_tgt': tgt_tensor[val_idx],
    }
    
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "brain_dti_dataset.pt")
    torch.save(dataset, save_path)
    print(f"-> ¡Dataset procesado guardado exitosamente en: {save_path}!")
    return save_path

if __name__ == "__main__":
    prepare_data()
