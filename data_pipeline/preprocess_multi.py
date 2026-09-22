"""
prepare_multisubject_data.py
Procesa los cerebros descargados de OpenNeuro ds000030 (UCLA)
y consolida un dataset multisugeto para el Transformer.

División por sujetos:
- El 80% de los sujetos se asigna a Entrenamiento
- El 20% de los sujetos se reserva a Validación (sujetos que el modelo jamás vio)
"""

import os
import glob
import torch
import numpy as np
import nibabel as nib
import torch.nn.functional as F
from dipy.io.gradients import read_bvals_bvecs
from dipy.core.gradients import gradient_table
import dipy.reconst.dti as dti
from tqdm import tqdm

def process_subject(sub_dir, target_size=(128, 128)):
    sub_id = os.path.basename(sub_dir)
    dwi_dir = os.path.join(sub_dir, "dwi")
    
    nii_path = os.path.join(dwi_dir, f"{sub_id}_dwi.nii.gz")
    bval_path = os.path.join(dwi_dir, f"{sub_id}_dwi.bval")
    bvec_path = os.path.join(dwi_dir, f"{sub_id}_dwi.bvec")
    
    if not (os.path.exists(nii_path) and os.path.exists(bval_path) and os.path.exists(bvec_path)):
        return None, None
        
    try:
        # 1. Cargar datos NIfTI y gradientes
        img = nib.load(nii_path)
        data = img.get_fdata()
        bvals, bvecs = read_bvals_bvecs(bval_path, bvec_path)
        gtab = gradient_table(bvals, bvecs=bvecs)
        
        # 2. Extraer volumen anatómico b0 (promedio de adquisiciones b0)
        b0_indices = np.where(gtab.b0s_mask)[0]
        if len(b0_indices) > 0:
            b0_vol = np.mean(data[..., b0_indices], axis=-1)
        else:
            b0_vol = data[..., 0]
            
        b0_vol = np.nan_to_num(b0_vol)
        p99 = np.percentile(b0_vol, 99.5)
        if p99 > 0:
            b0_vol = np.clip(b0_vol / p99, 0.0, 1.0)
            
        # 3. Ajustar TensorModel y calcular Color FA
        tenmodel = dti.TensorModel(gtab)
        tenfit = tenmodel.fit(data)
        
        fa = dti.fractional_anisotropy(tenfit.evals)
        fa = np.clip(np.nan_to_num(fa), 0.0, 1.0)
        
        cfa = dti.color_fa(fa, tenfit.evecs)
        cfa = np.clip(np.nan_to_num(cfa), 0.0, 1.0)
        
        # 4. Extraer cortes axiales 2D válidos
        n_slices = data.shape[2]
        src_slices = []
        tgt_slices = []
        
        for z in range(n_slices):
            slice_b0 = b0_vol[:, :, z]
            slice_cfa = cfa[:, :, z, :]
            
            if np.mean(slice_b0) < 0.035:
                continue
                
            t_b0 = torch.from_numpy(slice_b0).float().unsqueeze(0).unsqueeze(0)
            t_cfa = torch.from_numpy(slice_cfa).float().permute(2, 0, 1).unsqueeze(0)
            
            t_b0 = F.interpolate(t_b0, size=target_size, mode='bilinear', align_corners=False).squeeze(0)
            t_cfa = F.interpolate(t_cfa, size=target_size, mode='bilinear', align_corners=False).squeeze(0)
            
            src_slices.append(t_b0)
            tgt_slices.append(t_cfa)
            
        if not src_slices:
            return None, None
            
        return torch.stack(src_slices), torch.stack(tgt_slices)
    except Exception as e:
        print(f"Error procesando {sub_id}: {e}")
        return None, None

def prepare_multisubject_dataset(raw_dir="data/raw_openneuro", output_file="data/brain_dti_multisubject.pt", train_ratio=0.8):
    subject_dirs = sorted([d for d in glob.glob(os.path.join(raw_dir, "sub-*")) if os.path.isdir(d)])
    if not subject_dirs:
        raise FileNotFoundError(f"No se encontraron carpetas de sujetos en {raw_dir}. Ejecuta download_multisubject.py primero.")
        
    print(f"1. Procesando {len(subject_dirs)} cerebros humanos desde {raw_dir}...")
    
    # Dividir sujetos (cross-subject split)
    np.random.seed(42)
    shuffled_dirs = list(subject_dirs)
    np.random.shuffle(shuffled_dirs)
    
    n_train_subs = max(1, int(len(shuffled_dirs) * train_ratio))
    train_subs = shuffled_dirs[:n_train_subs]
    val_subs = shuffled_dirs[n_train_subs:]
    
    print(f"   -> Sujetos para Entrenamiento: {len(train_subs)}")
    print(f"   -> Sujetos para Validación:    {len(val_subs)} (¡Sujetos 100% independientes!)")
    
    train_src_list, train_tgt_list = [], []
    val_src_list, val_tgt_list = [], []
    all_src_list, all_tgt_list = [], []
    subject_slice_counts = {}
    
    for s_dir in tqdm(train_subs, desc="Procesando cerebros de Entrenamiento"):
        sub_id = os.path.basename(s_dir)
        src, tgt = process_subject(s_dir)
        if src is not None:
            train_src_list.append(src)
            train_tgt_list.append(tgt)
            all_src_list.append(src)
            all_tgt_list.append(tgt)
            subject_slice_counts[sub_id] = src.size(0)
            
    for s_dir in tqdm(val_subs, desc="Procesando cerebros de Validación"):
        sub_id = os.path.basename(s_dir)
        src, tgt = process_subject(s_dir)
        if src is not None:
            val_src_list.append(src)
            val_tgt_list.append(tgt)
            all_src_list.append(src)
            all_tgt_list.append(tgt)
            subject_slice_counts[sub_id] = src.size(0)
            
    dataset = {
        'train_src': torch.cat(train_src_list, dim=0),
        'train_tgt': torch.cat(train_tgt_list, dim=0),
        'val_src': torch.cat(val_src_list, dim=0),
        'val_tgt': torch.cat(val_tgt_list, dim=0),
        'all_src': torch.cat(all_src_list, dim=0),
        'all_tgt': torch.cat(all_tgt_list, dim=0),
        'subject_counts': subject_slice_counts
    }
    
    print(f"\n2. Resumen del Dataset Multi-Sujeto:")
    print(f"   - Total de cortes axiales:        {dataset['all_src'].size(0):,}")
    print(f"   - Cortes para Entrenamiento:       {dataset['train_src'].size(0):,}")
    print(f"   - Cortes para Validación:          {dataset['val_src'].size(0):,}")
    print(f"   - Cerebros procesados exitosamente: {len(subject_slice_counts)}")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    torch.save(dataset, output_file)
    print(f"-> ¡Dataset Multi-Sujeto guardado con éxito en: '{output_file}'!")
    return output_file

if __name__ == "__main__":
    prepare_multisubject_dataset()
