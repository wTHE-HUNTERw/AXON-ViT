"""
download_multisubject.py
Descarga concurrente de múltiples sujetos del dataset OpenNeuro ds000030 (UCLA)
Cada sujeto contiene:
- sub-XXXXX_dwi.nii.gz
- sub-XXXXX_dwi.bval
- sub-XXXXX_dwi.bvec
"""

import os
import sys
import requests
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

BASE_URL = "https://s3.amazonaws.com/openneuro.org/ds000030"

def get_participant_ids(max_subjects=15):
    print("1. Obteniendo lista de participantes desde OpenNeuro ds000030...")
    url = f"{BASE_URL}/participants.tsv"
    r = requests.get(url, timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"Error al obtener participantes: HTTP {r.status_code}")
        
    lines = r.text.strip().split("\n")
    subjects = []
    for line in lines[1:]:
        parts = line.split("\t")
        if parts and parts[0].startswith("sub-"):
            subjects.append(parts[0])
            if len(subjects) >= max_subjects:
                break
    return subjects

def download_file(url, dest_path):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
        return dest_path, True # Ya descargado
        
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    r = requests.get(url, stream=True, timeout=30)
    if r.status_code != 200:
        return dest_path, False
        
    temp_path = dest_path + ".tmp"
    with open(temp_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    os.replace(temp_path, dest_path)
    return dest_path, True

def download_subject(sub_id, output_dir):
    sub_dir = os.path.join(output_dir, sub_id, "dwi")
    files_to_download = [
        f"{sub_id}_dwi.nii.gz",
        f"{sub_id}_dwi.bval",
        f"{sub_id}_dwi.bvec"
    ]
    
    results = []
    for fname in files_to_download:
        url = f"{BASE_URL}/{sub_id}/dwi/{fname}"
        dest = os.path.join(sub_dir, fname)
        _, success = download_file(url, dest)
        results.append(success)
        
    return sub_id, all(results)

def download_dataset(num_subjects=15, output_dir="data/raw_openneuro", max_workers=6):
    subjects = get_participant_ids(num_subjects)
    print(f"2. Descargando {len(subjects)} cerebros (sujetos completos)...")
    os.makedirs(output_dir, exist_ok=True)
    
    successful = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_subject, sub, output_dir): sub for sub in subjects}
        with tqdm(total=len(subjects), desc="Cerebros descargados") as pbar:
            for fut in as_completed(futures):
                sub_id, ok = fut.result()
                if ok:
                    successful.append(sub_id)
                pbar.update(1)
                
    print(f"\n-> ¡Descarga finalizada! {len(successful)} de {len(subjects)} cerebros listos en '{output_dir}'.")
    return successful

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Descargar sujetos de OpenNeuro ds000030")
    parser.add_argument("--subjects", type=int, default=15, help="Número de sujetos a descargar (default: 15)")
    parser.add_argument("--workers", type=int, default=6, help="Hilos concurrentes (default: 6)")
    args = parser.parse_args()
    
    download_dataset(num_subjects=args.subjects, max_workers=args.workers)
