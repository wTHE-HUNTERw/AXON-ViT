"""
viewer.py
Visor interactivo para examinar las predicciones del Transformer Mínimo.
Permite recorrer los cortes axiales mediante un deslizador en tiempo real.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from transformer_mini import BrainImageToDTITransformer

def calculate_psnr(target, pred, max_val=1.0):
    mse = np.mean((target - pred) ** 2)
    if mse == 0:
        return 99.0
    return float(20 * np.log10(max_val / np.sqrt(mse)))

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Rutas de datos y checkpoints
    multi_path = os.path.join(script_dir, "data", "brain_dti_multisubject.pt")
    single_path = os.path.join(script_dir, "data", "brain_dti_dataset.pt")
    dataset_path = multi_path if os.path.exists(multi_path) else single_path

    ckpt_clean = os.path.join(script_dir, "checkpoints", "best_transformer.pth")
    ckpt_old = os.path.join(script_dir, "best_dti_transformer.pth")
    weights_path = ckpt_clean if os.path.exists(ckpt_clean) else ckpt_old

    if not os.path.exists(dataset_path):
        print(f"Error: No se encontró el dataset en {dataset_path}")
        return
    if not os.path.exists(weights_path):
        print(f"Error: No se encontraron los pesos en {weights_path}. Entrena primero con: python train.py")
        return

    import argparse
    parser = argparse.ArgumentParser(description="Visor del Transformer Mínimo")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train", "all"], help="Conjunto a visualizar: val (por defecto), train, o all")
    parser.add_argument("--max-slices", type=int, default=400, help="Máximo de cortes a cargar en el slider interactivo")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> Dispositivo: {device}")
    print(f"-> Cargando dataset: {os.path.basename(dataset_path)}")
    data = torch.load(dataset_path, weights_only=True)
    
    if args.split == "val":
        src_all = data['val_src']
        tgt_all = data['val_tgt']
        print(f"-> Mostrando MODO VALIDACIÓN: {src_all.size(0)} cortes de cerebros independientes (NO vistos en entrenamiento)")
    elif args.split == "train":
        src_all = data['train_src']
        tgt_all = data['train_tgt']
        print(f"-> Mostrando MODO ENTRENAMIENTO: {src_all.size(0)} cortes")
    else:
        src_all = data.get('all_src', torch.cat([data['train_src'], data['val_src']], dim=0))
        tgt_all = data.get('all_tgt', torch.cat([data['train_tgt'], data['val_tgt']], dim=0))
        print(f"-> Mostrando TODOS los cortes: {src_all.size(0)} cortes")

    num_slices = src_all.size(0)

    # Detectar resolución de parches automáticamente desde los pesos
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    num_patches = state_dict['pos_embed'].shape[1]
    patch_size = int(128 // (num_patches ** 0.5))
    print(f"-> Arquitectura: {num_patches:,} tokens (Parches {patch_size}x{patch_size})")

    model = BrainImageToDTITransformer(
        img_size=128, patch_size=patch_size, d_model=256, nhead=4, num_layers=2
    ).to(device)
    try:
        model.load_state_dict(state_dict)
    except Exception:
        print("\n[AVISO] Los pesos guardados en checkpoint corresponden a una versión anterior.")
        print("-> Para generar nuevos pesos con el modelo mínimo simplificado, ejecuta:")
        print("   python train.py --epochs 15\n")
        return

    # Pre-inferencia en lotes para navegación fluida
    print("Precalculando predicciones del Transformer...")
    preds_all = []
    with torch.no_grad():
        for i in range(0, min(num_slices, args.max_slices), 16): # Cortes cargados en memoria interactiva
            batch = src_all[i:i+16].to(device)
            with torch.amp.autocast(device_type="cuda" if "cuda" in str(device) else "cpu"):
                preds_all.append(model(batch).float().cpu())
    preds_all = torch.cat(preds_all, dim=0)
    max_viewable = preds_all.size(0)

    # Configuración de interfaz oscura
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5))
    fig.canvas.manager.set_window_title("Visor del Transformer Mínimo")
    plt.subplots_adjust(left=0.04, right=0.96, top=0.88, bottom=0.22, wspace=0.15)

    initial_slice = max_viewable // 2

    def get_slice_data(idx):
        src_img = src_all[idx, 0].numpy()
        tgt_img = np.clip(tgt_all[idx].permute(1, 2, 0).numpy(), 0.0, 1.0)
        pred_img = np.clip(preds_all[idx].permute(1, 2, 0).numpy(), 0.0, 1.0)

        mask = (src_img > 0.04)
        for c in range(3):
            pred_img[:, :, c] = pred_img[:, :, c] * mask

        err_map = np.mean(np.abs(tgt_img - pred_img), axis=2)
        psnr = calculate_psnr(tgt_img, pred_img)
        mae = float(np.mean(np.abs(tgt_img[mask] - pred_img[mask]))) if np.any(mask) else 0.0
        return src_img, tgt_img, pred_img, err_map, mae, psnr

    s0, t0, p0, e0, m0, psnr0 = get_slice_data(initial_slice)

    im_src = axes[0].imshow(s0, cmap="gray")
    axes[0].set_title("1. Entrada Anatómica", fontsize=12, fontweight="bold", color="#93c5fd", pad=8)
    axes[0].axis("off")

    im_tgt = axes[1].imshow(t0)
    axes[1].set_title("2. DTI Real (Objetivo)", fontsize=12, fontweight="bold", color="#86efac", pad=8)
    axes[1].axis("off")

    im_pred = axes[2].imshow(p0)
    axes[2].set_title("3. DTI Predicho por Transformer", fontsize=12, fontweight="bold", color="#fca5a5", pad=8)
    axes[2].axis("off")

    im_err = axes[3].imshow(e0, cmap="magma", vmin=0, vmax=0.4)
    axes[3].set_title("4. Error Absoluto", fontsize=12, fontweight="bold", color="#fde047", pad=8)
    axes[3].axis("off")

    title_text = fig.suptitle(
        f"Corte {initial_slice + 1}/{max_viewable}  |  MAE: {m0:.4f}  |  PSNR: {psnr0:.2f} dB",
        fontsize=14, fontweight="bold", y=0.96, color="#f5f5f5"
    )

    ax_slider = plt.axes([0.18, 0.08, 0.64, 0.04], facecolor="#2a2a2a")
    slider = Slider(ax_slider, 'Corte', 0, max_viewable - 1, valinit=initial_slice, valstep=1, valfmt='%d', color="#38bdf8")

    def update(val):
        idx = int(slider.val)
        s, t, p, e, m, psnr_val = get_slice_data(idx)
        im_src.set_data(s)
        im_tgt.set_data(t)
        im_pred.set_data(p)
        im_err.set_data(e)
        title_text.set_text(f"Corte {idx + 1}/{max_viewable}  |  MAE: {m:.4f}  |  PSNR: {psnr_val:.2f} dB")
        fig.canvas.draw_idle()

    slider.on_changed(update)

    def on_key(event):
        curr = int(slider.val)
        if event.key in ['left', 'down'] and curr > 0:
            slider.set_val(curr - 1)
        elif event.key in ['right', 'up'] and curr < max_viewable - 1:
            slider.set_val(curr + 1)

    fig.canvas.mpl_connect('key_press_event', on_key)

    print("\n" + "="*60)
    print("¡Visor listo! Usa el deslizador o las flechas <- / ->")
    print("="*60 + "\n")
    plt.show()

if __name__ == "__main__":
    main()
