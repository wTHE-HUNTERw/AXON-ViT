"""
evaluate.py
Evalúa el modelo Transformer entrenado sobre el conjunto de validación
y genera la gráfica comparativa en alta resolución 'dti_prediction_comparison.png'.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from transformer_mini import BrainImageToDTITransformer

def calculate_psnr(target, pred, max_val=1.0):
    mse = np.mean((target - pred) ** 2)
    if mse == 0:
        return 99.0
    return float(20 * np.log10(max_val / np.sqrt(mse)))

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    multi_path = os.path.join(script_dir, "data", "brain_dti_multisubject.pt")
    single_path = os.path.join(script_dir, "data", "brain_dti_dataset.pt")
    dataset_path = multi_path if os.path.exists(multi_path) else single_path

    ckpt_clean = os.path.join(script_dir, "checkpoints", "best_transformer.pth")
    ckpt_old = os.path.join(script_dir, "best_dti_transformer.pth")
    weights_path = ckpt_clean if os.path.exists(ckpt_clean) else ckpt_old

    if not os.path.exists(dataset_path) or not os.path.exists(weights_path):
        print("Error: No se encontró el dataset o los pesos.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> Dispositivo: {device}")
    print(f"-> Evaluando modelo: {os.path.basename(weights_path)}")
    print(f"-> Dataset: {os.path.basename(dataset_path)}")

    data = torch.load(dataset_path, weights_only=True)
    val_src = data['val_src']
    val_tgt = data['val_tgt']

    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    num_patches = state_dict['pos_embed'].shape[1]
    patch_size = int(128 // (num_patches ** 0.5))

    model = BrainImageToDTITransformer(
        img_size=128, patch_size=patch_size, d_model=256, nhead=4, num_layers=2
    ).to(device)
    try:
        model.load_state_dict(state_dict)
    except Exception as e:
        print("\n[AVISO] Los pesos guardados corresponden a una versión anterior del modelo.")
        print("-> Para generar nuevos pesos con el modelo mínimo simplificado, ejecuta:")
        print("   python train.py --epochs 15\n")
        return
    model.eval()

    # Selección de cortes representativos
    brain_areas = [(val_src[i, 0] > 0.08).sum().item() for i in range(len(val_src))]
    sorted_indices = np.argsort(brain_areas)
    indices = [
        sorted_indices[int(len(sorted_indices) * 0.50)], 
        sorted_indices[int(len(sorted_indices) * 0.78)], 
        sorted_indices[int(len(sorted_indices) * 0.95)]
    ]
    row_labels = ['Corte Basal / Tronco', 'Corte Medio / Cuerpo Calloso', 'Corte Superior / Corona Radiata']

    fig, axes = plt.subplots(3, 4, figsize=(16, 12), facecolor='#121316')
    plt.subplots_adjust(wspace=0.06, hspace=0.18, left=0.04, right=0.97, top=0.92, bottom=0.03)

    col_titles = [
        '1. Entrada Anatómica (b0)', 
        '2. DTI Real (Color FA Ground Truth)', 
        '3. DTI Predicho (Transformer Mínimo)', 
        '4. Error Absoluto en Tejido'
    ]
    col_colors = ['#93c5fd', '#86efac', '#fca5a5', '#fde047']

    with torch.no_grad():
        for row, idx in enumerate(indices):
            src = val_src[idx:idx+1].to(device)
            tgt = val_tgt[idx].numpy()
            with torch.amp.autocast(device_type="cuda" if "cuda" in str(device) else "cpu"):
                pred = model(src)[0].float().cpu().numpy()
            src_img = val_src[idx, 0].numpy()
            
            tgt_img = np.clip(np.transpose(tgt, (1, 2, 0)), 0.0, 1.0)
            pred_img = np.clip(np.transpose(pred, (1, 2, 0)), 0.0, 1.0)
            
            mask = (src_img > 0.05)
            for c in range(3):
                tgt_img[:, :, c] = tgt_img[:, :, c] * mask
                pred_img[:, :, c] = pred_img[:, :, c] * mask
                
            err_img = np.mean(np.abs(tgt_img - pred_img), axis=2) * mask
            mse = np.mean((tgt_img[mask] - pred_img[mask]) ** 2) if np.any(mask) else 1.0
            psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else 99.0
            mae = np.mean(np.abs(tgt_img[mask] - pred_img[mask])) if np.any(mask) else 0.0
            
            axes[row, 0].imshow(src_img, cmap='gray')
            axes[row, 1].imshow(tgt_img)
            axes[row, 2].imshow(pred_img)
            axes[row, 3].imshow(err_img, cmap='magma', vmin=0, vmax=0.35)
            
            for col in range(4):
                ax = axes[row, col]
                ax.set_facecolor('#121316')
                ax.axis('off')
                if row == 0:
                    ax.set_title(col_titles[col], color=col_colors[col], fontsize=13, fontweight='bold', pad=12)
            
            axes[row, 0].set_ylabel(row_labels[row], color='#e2e8f0', fontsize=12, fontweight='bold', labelpad=10)
            axes[row, 0].axis('on')
            axes[row, 0].set_xticks([])
            axes[row, 0].set_yticks([])
            for spine in axes[row, 0].spines.values():
                spine.set_visible(False)
                
            axes[row, 2].set_xlabel(f'PSNR: {psnr:.1f} dB', color='#fca5a5', fontsize=11, fontweight='bold', labelpad=6)
            axes[row, 2].axis('on')
            axes[row, 2].set_xticks([])
            axes[row, 2].set_yticks([])
            for spine in axes[row, 2].spines.values():
                spine.set_visible(False)

            axes[row, 3].set_xlabel(f'MAE: {mae:.3f}', color='#fde047', fontsize=11, fontweight='bold', labelpad=6)
            axes[row, 3].axis('on')
            axes[row, 3].set_xticks([])
            axes[row, 3].set_yticks([])
            for spine in axes[row, 3].spines.values():
                spine.set_visible(False)

    out_path = os.path.join(script_dir, "dti_prediction_comparison.png")
    plt.savefig(out_path, dpi=180, facecolor='#121316')
    plt.close()
    print(f"[OK] Grafica comparativa guardada exitosamente en: {out_path}")

if __name__ == "__main__":
    main()
