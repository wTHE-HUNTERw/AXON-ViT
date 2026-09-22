"""
export_web_viewer.py
Exporta los 58 cortes axiales procesados por el Transformer a un visor web interactivo
autocontenido (brain_viewer.html) que funciona en cualquier navegador.
"""

import os
import io
import base64
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformer_mini import BrainImageToDTITransformer

def calculate_psnr(target, pred, max_val=1.0):
    mse = np.mean((target - pred) ** 2)
    if mse == 0:
        return 99.0
    return float(20 * np.log10(max_val / np.sqrt(mse)))

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.02, dpi=120)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return f"data:image/png;base64,{img_b64}"

def export_viewer():
    dataset_path = "data/brain_dti_dataset.pt"
    model_weights = "best_dti_transformer.pth"
    output_html = "brain_viewer.html"

    print("1. Cargando modelo y datos...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(dataset_path, weights_only=True)
    src_all = data.get('all_src', torch.cat([data['train_src'], data['val_src']], dim=0))
    tgt_all = data.get('all_tgt', torch.cat([data['train_tgt'], data['val_tgt']], dim=0))

    num_slices = src_all.size(0)
    print(f"   Total de cortes a exportar: {num_slices}")

    state_dict = torch.load(model_weights, map_location=device, weights_only=True)
    num_patches = state_dict['pos_embed'].shape[1]
    detected_patch_size = int(128 // (num_patches ** 0.5))

    model = BrainImageToDTITransformer(
        img_size=128, patch_size=detected_patch_size, d_model=256, nhead=4, num_layers=2
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        preds_all = []
        for i in range(0, num_slices, 8):
            batch = src_all[i:i+8].to(device)
            preds_all.append(model(batch).cpu())
        preds_all = torch.cat(preds_all, dim=0)

    print("2. Renderizando vistas de cada corte...")
    slices_data = []

    for idx in range(num_slices):
        src_np = src_all[idx, 0].numpy()
        tgt_np = tgt_all[idx].permute(1, 2, 0).numpy()
        pred_np = preds_all[idx].permute(1, 2, 0).numpy()

        mask = (src_np > 0.04)
        for c in range(3):
            pred_np[:, :, c] = pred_np[:, :, c] * mask

        tgt_np = np.clip(tgt_np, 0.0, 1.0)
        pred_np = np.clip(pred_np, 0.0, 1.0)
        err_np = np.mean(np.abs(tgt_np - pred_np), axis=2)

        mae = float(np.mean(np.abs(tgt_np[mask] - pred_np[mask]))) if np.any(mask) else 0.0
        psnr = float(calculate_psnr(tgt_np, pred_np))

        # Renderizar panel cuádruple en una sola imagen compacta
        fig, axes = plt.subplots(1, 4, figsize=(10, 2.5), facecolor='#121316')
        for ax in axes:
            ax.set_facecolor('#121316')
            ax.axis('off')

        axes[0].imshow(src_np, cmap='gray')
        axes[1].imshow(tgt_np)
        axes[2].imshow(pred_np)
        axes[3].imshow(err_np, cmap='magma', vmin=0, vmax=0.4)

        img_b64 = fig_to_base64(fig)
        slices_data.append({
            'slice': idx + 1,
            'mae': round(mae, 4),
            'psnr': round(psnr, 2),
            'image': img_b64
        })

    print("3. Generando visor HTML autocontenido...")
    json_data = json.dumps(slices_data)

    html_content = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Visor Interactivo 3D: Transformer Anatómica a DTI</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap" rel="stylesheet">
  <style>
    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: 'Outfit', sans-serif;
    }}
    body {{
      background: radial-gradient(circle at top, #1a1d24, #0b0c0e);
      color: #e4e7eb;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 24px 16px;
    }}
    .header {{
      text-align: center;
      margin-bottom: 24px;
    }}
    .header h1 {{
      font-size: 26px;
      font-weight: 700;
      background: linear-gradient(135deg, #60a5fa, #c084fc);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 6px;
    }}
    .header p {{
      color: #94a3b8;
      font-size: 14px;
    }}
    .panel-container {{
      background: rgba(22, 25, 33, 0.85);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 16px;
      padding: 20px;
      box-shadow: 0 20px 40px rgba(0, 0, 0, 0.6);
      width: 100%;
      max-width: 1060px;
      backdrop-filter: blur(12px);
    }}
    .columns-labels {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      text-align: center;
      margin-bottom: 12px;
      font-size: 13px;
      font-weight: 600;
    }}
    .col-1 {{ color: #93c5fd; }}
    .col-2 {{ color: #86efac; }}
    .col-3 {{ color: #fca5a5; }}
    .col-4 {{ color: #fde047; }}
    .viewer-display {{
      background: #000;
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      justify-content: center;
      align-items: center;
      border: 1px solid rgba(255, 255, 255, 0.05);
      min-height: 240px;
    }}
    .viewer-display img {{
      width: 100%;
      max-width: 1000px;
      height: auto;
      display: block;
    }}
    .controls {{
      margin-top: 24px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .slider-row {{
      display: flex;
      align-items: center;
      gap: 16px;
    }}
    .slider-row input[type=range] {{
      flex: 1;
      height: 8px;
      border-radius: 4px;
      background: #334155;
      outline: none;
      -webkit-appearance: none;
      cursor: pointer;
    }}
    .slider-row input[type=range]::-webkit-slider-thumb {{
      -webkit-appearance: none;
      width: 20px;
      height: 20px;
      border-radius: 50%;
      background: #38bdf8;
      cursor: pointer;
      box-shadow: 0 0 10px rgba(56, 189, 248, 0.7);
      transition: transform 0.1s;
    }}
    .slider-row input[type=range]::-webkit-slider-thumb:hover {{
      transform: scale(1.2);
    }}
    .btn-play {{
      background: linear-gradient(135deg, #2563eb, #7c3aed);
      color: white;
      border: none;
      border-radius: 8px;
      padding: 8px 18px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: opacity 0.2s, transform 0.1s;
    }}
    .btn-play:hover {{
      opacity: 0.9;
      transform: translateY(-1px);
    }}
    .metrics-bar {{
      display: flex;
      justify-content: space-around;
      background: rgba(15, 23, 42, 0.6);
      border-radius: 10px;
      padding: 12px;
      font-size: 14px;
    }}
    .metric-item span {{
      color: #94a3b8;
      margin-right: 6px;
    }}
    .metric-item strong {{
      color: #38bdf8;
    }}
    .instructions {{
      margin-top: 16px;
      text-align: center;
      color: #64748b;
      font-size: 12px;
    }}
  </style>
</head>
<body>
  <div class="header">
    <h1>Visor 3D: Resonancia Anatómica &rarr; Tensor de Difusión (DTI)</h1>
    <p>Navega a través de los {num_slices} cortes axiales generados por el Transformer</p>
  </div>

  <div class="panel-container">
    <div class="columns-labels">
      <div class="col-1">1. Entrada Anatómica (b0)</div>
      <div class="col-2">2. DTI Real (Color FA)</div>
      <div class="col-3">3. DTI Predicho (Transformer)</div>
      <div class="col-4">4. Error Absoluto</div>
    </div>

    <div class="viewer-display">
      <img id="mainSliceImg" src="" alt="Corte Cerebral">
    </div>

    <div class="controls">
      <div class="slider-row">
        <button id="playBtn" class="btn-play">&#9654; Reproducir Cine</button>
        <input type="range" id="sliceSlider" min="1" max="{num_slices}" value="{num_slices // 2}" step="1">
      </div>

      <div class="metrics-bar">
        <div class="metric-item">
          <span>Corte Axial:</span> <strong id="lblSlice">--</strong>
        </div>
        <div class="metric-item">
          <span>MAE en Tejido:</span> <strong id="lblMae">--</strong>
        </div>
        <div class="metric-item">
          <span>PSNR:</span> <strong id="lblPsnr">-- dB</strong>
        </div>
      </div>
    </div>
    <div class="instructions">
      Tip: Usa el deslizador, haz clic en Reproducir, o usa las flechas &larr; y &rarr; del teclado para navegar.
    </div>
  </div>

  <script>
    const slices = {json_data};
    const slider = document.getElementById('sliceSlider');
    const imgEl = document.getElementById('mainSliceImg');
    const lblSlice = document.getElementById('lblSlice');
    const lblMae = document.getElementById('lblMae');
    const lblPsnr = document.getElementById('lblPsnr');
    const playBtn = document.getElementById('playBtn');

    let isPlaying = false;
    let playInterval = null;

    function renderSlice(sliceNum) {{
      const data = slices[sliceNum - 1];
      if (!data) return;
      imgEl.src = data.image;
      lblSlice.innerText = `${{data.slice}} / ${{slices.length}}`;
      lblMae.innerText = data.mae;
      lblPsnr.innerText = `${{data.psnr}} dB`;
    }}

    slider.addEventListener('input', (e) => {{
      renderSlice(parseInt(e.target.value));
    }});

    playBtn.addEventListener('click', () => {{
      if (isPlaying) {{
        clearInterval(playInterval);
        isPlaying = false;
        playBtn.innerHTML = '&#9654; Reproducir Cine';
      }} else {{
        isPlaying = true;
        playBtn.innerHTML = '&#10074;&#10074; Pausar';
        playInterval = setInterval(() => {{
          let current = parseInt(slider.value);
          let next = (current >= slices.length) ? 1 : current + 1;
          slider.value = next;
          renderSlice(next);
        }}, 120);
      }}
    }});

    window.addEventListener('keydown', (e) => {{
      let current = parseInt(slider.value);
      if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {{
        if (current < slices.length) {{
          slider.value = current + 1;
          renderSlice(current + 1);
        }}
      }} else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {{
        if (current > 1) {{
          slider.value = current - 1;
          renderSlice(current - 1);
        }}
      }}
    }});

    // Inicializar
    renderSlice(parseInt(slider.value));
  </script>
</body>
</html>
"""

    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"-> ¡Visor web generado exitosamente en: '{output_html}'!")
    return output_html

if __name__ == "__main__":
    export_viewer()
