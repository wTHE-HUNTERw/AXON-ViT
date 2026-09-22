"""
viewer_3d.py
==============================================================================
Visor 3D Interactivo para AXON-ViT (Ground Truth vs Prediccion del Modelo).
Apila los 58 cortes axiales con fusion continua de capas para visualizar con
maxima claridad el flujo de tractos axonales (WebGL / Three.js).
==============================================================================
"""

import os
import sys
import io
import json
import base64
import argparse
import webbrowser
import torch
import numpy as np
from PIL import Image
import matplotlib.cm as cm

# Asegurar codificacion UTF-8 en terminal de Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from transformer_mini import BrainImageToDTITransformer


def calculate_psnr(target, pred, max_val=1.0):
    mse = np.mean((target - pred) ** 2)
    if mse == 0:
        return 99.0
    return float(20 * np.log10(max_val / np.sqrt(mse)))


def get_region_name(slice_idx, total_slices=58):
    ratio = slice_idx / max(total_slices - 1, 1)
    if ratio < 0.25:
        return "Region Basal / Tronco Encefalico y Fosa Posterior"
    elif ratio < 0.55:
        return "Nivel Medio / Cuerpo Calloso (Genu, Splenium) y Ventriculos"
    elif ratio < 0.80:
        return "Nivel Superior / Corona Radiata y Centro Semiovale"
    else:
        return "Cortex Fronto-Parietal Superior y Vertice Craneal"


def create_texture_atlas(slices_rgba, grid_cols=8, grid_rows=8, tile_size=128):
    """
    Empaqueta los cortes en un unico atlas 2D de 1024x1024 en formato WebP con canal alfa.
    """
    atlas_w = grid_cols * tile_size
    atlas_h = grid_rows * tile_size
    atlas = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)

    num_slices = len(slices_rgba)
    for i in range(min(num_slices, grid_cols * grid_rows)):
        col = i % grid_cols
        row = i // grid_cols
        x0 = col * tile_size
        y0 = row * tile_size
        atlas[y0:y0+tile_size, x0:x0+tile_size] = slices_rgba[i]

    buf = io.BytesIO()
    img = Image.fromarray(atlas, mode='RGBA')
    img.save(buf, format='WEBP', quality=92)
    b64_str = base64.b64encode(buf.getvalue()).decode('ascii')
    return f"data:image/webp;base64,{b64_str}"


def generate_plotly_html(src_np, tgt_np, pred_np, output_path="brain_volume_3d_plotly.html"):
    """
    Genera una grafica 3D interactiva en Plotly con cortes apilados en el espacio 3D.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    print("-> Generando grafica interactiva Plotly 3D...")
    num_slices = src_np.shape[0]
    step = 2 if num_slices > 30 else 1
    selected_indices = list(range(0, num_slices, step))

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'surface'}, {'type': 'surface'}]],
        subplot_titles=(
            "<b>Ground Truth (DTI Real - Color FA)</b>",
            "<b>AXON-ViT (DTI Predicho por Transformer)</b>"
        ),
        horizontal_spacing=0.06
    )

    h, w = 128, 128
    downsample = 2
    xs = np.linspace(-6, 6, w // downsample)
    ys = np.linspace(-6, 6, h // downsample)
    X, Y = np.meshgrid(xs, ys)

    for idx in selected_indices:
        z_height = (idx - num_slices / 2.0) * 0.25
        Z = np.full_like(X, z_height)

        t_slice = tgt_np[idx]
        mask = (src_np[idx, 0] > 0.04)
        t_fa = np.sqrt(np.sum(t_slice**2, axis=0)) * mask
        t_fa_down = t_fa[::downsample, ::downsample]
        t_fa_down[t_fa_down < 0.02] = np.nan

        p_slice = pred_np[idx]
        p_fa = np.sqrt(np.sum(p_slice**2, axis=0)) * mask
        p_fa_down = p_fa[::downsample, ::downsample]
        p_fa_down[p_fa_down < 0.02] = np.nan

        fig.add_trace(
            go.Surface(
                x=X, y=Y, z=Z,
                surfacecolor=t_fa_down,
                colorscale='Turbo',
                cmin=0, cmax=1.0,
                showscale=False,
                opacity=0.85,
                hoverinfo='text',
                hovertext=f"Corte Real: {idx+1}/{num_slices}<br>Z: {z_height:.2f}"
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Surface(
                x=X, y=Y, z=Z,
                surfacecolor=p_fa_down,
                colorscale='Turbo',
                cmin=0, cmax=1.0,
                showscale=False,
                opacity=0.85,
                hoverinfo='text',
                hovertext=f"Corte AXON-ViT: {idx+1}/{num_slices}<br>Z: {z_height:.2f}"
            ),
            row=1, col=2
        )

    camera_setting = dict(
        eye=dict(x=1.6, y=-1.6, z=1.2),
        up=dict(x=0, y=0, z=1)
    )

    scene_layout = dict(
        xaxis=dict(showgrid=False, showticklabels=False, title="", backgroundcolor="#0c0e14"),
        yaxis=dict(showgrid=False, showticklabels=False, title="", backgroundcolor="#0c0e14"),
        zaxis=dict(showgrid=True, title="Eje Axial (Z)", gridcolor="#1e293b", backgroundcolor="#0c0e14"),
        camera=camera_setting,
        aspectmode='manual',
        aspectratio=dict(x=1, y=1, z=1.0)
    )

    fig.update_layout(
        title=dict(
            text="AXON-ViT: Comparacion Volumetrica 3D (Flujo Axonal Fusionado)",
            x=0.5, font=dict(size=20, color="#f1f5f9", family="Arial")
        ),
        paper_bgcolor="#0c0e14",
        plot_bgcolor="#0c0e14",
        font=dict(color="#cbd5e1"),
        scene=scene_layout,
        scene2=scene_layout,
        margin=dict(l=20, r=20, t=70, b=20),
        showlegend=False
    )

    fig.write_html(output_path, include_plotlyjs='cdn')
    print(f"-> Archivo Plotly 3D guardado exitosamente en: {output_path}")


def build_threejs_viewer_html(atlases, slice_metadata, global_stats, output_path="brain_volume_3d.html"):
    """
    Construye la aplicacion WebGL (Three.js) con fusion continua de capas,
    eliminando huecos entre cortes para mostrar el flujo axonal continuo.
    """
    html_content = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AXON-ViT | Visor de Volumen 3D (Flujo Axonal Fusionado)</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  
  <style>
    :root {{
      --bg-dark: #07090e;
      --panel-bg: rgba(14, 18, 27, 0.85);
      --panel-border: rgba(255, 255, 255, 0.08);
      --accent-cyan: #38bdf8;
      --accent-green: #4ade80;
      --accent-pink: #f43f5e;
      --accent-purple: #c084fc;
      --accent-amber: #fbbf24;
      --text-main: #f1f5f9;
      --text-dim: #94a3b8;
    }}

    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      user-select: none;
    }}

    body {{
      background-color: var(--bg-dark);
      color: var(--text-main);
      font-family: 'Outfit', sans-serif;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
    }}

    #webgl-canvas {{
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      z-index: 1;
    }}

    /* Barra Superior */
    .header-bar {{
      position: absolute;
      top: 16px;
      left: 20px;
      right: 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      z-index: 10;
      pointer-events: none;
    }}

    .title-group {{
      background: var(--panel-bg);
      backdrop-filter: blur(16px);
      border: 1px solid var(--panel-border);
      border-radius: 14px;
      padding: 10px 18px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.5);
      pointer-events: auto;
    }}

    .title-group h1 {{
      font-size: 18px;
      font-weight: 700;
      letter-spacing: -0.3px;
      display: flex;
      align-items: center;
      gap: 8px;
    }}

    .title-group h1 span.gradient {{
      background: linear-gradient(135deg, #38bdf8, #c084fc);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}

    .badge {{
      font-size: 10px;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 6px;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }}
    .badge-gpu {{
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent-cyan);
      border: 1px solid rgba(56, 189, 248, 0.3);
    }}

    .stats-bar {{
      display: flex;
      gap: 12px;
      pointer-events: auto;
    }}

    .stat-pill {{
      background: var(--panel-bg);
      backdrop-filter: blur(16px);
      border: 1px solid var(--panel-border);
      border-radius: 12px;
      padding: 8px 16px;
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }}

    .stat-label {{
      font-size: 10px;
      text-transform: uppercase;
      color: var(--text-dim);
      font-weight: 600;
      letter-spacing: 0.5px;
    }}

    .stat-val {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 15px;
      font-weight: 700;
    }}
    .stat-green {{ color: var(--accent-green); }}
    .stat-cyan {{ color: var(--accent-cyan); }}

    /* Etiquetas de Volumenes */
    .volume-tags {{
      position: absolute;
      top: 86px;
      left: 0;
      width: 100%;
      display: flex;
      justify-content: space-around;
      padding: 0 10%;
      z-index: 5;
      pointer-events: none;
    }}

    .vol-tag {{
      background: rgba(14, 18, 27, 0.88);
      backdrop-filter: blur(12px);
      border: 1px solid var(--panel-border);
      padding: 7px 16px;
      border-radius: 24px;
      font-size: 13px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 8px;
      box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    }}

    .tag-dot {{
      width: 9px;
      height: 9px;
      border-radius: 50%;
    }}
    .dot-target {{ background: var(--accent-green); box-shadow: 0 0 10px var(--accent-green); }}
    .dot-pred {{ background: var(--accent-pink); box-shadow: 0 0 10px var(--accent-pink); }}

    /* Dock de Controles */
    .control-dock {{
      position: absolute;
      top: 140px;
      left: 20px;
      width: 325px;
      max-height: calc(100vh - 165px);
      overflow-y: auto;
      background: var(--panel-bg);
      backdrop-filter: blur(20px);
      border: 1px solid var(--panel-border);
      border-radius: 18px;
      padding: 18px;
      z-index: 10;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6);
      scrollbar-width: thin;
      scrollbar-color: rgba(255,255,255,0.2) transparent;
    }}

    .control-section {{
      margin-bottom: 20px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
      padding-bottom: 16px;
    }}
    .control-section:last-child {{
      margin-bottom: 0;
      border-bottom: none;
      padding-bottom: 0;
    }}

    .section-title {{
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: var(--text-dim);
      margin-bottom: 12px;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 6px;
    }}

    .control-row {{
      margin-bottom: 12px;
    }}

    .row-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12px;
      margin-bottom: 6px;
      color: #cbd5e1;
    }}

    .val-display {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 11px;
      font-weight: 600;
      color: var(--accent-cyan);
    }}

    input[type="range"] {{
      width: 100%;
      height: 5px;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.12);
      outline: none;
      -webkit-appearance: none;
      cursor: pointer;
    }}

    input[type="range"]::-webkit-slider-thumb {{
      -webkit-appearance: none;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: var(--accent-cyan);
      box-shadow: 0 0 10px var(--accent-cyan);
      cursor: pointer;
      transition: transform 0.15s ease;
    }}
    input[type="range"]::-webkit-slider-thumb:hover {{
      transform: scale(1.2);
    }}

    .btn-grid {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
    }}

    .btn {{
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.08);
      color: #cbd5e1;
      padding: 8px 10px;
      border-radius: 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }}

    .btn:hover {{
      background: rgba(255, 255, 255, 0.12);
      color: #fff;
      border-color: rgba(255, 255, 255, 0.2);
    }}

    .btn.active {{
      background: rgba(56, 189, 248, 0.2);
      border-color: var(--accent-cyan);
      color: #fff;
      box-shadow: 0 0 12px rgba(56, 189, 248, 0.3);
    }}

    .btn-fuse {{
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.2), rgba(192, 132, 252, 0.2));
      border-color: rgba(56, 189, 248, 0.4);
      color: #fff;
      font-weight: 700;
    }}
    .btn-fuse.active {{
      background: linear-gradient(135deg, #0284c7, #9333ea);
      box-shadow: 0 0 14px rgba(56, 189, 248, 0.45);
      border-color: #fff;
    }}

    .btn-full {{
      grid-column: span 2;
    }}

    /* Inspector Card */
    .inspector-card {{
      position: absolute;
      bottom: 20px;
      right: 20px;
      width: 380px;
      background: var(--panel-bg);
      backdrop-filter: blur(20px);
      border: 1px solid var(--panel-border);
      border-radius: 18px;
      padding: 16px;
      z-index: 10;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6);
    }}

    .inspector-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 8px;
    }}

    .slice-num-title {{
      font-size: 14px;
      font-weight: 700;
      color: #f1f5f9;
    }}

    .slice-region-hint {{
      font-size: 11px;
      color: var(--accent-cyan);
      margin-bottom: 12px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    .preview-quad {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin-bottom: 12px;
    }}

    .quad-item {{
      background: #000;
      border-radius: 8px;
      overflow: hidden;
      border: 1px solid rgba(255,255,255,0.1);
      position: relative;
    }}

    .quad-canvas {{
      width: 100%;
      aspect-ratio: 1;
      display: block;
    }}

    .quad-label {{
      position: absolute;
      bottom: 2px;
      left: 4px;
      font-size: 8.5px;
      font-weight: 700;
      text-transform: uppercase;
      background: rgba(0,0,0,0.7);
      padding: 1px 4px;
      border-radius: 3px;
    }}

    .metrics-row {{
      display: flex;
      justify-content: space-between;
      background: rgba(255, 255, 255, 0.04);
      border-radius: 8px;
      padding: 8px 12px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 11px;
    }}

    /* Leyenda de Orientacion DTI */
    .color-legend {{
      position: absolute;
      bottom: 20px;
      left: 20px;
      background: var(--panel-bg);
      backdrop-filter: blur(16px);
      border: 1px solid var(--panel-border);
      border-radius: 14px;
      padding: 10px 14px;
      z-index: 10;
      font-size: 10.5px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }}

    .legend-item {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 4px;
      color: #cbd5e1;
    }}
    .legend-item:last-child {{ margin-bottom: 0; }}

    .legend-pill {{
      width: 10px;
      height: 10px;
      border-radius: 3px;
    }}
    .pill-red {{ background: #ef4444; box-shadow: 0 0 6px #ef4444; }}
    .pill-green {{ background: #22c55e; box-shadow: 0 0 6px #22c55e; }}
    .pill-blue {{ background: #3b82f6; box-shadow: 0 0 6px #3b82f6; }}

    .help-tooltip {{
      position: absolute;
      top: 16px;
      right: 320px;
      font-size: 11px;
      color: var(--text-dim);
      background: rgba(0,0,0,0.6);
      padding: 6px 12px;
      border-radius: 20px;
      border: 1px solid rgba(255,255,255,0.08);
      pointer-events: none;
    }}
  </style>
  
  <!-- Three.js con fallback automatico -->
  <script src="assets/three.min.js"></script>
  <script>
    if (typeof THREE === 'undefined') {{
      document.write('<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"><\\/script>');
    }}
  </script>
  <script src="assets/OrbitControls.js"></script>
  <script>
    if (typeof THREE.OrbitControls === 'undefined') {{
      document.write('<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"><\\/script>');
    }}
  </script>
</head>
<body>

  <canvas id="webgl-canvas"></canvas>

  <!-- Barra Superior -->
  <header class="header-bar">
    <div class="title-group">
      <h1>
        <span>[3D]</span>
        <span class="gradient">AXON-ViT</span>
        <span style="color: #64748b; font-weight: 300;">|</span>
        <span style="font-size: 14px; font-weight: 600;">Reconstruccion Volumetrica 3D</span>
        <span class="badge badge-gpu">WebGL Estatico</span>
      </h1>
    </div>

    <div class="stats-bar">
      <div class="stat-pill">
        <span class="stat-label">PSNR Volumetrico 3D</span>
        <span class="stat-val stat-green">{global_stats['psnr']:.2f} dB</span>
      </div>
      <div class="stat-pill">
        <span class="stat-label">MAE Tejido Cerebral</span>
        <span class="stat-val stat-cyan">{global_stats['mae']:.4f}</span>
      </div>
      <div class="stat-pill">
        <span class="stat-label">Cortes Axiales Apilados</span>
        <span class="stat-val" style="color: #cbd5e1;">{global_stats['num_slices']}</span>
      </div>
    </div>
  </header>

  <!-- Etiquetas de los Volumenes -->
  <div class="volume-tags" id="volTags">
    <div class="vol-tag">
      <div class="tag-dot dot-target"></div>
      <span>TARGET: DTI Real (Ground Truth)</span>
    </div>
    <div class="vol-tag">
      <div class="tag-dot dot-pred"></div>
      <span>MODELO: AXON-ViT Predicho</span>
    </div>
  </div>

  <!-- Dock de Controles -->
  <aside class="control-dock">
    
    <!-- Seccion 1: Fusión y Flujo de Capas -->
    <div class="control-section">
      <div class="section-title">🌊 Fusion de Capas y Flujo Axonal</div>
      
      <div class="btn-grid" style="margin-bottom: 14px;">
        <button class="btn btn-fuse active btn-full" id="btnPresetFused" title="Capas compactadas para continuidad total del flujo">🌊 Flujo Axonal Fusionado (Recomendado)</button>
        <button class="btn" id="btnPresetAnatomic" title="Espaciado segun proporcion anatomica 1:1">🧬 Escala Anatomica</button>
        <button class="btn" id="btnPresetExpanded" title="Separa las laminas para inspeccion individual">📑 Separar Laminas</button>
      </div>

      <div class="control-row">
        <div class="row-header">
          <span>Espaciado Z (Fusion de Capas)</span>
          <span class="val-display" id="valSpacing">0.14x</span>
        </div>
        <input type="range" id="sliderSpacing" min="0.04" max="0.70" step="0.01" value="0.14">
      </div>

      <div class="control-row">
        <div class="row-header">
          <span>Opacidad y Transparencia 3D</span>
          <span class="val-display" id="valOpacity">70%</span>
        </div>
        <input type="range" id="sliderOpacity" min="0.05" max="1.00" step="0.01" value="0.70">
        <div class="btn-grid" style="grid-template-columns: repeat(3, 1fr); margin-top: 8px;">
          <button class="btn" id="btnOpTrans" title="Alta transparencia para ver fibras profundas">💎 40%</button>
          <button class="btn active" id="btnOpOpt" title="Transparencia balanceada (Recomendada)">🔮 70%</button>
          <button class="btn" id="btnOpSolid" title="Mayor densidad">🧱 90%</button>
        </div>
      </div>

      <div class="control-row">
        <div class="row-header">
          <span>Claridad / Modo de Fusión</span>
        </div>
        <div class="btn-grid" style="grid-template-columns: 1fr 1fr; margin-top: 4px;">
          <button class="btn active" id="btnBlendNormal" title="Mezcla estándar con tejido completo">🔮 Volumétrico</button>
          <button class="btn" id="btnBlendAdditive" title="Elimina la neblina oscura y hace brillar los tractos axionales internos">⚡ Tractos Nítidos</button>
        </div>
      </div>

      <div class="control-row">
        <div class="row-header">
          <span>Corte Inferior (Clip Min)</span>
          <span class="val-display" id="valClipMin">Corte 1</span>
        </div>
        <input type="range" id="sliderClipMin" min="1" max="{global_stats['num_slices']}" step="1" value="1">
      </div>

      <div class="control-row">
        <div class="row-header">
          <span>Corte Superior (Clip Max)</span>
          <span class="val-display" id="valClipMax">Corte {global_stats['num_slices']}</span>
        </div>
        <input type="range" id="sliderClipMax" min="1" max="{global_stats['num_slices']}" step="1" value="{global_stats['num_slices']}">
        <div class="btn-grid" style="grid-template-columns: 1fr 1fr; margin-top: 8px;">
          <button class="btn" id="btnClipCenter" title="Aísla el cuerpo calloso y vías internas sin corteza superficial">🔬 Núcleo (20-42)</button>
          <button class="btn" id="btnClipAll" title="Ver todo el cerebro de base a vértice">🧠 Todo (1-{global_stats['num_slices']})</button>
        </div>
      </div>

      <div class="control-row">
        <div class="row-header">
          <span>Corte Activo (Escaneo)</span>
          <span class="val-display" id="valActiveSlice">Corte 29</span>
        </div>
        <input type="range" id="sliderActiveSlice" min="1" max="{global_stats['num_slices']}" step="1" value="29">
      </div>
    </div>

    <!-- Seccion 2: Modo de Comparacion -->
    <div class="control-section">
      <div class="section-title">Modo de Comparacion</div>
      <div class="btn-grid">
        <button class="btn active" id="btnSideBySide" title="Ver ambos cerebros lado a lado en 3D">Lado a Lado</button>
        <button class="btn" id="btnOverlay" title="Superponer ambos volumenes en el origen">Superpuesto</button>
        <button class="btn" id="btnModeError" title="Mostrar volumen 3D del mapa de error absoluto">Vol. de Error</button>
        <button class="btn" id="btnModeAnatomical" title="Comparar entrada b0 frente a prediccion">Anatomia vs DTI</button>
      </div>
    </div>

    <!-- Seccion 3: Vistas Rapidas de Camara -->
    <div class="control-section">
      <div class="section-title">Perspectivas Anatomicas</div>
      <div class="btn-grid">
        <button class="btn" id="btnCamIso">Isometrica</button>
        <button class="btn" id="btnCamAxial">Axial (Top)</button>
        <button class="btn" id="btnCamCoronal">Coronal (Front)</button>
        <button class="btn" id="btnCamSagittal">Sagital (Side)</button>
        <button class="btn btn-full" id="btnResetView">Reiniciar Camara</button>
      </div>
    </div>

    <!-- Seccion 4: Ajustes Auxiliares -->
    <div class="control-section">
      <div class="btn-grid">
        <button class="btn btn-full active" id="btnToggleGrid">Cuadricula de Referencia 3D</button>
      </div>
    </div>

  </aside>

  <!-- Leyenda de Ejes DTI -->
  <div class="color-legend">
    <div style="font-weight: 700; margin-bottom: 6px; color: #94a3b8;">ORIENTACION AXONAL (DTI)</div>
    <div class="legend-item">
      <div class="legend-pill pill-red"></div>
      <span><b>Rojo (X):</b> Izquierda ↔ Derecha (Cuerpo Calloso)</span>
    </div>
    <div class="legend-item">
      <div class="legend-pill pill-green"></div>
      <span><b>Verde (Y):</b> Frontal ↔ Occipital</span>
    </div>
    <div class="legend-item">
      <div class="legend-pill pill-blue"></div>
      <span><b>Azul (Z):</b> Craneo-Caudal (Tracto Corticoespinal)</span>
    </div>
  </div>

  <!-- Inspector del Corte Activo -->
  <div class="inspector-card" id="inspectorCard">
    <div class="inspector-head">
      <div class="slice-num-title" id="inspSliceTitle">Corte Axial #29 de {global_stats['num_slices']}</div>
      <span class="badge" style="background: rgba(251,191,36,0.15); color: var(--accent-amber); font-size: 9px;">INSPECTOR 2D</span>
    </div>
    <div class="slice-region-hint" id="inspRegionHint">Nivel Medio / Cuerpo Calloso y Ventriculos</div>

    <div class="preview-quad">
      <div class="quad-item">
        <canvas class="quad-canvas" id="canvasSrc"></canvas>
        <span class="quad-label" style="color: #93c5fd;">1. b0 Entrada</span>
      </div>
      <div class="quad-item">
        <canvas class="quad-canvas" id="canvasTgt"></canvas>
        <span class="quad-label" style="color: #86efac;">2. DTI Real</span>
      </div>
      <div class="quad-item">
        <canvas class="quad-canvas" id="canvasPred"></canvas>
        <span class="quad-label" style="color: #fca5a5;">3. AXON-ViT</span>
      </div>
    </div>

    <div class="metrics-row">
      <span>PSNR Corte: <b id="inspPsnr" style="color: var(--accent-green);">21.40 dB</b></span>
      <span>MAE Corte: <b id="inspMae" style="color: var(--accent-cyan);">0.0542</b></span>
    </div>
  </div>

  <div class="help-tooltip">Click izquierdo: Rotar 3D | Click derecho: Desplazar | Rueda: Zoom (Estático, Sin Giro)</div>

  <script>
    // Inyeccion de Datos desde Python
    const METADATA = {json.dumps(slice_metadata)};
    const TOTAL_SLICES = {global_stats['num_slices']};
    
    // Atlas WebP en Base64
    const ATLAS_URLS = {{
      tgt: "{atlases['tgt']}",
      pred: "{atlases['pred']}",
      src: "{atlases['src']}",
      err: "{atlases['err']}"
    }};

    // Variables Principales de Three.js
    let scene, camera, renderer, controls;
    let groupTgt, groupPred, groupHighlight;
    let gridHelper;
    // Espaciado por defecto compacto (0.14) para fusion continua del flujo sin separacion
    let currentSpacing = 0.14;
    let currentOpacity = 0.70;
    let currentBlending = THREE.NormalBlending;
    let clipMin = 1;
    let clipMax = TOTAL_SLICES;
    let activeSlice = 29;
    let isSideBySide = true;
    let currentViewMode = 'standard';

    const textures = {{}};
    const atlasImages = {{}};

    function init() {{
      const container = document.getElementById('webgl-canvas');
      
      // 1. Escena
      scene = new THREE.Scene();
      scene.background = new THREE.Color(0x07090e);
      scene.fog = new THREE.FogExp2(0x07090e, 0.01);

      // 2. Camara centrada en el volumen compacto
      camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
      camera.position.set(0, 10, 32);

      // 3. Renderer
      renderer = new THREE.WebGLRenderer({{ canvas: container, antialias: true, alpha: false }});
      renderer.setSize(window.innerWidth, window.innerHeight);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.15;

      // 4. Controles de Orbita 100% ESTÁTICOS (SIN auto-rotacion, freno inmediato al soltar raton)
      controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.20; // Frena al instante sin deslizamiento inercial
      controls.autoRotate = false;   // Desactivado estrictamente
      controls.maxDistance = 100;
      controls.minDistance = 4;
      controls.target.set(0, 0, 0);

      // 5. Iluminacion
      const ambientLight = new THREE.AmbientLight(0xffffff, 0.95);
      scene.add(ambientLight);

      const dirLight = new THREE.DirectionalLight(0xffffff, 0.4);
      dirLight.position.set(15, 30, 20);
      scene.add(dirLight);

      gridHelper = new THREE.GridHelper(60, 30, 0x1e293b, 0x0f172a);
      gridHelper.position.y = -8;
      scene.add(gridHelper);

      // 6. Grupos de Volumenes
      groupTgt = new THREE.Group();
      groupPred = new THREE.Group();
      groupHighlight = new THREE.Group();
      scene.add(groupTgt);
      scene.add(groupPred);
      scene.add(groupHighlight);

      loadAtlasTextures(() => {{
        buildVolumes();
        updatePositions();
        updateHighlightPlanes();
        updateInspector2D(activeSlice);
        animate();
      }});

      setupEventListeners();
      window.addEventListener('resize', onWindowResize);
    }}

    function loadAtlasTextures(callback) {{
      let loadedCount = 0;
      const keys = Object.keys(ATLAS_URLS);

      keys.forEach(key => {{
        const img = new Image();
        img.src = ATLAS_URLS[key];
        img.onload = () => {{
          atlasImages[key] = img;
          const tex = new THREE.Texture(img);
          tex.needsUpdate = true;
          tex.generateMipmaps = true;
          tex.minFilter = THREE.LinearMipmapLinearFilter;
          tex.magFilter = THREE.LinearFilter;
          textures[key] = tex;

          loadedCount++;
          if (loadedCount === keys.length) {{
            callback();
          }}
        }};
      }});
    }}

    function createSliceMesh(sliceIdx, texture, width = 10, height = 10) {{
      const col = sliceIdx % 8;
      const row = Math.floor(sliceIdx / 8);
      
      const uMin = col / 8.0;
      const uMax = (col + 1) / 8.0;
      const vBottom = 1.0 - (row + 1) / 8.0;
      const vTop = 1.0 - row / 8.0;

      const geom = new THREE.PlaneGeometry(width, height);
      const uvAttr = geom.attributes.uv;
      
      uvAttr.setXY(0, uMin, vTop);
      uvAttr.setXY(1, uMax, vTop);
      uvAttr.setXY(2, uMin, vBottom);
      uvAttr.setXY(3, uMax, vBottom);
      uvAttr.needsUpdate = true;

      const mat = new THREE.MeshBasicMaterial({{
        map: texture,
        transparent: true,
        opacity: currentOpacity,
        side: THREE.DoubleSide,
        depthWrite: false,
        blending: currentBlending
      }});

      const mesh = new THREE.Mesh(geom, mat);
      mesh.rotation.x = -Math.PI / 2; // Plano horizontal axial (XZ)
      mesh.userData = {{ sliceIdx: sliceIdx }};
      return mesh;
    }}

    function buildVolumes() {{
      while(groupTgt.children.length > 0) groupTgt.remove(groupTgt.children[0]);
      while(groupPred.children.length > 0) groupPred.remove(groupPred.children[0]);

      for (let i = 0; i < TOTAL_SLICES; i++) {{
        const meshTgt = createSliceMesh(i, textures.tgt);
        const meshPred = createSliceMesh(i, textures.pred);
        groupTgt.add(meshTgt);
        groupPred.add(meshPred);
      }}

      addBoundingBox(groupTgt, 0x22c55e);
      addBoundingBox(groupPred, 0xf43f5e);
    }}

    function addBoundingBox(group, colorHex) {{
      const boxGeom = new THREE.BoxGeometry(10.1, 1, 10.1);
      const wireMat = new THREE.LineBasicMaterial({{ color: colorHex, transparent: true, opacity: 0.35 }});
      const edges = new THREE.EdgesGeometry(boxGeom);
      const boxLine = new THREE.LineSegments(edges, wireMat);
      boxLine.name = "bbox";
      group.add(boxLine);
    }}

    function updatePositions() {{
      const totalH = (TOTAL_SLICES - 1) * currentSpacing;
      
      for (let i = 0; i < TOTAL_SLICES; i++) {{
        const yPos = (i - (TOTAL_SLICES - 1) / 2) * currentSpacing;
        const isVisible = (i + 1 >= clipMin) && (i + 1 <= clipMax);

        const mTgt = groupTgt.children[i];
        const mPred = groupPred.children[i];

        if (mTgt) {{
          mTgt.position.y = yPos;
          mTgt.visible = isVisible;
          mTgt.material.opacity = currentOpacity;
        }}
        if (mPred) {{
          mPred.position.y = yPos;
          mPred.visible = isVisible;
          mPred.material.opacity = currentOpacity;
        }}
      }}

      if (isSideBySide) {{
        groupTgt.position.x = -12.5;
        groupPred.position.x = 12.5;
        document.getElementById('volTags').style.display = 'flex';
      }} else {{
        groupTgt.position.x = 0;
        groupPred.position.x = 0;
        document.getElementById('volTags').style.display = 'none';
      }}

      [groupTgt, groupPred].forEach(grp => {{
        const bbox = grp.getObjectByName("bbox");
        if (bbox) {{
          bbox.scale.set(1, Math.max(totalH, 0.4), 1);
          bbox.position.y = 0;
        }}
      }});

      updateHighlightPlanes();
    }}

    function updateHighlightPlanes() {{
      while(groupHighlight.children.length > 0) groupHighlight.remove(groupHighlight.children[0]);

      if (activeSlice < clipMin || activeSlice > clipMax) return;

      const idx = activeSlice - 1;
      const yPos = (idx - (TOTAL_SLICES - 1) / 2) * currentSpacing;

      function createOutline() {{
        const geom = new THREE.PlaneGeometry(10.2, 10.2);
        const edges = new THREE.EdgesGeometry(geom);
        const lineMat = new THREE.LineBasicMaterial({{ color: 0x38bdf8, linewidth: 2 }});
        const line = new THREE.LineSegments(edges, lineMat);
        line.rotation.x = -Math.PI / 2;
        line.position.y = yPos;
        return line;
      }}

      if (isSideBySide) {{
        const h1 = createOutline();
        h1.position.x = -12.5;
        const h2 = createOutline();
        h2.position.x = 12.5;
        groupHighlight.add(h1);
        groupHighlight.add(h2);
      }} else {{
        const h = createOutline();
        h.position.x = 0;
        groupHighlight.add(h);
      }}
    }}

    function updateInspector2D(sliceNum) {{
      const meta = METADATA[sliceNum - 1];
      if (!meta) return;

      document.getElementById('inspSliceTitle').innerText = `Corte Axial #${{sliceNum}} de ${{TOTAL_SLICES}}`;
      document.getElementById('inspRegionHint').innerText = meta.region;
      document.getElementById('inspPsnr').innerText = `${{meta.psnr.toFixed(2)}} dB`;
      document.getElementById('inspMae').innerText = meta.mae.toFixed(4);

      const col = (sliceNum - 1) % 8;
      const row = Math.floor((sliceNum - 1) / 8);
      const sx = col * 128;
      const sy = row * 128;

      function drawToCanvas(canvasId, imgKey) {{
        const canvas = document.getElementById(canvasId);
        if (!canvas || !atlasImages[imgKey]) return;
        canvas.width = 128;
        canvas.height = 128;
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, 128, 128);
        ctx.drawImage(atlasImages[imgKey], sx, sy, 128, 128, 0, 0, 128, 128);
      }}

      drawToCanvas('canvasSrc', 'src');
      drawToCanvas('canvasTgt', 'tgt');
      drawToCanvas('canvasPred', currentViewMode === 'error' ? 'err' : 'pred');
    }}

    function setViewMode(mode) {{
      currentViewMode = mode;
      document.querySelectorAll('#btnSideBySide, #btnOverlay, #btnModeError, #btnModeAnatomical').forEach(b => b.classList.remove('active'));

      if (mode === 'side-by-side') {{
        isSideBySide = true;
        document.getElementById('btnSideBySide').classList.add('active');
        applyTexturesToGroup(groupTgt, textures.tgt);
        applyTexturesToGroup(groupPred, textures.pred);
      }} else if (mode === 'overlay') {{
        isSideBySide = false;
        document.getElementById('btnOverlay').classList.add('active');
        applyTexturesToGroup(groupTgt, textures.tgt);
        applyTexturesToGroup(groupPred, textures.pred);
      }} else if (mode === 'error') {{
        document.getElementById('btnModeError').classList.add('active');
        applyTexturesToGroup(groupPred, textures.err);
      }} else if (mode === 'anatomical') {{
        document.getElementById('btnModeAnatomical').classList.add('active');
        applyTexturesToGroup(groupTgt, textures.src);
        applyTexturesToGroup(groupPred, textures.pred);
      }}

      updatePositions();
      updateInspector2D(activeSlice);
    }}

    function applyTexturesToGroup(group, tex) {{
      for (let i = 0; i < TOTAL_SLICES; i++) {{
        const mesh = group.children[i];
        if (mesh && mesh.material) {{
          mesh.material.map = tex;
          mesh.material.needsUpdate = true;
        }}
      }}
    }}

    function applySpacing(val) {{
      currentSpacing = val;
      document.getElementById('sliderSpacing').value = val;
      document.getElementById('valSpacing').innerText = val.toFixed(2) + 'x';

      document.querySelectorAll('#btnPresetFused, #btnPresetAnatomic, #btnPresetExpanded').forEach(b => b.classList.remove('active'));

      if (Math.abs(val - 0.14) < 0.02) {{
        document.getElementById('btnPresetFused').classList.add('active');
      }} else if (Math.abs(val - 0.22) < 0.03) {{
        document.getElementById('btnPresetAnatomic').classList.add('active');
      }} else if (val > 0.30) {{
        document.getElementById('btnPresetExpanded').classList.add('active');
      }}

      updatePositions();
    }}

    function setOpacity(val) {{
      currentOpacity = val;
      document.getElementById('sliderOpacity').value = val;
      document.getElementById('valOpacity').innerText = Math.round(val * 100) + '%';

      document.querySelectorAll('#btnOpTrans, #btnOpOpt, #btnOpSolid').forEach(b => b.classList.remove('active'));
      if (Math.abs(val - 0.40) < 0.05) {{
        document.getElementById('btnOpTrans')?.classList.add('active');
      }} else if (Math.abs(val - 0.70) < 0.05) {{
        document.getElementById('btnOpOpt')?.classList.add('active');
      }} else if (Math.abs(val - 0.90) < 0.05) {{
        document.getElementById('btnOpSolid')?.classList.add('active');
      }}

      updatePositions();
    }}

    function setBlendingMode(isAdditive) {{
      currentBlending = isAdditive ? THREE.AdditiveBlending : THREE.NormalBlending;
      document.getElementById('btnBlendNormal')?.classList.toggle('active', !isAdditive);
      document.getElementById('btnBlendAdditive')?.classList.toggle('active', isAdditive);

      [groupTgt, groupPred].forEach(group => {{
        group.children.forEach(mesh => {{
          if (mesh && mesh.material && mesh.name !== 'bbox') {{
            mesh.material.blending = currentBlending;
            mesh.material.needsUpdate = true;
          }}
        }});
      }});
    }}

    function applyClipping(minVal, maxVal) {{
      clipMin = minVal;
      clipMax = maxVal;
      document.getElementById('sliderClipMin').value = clipMin;
      document.getElementById('valClipMin').innerText = 'Corte ' + clipMin;
      document.getElementById('sliderClipMax').value = clipMax;
      document.getElementById('valClipMax').innerText = 'Corte ' + clipMax;
      updatePositions();
    }}

    function setupEventListeners() {{
      // Presets de Fusión (Conservan la opacidad elegida por el usuario)
      document.getElementById('btnPresetFused').addEventListener('click', () => applySpacing(0.14));
      document.getElementById('btnPresetAnatomic').addEventListener('click', () => applySpacing(0.22));
      document.getElementById('btnPresetExpanded').addEventListener('click', () => applySpacing(0.42));

      // Botones de Modo de Fusión / Claridad
      document.getElementById('btnBlendNormal').addEventListener('click', () => setBlendingMode(false));
      document.getElementById('btnBlendAdditive').addEventListener('click', () => setBlendingMode(true));

      // Botones rápidos de Opacidad
      document.getElementById('btnOpTrans').addEventListener('click', () => setOpacity(0.40));
      document.getElementById('btnOpOpt').addEventListener('click', () => setOpacity(0.70));
      document.getElementById('btnOpSolid').addEventListener('click', () => setOpacity(0.90));

      // Botones rápidos de Clipping
      document.getElementById('btnClipCenter').addEventListener('click', () => applyClipping(20, 42));
      document.getElementById('btnClipAll').addEventListener('click', () => applyClipping(1, TOTAL_SLICES));

      // Slider de Espaciado Z
      const sSpacing = document.getElementById('sliderSpacing');
      sSpacing.addEventListener('input', (e) => {{
        applySpacing(parseFloat(e.target.value));
      }});

      // Slider de Opacidad
      const sOpacity = document.getElementById('sliderOpacity');
      sOpacity.addEventListener('input', (e) => {{
        setOpacity(parseFloat(e.target.value));
      }});

      // Clipping Min
      const sClipMin = document.getElementById('sliderClipMin');
      sClipMin.addEventListener('input', (e) => {{
        clipMin = parseInt(e.target.value);
        if (clipMin > clipMax) {{
          clipMax = clipMin;
          document.getElementById('sliderClipMax').value = clipMax;
          document.getElementById('valClipMax').innerText = 'Corte ' + clipMax;
        }}
        document.getElementById('valClipMin').innerText = 'Corte ' + clipMin;
        updatePositions();
      }});

      // Clipping Max
      const sClipMax = document.getElementById('sliderClipMax');
      sClipMax.addEventListener('input', (e) => {{
        clipMax = parseInt(e.target.value);
        if (clipMax < clipMin) {{
          clipMin = clipMax;
          document.getElementById('sliderClipMin').value = clipMin;
          document.getElementById('valClipMin').innerText = 'Corte ' + clipMin;
        }}
        document.getElementById('valClipMax').innerText = 'Corte ' + clipMax;
        updatePositions();
      }});

      // Corte Activo
      const sActive = document.getElementById('sliderActiveSlice');
      sActive.addEventListener('input', (e) => {{
        activeSlice = parseInt(e.target.value);
        document.getElementById('valActiveSlice').innerText = 'Corte ' + activeSlice;
        updateHighlightPlanes();
        updateInspector2D(activeSlice);
      }});

      // Modos de Comparacion
      document.getElementById('btnSideBySide').addEventListener('click', () => setViewMode('side-by-side'));
      document.getElementById('btnOverlay').addEventListener('click', () => setViewMode('overlay'));
      document.getElementById('btnModeError').addEventListener('click', () => setViewMode('error'));
      document.getElementById('btnModeAnatomical').addEventListener('click', () => setViewMode('anatomical'));

      // Camaras Rapidas
      document.getElementById('btnCamIso').addEventListener('click', () => setCameraView(0, 10, 32));
      document.getElementById('btnCamAxial').addEventListener('click', () => setCameraView(0, 38, 0.01));
      document.getElementById('btnCamCoronal').addEventListener('click', () => setCameraView(0, 0, 38));
      document.getElementById('btnCamSagittal').addEventListener('click', () => setCameraView(38, 0, 0));
      document.getElementById('btnResetView').addEventListener('click', () => {{
        controls.reset();
        setCameraView(0, 10, 32);
      }});

      document.getElementById('btnToggleGrid').addEventListener('click', (e) => {{
        gridHelper.visible = !gridHelper.visible;
        e.target.classList.toggle('active', gridHelper.visible);
      }});

      window.addEventListener('keydown', (e) => {{
        if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {{
          if (activeSlice < TOTAL_SLICES) {{
            activeSlice++;
            sActive.value = activeSlice;
            sActive.dispatchEvent(new Event('input'));
          }}
        }} else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {{
          if (activeSlice > 1) {{
            activeSlice--;
            sActive.value = activeSlice;
            sActive.dispatchEvent(new Event('input'));
          }}
        }}
      }});
    }}

    function setCameraView(x, y, z) {{
      camera.position.set(x, y, z);
      camera.lookAt(0, 0, 0);
      controls.target.set(0, 0, 0);
      controls.update();
    }}

    function onWindowResize() {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }}

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}

    window.onload = init;
  </script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"-> Aplicacion WebGL 3D compilada exitosamente en: {output_path}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Visor de Volumen 3D Interactivo para AXON-ViT")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Ruta opcional al dataset (.pt). Por defecto usa data/brain_dti_dataset.pt (volumen 3D coherente de 58 cortes)")
    parser.add_argument("--split", type=str, default="all", choices=["all", "val", "train"],
                        help="Conjunto de datos a procesar: all (por defecto, 58 cortes), val, o train")
    parser.add_argument("--engine", type=str, default="webgl", choices=["webgl", "plotly", "both"],
                        help="Motor de renderizado 3D: webgl (recomendado, acelerado por GPU), plotly, o both")
    parser.add_argument("--output", type=str, default="brain_volume_3d.html",
                        help="Nombre del archivo HTML de salida")
    parser.add_argument("--no-browser", action="store_true",
                        help="No abrir automaticamente el navegador al terminar")
    args = parser.parse_args()

    print("\n" + "="*70)
    print("[AXON-ViT] GENERADOR DEL VISOR DE VOLUMEN 3D INTERACTIVO")
    print("="*70)

    # Rutas
    single_path = os.path.join(script_dir, "data", "brain_dti_dataset.pt")
    multi_path = os.path.join(script_dir, "data", "brain_dti_multisubject.pt")
    if args.dataset:
        dataset_path = args.dataset
    elif os.path.exists(single_path):
        dataset_path = single_path
    else:
        dataset_path = multi_path

    ckpt_clean = os.path.join(script_dir, "checkpoints", "best_transformer.pth")
    ckpt_old = os.path.join(script_dir, "best_dti_transformer.pth")
    weights_path = ckpt_clean if os.path.exists(ckpt_clean) else ckpt_old

    if not os.path.exists(dataset_path):
        print(f"Error: No se encontro el dataset en {dataset_path}")
        return
    if not os.path.exists(weights_path):
        print(f"Error: No se encontro el checkpoint en {weights_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"1. Dispositivo de Computo: {device}")
    print(f"   Cargando Dataset: {os.path.basename(dataset_path)}")
    data = torch.load(dataset_path, weights_only=True)

    if args.split == "val":
        src_all = data['val_src']
        tgt_all = data['val_tgt']
        print(f"   Modo: VALIDACION ({src_all.size(0)} cortes)")
    elif args.split == "train":
        src_all = data['train_src']
        tgt_all = data['train_tgt']
        print(f"   Modo: ENTRENAMIENTO ({src_all.size(0)} cortes)")
    else:
        src_all = data.get('all_src', torch.cat([data['train_src'], data['val_src']], dim=0))
        tgt_all = data.get('all_tgt', torch.cat([data['train_tgt'], data['val_tgt']], dim=0))
        print(f"   Modo: CEREBRO COMPLETO ({src_all.size(0)} cortes axiales)")

    if src_all.size(0) > 64:
        print(f"   [Aviso] Se limitan a los primeros 58 cortes para representar un volumen cerebral 3D continuo.")
        src_all = src_all[:58]
        tgt_all = tgt_all[:58]

    num_slices = src_all.size(0)

    # Cargar modelo Transformer
    print(f"2. Cargando Pesos del Transformer: {os.path.basename(weights_path)}")
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    num_patches = state_dict['pos_embed'].shape[1]
    patch_size = int(128 // (num_patches ** 0.5))

    model = BrainImageToDTITransformer(
        img_size=128, patch_size=patch_size, d_model=256, nhead=4, num_layers=2
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    # Inferencia volumetrica completa
    print("3. Ejecutando inferencia 3D sobre todos los cortes axiales...")
    preds_all = []
    with torch.no_grad():
        for i in range(0, num_slices, 16):
            batch = src_all[i:i+16].to(device)
            with torch.amp.autocast(device_type="cuda" if "cuda" in str(device) else "cpu"):
                preds_all.append(model(batch).float().cpu())
    preds_all = torch.cat(preds_all, dim=0)

    src_numpy = src_all.numpy()
    tgt_numpy = tgt_all.numpy()
    pred_numpy = preds_all.numpy()

    # 4. Calculo de metricas y preparacion de cortes RGBA
    print("4. Empaquetando atlas de texturas volumetricas (WebP con canal alfa)...")
    slices_tgt_rgba = []
    slices_pred_rgba = []
    slices_src_rgba = []
    slices_err_rgba = []
    slice_metadata = []

    global_mses = []
    global_maes = []

    for idx in range(num_slices):
        s_img = src_numpy[idx, 0]
        t_img = np.clip(np.transpose(tgt_numpy[idx], (1, 2, 0)), 0.0, 1.0)
        p_img = np.clip(np.transpose(pred_numpy[idx], (1, 2, 0)), 0.0, 1.0)

        mask = (s_img > 0.04)
        for c in range(3):
            p_img[:, :, c] *= mask
            t_img[:, :, c] *= mask

        err_map = np.mean(np.abs(t_img - p_img), axis=2) * mask

        if np.any(mask):
            mse = float(np.mean((t_img[mask] - p_img[mask]) ** 2))
            mae = float(np.mean(np.abs(t_img[mask] - p_img[mask])))
            psnr = float(calculate_psnr(t_img, p_img))
        else:
            mse, mae, psnr = 0.0, 0.0, 99.0

        global_mses.append(mse)
        global_maes.append(mae)

        slice_metadata.append({
            "slice": idx + 1,
            "psnr": round(psnr, 2),
            "mae": round(mae, 4),
            "region": get_region_name(idx, num_slices)
        })

        alpha = (mask * 255).astype(np.uint8)

        t_rgba = np.dstack([(t_img * 255).astype(np.uint8), alpha])
        slices_tgt_rgba.append(t_rgba)

        p_rgba = np.dstack([(p_img * 255).astype(np.uint8), alpha])
        slices_pred_rgba.append(p_rgba)

        s_norm = np.clip(s_img / max(np.max(s_img), 1e-4), 0.0, 1.0)
        s_gray = (s_norm * 255).astype(np.uint8)
        slices_src_rgba.append(np.dstack([s_gray, s_gray, s_gray, alpha]))

        err_norm = np.clip(err_map / 0.35, 0.0, 1.0)
        err_colored = (cm.magma(err_norm)[:, :, :3] * 255).astype(np.uint8)
        slices_err_rgba.append(np.dstack([err_colored, alpha]))

    global_mse = np.mean(global_mses)
    global_psnr = 20 * np.log10(1.0 / np.sqrt(global_mse)) if global_mse > 0 else 99.0
    global_mae = np.mean(global_maes)

    global_stats = {
        "num_slices": num_slices,
        "psnr": float(global_psnr),
        "mae": float(global_mae)
    }

    print(f"   -> Metricas Volumetricas 3D: PSNR = {global_psnr:.2f} dB  |  MAE = {global_mae:.4f}")

    atlases = {
        "tgt": create_texture_atlas(slices_tgt_rgba),
        "pred": create_texture_atlas(slices_pred_rgba),
        "src": create_texture_atlas(slices_src_rgba),
        "err": create_texture_atlas(slices_err_rgba)
    }

    # 5. Generar Visor WebGL / Three.js
    if args.engine in ["webgl", "both"]:
        out_webgl = os.path.join(script_dir, args.output)
        build_threejs_viewer_html(atlases, slice_metadata, global_stats, out_webgl)

    # 6. Generar Grafica Plotly 3D
    if args.engine in ["plotly", "both"]:
        plotly_out = os.path.join(script_dir, "brain_volume_3d_plotly.html")
        generate_plotly_html(src_numpy, tgt_numpy, pred_numpy, plotly_out)

    target_file = out_webgl if args.engine in ["webgl", "both"] else plotly_out

    print("\n" + "="*70)
    print("VISUALIZACION 3D INTERACTIVA GENERADA CON EXITO!")
    print(f"Archivo: {os.path.abspath(target_file)}")
    print("="*70 + "\n")

    if not args.no_browser:
        print("-> Abriendo visor en el navegador web...")
        webbrowser.open(f"file:///{os.path.abspath(target_file).replace(os.sep, '/')}")


if __name__ == "__main__":
    main()
