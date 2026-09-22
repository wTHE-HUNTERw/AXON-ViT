# 🧠 AXON-ViT: Anatomical to X-directional Orientation Network via Vision Transformer

<div align="center">

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-OpenNeuro%20ds000221-blue?style=for-the-badge)](https://openneuro.org/)
[![Model](https://img.shields.io/badge/Params-2.9M%20(Lightweight)-purple?style=for-the-badge)](#arquitectura)

**Cross-Modality Brain MRI Synthesis: Synthesizing Diffusion Tensor Fractional Anisotropy (Color FA) from Anatomical Scans using a Minimal Vision Transformer**

[Visor Interactivo 3D](#-visor-interactivo-3d-en-el-navegador) •
[Resultados](#-resultados-visuales-y-métricas) •
[Arquitectura](#-arquitectura-del-modelo) •
[Instalación](#-instalación-y-uso) •
[Citación](#-citación)

</div>

---

## 🌟 Visión General

La adquisición de imágenes por resonancia magnética con tensor de difusión (**DTI**) es el estándar clínico para mapear la conectividad axonal y la integridad de la sustancia blanca (*tractografía*). Sin embargo, un estudio DTI clínico requiere aplicar decenas de gradientes de difusión magnética, obligando al paciente a permanecer inmóvil dentro del resonador durante **15 a 30 minutos** (inviable para pacientes pediátricos, claustrofóbicos o con patologías motoras).

**AXON-ViT** propone una alternativa minimalista y eficiente: una arquitectura de **Vision Transformer puro de solo ~2.9 millones de parámetros** capaz de aprender la correlación espacial no lineal entre la anatomía cerebral (resonancia estructural / $b_0$) y los mapas de anisotropía fraccional direccional (**Color FA** en RGB).

A diferencia de modelos hipercomplejos de la literatura (U-Nets 3D + Swin Transformers con más de 50M de parámetros), **AXON-ViT** demuestra que el mecanismo de atención espacial (*Multi-Head Self-Attention*) es suficiente para inferir la simetría cerebral y las orientaciones de los tractos principales con un tiempo de entrenamiento de solo **~2 minutos**.

---

## 🔬 Resultados Visuales y Métricas

La red fue entrenada y evaluada con resonancias magnéticas de difusión del dataset **OpenNeuro ds000221**, procesadas mediante el formalismo tensorial de **DIPY**.

<div align="center">
  <img src="assets/dti_prediction_comparison.png" alt="AXON-ViT: Comparativa de Inferencia" width="95%">
  <p><em>Figura 1: Comparación de inferencia multirregional: (1) Entrada estructural b0, (2) DTI Ground Truth real calculado con DIPY, (3) Predicción generada por AXON-ViT, (4) Mapa de error absoluto ponderado en parénquima cerebral.</em></p>
</div>

### Métricas Cuantitativas por Corte Axial

| Región Anatómica | PSNR (dB) | MAE (Error Absoluto) | Tractos Reconstruidos Clave |
| :--- | :---: | :---: | :--- |
| **Corte Basal / Tronco Encefálico** | **21.3 dB** | **0.059** | Pedúnculos cerebrales, lóbulos temporales, tractos cerebelares |
| **Corte Medio / Cuerpo Calloso** | **20.4 dB** | **0.066** | Genu y splenium del *Corpus Callosum* (Rojo: comisural Izq-Der) |
| **Corte Superior / Corona Radiata** | **14.3 dB** | **0.157** | Fibras de proyección corticoespinal (Azul: Cráneo-Caudal) |

> **Convención de Color DTI Estándar:**
> * 🔴 **Rojo**: Fibras con orientación transversal (Izquierda $\leftrightarrow$ Derecha, e.g., Cuerpo Calloso).
> * 🟢 **Verde**: Fibras con orientación anteroposterior (Frontal $\leftrightarrow$ Occipital).
> * 🔵 **Azul**: Fibras con orientación cráneo-caudal (Superior $\leftrightarrow$ Inferior, e.g., Haz Corticoespinal).

---

## 📈 Dinámica de Entrenamiento y Convergencia

El modelo demostró una convergencia estable en 50 épocas utilizando función de pérdida **L1 (MAE)** y optimizador **AdamW** ($lr = 5 \times 10^{-4}$ con *Cosine Annealing*):

<div align="center">
  <img src="assets/loss_curve.png" alt="Curva de Pérdida de Entrenamiento y Validación" width="80%">
  <p><em>Figura 2: Curva de convergencia de pérdida L1 durante 50 épocas (Train vs. Validación).</em></p>
</div>

Durante el entrenamiento se monitoreó la síntesis en tiempo real:

<div align="center">
  <img src="assets/preview_live.png" alt="Monitoreo de Entrenamiento" width="80%">
  <p><em>Figura 3: Diagnóstico en vivo durante la fase de optimización.</em></p>
</div>

---

## 💻 Visor Interactivo 3D en el Navegador

El repositorio incluye **`brain_viewer.html`**, una aplicación web interactiva autónoma (HTML5/Canvas/CSS moderno) que permite explorar el volumen cerebral corte por corte sin necesidad de instalar entornos Python.

### Características del Visor:
* 🎚️ **Scrubber Axial 3D**: Navega por todos los cortes axiales del cerebro con deslizador suave o teclas de dirección.
* 👁️ **Alternador de Modalidades**: Alterna en tiempo real entre *Anatómica ($b_0$)*, *DTI Real (Ground Truth)* y *AXON-ViT Predicho*.
* 🔍 **Lente de Aumento y Píxel Inspector**: Muestra los componentes RGB y la dirección principal del tensor en cada vóxel.
* 📊 **HUD de Métricas en Vivo**: Muestra PSNR y MAE exactos para el corte visualizado.

```bash
# Para usar el visor:
# Simplemente abre el archivo con tu navegador preferido:
start brain_viewer.html   # En Windows
open brain_viewer.html    # En macOS
```

---

## 📐 Arquitectura del Modelo

AXON-ViT adopta un esquema **Patch-based Vision Transformer Encoder-Decoder**:

```mermaid
graph LR
    A["Entrada b0 (1 x 128 x 128)"] --> B["Patch Extraction (16 x 16)"]
    B --> C["Linear Projection (Dim: 256)"]
    C --> D["Positional Embeddings"]
    D --> E["4x Transformer Encoder Blocks (8 Heads)"]
    E --> F["MLP Expansion (1024)"]
    F --> G["Patch Decoder Head"]
    G --> H["Salida Color FA (3 x 128 x 128)"]
```

* **Resolución de entrada**: $1 \times 128 \times 128$ vóxeles (corte estructural $b_0$).
* **Tamaño de parche ($P$)**: $16 \times 16 \implies 64$ tokens visuales.
* **Dimensión de incrustación ($d_{model}$)**: $256$.
* **Capas Transformer**: $4$ bloques apilados.
* **Cabezas de atención ($n_{head}$)**: $8$ cabezas paralelas.
* **Proyección de salida**: Reconstrucción lineal a canales RGB normalizados $[0, 1]$.
* **Total de Parámetros**: **2,897,411** (~2.9M).

---

## 📂 Estructura del Repositorio

```text
AXON-ViT/
├── assets/                          # Imágenes y recursos del README
│   ├── dti_prediction_comparison.png
│   ├── loss_curve.png
│   └── preview_live.png
├── data_pipeline/                   # Pipeline de descarga y procesamiento
│   ├── __init__.py
│   ├── download.py                  # Descarga automática de OpenNeuro ds000221
│   ├── loader.py                    # PyTorch Dataset y DataLoader optimizado
│   ├── preprocess_multi.py          # Extracción multisujeto y ajuste DTI con DIPY
│   ├── preprocess_single.py         # Pipeline de prueba monosujecto
│   └── export_web.py                # Generador de datos para el visor web 3D
├── transformer_mini.py              # Definición de la arquitectura AXON-ViT
├── train.py                         # Script de entrenamiento con validación
├── evaluate.py                      # Evaluación con métricas (PSNR, MAE, SSIM)
├── viewer.py                        # Visor interactivo en Matplotlib
├── brain_viewer.html                # Visor web interactivo 3D interactivo
├── best_dti_transformer.pth        # Pesos preentrenados del modelo (16.4 MB)
├── requirements.txt                 # Dependencias del proyecto
├── LICENSE                          # Licencia MIT
└── README.md                        # Documentación oficial
```

---

## 🚀 Instalación y Uso

### 1. Clonar el Repositorio
```bash
git clone https://github.com/wTHE-HUNTERw/AXON-ViT.git
cd AXON-ViT
```

### 2. Crear Entorno Virtual e Instalar Dependencias
```bash
python -m venv venv
# Activar entorno:
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Evaluar el Modelo Preentrenado
El repositorio incluye el checkpoint preentrenado `best_dti_transformer.pth`. Para ejecutar la evaluación cuantitativa y regenerar las figuras comparativas:
```bash
python evaluate.py
```

### 4. Lanzar el Visor de Escritorio (Matplotlib)
```bash
python viewer.py
```

### 5. Entrenar tu Propio Modelo
```bash
python train.py --epochs 50 --batch_size 16 --lr 0.0005
```

---

## 📜 Citación y Autoría

Si utilizas este código o arquitectura en tus investigaciones, proyectos o publicaciones, por favor cita:

```bibtex
@software{campa2026axonvit,
  author       = {Erick Campa (wTHE-HUNTERw)},
  title        = {AXON-ViT: Anatomical to X-directional Orientation Network via Vision Transformer},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/wTHE-HUNTERw/AXON-ViT}}
}
```

---

## 📄 Licencia

Este proyecto está bajo la Licencia **MIT** - consulta el archivo [LICENSE](LICENSE) para más detalles.
