# ==============================================================================
# transformer_mini.py
# Modelo Transformer Mínimo (Encoder-Decoder con Atención)
# Aplicado a la traducción de cortes cerebrales (b0) a tensores DTI (Color FA RGB)
# ==============================================================================

import torch
import torch.nn as nn

class BrainImageToDTITransformer(nn.Module):
    """
    Transformer Mínimo Encoder-Decoder para traducción de imagen cerebral a DTI.
    
    1. Entrada: Corte anatómico b0 (Batch, 1, H, W)
    2. Tokenización: Divide la imagen en parches y suma posición aprendible.
    3. Núcleo: Transformer Encoder-Decoder con mecanismo de Multi-Head Attention.
    4. Salida: Proyección lineal directa a los píxeles DTI Color FA (Batch, 3, H, W)
    """
    def __init__(
        self,
        img_size=128,
        patch_size=4,
        in_channels=1,
        out_channels=3,
        d_model=256,
        nhead=4,
        num_layers=2,
        dim_feedforward=512
    ):
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.out_channels = out_channels

        # 1. Proyección de cada parche de imagen a un token de dimensión d_model
        self.patch_embed = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        # 2. Transformer Mínimo: Encoder + Decoder con Atención nativo en PyTorch
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )

        # 3. Proyección lineal directa: de cada token a los píxeles del parche (P*P*3)
        self.to_pixels = nn.Linear(d_model, patch_size * patch_size * out_channels)

    def forward(self, x):
        # x: (Batch, 1, 128, 128)
        B = x.shape[0]

        # Extraer tokens y sumar codificación posicional: (B, num_patches, d_model)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed

        # Encoder atiende la anatomía cerebral; Decoder genera las características DTI
        out_tokens = self.transformer(src=tokens, tgt=tokens)

        # Proyectar tokens a valores de color [0, 1] y reensamblar imagen 2D
        P, G, C = self.patch_size, self.grid_size, self.out_channels
        pixels = torch.sigmoid(self.to_pixels(out_tokens))
        pixels = pixels.view(B, G, G, P, P, C).permute(0, 5, 1, 3, 2, 4).contiguous()
        return pixels.view(B, C, G * P, G * P)


# Alias por si se referencia genéricamente
MiniTransformer = BrainImageToDTITransformer


if __name__ == "__main__":
    print("--- Prueba del Transformer Mínimo Simplificado ---")
    model = BrainImageToDTITransformer(img_size=128, patch_size=4, d_model=256, nhead=4, num_layers=2)
    
    # Simulación de un lote de 2 cortes cerebrales anatómicos (1 canal)
    x_test = torch.randn(2, 1, 128, 128)
    y_pred = model(x_test)
    
    print(f"Entrada anatómica (b0):     {x_test.shape}")
    print(f"Salida predicha DTI (Color): {y_pred.shape}")
    print(f"Total de parámetros:         {sum(p.numel() for p in model.parameters()):,}")
    print("¡Modelo mínimo funcionando correctamente!")