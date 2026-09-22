# ==============================================================================
# train.py
# Entrenamiento Mínimo del Transformer
# Solo entrena el modelo, valida y genera la curva de pérdida (loss_curve.png)
# ==============================================================================

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from transformer_mini import BrainImageToDTITransformer
from data_pipeline.loader import get_dataloaders

def main():
    parser = argparse.ArgumentParser(description="Entrenar el Transformer Mínimo")
    parser.add_argument("--epochs", type=int, default=50, help="Número de épocas (default: 50)")
    parser.add_argument("--batch-size", type=int, default=32, help="Tamaño de lote (default: 32)")
    parser.add_argument("--patch-size", type=int, default=4, help="Tamaño de parche (default: 4)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Tasa de aprendizaje (default: 3e-4)")
    parser.add_argument("--dataset", type=str, default=None, help="Ruta a dataset específico (opcional)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> Dispositivo: {device}")
    print(f"-> Parches: {args.patch_size}x{args.patch_size} (Tokens: {(128//args.patch_size)**2:,})")

    # 1. Cargar datos limpios
    train_loader, val_loader = get_dataloaders(dataset_path=args.dataset, batch_size=args.batch_size)

    # 2. Inicializar el Transformer Mínimo
    model = BrainImageToDTITransformer(
        img_size=128,
        patch_size=args.patch_size,
        in_channels=1,
        out_channels=3,
        d_model=256,
        nhead=4,
        num_layers=2
    ).to(device)

    # 3. Pérdida, optimizador y acelerador AMP
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    use_cuda = "cuda" in str(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    os.makedirs("checkpoints", exist_ok=True)
    weights_path = os.path.join("checkpoints", "best_transformer.pth")

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")

    total_batches = len(train_loader)
    print(f"\n--- Iniciando Entrenamiento ({args.epochs} épocas, {total_batches} lotes por época) ---")

    for epoch in range(1, args.epochs + 1):
        # --- Fase de Entrenamiento ---
        model.train()
        running_train_loss = 0.0
        for batch_idx, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_cuda):
                pred = model(x)
                loss = criterion(pred, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_train_loss += loss.item() * x.size(0)

            pct = (batch_idx / total_batches) * 100
            print(f"\rÉpoca [{epoch:02d}/{args.epochs:02d}] -> Lote [{batch_idx:03d}/{total_batches:03d}] ({pct:3.0f}%) | Pérdida: {loss.item():.4f}", end="", flush=True)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)

        # --- Fase de Validación ---
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    pred = model(x)
                    loss = criterion(pred, y)
                running_val_loss += loss.item() * x.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        # Guardar si es el mejor modelo
        tag = ""
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), weights_path)
            tag = "★ Mejor modelo guardado"

        # Limpiar línea e imprimir resumen de la época
        print(f"\rÉpoca [{epoch:02d}/{args.epochs:02d}] | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | {tag}" + " " * 25)

    # 4. Generar únicamente la curva de pérdida
    print("\nGenerando gráfica de pérdida...")
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, args.epochs + 1), train_losses, label="Pérdida Entrenamiento (Train)", color="#0284c7", linewidth=2)
    plt.plot(range(1, args.epochs + 1), val_losses, label="Pérdida Validación (Val)", color="#ea580c", linewidth=2)
    plt.xlabel("Épocas")
    plt.ylabel("Pérdida (L1 Loss)")
    plt.title("Curva de Aprendizaje - Transformer Mínimo")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=150)
    plt.close()

    print("-> ¡Completado con éxito!")
    print(f"-> Mejor modelo guardado en: {weights_path}")
    print("-> Curva de pérdida guardada en: loss_curve.png")

if __name__ == "__main__":
    main()
