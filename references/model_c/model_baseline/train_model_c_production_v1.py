
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from model_baseline.paired_dataset_v1 import (
    PairedStrainDataset,
)
from model_baseline.strain_cnn_model_c import (
    StrainCNNModelC,
)


# ==========================================
# Configuration
# ==========================================

SEED = 20261102
BATCH_SIZE = 32
LR = 1e-4
MAX_EPOCHS = 10
PATIENCE = 4
TARGET_SCALE = 100.0

RUN_DIR = Path(
    "model_baseline/runs/model_c_production_v1"
)


def evaluate(model, loader):
    model.eval()

    squared_scaled = 0.0
    absolute_scaled = 0.0
    count = 0

    with torch.inference_mode():
        for x, y in loader:
            pred, _ = model(x)

            diff = pred - y

            squared_scaled += (
                diff.square().sum().item()
            )
            absolute_scaled += (
                diff.abs().sum().item()
            )
            count += y.numel()

    mse_scaled = squared_scaled / count
    mae = absolute_scaled / count / TARGET_SCALE
    rmse = math.sqrt(mse_scaled) / TARGET_SCALE

    return mse_scaled, mae, rmse


def save_history(history):
    columns = [
        "epoch",
        "train_mse_scaled",
        "val_mse_scaled",
        "val_mae",
        "val_rmse",
    ]

    with open(
        RUN_DIR / "history.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(history)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)

    # ======================================
    # 1. Load Production Dataset
    # ======================================

    print("=== Loading Model C Dataset ===")

    train_ds = PairedStrainDataset("train")
    val_ds = PairedStrainDataset("val")

    assert len(train_ds) == 24000
    assert len(val_ds) == 3000

    print("Train samples:", len(train_ds))
    print("Val samples:", len(val_ds))

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ======================================
    # 2. Constant Baselines
    # ======================================

    train_y = np.array(
        [r["strain_rms"] for r in train_ds.rows],
        dtype=np.float64
    )

    val_y = np.array(
        [r["strain_rms"] for r in val_ds.rows],
        dtype=np.float64
    )

    print("\n=== Validation Constant Baselines ===")

    for name, value in [
        ("Mean", np.mean(train_y)),
        ("Median", np.median(train_y)),
    ]:
        error = val_y - value
        mae = np.mean(np.abs(error))
        rmse = np.sqrt(np.mean(error ** 2))

        print(
            f"{name:6s} | "
            f"MAE: {mae:.8f} | RMSE: {rmse:.8f}"
        )

    # ======================================
    # 3. Create Model C
    # ======================================

    model = StrainCNNModelC()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert parameters == 537553

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    criterion = nn.MSELoss()

    print("\nModel Parameters:", parameters)

    # ======================================
    # 4. Prepare New Run Directory
    # ======================================

    # Do not overwrite an existing run.
    RUN_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    config = {
        "model_name": "StrainCNNModelC",
        "input_channels": 2,
        "input_points": 3500,
        "target": "strain_rms",
        "target_scale": TARGET_SCALE,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "parameters": parameters,
    }

    with open(RUN_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ======================================
    # 5. Production Training
    # ======================================

    best_val_mse = float("inf")
    best_epoch = None
    no_improve = 0
    history = []

    print("\n=== Model C Production Training ===")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        train_squared = 0.0
        train_count = 0

        for x, y in train_loader:
            optimizer.zero_grad()

            pred, _ = model(x)
            loss = criterion(pred, y)

            loss.backward()
            optimizer.step()

            train_squared += (
                loss.item() * y.numel()
            )
            train_count += y.numel()

        train_mse = train_squared / train_count

        # Validation: no weight updates
        val_mse, val_mae, val_rmse = evaluate(
            model, val_loader
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train MSE: {train_mse:.8f} | "
            f"Val MSE: {val_mse:.8f} | "
            f"Val MAE: {val_mae:.8f} | "
            f"Val RMSE: {val_rmse:.8f}",
            flush=True
        )

        history.append({
            "epoch": epoch,
            "train_mse_scaled": train_mse,
            "val_mse_scaled": val_mse,
            "val_mae": val_mae,
            "val_rmse": val_rmse,
        })

        save_history(history)

        # ==================================
        # 6. Best Checkpoint Selection
        # ==================================

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            no_improve = 0

            checkpoint = {
                "model_name": "StrainCNNModelC",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "val_mse_scaled": val_mse,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "target_scale": TARGET_SCALE,
            }

            torch.save(
                checkpoint,
                RUN_DIR / "best_model.pt"
            )

            print(
                "  -> Best model saved",
                flush=True
            )

        else:
            no_improve += 1

            if no_improve >= PATIENCE:
                print(
                    "\nEarly stopping triggered.",
                    flush=True
                )
                break

    # ======================================
    # 7. Final Summary
    # ======================================

    print("\n=== Training Complete ===")
    print("Best epoch:", best_epoch)
    print("Best Val MSE:", best_val_mse)
    print("Checkpoint:", RUN_DIR / "best_model.pt")
    print("History:", RUN_DIR / "history.csv")
    print("\nModel C Production Training: COMPLETE")


if __name__ == "__main__":
    main()

