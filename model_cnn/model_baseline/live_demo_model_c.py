
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_baseline.paired_dataset_v1 import (
    PairedStrainDataset,
)
from model_baseline.strain_cnn_model_c import (
    StrainCNNModelC,
)


# ==========================================
# Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    BASE_DIR
    / "runs"
    / "model_c_production_v1"
    / "best_model.pt"
)

OUTPUT_DIR = BASE_DIR / "demo_outputs_model_c"

PAGE_SIZE = 15
N_POINTS = 3500

TWO_THETA = (
    10.0 + np.arange(N_POINTS) * 0.02
)

IDEAL_COLOR = "#2563EB"
PERTURBED_COLOR = "#EA580C"


# ==========================================
# 1. Load Model C
# ==========================================

def load_model_c():

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = StrainCNNModelC()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    scale = float(
        checkpoint["target_scale"]
    )

    if scale != 100.0:
        raise ValueError("Unexpected target scale")

    print("\n=== MODEL C CHECKPOINT ===")
    print("Best Epoch:", checkpoint["epoch"])
    print("Validation MAE:", checkpoint["val_mae"])
    print("Validation RMSE:", checkpoint["val_rmse"])
    print("Checkpoint Loaded: PASS")

    return model, scale


# ==========================================
# 2. Output Directory
# ==========================================

def get_case_output_dir(index):

    case_dir = (
        OUTPUT_DIR / f"test_index_{index}"
    )

    case_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return case_dir


# ==========================================
# 3. Strain Categories
# ==========================================

def build_categories(labels):

    return [
        (
            "Zero Strain",
            np.flatnonzero(labels == 0)
        ),
        (
            "0 ~ 0.001",
            np.flatnonzero(
                (labels > 0) & (labels < 0.001)
            )
        ),
        (
            "0.001 ~ 0.002",
            np.flatnonzero(
                (labels >= 0.001) & (labels < 0.002)
            )
        ),
        (
            "0.002 ~ 0.004",
            np.flatnonzero(
                (labels >= 0.002) & (labels < 0.004)
            )
        ),
        (
            "0.004 ~ 0.006",
            np.flatnonzero(
                (labels >= 0.004) & (labels < 0.006)
            )
        ),
        (
            "0.006 ~ 0.008",
            np.flatnonzero(
                (labels >= 0.006) & (labels < 0.008)
            )
        ),
        (
            "0.008 ~ 0.010",
            np.flatnonzero(
                (labels >= 0.008) & (labels <= 0.010)
            )
        ),
    ]


# ==========================================
# 4. Plot Ideal + Perturbed XRD
# ==========================================

def plot_pair(ax1, ax2, ideal, perturbed, index):

    ax1.plot(
        TWO_THETA,
        ideal,
        color=IDEAL_COLOR,
        linewidth=1.0
    )

    ax1.set_title(
        f"Channel 0 - Ideal XRD | Test Index {index}"
    )

    ax1.set_ylabel("Intensity (a.u.)")
    ax1.set_xlim(10, 79.98)
    ax1.grid(alpha=0.2)

    ax2.plot(
        TWO_THETA,
        perturbed,
        color=PERTURBED_COLOR,
        linewidth=1.0
    )

    ax2.set_title(
        f"Channel 1 - Perturbed XRD | Test Index {index}"
    )

    ax2.set_xlabel("2 Theta (degree)")
    ax2.set_ylabel("Intensity (a.u.)")
    ax2.set_xlim(10, 79.98)
    ax2.grid(alpha=0.2)


# ==========================================
# 5. Save Input Preview
# ==========================================

def save_input_preview(x, index):

    case_dir = get_case_output_dir(index)

    path = (
        case_dir / f"input_test_{index}.png"
    )

    ideal = x[0]
    perturbed = x[1]

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(12, 7),
        sharex=True
    )

    plot_pair(
        ax1, ax2,
        ideal, perturbed, index
    )

    fig.suptitle(
        "Model C - Two-Channel Input Preview",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    return path


# ==========================================
# 6. Save Final Prediction Result
# ==========================================

def save_result_plot(x, prediction, truth, index):

    case_dir = get_case_output_dir(index)

    path = (
        case_dir / f"result_test_{index}.png"
    )

    ideal = x[0]
    perturbed = x[1]

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1,
        figsize=(12, 9),
        gridspec_kw={
            "height_ratios": [3, 3, 1.8]
        }
    )

    plot_pair(
        ax1, ax2,
        ideal, perturbed, index
    )

    ax3.axis("off")

    error = abs(prediction - truth)

    ax3.text(
        0.03, 0.83,
        f"Predicted Strain RMS: {prediction:.8f}",
        fontsize=16,
        fontweight="bold",
        transform=ax3.transAxes
    )

    ax3.text(
        0.03, 0.60,
        f"Predicted Strain (%): {prediction * 100:.4f}%",
        fontsize=12,
        transform=ax3.transAxes
    )

    ax3.text(
        0.03, 0.37,
        f"Ground Truth: {truth:.8f}"
        f"   |   Absolute Error: {error:.8f}",
        fontsize=12,
        transform=ax3.transAxes
    )

    ax3.text(
        0.03, 0.12,
        "Model C | Ideal + Perturbed XRD | "
        "Two-Channel CNN | Best Epoch 9",
        fontsize=10,
        color="#666666",
        transform=ax3.transAxes
    )

    fig.suptitle(
        f"Model C - Live Inference | Test Index {index}",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    return path


# ==========================================
# 7. Actual CNN Inference
# ==========================================

def run_inference(index, dataset, model, scale):

    x_tensor, y_scaled = dataset[index]

    if tuple(x_tensor.shape) != (2, N_POINTS):
        raise ValueError("Invalid CNN input shape")

    x = x_tensor.numpy().copy()

    truth = float(
        y_scaled.item() / scale
    )

    row = dataset.rows[index]

    structure_id = row["structure_index"]
    ideal_row = row["ideal_row"]

    print("\n" + "=" * 55)
    print("MODEL C - TWO-CHANNEL INPUT")
    print("=" * 55)

    print("Dataset: TEST")
    print("Test Index:", index)
    print("Structure Index:", structure_id)
    print("Ideal XRD Row:", ideal_row)

    print("\nChannel 0: Ideal XRD")
    print("Channel 1: Perturbed XRD")

    print("\nSingle Sample Shape:", tuple(x_tensor.shape))
    print(
        "CNN Input Shape:",
        tuple(x_tensor.unsqueeze(0).shape)
    )

    # --------------------------------------
    # Save Preview
    # --------------------------------------

    preview_path = save_input_preview(
        x, index
    )

    print("\nInput Preview Saved:")
    print(preview_path)

    print("\nGround Truth is hidden until inference.")

    command = input(
        "\nPress Enter to run Model C CNN (b = cancel): "
    ).strip().lower()

    if command == "b":
        print("Inference cancelled.")
        return

    # --------------------------------------
    # Actual CNN Forward
    # --------------------------------------

    cnn_input = x_tensor.unsqueeze(0)

    with torch.inference_mode():
        prediction_scaled, _ = model(cnn_input)

    prediction = float(
        prediction_scaled.item() / scale
    )

    if not np.isfinite(prediction):
        raise RuntimeError(
            "Non-finite model prediction"
        )

    # --------------------------------------
    # Reveal Prediction and Truth
    # --------------------------------------

    print("\n" + "=" * 55)
    print("MODEL C - CNN PREDICTION")
    print("=" * 55)

    print(f"Predicted Strain RMS: {prediction:.8f}")
    print(f"Predicted Strain (%): {prediction * 100:.4f}%")

    print("\n--- GROUND TRUTH ---")

    print(f"Ground Truth:         {truth:.8f}")
    print(
        f"Absolute Error:       "
        f"{abs(prediction - truth):.8f}"
    )

    # --------------------------------------
    # Save Result
    # --------------------------------------

    result_path = save_result_plot(
        x,
        prediction,
        truth,
        index
    )

    print("\nPrediction Result Saved:")
    print(result_path)

    print("\nModel C Live Inference: PASS")

    input("\nPress Enter to continue...")


# ==========================================
# 8. Browse Category
# ==========================================

def browse_category(
    name, indices, dataset, model, scale
):

    if len(indices) == 0:
        print("No samples in this category.")
        return

    page = 0

    total_pages = (
        len(indices) + PAGE_SIZE - 1
    ) // PAGE_SIZE

    allowed = set(
        int(i) for i in indices
    )

    while True:

        start = page * PAGE_SIZE
        current = indices[
            start:start + PAGE_SIZE
        ]

        print("\n" + "=" * 55)
        print("CATEGORY:", name)
        print("Total XRD:", len(indices))
        print(f"Page: {page + 1}/{total_pages}")
        print("=" * 55)

        for idx in current:
            print(f"  Test Index: {int(idx)}")

        print("\nCommands:")
        print("  [Index] : Select XRD")
        print("  n       : Next page")
        print("  p       : Previous page")
        print("  b       : Back")

        command = input(
            "\nSelect: "
        ).strip().lower()

        if command == "b":
            return

        if command == "n":
            if page < total_pages - 1:
                page += 1
            else:
                print("Last page.")
            continue

        if command == "p":
            if page > 0:
                page -= 1
            else:
                print("First page.")
            continue

        try:
            index = int(command)
        except ValueError:
            print("Invalid command.")
            continue

        if index not in allowed:
            print("Index is not in this category.")
            continue

        run_inference(
            index, dataset, model, scale
        )


# ==========================================
# 9. Main Menu
# ==========================================

def main():

    torch.set_num_threads(2)

    print("\n=== MODEL C LIVE XRD INFERENCE ===")

    model, scale = load_model_c()

    dataset = PairedStrainDataset("test")

    assert len(dataset) == 3000

    # Metadata used only to organize the menu.
    # Ground Truth is NOT provided to the CNN.

    labels = np.array(
        [
            row["strain_rms"]
            for row in dataset.rows
        ],
        dtype=np.float64
    )

    categories = build_categories(labels)

    covered = sum(
        len(indices)
        for _, indices in categories
    )

    if covered != 3000:
        raise ValueError(
            f"Strain categories cover {covered}/3000 samples"
        )

    all_indices = np.arange(
        len(dataset)
    )

    print("\nTest Dataset: 3000 XRD")
    print("Two-Channel Input: READY")
    print("Strain Classification: PASS")

    while True:

        print("\n" + "=" * 55)
        print("MODEL C - SELECT STRAIN RANGE")
        print("=" * 55)

        for i, (name, indices) in enumerate(
            categories, 1
        ):
            print(
                f"{i}. {name:18s} "
                f"({len(indices)} XRD)"
            )

        print("8. All XRD (3000 XRD)")
        print("9. Enter Test Index Directly")
        print("q. Quit")

        choice = input(
            "\nSelect category: "
        ).strip().lower()

        if choice == "q":
            break

        if choice == "8":

            browse_category(
                "All Test XRD",
                all_indices,
                dataset,
                model,
                scale
            )

            continue

        if choice == "9":

            try:
                index = int(
                    input("Test Index (0-2999): ")
                )
            except ValueError:
                print("Invalid index.")
                continue

            if not 0 <= index < len(dataset):
                print("Index out of range.")
                continue

            run_inference(
                index,
                dataset,
                model,
                scale
            )

            continue

        try:
            category_number = int(choice)
        except ValueError:
            print("Invalid category.")
            continue

        if not 1 <= category_number <= len(categories):
            print("Invalid category.")
            continue

        name, indices = categories[
            category_number - 1
        ]

        browse_category(
            name,
            indices,
            dataset,
            model,
            scale
        )

    print("\nModel C Live Demo Finished.")


if __name__ == "__main__":
    main()

