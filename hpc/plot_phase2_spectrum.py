import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from model import PhysicsUNet

def compute_1d_power_spectrum(image_tensor):
    """
    Computes 1D radially averaged power spectrum C_l from 2D spatial maps.
    image_tensor: shape (B, C, H, W) or (H, W)
    """
    if image_tensor.ndim == 4:
        image = image_tensor.squeeze().cpu().numpy()
    else:
        image = image_tensor.cpu().numpy()

    if image.ndim == 3:  # Take average across batch if batch provided
        image = image[0]

    h, w = image.shape
    # 2D Fourier Transform
    fft2 = np.fft.fftshift(np.fft.fft2(image))
    power2d = np.abs(fft2) ** 2

    # Calculate radial distances from center
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[-cy:h-cy, -cx:w-cx]
    r = np.hypot(x, y).astype(int)

    # Bin power spectrum radially
    tbin = np.bincount(r.ravel(), power2d.ravel())
    nr = np.bincount(r.ravel())
    radial_profile = tbin / np.maximum(nr, 1)

    return radial_profile[:min(cy, cx)]

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    checkpoint_path = "best_unet_model_phase2.pth"
    dataset_path = "dataset/pysm3_training_set_phase2.pt"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Could not find model file: {checkpoint_path}")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Could not find dataset file: {dataset_path}")

    # 1. Load Model
    print(f"Loading weights from {checkpoint_path}...")
    model = PhysicsUNet(n_channels=6, n_classes=1, dropout_rate=0.15).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # 2. Load Dataset
    print("Loading test dataset...")
    data = torch.load(dataset_path)
    X, Y = data['X'], data['Y']

    # Use last 20% for test evaluation
    split_idx = int(0.8 * len(X))
    X_test, Y_test = X[split_idx:], Y[split_idx:]
    test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=1, shuffle=False)

    print("Running model inference on test set...")
    pred_ps_list = []
    true_ps_list = []

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            preds = model(x_batch)

            ps_pred = compute_1d_power_spectrum(preds)
            ps_true = compute_1d_power_spectrum(y_batch)

            pred_ps_list.append(ps_pred)
            true_ps_list.append(ps_true)

    mean_pred_ps = np.mean(pred_ps_list, axis=0)
    mean_true_ps = np.mean(true_ps_list, axis=0)
    k_modes = np.arange(len(mean_pred_ps))

    # Calculate Transfer Function T(k) = P_pred / P_true
    transfer_function = mean_pred_ps / np.maximum(mean_true_ps, 1e-8)
    mean_transfer = np.mean(transfer_function[1:])  # Ignore DC component k=0

    print(f"\n=========================================")
    print(f"Mean Transfer Function T(k): {mean_transfer:.4f}")
    print(f"=========================================\n")

    # 3. Plotting Results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

    # Power Spectrum Plot
    ax1.plot(k_modes[1:], mean_true_ps[1:], label="True Target CMB $P(k)$", color="black", linewidth=2)
    ax1.plot(k_modes[1:], mean_pred_ps[1:], label="Phase 2 U-Net Output $P(k)$", color="crimson", linestyle="--", linewidth=2)
    ax1.set_yscale('log')
    ax1.set_ylabel("Power Spectrum $P(k)$")
    ax1.set_title("Phase 2 Evaluation: CMB Power Spectrum Matching")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    # Transfer Function Plot T(k)
    ax2.plot(k_modes[1:], transfer_function[1:], color="navy", linewidth=2, label=f"Transfer Function $T(k)$ (Mean = {mean_transfer:.4f})")
    ax2.axhline(1.0, color="gray", linestyle=":", linewidth=1.5, label="Ideal Target ($T(k)=1.0$)")
    ax2.set_xlabel("Spatial Frequency $k$ (Multipole mode proxy)")
    ax2.set_ylabel("Ratio $P_{\\text{pred}} / P_{\\text{true}}$")
    ax2.set_ylim(0.5, 1.2)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_png = "phase2_final_power_spectrum.png"
    plt.savefig(output_png, dpi=300)
    print(f"Saved evaluation plot successfully to {output_png}!")

if __name__ == "__main__":
    main()
