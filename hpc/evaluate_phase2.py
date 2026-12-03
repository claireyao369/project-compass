import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from model import PhysicsUNet

def compute_2d_power_spectrum(image):
    ny, nx = image.shape
    fft_img = np.fft.fftshift(np.fft.fft2(image))
    power_2d = np.abs(fft_img)**2 / (nx * ny)

    kx = np.fft.fftshift(np.fft.fftfreq(nx))
    ky = np.fft.fftshift(np.fft.fftfreq(ny))
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX**2 + KY**2)

    k_bins = np.linspace(0, 0.5, num=nx // 2)
    k_centers = 0.5 * (k_bins[1:] + k_bins[:-1])

    p_k = np.zeros(len(k_centers))
    for i in range(len(k_centers)):
        mask = (K >= k_bins[i]) & (K < k_bins[i+1])
        if np.any(mask):
            p_k[i] = power_2d[mask].mean()

    return k_centers, p_k

def evaluate_phase2():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Phase 2 Data & Scaling factors
    dataset_path = "dataset/pysm3_training_set_phase2.pt"
    data = torch.load(dataset_path)
    X, Y = data['X'], data['Y']
    y_mean = data.get('y_mean', 0.0)
    y_std = data.get('y_std', 1.0)

    # Load Phase 2 Model
    model = PhysicsUNet(n_channels=6, n_classes=1, dropout_rate=0.3).to(device)
    checkpoint_path = "best_unet_model_phase2.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    pk_target_list = []
    pk_pred_list = []
    k_vals = None

    with torch.no_grad():
        for i, (x_batch, y_batch) in enumerate(loader):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            preds = model(x_batch)

            # Convert back to physical uK units for accurate P(k) calculation
            preds_unnorm = preds * y_std + y_mean
            y_unnorm = y_batch * y_std + y_mean

            if i == 0:
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                im0 = axes[0].imshow(x_batch[0, 3].cpu().numpy(), cmap='inferno')
                axes[0].set_title("Input (100 GHz Obs + FG)")
                plt.colorbar(im0, ax=axes[0])

                im1 = axes[1].imshow(y_unnorm[0, 0].cpu().numpy(), cmap='viridis')
                axes[1].set_title("Target (Pure CMB)")
                plt.colorbar(im1, ax=axes[1])

                im2 = axes[2].imshow(preds_unnorm[0, 0].cpu().numpy(), cmap='viridis')
                axes[2].set_title("Phase 2 Cleaned CMB")
                plt.colorbar(im2, ax=axes[2])

                plt.tight_layout()
                plt.savefig("phase2_map_comparison.png", dpi=300)
                plt.close()

            for j in range(x_batch.size(0)):
                tgt_map = y_unnorm[j, 0].cpu().numpy()
                pred_map = preds_unnorm[j, 0].cpu().numpy()

                k_centers, p_k_tgt = compute_2d_power_spectrum(tgt_map)
                _, p_k_pred = compute_2d_power_spectrum(pred_map)

                if k_vals is None:
                    k_vals = k_centers

                pk_target_list.append(p_k_tgt)
                pk_pred_list.append(p_k_pred)

            if len(pk_target_list) >= 100:
                break

    mean_pk_tgt = np.mean(pk_target_list, axis=0)
    mean_pk_pred = np.mean(pk_pred_list, axis=0)
    transfer_function = mean_pk_pred / np.maximum(mean_pk_tgt, 1e-10)

    # Plot Transfer Function
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

    ax1.plot(k_vals, mean_pk_tgt, label="Target P(k)", color="black", linewidth=2)
    ax1.plot(k_vals, mean_pk_pred, label="Phase 2 U-Net P(k)", color="crimson", linestyle="--", linewidth=2)
    ax1.set_yscale('log')
    ax1.set_ylabel("Power Spectrum P(k)", fontsize=12)
    ax1.set_title("Phase 2: Full Multi-Frequency Foreground Separation", fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, which="both", ls="--", alpha=0.5)

    ax2.plot(k_vals, transfer_function, color="teal", linewidth=2)
    ax2.axhline(1.0, color="gray", linestyle=":", label="Ideal (No Bias)")
    ax2.axhspan(0.95, 1.05, color="gray", alpha=0.2, label="±5% Tolerance")
    ax2.set_xlabel("Spatial Frequency k", fontsize=12)
    ax2.set_ylabel("T(k) = P_pred / P_tgt", fontsize=12)
    ax2.set_ylim(0.8, 1.2)
    ax2.legend(fontsize=10)
    ax2.grid(True, ls="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("phase2_power_spectrum.png", dpi=300)
    plt.close()

    print("\nPhase 2 Evaluation Complete!")
    print(f"Mean Transfer Function across all scales: {np.mean(transfer_function):.4f}")

if __name__ == '__main__':
    evaluate_phase2()
