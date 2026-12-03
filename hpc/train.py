import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from model import PhysicsUNet

class StableSpectralLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.1, eps=1e-5):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, pred, target):
        # 1. Pixel Loss (MSE + L1)
        pixel_loss = self.mse(pred, target) + 0.2 * self.l1(pred, target)

        # 2. Stable Log-Power Spectrum Loss
        fft_pred = torch.fft.rfft2(pred)
        fft_tgt = torch.fft.rfft2(target)

        power_pred = torch.abs(fft_pred)**2
        power_tgt = torch.abs(fft_tgt)**2

        # Log power spectrum comparison (prevents division explosions)
        log_p_pred = torch.log(power_pred + self.eps)
        log_p_tgt = torch.log(power_tgt + self.eps)
        spectral_loss = self.mse(log_p_pred, log_p_tgt)

        # 3. Spatial Gradient Loss
        dy_pred, dx_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :], pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dy_tgt, dx_tgt = target[:, :, 1:, :] - target[:, :, :-1, :], target[:, :, :, 1:] - target[:, :, :, :-1]
        grad_loss = self.l1(dy_pred, dy_tgt) + self.l1(dx_pred, dx_tgt)

        return pixel_loss + self.alpha * spectral_loss + self.beta * grad_loss

def train_phase2():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    dataset_path = "dataset/pysm3_training_set_phase2.pt"
    data = torch.load(dataset_path)
    X, Y = data['X'], data['Y']

    dataset = TensorDataset(X, Y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = PhysicsUNet(n_channels=6, n_classes=1, dropout_rate=0.15).to(device)

    criterion = StableSpectralLoss(alpha=0.5, beta=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # Gradient clipping to ensure stability
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    epochs = 120
    best_val_loss = float('inf')
    save_path = "best_unet_model_phase2.pth"

    print("\nStarting Training with Stable Spectral Loss...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            # Data Augmentation
            if torch.rand(1).item() > 0.5:
                x_batch = torch.flip(x_batch, dims=[3])
                y_batch = torch.flip(y_batch, dims=[3])
            if torch.rand(1).item() > 0.5:
                k_rot = torch.randint(1, 4, (1,)).item()
                x_batch = torch.rot90(x_batch, k_rot, dims=[2, 3])
                y_batch = torch.rot90(y_batch, k_rot, dims=[2, 3])

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            loss.backward()

            # Clip gradients to avoid any residual instability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            train_loss += loss.item() * x_batch.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                preds = model(x_batch)
                loss = criterion(preds, y_batch)
                val_loss += loss.item() * x_batch.size(0)

        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            saved_str = " -> Model Saved!"
        else:
            saved_str = ""

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch:03d}/{epochs}] | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}{saved_str}")

    print(f"\nTraining Complete! Best Val Loss: {best_val_loss:.6f}")

if __name__ == '__main__':
    train_phase2()
