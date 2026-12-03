import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from model import PhysicsUNet

def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Initialize Model
    model = PhysicsUNet(n_channels=3, n_classes=1, dropout_rate=0.3).to(device)

    # 2. Load Checkpoint
    checkpoint_path = "best_unet_model.pth"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    print(f"Loading trained weights from {checkpoint_path}...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # 3. Load Dataset
    dataset_path = "dataset/pysm3_training_set.pt"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    print(f"Loading data from {dataset_path}...")
    data = torch.load(dataset_path)

    if isinstance(data, dict):
        inputs = data['X']
        targets = data['Y']
    elif isinstance(data, (tuple, list)):
        inputs, targets = data[0], data[1]
    else:
        raise ValueError(f"Unexpected dataset structure: {type(data)}")

    dataset = TensorDataset(inputs, targets)
    # Using a small batch to evaluate sample predictions
    eval_loader = DataLoader(dataset, batch_size=4, shuffle=False)

    criterion = nn.MSELoss()
    total_loss = 0.0

    print("Running evaluation...")
    with torch.no_grad():
        for i, (x, y) in enumerate(eval_loader):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)

            # Plot predictions for the first batch
            if i == 0:
                fig, axes = plt.subplots(4, 3, figsize=(12, 12))
                for j in range(min(4, x.size(0))):
                    inp = x[j, 0].cpu().numpy()
                    tgt = y[j, 0].cpu().numpy()
                    pred = out[j, 0].cpu().numpy()

                    im0 = axes[j, 0].imshow(inp, cmap='viridis')
                    axes[j, 0].set_title(f"Sample {j+1}: Input")
                    plt.colorbar(im0, ax=axes[j, 0])

                    im1 = axes[j, 1].imshow(tgt, cmap='viridis')
                    axes[j, 1].set_title(f"Sample {j+1}: Target")
                    plt.colorbar(im1, ax=axes[j, 1])

                    im2 = axes[j, 2].imshow(pred, cmap='viridis')
                    axes[j, 2].set_title(f"Sample {j+1}: Prediction")
                    plt.colorbar(im2, ax=axes[j, 2])

                plt.tight_layout()
                output_plot = "unet_evaluation_result.png"
                plt.savefig(output_plot, dpi=300)
                plt.close()
                print(f"Evaluation plot saved to {output_plot}")

    avg_mse = total_loss / len(dataset)
    print(f"Overall Evaluation MSE: {avg_mse:.6f}")

if __name__ == '__main__':
    evaluate()
