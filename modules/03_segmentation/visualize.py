import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from unet import UNet, OEMPatchDataset

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATCH_SIZE  = 128
NUM_CLASSES = 9

CLASS_NAMES = ['Background', 'Bareland', 'Rangeland', 'Developed',
               'Road', 'Tree', 'Water', 'Agriculture', 'Building']

def visualize_predictions(num_samples=4):
    # Load model
    model = UNet(in_channels=3, num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load('../../../results/checkpoints/unet_best.pth',
                                     map_location=DEVICE))
    model.eval()

    # Load val patches
    val = load_dataset("EVER-Z/open_earth_map", split="val[:10%]")
    val_ds = OEMPatchDataset(val, patch_size=PATCH_SIZE)

    fig, axes = plt.subplots(num_samples, 3, figsize=(15, num_samples * 5))

    indices = np.random.choice(len(val_ds), num_samples, replace=False)

    with torch.no_grad():
        for row, idx in enumerate(indices):
            img_tensor, mask = val_ds[idx]
            pred = model(img_tensor.unsqueeze(0).to(DEVICE))
            pred = pred.argmax(dim=1).squeeze().cpu().numpy()
            mask = mask.numpy()

            # Denormalize image for display
            mean = np.array([0.485, 0.456, 0.406])
            std  = np.array([0.229, 0.224, 0.225])
            img_display = img_tensor.permute(1,2,0).numpy()
            img_display = (img_display * std + mean).clip(0, 1)

            # Compute IoU for this patch
            ious = []
            for cls in range(NUM_CLASSES):
                inter = ((pred==cls) & (mask==cls)).sum()
                union = ((pred==cls) | (mask==cls)).sum()
                if union > 0:
                    ious.append(inter/union)
            patch_iou = np.mean(ious) if ious else 0

            axes[row, 0].imshow(img_display)
            axes[row, 0].set_title("Input Patch")
            axes[row, 0].axis('off')

            axes[row, 1].imshow(mask, cmap='tab10', vmin=0, vmax=8)
            axes[row, 1].set_title("Ground Truth")
            axes[row, 1].axis('off')

            axes[row, 2].imshow(pred, cmap='tab10', vmin=0, vmax=8)
            axes[row, 2].set_title(f"U-Net Prediction (IoU={patch_iou:.2f})")
            axes[row, 2].axis('off')

    plt.suptitle("U-Net Segmentation — Val Patches", fontsize=14)
    plt.tight_layout()
    plt.savefig("../../../results/plots/unet_predictions.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    visualize_predictions(num_samples=4)