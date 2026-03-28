import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.morphology import disk
from scipy import ndimage
from evaluate import iou_score, dice_score
import os

os.makedirs("../../../results/plots", exist_ok=True)

# ── Load one sample ──────────────────────────────────────────────
oem = load_dataset("EVER-Z/open_earth_map", split="train[:10%]")

def run_otsu(image: np.ndarray) -> np.ndarray:
    """
    Otsu thresholding on grayscale.
    Returns binary mask — field vs non-field.
    """
    gray = image.mean(axis=2)
    thresh = threshold_otsu(gray)
    return (gray > thresh).astype(np.uint8)

def run_watershed(image: np.ndarray) -> np.ndarray:
    gray = image.mean(axis=2).astype(np.float32)
    # Smooth first — reduces noise peaks
    from skimage.filters import gaussian
    smoothed = gaussian(gray, sigma=3)
    inverted = smoothed.max() - smoothed
    # Much smaller min_distance for large images
    coords = peak_local_max(inverted, min_distance=10, threshold_rel=0.1)
    mask = np.zeros(inverted.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    markers, _ = ndimage.label(mask)
    labels = watershed(inverted, markers)
    return labels

def visualize_classical(sample, save_path=None):
    img  = np.array(sample['image'])
    mask = np.array(sample['mask'])

    otsu_pred      = run_otsu(img)
    watershed_pred = run_watershed(img)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    axes[1].imshow(mask, cmap='tab10', vmin=0, vmax=8)
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis('off')

    axes[2].imshow(otsu_pred, cmap='gray')
    axes[2].set_title("Otsu Thresholding")
    axes[2].axis('off')

    axes[3].imshow(watershed_pred, cmap='tab20')
    axes[3].set_title("Watershed Segmentation")
    axes[3].axis('off')

    plt.suptitle(f"Classical Segmentation — {sample['image_name']}", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

if __name__ == "__main__":
    sample = oem[0]
    visualize_classical(sample, save_path="../../../results/plots/classical_segmentation.png")
    print("Classical segmentation done.")