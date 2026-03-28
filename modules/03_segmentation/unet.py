import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
from datasets import load_dataset
import matplotlib.pyplot as plt
import os

os.makedirs(r"E:\NEW PROJECTS\satellite-crop-intelligence\results\plots", exist_ok=True)
os.makedirs(r"E:\NEW PROJECTS\satellite-crop-intelligence\results\checkpoints", exist_ok=True)

PATCH_SIZE  = 128
NUM_CLASSES = 9
BATCH_SIZE  = 8
EPOCHS      = 20
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Double Conv Block ─────────────────────────────────────────────
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

# ── U-Net ─────────────────────────────────────────────────────────
class UNet(nn.Module):
    """
    Encoder: 3 → 64 → 128 → 256 → 512
    Bottleneck: 512 → 1024
    Decoder: mirrors encoder with skip connections
    Skip connections: concatenate encoder feature maps to decoder
    """
    def __init__(self, in_channels=3, num_classes=9):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder
        self.up4    = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4   = DoubleConv(1024, 512)  # 1024 = 512 skip + 512 up
        self.up3    = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3   = DoubleConv(512, 256)
        self.up2    = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2   = DoubleConv(256, 128)
        self.up1    = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1   = DoubleConv(128, 64)

        # Final 1x1 conv → class scores per pixel
        self.final  = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        # Encoder — save for skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b  = self.bottleneck(self.pool(e4))

        # Decoder — concatenate skip connections
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.final(d1)

# ── Dataset — tiles 1000x1000 into 128x128 patches ───────────────
class OEMPatchDataset(Dataset):
    def __init__(self, hf_dataset, patch_size=128, augment=False):
        self.patches = []
        self.augment = augment
        print(f"Tiling {len(hf_dataset)} images into {patch_size}x{patch_size} patches...")
        for sample in hf_dataset:
            img  = np.array(sample['image'])    # (1000,1000,3)
            mask = np.array(sample['mask'])     # (1000,1000)
            h, w = img.shape[:2]
            for y in range(0, h - patch_size + 1, patch_size):
                for x in range(0, w - patch_size + 1, patch_size):
                    img_patch  = img[y:y+patch_size, x:x+patch_size]
                    mask_patch = mask[y:y+patch_size, x:x+patch_size]
                    self.patches.append((img_patch, mask_patch))
        print(f"Total patches: {len(self.patches)}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        img, mask = self.patches[idx]
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
        img  = (img - mean) / std
        mask = torch.from_numpy(mask).long()
        return img, mask

# ── Loss — Dice + CrossEntropy combined ──────────────────────────
class DiceLoss(nn.Module):
    def __init__(self, num_classes=9, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth      = smooth

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        loss  = 0
        for cls in range(self.num_classes):
            pred_cls   = probs[:, cls]
            target_cls = (targets == cls).float()
            intersection = (pred_cls * target_cls).sum()
            dice = (2*intersection + self.smooth) / \
                   (pred_cls.sum() + target_cls.sum() + self.smooth)
            loss += (1 - dice)
        return loss / self.num_classes

class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce   = nn.CrossEntropyLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.ce(logits, targets) + self.dice(logits, targets)

# ── Training ──────────────────────────────────────────────────────
def train():
    oem   = load_dataset("EVER-Z/open_earth_map", split="train[:10%]")
    val   = load_dataset("EVER-Z/open_earth_map", split="val[:10%]")

    train_ds = OEMPatchDataset(oem, patch_size=PATCH_SIZE)
    val_ds   = OEMPatchDataset(val, patch_size=PATCH_SIZE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)

    model     = UNet(in_channels=3, num_classes=NUM_CLASSES).to(DEVICE)
    criterion = CombinedLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    print(f"U-Net parameters: {total:,}")
    print(f"Device: {DEVICE}")
    print(f"Training on {len(train_ds)} patches, validating on {len(val_ds)} patches\n")

    history = {'train_loss': [], 'val_loss': [], 'val_miou': []}
    best_miou = 0

    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss    = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validate
        model.eval()
        val_loss, all_ious = 0, []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                outputs = model(imgs)
                val_loss += criterion(outputs, masks).item()
                preds = outputs.argmax(dim=1).cpu().numpy()
                gt    = masks.cpu().numpy()
                for pred, target in zip(preds, gt):
                    ious = []
                    for cls in range(NUM_CLASSES):
                        inter = ((pred==cls) & (target==cls)).sum()
                        union = ((pred==cls) | (target==cls)).sum()
                        if union > 0:
                            ious.append(inter/union)
                    if ious:
                        all_ious.append(np.mean(ious))

        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)
        miou      = np.mean(all_ious) if all_ious else 0

        history['train_loss'].append(avg_train)
        history['val_loss'].append(avg_val)
        history['val_miou'].append(miou)

        scheduler.step(avg_val)

        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), r"E:\NEW PROJECTS\satellite-crop-intelligence\results\checkpoints\unet_best.pth")

        print(f"Epoch {epoch+1:02d}/{EPOCHS} | "
              f"Train Loss: {avg_train:.4f} | "
              f"Val Loss: {avg_val:.4f} | "
              f"Val mIoU: {miou:.4f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'],   label='Val')
    axes[0].set_title("Loss"), axes[0].legend(), axes[0].grid(True)
    axes[1].plot(history['val_miou'], color='green', marker='o')
    axes[1].set_title("Val mIoU"), axes[1].grid(True)
    plt.tight_layout()
    plt.savefig("../../../results/plots/unet_training.png", dpi=150)
    plt.show()
    print(f"\nBest Val mIoU: {best_miou:.4f}")
    return model, history

if __name__ == "__main__":
    model, history = train()