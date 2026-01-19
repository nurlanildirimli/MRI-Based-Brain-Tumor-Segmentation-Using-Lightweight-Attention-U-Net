import os
import time
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch import optim
from src.dataset import BrainMRISegmentationDataset
from models.unet_attention_light import AttUNet
from metrics import (
    BCEDiceLoss,
    dice_coefficient,
    iou_score,
    sensitivity,
    specificity,
    boundary_f1,
)

DATA_ROOT = Path("data")
SPLIT_ROOT = Path("splits")
CHECKPOINT_DIR = Path("checkpoints")

IMAGE_SIZE = (192, 192)
BATCH_SIZE = 4
NUM_EPOCHS = 40
LEARNING_RATE = 1e-3
PATIENCE = 10
NUM_WORKERS = 4

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def create_dataloaders(batch_size: int):
    images_dir = DATA_ROOT / "raw" / "YES"
    masks_dir = DATA_ROOT / "masks"

    train_split = SPLIT_ROOT / "train_seg.txt"
    val_split = SPLIT_ROOT / "val_seg.txt"

    train_dataset = BrainMRISegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        split_file=train_split,
        augmentation_level="minimal",
        image_size=IMAGE_SIZE,
    )

    val_dataset = BrainMRISegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        split_file=val_split,
        augmentation_level="none",
        image_size=IMAGE_SIZE,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    return train_loader, val_loader

def train_one_epoch(model, dataloader, optimizer, loss_fn, device):
    model.train()
    running_loss = 0.0

    for images, masks in dataloader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, masks)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss

@torch.no_grad()
def evaluate(model, dataloader, loss_fn, device):
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_sens = 0.0
    total_spec = 0.0
    total_bf1 = 0.0

    num_samples = 0

    for images, masks in dataloader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = loss_fn(logits, masks)

        batch_size = images.size(0)
        num_samples += batch_size

        total_loss += loss.item() * batch_size
        total_dice += dice_coefficient(logits, masks).item() * batch_size
        total_iou += iou_score(logits, masks).item() * batch_size
        total_sens += sensitivity(logits, masks).item() * batch_size
        total_spec += specificity(logits, masks).item() * batch_size

        total_bf1 += boundary_f1(logits, masks).item() * batch_size

    avg_loss = total_loss / num_samples
    avg_dice = total_dice / num_samples
    avg_iou = total_iou / num_samples
    avg_sens = total_sens / num_samples
    avg_spec = total_spec / num_samples
    avg_bf1 = total_bf1 / num_samples

    metrics = {
        "loss": avg_loss,
        "dice": avg_dice,
        "iou": avg_iou,
        "sensitivity": avg_sens,
        "specificity": avg_spec,
        "boundary_f1": avg_bf1,
    }

    return metrics

def save_checkpoint(model, optimizer, epoch, best_metric, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_metric": best_metric,
        },
        path,
    )

def main():
    set_seed(42)
    device = get_device()

    train_loader, val_loader = create_dataloaders(BATCH_SIZE)

    model = AttUNet(in_channels=1, out_channels=1, base_channels=32).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = BCEDiceLoss(alpha=0.5, beta=0.5)

    best_val_dice = -1.0
    epochs_without_improvement = 0

    checkpoint_path = CHECKPOINT_DIR / "attunet_light_best_minimal.pt"

    t_start = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        t_epoch_start = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = evaluate(model, val_loader, loss_fn, device)

        val_loss = val_metrics["loss"]
        val_dice = val_metrics["dice"]

        elapsed = time.time() - t_epoch_start

        print(
            f"Epoch [{epoch:03d}/{NUM_EPOCHS:03d}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"Val IoU: {val_metrics['iou']:.4f} | "
            f"Val Sens: {val_metrics['sensitivity']:.4f} | "
            f"Val Spec: {val_metrics['specificity']:.4f} | "
            f"Val BF1: {val_metrics['boundary_f1']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_dice > best_val_dice + 1e-4:
            best_val_dice = val_dice
            epochs_without_improvement = 0
            save_checkpoint(model, optimizer, epoch, best_val_dice, checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            break

    total_time = (time.time() - t_start) / 60.0

if __name__ == "__main__":
    main()
