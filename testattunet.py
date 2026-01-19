import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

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
CHECKPOINT_PATH = Path("checkpoints/attunet_light_best_minimal.pt")

IMAGE_SIZE = (192, 192)
BATCH_SIZE = 4
NUM_WORKERS = 4

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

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

def create_test_loader():
    images_dir = DATA_ROOT / "raw" / "YES"
    masks_dir = DATA_ROOT / "masks"
    test_split = SPLIT_ROOT / "test_seg.txt"

    test_dataset = BrainMRISegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        split_file=test_split,
        augmentation_level="none",
        image_size=IMAGE_SIZE,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )
    return test_loader

def main():
    device = get_device()

    model = AttUNet(in_channels=1, out_channels=1, base_channels=32).to(device)

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint bulunamadı: {CHECKPOINT_PATH}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        best_metric = ckpt.get("best_metric", None)
        epoch = ckpt.get("epoch", None)
    else:
        model.load_state_dict(ckpt)

    loss_fn = BCEDiceLoss(alpha=0.5, beta=0.5)
    test_loader = create_test_loader()

    t_start = time.time()
    test_metrics = evaluate(model, test_loader, loss_fn, device)
    elapsed = time.time() - t_start

    print("\n========== Test Results (Attention U-Net) ==========")
    print(f"Test Loss       : {test_metrics['loss']:.4f}")
    print(f"Test Dice       : {test_metrics['dice']:.4f}")
    print(f"Test IoU        : {test_metrics['iou']:.4f}")
    print(f"Test Sensitivity: {test_metrics['sensitivity']:.4f}")
    print(f"Test Specificity: {test_metrics['specificity']:.4f}")
    print(f"Test Boundary-F1: {test_metrics['boundary_f1']:.4f}")
    print(f"Time elapsed    : {elapsed:.1f} s")
    print("===================================================\n")

if __name__ == "__main__":
    main()
