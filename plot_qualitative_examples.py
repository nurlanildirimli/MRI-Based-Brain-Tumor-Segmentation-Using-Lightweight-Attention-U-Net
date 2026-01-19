import os
import torch
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
from models.unet_baseline import UNet
from models.unet_attention_light  import AttUNet
from src.dataset import BrainMRISegmentationDataset

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINT_BEST = {
    "Baseline U-Net": "checkpoints/unet_baseline_best.pt",
    "AttU-Net Strong": "checkpoints/attunet_light_best.pt",
    "AttU-Net Minimal": "checkpoints/attunet_light_best_minimal.pt",
}

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

test_dataset = BrainMRISegmentationDataset("test_seg.txt", augment=False)

def load_model(name, path):
    if "Baseline" in name:
        model = UNet(base_channels=32)
    else:
        model = AttUNet(base_channels=32)
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model

idxs = [0, 10, 25]
models = list(CHECKPOINT_BEST.keys())

fig, axes = plt.subplots(len(idxs), len(models) + 2, figsize=(18, 8))

for row, idx in enumerate(idxs):
    img, mask = test_dataset[idx]
    img_chip = img.unsqueeze(0).to(DEVICE)

    axes[row][0].imshow(img.permute(1, 2, 0))
    axes[row][0].set_title("Image")
    axes[row][0].axis("off")

    axes[row][1].imshow(mask.squeeze(), cmap="gray")
    axes[row][1].set_title("Ground Truth")
    axes[row][1].axis("off")

    for col, name in enumerate(models, start=2):
        model = load_model(name, CHECKPOINT_BEST[name])
        with torch.no_grad():
            pred = torch.sigmoid(model(img_chip))[0, 0].cpu().numpy() > 0.5

        axes[row][col].imshow(pred, cmap="gray")
        axes[row][col].set_title(name)
        axes[row][col].axis("off")

plt.tight_layout()
out_path = os.path.join(PLOT_DIR, "qualitative_examples.png")
plt.savefig(out_path, dpi=300)
