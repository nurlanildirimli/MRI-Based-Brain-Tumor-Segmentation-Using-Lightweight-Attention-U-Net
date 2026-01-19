import os
import matplotlib.pyplot as plt
import numpy as np

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

models = ["Baseline U-Net", "AttU-Net Strong", "AttU-Net Minimal"]

test_dice = [0.7619, 0.7367, 0.7345]
test_iou  = [0.6738, 0.6449, 0.6421]
test_sens = [0.8022, 0.7771, 0.8429]
test_spec = [0.9974, 0.9971, 0.9937]
test_loss = [0.1330, 0.1482, 0.1503]
test_bf1  = [0.3610, 0.3663, 0.3386]

def plot_bars(values1, label1, values2=None, label2=None, title="", filename="", ylabel=""):
    x = np.arange(len(models))
    width = 0.35
    plt.figure(figsize=(8, 5))

    plt.bar(x - width/2, values1, width, label=label1)

    if values2 is not None:
        plt.bar(x + width/2, values2, width, label=label2)

    plt.xticks(x, models, rotation=15)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, filename)
    plt.savefig(out_path, dpi=300)

plot_bars(
    test_dice, "Dice",
    test_iou, "IoU",
    "Test Dice & IoU Comparison",
    "test_dice_iou_comparison.png",
    "Score"
)

plot_bars(
    test_sens, "Sensitivity",
    test_spec, "Specificity",
    "Test Sensitivity & Specificity Comparison",
    "test_sens_spec_comparison.png",
    "Score"
)

plot_bars(
    test_loss, "Loss",
    test_bf1, "Boundary-F1",
    "Test Loss & Boundary-F1 Comparison",
    "test_loss_bf1_comparison.png",
    "Value"
)
