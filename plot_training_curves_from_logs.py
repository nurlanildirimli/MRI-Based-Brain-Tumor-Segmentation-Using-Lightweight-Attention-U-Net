import re
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LOG_DIR = Path("logs")
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True, parents=True)

epoch_line_re = re.compile(
    r"Epoch \[(\d+)/(\d+)\] Train Loss: ([0-9.]+) \| Val Loss: ([0-9.]+) \| Val Dice: ([0-9.]+)"
)

def parse_log_file(log_path: Path):
    epochs = []
    train_loss = []
    val_loss = []
    val_dice = []

    with log_path.open("r") as f:
        for line in f:
            m = epoch_line_re.search(line)
            if m:
                ep = int(m.group(1))

                tr_loss = float(m.group(3))
                v_loss = float(m.group(4))
                v_dice = float(m.group(5))

                epochs.append(ep)
                train_loss.append(tr_loss)
                val_loss.append(v_loss)
                val_dice.append(v_dice)

    history = {
        "epoch": epochs,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_dice": val_dice,
    }
    return history

def save_history_json(history, json_path: Path):
    json_path.parent.mkdir(exist_ok=True, parents=True)
    with json_path.open("w") as f:
        json.dump(history, f, indent=2)

def plot_loss_curves(histories, labels, title, save_path):
    plt.figure(figsize=(10, 5))
    for hist, label in zip(histories, labels):
        epochs = hist["epoch"]
        plt.plot(epochs, hist["train_loss"], linestyle="--", label=f"{label} - Train loss")
        plt.plot(epochs, hist["val_loss"], linestyle="-", label=f"{label} - Val loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")

def plot_dice_curves(histories, labels, title, save_path):
    plt.figure(figsize=(10, 5))
    for hist, label in zip(histories, labels):
        epochs = hist["epoch"]
        plt.plot(epochs, hist["val_dice"], linestyle="-", label=f"{label} - Val Dice")

    plt.xlabel("Epoch")
    plt.ylabel("Dice score")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")

def main():

    baseline_log = LOG_DIR / "baseline_train.log"
    att_strong_log = LOG_DIR / "att_unet_strong.log"
    att_min_log = LOG_DIR / "att_unet_minimal.log"

    baseline_hist = parse_log_file(baseline_log)
    att_strong_hist = parse_log_file(att_strong_log)
    att_min_hist = parse_log_file(att_min_log)

    save_history_json(baseline_hist, LOG_DIR / "baseline_history.json")
    save_history_json(att_strong_hist, LOG_DIR / "att_unet_strong_history.json")
    save_history_json(att_min_hist, LOG_DIR / "att_unet_minimal_history.json")

    plot_loss_curves(
        [baseline_hist, att_strong_hist, att_min_hist],
        ["Baseline", "Att. strong", "Att. minimal"],
        "Training and Validation Loss per Epoch",
        PLOT_DIR / "train_val_loss_all_models.png",
    )

    plot_dice_curves(
        [baseline_hist, att_strong_hist, att_min_hist],
        ["Baseline", "Att. strong", "Att. minimal"],
        "Validation Dice per Epoch",
        PLOT_DIR / "val_dice_all_models.png",
    )

if __name__ == "__main__":
    main()
