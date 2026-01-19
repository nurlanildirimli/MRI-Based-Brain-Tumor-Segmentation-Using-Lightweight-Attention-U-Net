import os
import re
import matplotlib.pyplot as plt

LOG_DIR = "logs"
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

def parse_log_file(path):
    epoch_list = []
    train_loss_list = []
    val_loss_list = []
    val_dice_list = []

    pattern = re.compile(
        r"Epoch \[(\d+)/\d+\]\s+Train Loss: ([0-9.]+) \| Val Loss: ([0-9.]+) \| Val Dice: ([0-9.]+)"
    )

    with open(path, "r") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                epoch = int(m.group(1))
                train_loss = float(m.group(2))
                val_loss = float(m.group(3))
                val_dice = float(m.group(4))

                epoch_list.append(epoch)
                train_loss_list.append(train_loss)
                val_loss_list.append(val_loss)
                val_dice_list.append(val_dice)

    return epoch_list, train_loss_list, val_loss_list, val_dice_list

def main():

    configs = [
        {
            "path": os.path.join(LOG_DIR, "baseline_train.log"),
            "name": "Baseline U-Net",
        },
        {
            "path": os.path.join(LOG_DIR, "att_unet_strong.log"),
            "name": "Attention U-Net (strong aug.)",
        },
        {
            "path": os.path.join(LOG_DIR, "att_unet_minimal.log"),
            "name": "Attention U-Net (minimal aug.)",
        },
    ]

    histories = []
    for cfg in configs:
        if not os.path.isfile(cfg["path"]):
            continue
        epochs, tr_loss, val_loss, val_dice = parse_log_file(cfg["path"])
        histories.append(
            {
                "name": cfg["name"],
                "epochs": epochs,
                "train_loss": tr_loss,
                "val_loss": val_loss,
                "val_dice": val_dice,
            }
        )

    if not histories:
        return

    plt.figure(figsize=(8, 5))

    for h in histories:
        plt.plot(h["epochs"], h["train_loss"], label=f"{h['name']} (train)")
    for h in histories:
        plt.plot(
            h["epochs"],
            h["val_loss"],
            linestyle="--",
            label=f"{h['name']} (val)",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss (All Models)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    out_path1 = os.path.join(PLOT_DIR, "train_val_loss_all_models.png")
    plt.savefig(out_path1, dpi=300)

    plt.figure(figsize=(8, 5))

    for h in histories:
        plt.plot(h["epochs"], h["val_dice"], label=h["name"])

    plt.xlabel("Epoch")
    plt.ylabel("Validation Dice")
    plt.title("Validation Dice (All Models)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    out_path2 = os.path.join(PLOT_DIR, "val_dice_all_models.png")
    plt.savefig(out_path2, dpi=300)

if __name__ == "__main__":
    main()
