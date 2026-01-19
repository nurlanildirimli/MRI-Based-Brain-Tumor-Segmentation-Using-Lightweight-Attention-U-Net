import os
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW_ROOT = Path("data/raw")

SPLIT_ROOT = Path("splits")
SPLIT_ROOT.mkdir(parents=True, exist_ok=True)

YES_DIR = RAW_ROOT / "YES"
NO_DIR = RAW_ROOT / "NO"

def get_file_list(folder, label):
    files = []
    for f in folder.iterdir():
        if f.is_file() and f.suffix.lower() in [".jpg", ".png", ".jpeg"]:
            files.append((f.name, label))
    return files

yes_files = get_file_list(YES_DIR, 1)
no_files = get_file_list(NO_DIR, 0)

all_data = yes_files + no_files
filenames = [x[0] for x in all_data]
labels = [x[1] for x in all_data]

train_files, temp_files, train_labels, temp_labels = train_test_split(
    filenames, labels, test_size=0.30, random_state=42, stratify=labels
)

val_files, test_files, val_labels, test_labels = train_test_split(
    temp_files, temp_labels, test_size=0.50, random_state=42, stratify=temp_labels
)

def save_split(name, split_list):
    with open(SPLIT_ROOT / f"{name}.txt", "w") as f:
        for filename in split_list:
            f.write(filename + "\n")

save_split("train", train_files)
save_split("val", val_files)
save_split("test", test_files)

