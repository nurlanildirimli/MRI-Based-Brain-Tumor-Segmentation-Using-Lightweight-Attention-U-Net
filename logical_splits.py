from pathlib import Path

SPLIT_ROOT = Path("splits")
MASK_ROOT = Path("data/masks")

mask_files = {p.name for p in MASK_ROOT.iterdir() if p.is_file()}

def filter_split(src_name, dst_name):
    src_path = SPLIT_ROOT / src_name
    dst_path = SPLIT_ROOT / dst_name

    kept = 0
    with src_path.open("r") as fin, dst_path.open("w") as fout:
        for line in fin:
            fname = line.strip()
            if fname in mask_files:
                fout.write(fname + "\n")
                kept += 1


filter_split("train.txt", "train_seg.txt")
filter_split("val.txt", "val_seg.txt")
filter_split("test.txt", "test_seg.txt")
