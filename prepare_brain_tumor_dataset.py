import os
import shutil
from pathlib import Path

SRC_ROOT = Path("/Users/nurlanildirimli/Downloads/DATASET")

DST_ROOT = Path("data1")

MASK_KEYWORD = "mask"

def ensure_dirs():
    (DST_ROOT / "raw" / "YES").mkdir(parents=True, exist_ok=True)
    (DST_ROOT / "raw" / "NO").mkdir(parents=True, exist_ok=True)
    (DST_ROOT / "masks").mkdir(parents=True, exist_ok=True)

def is_image_file(path: Path):
    return path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

def process_segmentation():
    seg_root = SRC_ROOT / "Segmentation"
    if not seg_root.is_dir():
        return


    tumor_classes = [d for d in seg_root.iterdir() if d.is_dir()]

    for cls_dir in tumor_classes:

        pairs = {}

        for img_path in cls_dir.iterdir():
            if not img_path.is_file() or not is_image_file(img_path):
                continue

            name_lower = img_path.stem.lower()
            if MASK_KEYWORD in name_lower:

                base_id = name_lower.replace(MASK_KEYWORD, "")
                base_id = base_id.replace("__", "_").strip("_")
                entry = pairs.setdefault(base_id, {})
                entry["mask"] = img_path
            else:
                base_id = name_lower
                entry = pairs.setdefault(base_id, {})
                entry["image"] = img_path

        for base_id, entry in pairs.items():
            img_path = entry.get("image", None)
            mask_path = entry.get("mask", None)

            if img_path is None or mask_path is None:
                continue

            img_new_name = f"{cls_dir.name.replace(' ', '')}_{base_id}{img_path.suffix}"
            mask_new_name = f"{cls_dir.name.replace(' ', '')}_{base_id}{mask_path.suffix}"

            dst_img = DST_ROOT / "raw" / "YES" / img_new_name
            dst_mask = DST_ROOT / "masks" / mask_new_name

            shutil.copy2(img_path, dst_img)
            shutil.copy2(mask_path, dst_mask)


def process_classification():
    cls_root = SRC_ROOT / "Classification"
    if not cls_root.is_dir():
        return


    for split in ["Training", "Testing"]:
        split_dir = cls_root / split
        if not split_dir.is_dir():
            continue


        for cls_dir in split_dir.iterdir():
            if not cls_dir.is_dir():
                continue

            class_name = cls_dir.name

            if class_name.lower() in ["notumor", "no_tumor", "no-tumor", "no", "none"]:
                label = "NO"
            else:
                label = "YES"

            for img_path in cls_dir.iterdir():
                if not img_path.is_file() or not is_image_file(img_path):
                    continue

                new_name = f"{split}_{class_name.replace(' ', '')}_{img_path.name}"
                dst_img = DST_ROOT / "raw" / label / new_name

                shutil.copy2(img_path, dst_img)


def main():
    ensure_dirs()
    process_segmentation()
    process_classification()

if __name__ == "__main__":
    main()
