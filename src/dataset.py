from pathlib import Path
from typing import Optional, Callable, Tuple

from PIL import Image
from torch.utils.data import Dataset

from src.transforms import SegmentationTransform


class BrainMRISegmentationDataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        masks_dir: Path,
        split_file: Path,
        augmentation_level: str = "none",
        image_size: Tuple[int, int] = (256, 256),
    ):

        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)

        with open(split_file, "r") as f:
            self.filenames = [line.strip() for line in f if line.strip()]

        self.transform = SegmentationTransform(
            image_size=image_size,
            augmentation_level=augmentation_level,
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]

        img_path = self.images_dir / fname
        mask_path = self.masks_dir / fname

        image = Image.open(img_path)
        mask = Image.open(mask_path)

        image_tensor, mask_tensor = self.transform(image, mask)

        return image_tensor, mask_tensor
