import random
from typing import Tuple

import torch
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.transforms.functional import InterpolationMode

class SegmentationTransform:

    def __init__(
        self,
        image_size: Tuple[int, int] = (256, 256),
        augmentation_level: str = "none",
        mean: float = 0.5,
        std: float = 0.5,
        horizontal_flip_p: float = 0.5,
    ):
        self.image_size = image_size
        self.augmentation_level = augmentation_level
        self.mean = mean
        self.std = std
        self.horizontal_flip_p = horizontal_flip_p

        if augmentation_level not in {"none", "minimal", "strong"}:
            raise ValueError(f"Unknown augmentation_level: {augmentation_level}")

    def __call__(self, image: Image.Image, mask: Image.Image):


        image = image.convert("L")
        mask = mask.convert("L")

        image = F.resize(
            image,
            self.image_size,
            interpolation=InterpolationMode.BILINEAR,
        )
        mask = F.resize(
            mask,
            self.image_size,
            interpolation=InterpolationMode.NEAREST,
        )

        image, mask = self._apply_augmentations(image, mask)

        image = F.to_tensor(image)
        mask = F.to_tensor(mask)

        mask = (mask > 0.5).float()

        image = F.normalize(image, [self.mean], [self.std])

        return image, mask

    def _apply_augmentations(self, image: Image.Image, mask: Image.Image):
        if self.augmentation_level == "none":

            return image, mask

        if random.random() < self.horizontal_flip_p:
            image = F.hflip(image)
            mask = F.hflip(mask)

        max_deg = 10
        angle = random.uniform(-max_deg, max_deg)

        if self.augmentation_level == "minimal":
            image = F.rotate(
                image,
                angle,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            mask = F.rotate(
                mask,
                angle,
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )
            return image, mask

        translate_x = random.uniform(-0.05, 0.05) * self.image_size[1]
        translate_y = random.uniform(-0.05, 0.05) * self.image_size[0]
        scale = random.uniform(0.9, 1.1)
        shear = random.uniform(-5, 5)

        image = F.affine(
            image,
            angle=angle,
            translate=(translate_x, translate_y),
            scale=scale,
            shear=shear,
            interpolation=InterpolationMode.BILINEAR,
            fill=0,
        )
        mask = F.affine(
            mask,
            angle=angle,
            translate=(translate_x, translate_y),
            scale=scale,
            shear=shear,
            interpolation=InterpolationMode.NEAREST,
            fill=0,
        )

        b_factor = random.uniform(0.9, 1.1)
        c_factor = random.uniform(0.9, 1.1)
        image = F.adjust_brightness(image, b_factor)
        image = F.adjust_contrast(image, c_factor)

        return image, mask
