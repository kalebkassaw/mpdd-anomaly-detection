from typing import Any

import cv2
import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

REFERENCE_COLOR_RANGE_HSV = ((20, 80, 90), (82, 255, 220))


class RemoveBackground(v2.Transform):
    def __init__(
        self,
        color_range: tuple[
            tuple[int, int, int], tuple[int, int, int]
        ] = REFERENCE_COLOR_RANGE_HSV,
    ):
        super().__init__()
        self.color_range = color_range

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        if isinstance(inpt, (tv_tensors.Image, torch.Tensor)):
            # Expects (..., C, H, W) tensor; convert to (..., H, W, C) uint8 for OpenCV
            chw = inpt.detach().cpu().numpy()
            if chw.ndim < 3:
                return inpt
            hwc = np.moveaxis(chw, -3, -1)
            if hwc.dtype != np.uint8:
                # Scale [0, 1] floats to [0, 255] if needed
                if np.issubdtype(hwc.dtype, np.floating) and hwc.max() <= 1.0:
                    hwc = hwc * 255.0
                hwc = np.clip(hwc, 0, 255).astype(np.uint8)

            rgba_hwc = remove_background_hsv(hwc, self.color_range)
            rgba_chw = np.moveaxis(rgba_hwc, -1, -3)

            # Return float [0.0, 1.0] tensor for downstream Normalize / ResNet
            out = (
                torch.from_numpy(rgba_chw).to(dtype=torch.float32, device=inpt.device)
                / 255.0
            )

            if isinstance(inpt, tv_tensors.Image):
                return tv_tensors.Image(out)
            return out


def remove_background_hsv(
    image: np.ndarray,
    color_range: tuple[tuple[int, int, int], tuple[int, int, int]],
    fill_rgb: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Removes background matching HSV color_range and returns (..., H, W, 3) uint8."""
    if image.ndim > 3:
        return np.stack(
            [remove_background_hsv(img, color_range, fill_rgb) for img in image],
            axis=0,
        )

    rgb = image[..., :3].astype(np.uint8, copy=False)
    if rgb.shape[-1] == 1:
        rgb = np.repeat(rgb, 3, axis=-1)

    hsv_image = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower = np.array(color_range[0], dtype=np.uint8)
    upper = np.array(color_range[1], dtype=np.uint8)
    bkgd_mask = cv2.inRange(hsv_image, lower, upper) > 0

    fill = np.array(fill_rgb, dtype=np.uint8).reshape(1, 1, 3)
    return np.where(bkgd_mask[..., None], fill, rgb)
