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
            # Expects (..., C, H, W) tensor; convert to (H, W, C) uint8 for OpenCV
            chw = inpt.detach().cpu().numpy()
            if chw.ndim < 3:
                return inpt
            hwc = np.moveaxis(chw, -3, -1)
            if hwc.dtype != np.uint8:
                hwc = np.clip(hwc, 0, 255).astype(np.uint8)

            rgba_hwc = remove_background_hsv(hwc, self.color_range)
            rgba_chw = np.moveaxis(rgba_hwc, -1, -3)
            out = torch.from_numpy(rgba_chw).to(device=inpt.device)

            if isinstance(inpt, tv_tensors.Image):
                return tv_tensors.Image(out)
            return out

        if isinstance(inpt, np.ndarray):
            return remove_background_hsv(inpt, self.color_range)

        return inpt


def remove_background_hsv(
    image: np.ndarray,
    color_range: tuple[tuple[int, int, int], tuple[int, int, int]],
) -> np.ndarray:
    """Removes background pixels matching HSV color_range and returns (H, W, 4) uint8."""
    rgb = image[..., :3]
    hsv_image = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower = np.array(color_range[0], dtype=np.uint8)
    upper = np.array(color_range[1], dtype=np.uint8)
    bkgd_mask = cv2.inRange(hsv_image, lower, upper)

    alpha = np.where(bkgd_mask > 0, 0, 255).astype(np.uint8)[..., None]
    return np.concatenate([rgb.astype(np.uint8), alpha], axis=-1)
