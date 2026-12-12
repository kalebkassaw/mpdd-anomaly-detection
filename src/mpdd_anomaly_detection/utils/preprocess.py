import numpy as np


def remove_background(image: np.ndarray, bkgd_mask: np.ndarray) -> np.ndarray:
    """Removes background from image.

    :param image: (HxWx3 or HxWx4 array)
    :param bkgd_mask: (HxW array)

    :return: (HxWx4 array) background-less image
    """
    cast_image = np.concatenate([image, 255 * np.ones((*image.shape[:-1], 1))], axis=-1)
    cast_mask = np.tile((bkgd_mask > 0)[..., None], (1, 1, 4))
    return np.where(cast_mask, np.zeros_like(cast_image), cast_image).astype(np.uint8)
