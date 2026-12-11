import os
from typing import Any

import numpy as np
from PIL import Image

type CV2Matrix = np.ndarray[Any, np.dtype[np.integer[Any] | np.floating[Any]]]


def read_image(path: os.PathLike) -> Image.Image:
    return Image.open(str(path)).convert("RGB")
