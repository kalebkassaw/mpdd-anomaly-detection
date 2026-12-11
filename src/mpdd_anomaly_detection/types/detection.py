from dataclasses import dataclass

from mpdd_anomaly_detection.types import Classification


@dataclass
class Detection(Classification):
    """Detection container.

    :ivar category: (int) category id
    :ivar categories: (list[str]) list of categories to index
    :ivar bounding_box: (tuple 4*float): bounding box coordinates
        x y w h (x and y denote center point of object)"""

    bounding_box: tuple[float, float, float, float]
