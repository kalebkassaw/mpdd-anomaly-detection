import os
from dataclasses import dataclass

from mpdd_anomaly_detection.types import Classification


@dataclass
class Prediction:
    file: os.PathLike
    predictions: list[Classification]
    source: str = ""
