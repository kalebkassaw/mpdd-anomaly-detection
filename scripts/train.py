import argparse
import os
from types import SimpleNamespace

from anomalib.data import Folder
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.pre_processing import PreProcessor
from dotenv import load_dotenv
from torchvision.transforms.v2 import Compose, Normalize, Resize

from mpdd_anomaly_detection.utils.preprocess import RemoveBackground

load_dotenv()


class TrainingArgs(SimpleNamespace):
    pass


def main(args: TrainingArgs) -> None:
    datamodule = Folder(
        name="bracket_black",
        root="./data/bracket_black/",
        normal_dir="train/good",
        num_workers=6,
        abnormal_dir=[
            f"test/{i}"
            for i in os.listdir("./data/bracket_black/test")
            if i[0] != "." and i != "good"
        ],
        normal_test_dir="test/good",
    )
    datamodule.setup()

    transform = Compose(
        [
            RemoveBackground(),
            Resize((256, 256), antialias=True),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    pre_processor = PreProcessor(transform=transform)

    model = Patchcore(
        backbone="resnet18",
        layers=["layer2", "layer3"],
        pre_trained=True,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
        pre_processor=pre_processor,
    )

    engine = Engine(
        max_epochs=1,
        accelerator="cpu",
    )

    engine.fit(datamodule=datamodule, model=model)
    engine.test(datamodule=datamodule, model=model)

    # Prefer ONNX or TORCH on Mac unless OpenVINO is explicitly installed and supported
    engine.export(
        model=model,
        export_type=ExportType.TORCH,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args(namespace=TrainingArgs())
    main(args)
