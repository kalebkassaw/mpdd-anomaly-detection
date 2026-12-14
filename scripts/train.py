import os

# Keep CPU/fallback predictable on macOS
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
from pathlib import Path
from types import SimpleNamespace

from anomalib.data import Folder
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.pre_processing import PreProcessor
from torchvision.transforms.v2 import Compose, Normalize, Resize

from mpdd_anomaly_detection.utils.preprocess import RemoveBackground

REFERENCE_COLOR_RANGE_HSV = ((20, 80, 90), (82, 255, 220))


class TrainingArgs(SimpleNamespace):
    image: str
    ckpt: str
    output: str


def main(args: TrainingArgs) -> None:
    image_path = Path(args.image)
    ckpt_path = Path(args.ckpt)
    default_out = (
        image_path.parent / "pred" if image_path.is_file() else image_path / "pred"
    )
    output_path = Path(args.output) if args.output else default_out
    output_path.mkdir(parents=True, exist_ok=True)

    datamodule = Folder(
        name="bracket_black",
        root="./data/bracket_black",
        normal_dir="train/good",
        num_workers=0,
        abnormal_dir=[
            f"test/{i}"
            for i in os.listdir("./data/test")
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
        num_neighbors=6,
        pre_processor=pre_processor,
    )

    engine = Engine(
        max_epochs=10,
        accelerator="cpu",
    )

    engine.fit(datamodule=datamodule, model=model)
    engine.test(datamodule=datamodule, model=model)

    # Prefer ONNX or TORCH on Mac unless OpenVINO is explicitly installed and supported
    engine.export(
        model=model,
        export_type=ExportType.TORCH,
        ckpt_path=ckpt_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=str, help="path to image")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=os.getenv("MPDD_MODEL_CKPT"),
    )
    parser.add_argument(
        "--output", type=str, default="", help="path to output prediction results"
    )
    args = parser.parse_args(namespace=TrainingArgs())
    main(args)
