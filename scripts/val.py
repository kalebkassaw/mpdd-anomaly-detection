import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import matplotlib.pyplot as plt
from anomalib.data import Batch, PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.pre_processing import PreProcessor
from dotenv import load_dotenv
from torchvision.transforms.v2 import Compose, Normalize, Resize

from mpdd_anomaly_detection.utils.preprocess import RemoveBackground

load_dotenv()


class ValidationArgs(SimpleNamespace):
    image: str
    ckpt: str
    output: str


def main(args: ValidationArgs) -> None:
    image_path = Path(args.image)
    ckpt_path = Path(args.ckpt)
    default_out = (
        image_path.parent / "pred" if image_path.is_file() else image_path / "pred"
    )
    output_path = Path(args.output) if args.output else default_out
    output_path.mkdir(parents=True, exist_ok=True)

    transform = Compose(
        [
            RemoveBackground(),
            Resize((256, 256), antialias=True),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    pre_processor = PreProcessor(transform=transform)

    # Rebuild the model with the same backbone, layers, and pre_processor used in training
    model = Patchcore(
        backbone="resnet18",
        layers=["layer2", "layer3"],
        pre_trained=True,
        coreset_sampling_ratio=0.02,
        num_neighbors=6,
        pre_processor=pre_processor,
    )

    engine = Engine(accelerator="cpu")

    # Point to a single image path or a folder of new images
    dataset = PredictDataset(
        path=image_path,
        image_size=(256, 256),
    )

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        ckpt_path=ckpt_path,
    )

    if predictions is None:
        return

    for raw_batch in predictions:
        if not isinstance(raw_batch, Batch):
            continue
        batch = cast(Any, raw_batch)
        for idx, score in enumerate(batch.pred_score):
            img_path = batch.image_path[idx]
            pred_label = int(batch.pred_label[idx].item())
            heatmap = batch.anomaly_map[idx].squeeze().detach().cpu().numpy()

            print(f"{img_path} | score={float(score.item()):.4f} | label={pred_label}")

            # Save a side-by-side heatmap figure for visual inspection
            fig, ax = plt.subplots(figsize=(5, 4))
            im = ax.imshow(heatmap, cmap="jet")
            ax.set_title(f"Score: {float(score.item()):.4f} (Label: {pred_label})")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(f"./heatmap_{idx}.png", dpi=150)
            plt.close(fig)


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
    args = parser.parse_args(namespace=ValidationArgs())
    main(args)
