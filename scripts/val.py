import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.pre_processing import PreProcessor
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, auc, confusion_matrix, roc_curve
from torchvision.transforms.v2 import Compose, Normalize, Resize

from mpdd_anomaly_detection.utils.preprocess import RemoveBackground

load_dotenv()

GOOD = 0
BAD = 1


class ValidationArgs(SimpleNamespace):
    image: str
    ckpt: str
    output: str


def infer_label(img_path: str) -> int | None:
    """Ground truth from the parent folder name: .../good/x.png -> 0, .../bad/x.png -> 1."""
    parent = Path(img_path).parent.name.lower()
    if parent == "good":
        return GOOD
    else:
        return BAD


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    # "Positive" class is BAD (1)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[GOOD, BAD]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0  # sensitivity / TPR
    specificity = tn / (tn + fp) if (tn + fp) else 0.0  # TNR
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def evaluate(
    y_true: list[int],
    scores: list[float],
    pred_labels: list[int],
    output_path: Path,
) -> None:
    y_true_arr = np.asarray(y_true)
    scores_arr = np.asarray(scores)
    pred_arr = np.asarray(pred_labels)

    if len(np.unique(y_true_arr)) < 2:
        print("Need both good (0) and bad (1) samples to compute ROC metrics.")
        return

    # Higher anomaly score = more anomalous, so BAD is the positive class
    fpr, tpr, thresholds = roc_curve(y_true_arr, scores_arr, pos_label=BAD)
    roc_auc = auc(fpr, tpr)

    # Youden's J statistic: threshold that maximizes TPR - FPR
    best_idx = int(np.argmax(tpr - fpr))
    best_thr = float(thresholds[best_idx])
    optimal_pred = (scores_arr >= best_thr).astype(int)

    results = {
        "n_samples": len(y_true_arr),
        "n_good": int((y_true_arr == GOOD).sum()),
        "n_bad": int((y_true_arr == BAD).sum()),
        "roc_auc": float(roc_auc),
        "model_threshold": classification_metrics(y_true_arr, pred_arr),
        "optimal_threshold": {
            "threshold": best_thr,
            **classification_metrics(y_true_arr, optimal_pred),
        },
    }

    metrics_file = output_path / "metrics.json"
    metrics_file.write_text(json.dumps(results, indent=2))

    print("\n=== Validation metrics ===")
    print(
        f"Samples: {results['n_samples']} (good={results['n_good']}, bad={results['n_bad']})"
    )
    print(f"ROC AUC: {roc_auc:.4f}")
    for name, m in [
        ("model threshold", results["model_threshold"]),
        (f"optimal threshold ({best_thr:.4f})", results["optimal_threshold"]),
    ]:
        print(
            f"[{name}] acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
            f"rec={m['recall']:.4f} spec={m['specificity']:.4f} f1={m['f1']:.4f} "
            f"cm={m['confusion_matrix']}"
        )
    print(f"Saved metrics to {metrics_file}")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.scatter(
        fpr[best_idx],
        tpr[best_idx],
        c="red",
        zorder=5,
        label=f"Optimal thr = {best_thr:.3f}",
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC curve (bad = positive)",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path / "roc_curve.png", dpi=150)
    plt.close(fig)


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

    model = Patchcore(
        backbone="resnet18",
        layers=["layer2", "layer3"],
        pre_trained=False,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
        pre_processor=pre_processor,
    )

    dataset = PredictDataset(path=image_path)

    engine = Engine(accelerator="cpu")

    dataset = PredictDataset(path=image_path)

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        ckpt_path=ckpt_path,
    )

    if predictions is None:
        return

    y_true: list[int] = []
    scores: list[float] = []
    pred_labels: list[int] = []
    n_unlabeled = 0

    for raw_batch in predictions:
        batch = cast(Any, raw_batch)
        for idx, score in enumerate(batch.pred_score):
            img_path = batch.image_path[idx]
            score_val = float(score.item())
            pred_label = int(batch.pred_label[idx].item())
            heatmap = batch.anomaly_map[idx].squeeze().detach().cpu().numpy()

            print(f"{img_path} | score={score_val:.4f} | label={pred_label}")

            gt = infer_label(img_path)
            if gt is None:
                n_unlabeled += 1
            else:
                y_true.append(gt)
                scores.append(score_val)
                pred_labels.append(pred_label)

            # Save a heatmap per image (named by source file, written to output dir)
            fig, ax = plt.subplots(figsize=(5, 4))
            im = ax.imshow(heatmap, cmap="jet")
            gt_str = "?" if gt is None else str(gt)
            ax.set_title(f"Score: {score_val:.4f} (Pred: {pred_label}, GT: {gt_str})")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(output_path / f"heatmap_{Path(img_path).stem}.png", dpi=150)
            plt.close(fig)

    if n_unlabeled:
        print(f"\nSkipped {n_unlabeled} image(s) without a good/bad parent folder.")

    evaluate(y_true, scores, pred_labels, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=str, help="path to image or folder")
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
