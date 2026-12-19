"""Train a CNN on the full CIFAR-10 dataset — the Azure ML version of this project.

This script is designed to run as an Azure Machine Learning command job
(see submit_job.py), but it also runs anywhere PyTorch is available:

    pip install -r azure/requirements-azure.txt
    python azure/train_cnn.py --epochs 40 --output-dir outputs

Differences from the local classical model (src/train.py):
  * Full 50,000-image training set instead of a 12,000-image subset.
  * A convolutional network learns spatial features end-to-end instead of
    hand-crafted pixel + PCA features, with data augmentation
    (random crop + horizontal flip) and a learning-rate schedule.
  * Metrics are logged to MLflow when running inside Azure ML
    (azureml-mlflow), and fall back to plain stdout locally.

Configuration comes from CLI flags, each defaulting to an environment
variable so the Azure job can be parameterised without code changes.
No credentials or workspace identifiers are hard-coded anywhere.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
# CIFAR-10 channel statistics (computed from the training set).
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=os.getenv("DATA_DIR", "data"),
                   help="Where CIFAR-10 is downloaded/cached (default: $DATA_DIR or ./data)")
    p.add_argument("--output-dir", default=os.getenv("OUTPUT_DIR", "outputs"),
                   help="Where the trained weights are saved (default: $OUTPUT_DIR or ./outputs)")
    p.add_argument("--epochs", type=int, default=int(os.getenv("EPOCHS", "40")))
    p.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", "128")))
    p.add_argument("--learning-rate", type=float,
                   default=float(os.getenv("LEARNING_RATE", "0.001")))
    p.add_argument("--seed", type=int, default=int(os.getenv("SEED", "42")))
    return p.parse_args()


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CifarCNN(nn.Module):
    """Compact VGG-style CNN: 32x32 -> 16x16 -> 8x8 -> 4x4 -> 10 classes."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 64, dropout=0.10),
            ConvBlock(64, 128, dropout=0.20),
            ConvBlock(128, 256, dropout=0.30),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_loaders(data_dir: str, batch_size: int) -> tuple[DataLoader, DataLoader]:
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_set = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2),
        DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2),
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return loss_sum / total, correct / total


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | epochs={args.epochs} batch={args.batch_size} "
          f"lr={args.learning_rate}")

    # Optional MLflow logging (active inside Azure ML; harmless locally).
    mlflow = None
    try:
        import mlflow as _mlflow

        _mlflow.start_run()
        _mlflow.log_params(vars(args))
        mlflow = _mlflow
    except Exception as exc:  # noqa: BLE001 - logging must never block training
        print(f"MLflow logging unavailable ({exc}); continuing with stdout only.")

    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size)
    model = CifarCNN().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad()
            loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            loss.backward()
            optimiser.step()
        scheduler.step()

        test_loss, test_acc = evaluate(model, test_loader, device)
        best_acc = max(best_acc, test_acc)
        print(f"epoch {epoch:>3}/{args.epochs}  test_loss={test_loss:.4f}  "
              f"test_acc={test_acc:.4f}  best={best_acc:.4f}  ({time.time() - t0:.0f}s)")
        if mlflow is not None:
            mlflow.log_metrics(
                {"test_loss": test_loss, "test_accuracy": test_acc}, step=epoch
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = output_dir / "cifar10_cnn.pt"
    torch.save(
        {"state_dict": model.state_dict(), "class_names": CLASS_NAMES,
         "best_test_accuracy": best_acc},
        weights,
    )
    print(f"Saved {weights} (best test accuracy {best_acc:.4f})")
    if mlflow is not None:
        mlflow.log_metric("best_test_accuracy", best_acc)
        mlflow.log_artifact(str(weights))
        mlflow.end_run()


if __name__ == "__main__":
    main()
