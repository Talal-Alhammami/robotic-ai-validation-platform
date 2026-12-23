import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import WeightedRandomSampler

from robotic_ai.models import RobotActionCNN
from robotic_ai.training.data import RobotImageDataset


def evaluate(model, loader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    confusion = torch.zeros(3, 3, dtype=torch.int64)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, labels).item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            for target, predicted in zip(labels.cpu(), predictions.cpu()):
                confusion[target, predicted] += 1
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1),
            "confusion_matrix": confusion.tolist()}


def main():
    parser = argparse.ArgumentParser(description="Train CNN by supervised imitation learning")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--output", default="models/checkpoints/cnn_spatial_v1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("epochs and batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = RobotImageDataset(Path(args.data) / "train.npz", augment=True)
    val_ds = RobotImageDataset(Path(args.data) / "validation.npz", augment=False)
    #train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    #val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Count samples for each class
    class_counts = np.bincount(
        train_ds.labels,
        minlength=3
    )

    print("Original class distribution:", class_counts)

    # Ensure all classes exist
    if np.any(class_counts == 0):
        raise ValueError("All three classes must exist")

    # Calculate class weights
    class_weights = 1.0 / class_counts

    # Assign weight to each sample
    sample_weights = class_weights[train_ds.labels]

    # Create balanced sampler
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_weights,
            dtype=torch.double
        ),
        num_samples=len(train_ds),
        replacement=True
    )

    # Training DataLoader
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0
    )

    # Validation DataLoader
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    model = RobotActionCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        val_metrics = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": running_loss / max(total, 1),
                  "train_accuracy": correct / max(total, 1), "validation": val_metrics}
        history.append(record)
        print(json.dumps(record))
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save({"model_state_dict": model.state_dict(), "model_version": "1.0.0",
                        "seed": args.seed, "epoch": epoch, "validation": val_metrics,
                        "action_mapping": ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"],
                        "normalization": {"mean": [0.5]*3, "std": [0.5]*3}}, output / "best.pt")

    (output / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"device={device}; best_validation_accuracy={best_accuracy:.4f}")
    if device.type == "cuda":
        print(f"peak_cuda_memory_mb={torch.cuda.max_memory_allocated() / 1024**2:.2f}")


if __name__ == "__main__":
    main()
