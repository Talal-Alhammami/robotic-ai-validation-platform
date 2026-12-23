import torch
from torch import nn


def evaluate_classifier(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    confusion = torch.zeros(3, 3, dtype=torch.int64)
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, labels).item() * labels.size(0)
            predictions = logits.argmax(1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            for target, predicted in zip(labels.cpu(), predictions.cpu()):
                confusion[target, predicted] += 1
    return {"samples": total, "loss": total_loss / max(total, 1),
            "accuracy": correct / max(total, 1), "confusion_matrix": confusion.tolist()}
