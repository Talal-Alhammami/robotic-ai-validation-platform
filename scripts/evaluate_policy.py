import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from robotic_ai.models import RobotActionCNN
from robotic_ai.training.data import RobotImageDataset
from robotic_ai.training.evaluate import evaluate_classifier


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained policy on held-out maps")
    parser.add_argument("--data", default="data/processed/test.npz")
    parser.add_argument("--checkpoint", default="models/checkpoints/cnn_spatial_v1/best.pt")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = RobotActionCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = evaluate_classifier(model, DataLoader(RobotImageDataset(args.data), batch_size=64), device)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
