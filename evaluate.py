"""
Task-03: Evaluate CNN on MNIST test set + confusion matrix
Prodigy Infotech Internship
"""

import argparse
import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from train import DigitCNN


def evaluate(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    test_data   = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy   = (all_preds == all_labels).mean() * 100

    print(f"\n📊 Test Accuracy: {accuracy:.2f}%")
    print(f"   Correct: {(all_preds == all_labels).sum()} / {len(all_labels)}\n")

    # Confusion matrix (text)
    matrix = np.zeros((10, 10), dtype=int)
    for t, p in zip(all_labels, all_preds):
        matrix[t][p] += 1

    print("Confusion Matrix (rows=actual, cols=predicted):")
    print("     " + "  ".join(str(i) for i in range(10)))
    print("   " + "-" * 33)
    for i, row in enumerate(matrix):
        print(f"{i}  | " + "  ".join(f"{v:3d}" for v in row))

    # Per-class accuracy
    print("\nPer-class Accuracy:")
    for i in range(10):
        class_acc = matrix[i][i] / matrix[i].sum() * 100
        print(f"  Digit {i}: {class_acc:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CNN on MNIST test set")
    parser.add_argument("--model", type=str, default="mnist_cnn.pth", help="Path to saved model")
    args = parser.parse_args()
    evaluate(args.model)
