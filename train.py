"""
Task-03: Train a CNN on MNIST for handwritten digit recognition
Prodigy Infotech Internship
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def train(epochs, batch_size, lr, output_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    print("📥 Downloading MNIST dataset...")
    train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_data  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_data,  batch_size=batch_size, shuffle=False)

    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"\n🚀 Training for {epochs} epoch(s)...\n")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct = 0, 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()

            if (batch_idx + 1) % 100 == 0:
                print(f"  Epoch [{epoch}/{epochs}] Step [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f}")

        acc = correct / len(train_data) * 100
        avg_loss = total_loss / len(train_loader)
        print(f"\n✅ Epoch {epoch} — Avg Loss: {avg_loss:.4f} | Train Acc: {acc:.2f}%\n")

    torch.save(model.state_dict(), output_path)
    print(f"💾 Model saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN on MNIST")
    parser.add_argument("--epochs",     type=int,   default=10,            help="Number of epochs")
    parser.add_argument("--batch_size", type=int,   default=64,            help="Batch size")
    parser.add_argument("--lr",         type=float, default=0.001,         help="Learning rate")
    parser.add_argument("--output",     type=str,   default="mnist_cnn.pth", help="Output model path")
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.lr, args.output)
