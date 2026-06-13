"""
Task-03: Predict digit from a single image
Prodigy Infotech Internship
"""

import argparse
import torch
from PIL import Image
from torchvision import transforms
from train import DigitCNN


def predict(model_path, image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    image = Image.open(image_path)
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]
        pred = probs.argmax().item()
        confidence = probs[pred].item() * 100

    print(f"\n🔢 Predicted Digit : {pred}")
    print(f"   Confidence      : {confidence:.1f}%\n")
    print("   Top-3 predictions:")
    top3 = probs.topk(3)
    for prob, idx in zip(top3.values, top3.indices):
        print(f"     Digit {idx.item()}: {prob.item()*100:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict digit from an image")
    parser.add_argument("--model", type=str, default="mnist_cnn.pth", help="Path to saved model")
    parser.add_argument("--image", type=str, required=True,            help="Path to input image")
    args = parser.parse_args()
    predict(args.model, args.image)
