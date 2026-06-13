# Task-03: Handwritten Digit Recognizer

> Train a Convolutional Neural Network (CNN) to recognize handwritten digits using the MNIST dataset.

---

## 📌 Overview

This project builds a CNN model that classifies handwritten digits (0–9) from grayscale images. It uses the MNIST dataset — 70,000 labeled images — and achieves ~99% accuracy on the test set.

---

## 🗂️ Project Structure

```
handwritten-digit-recognizer/
├── train.py          # Train the CNN model
├── predict.py        # Predict digit from an image
├── evaluate.py       # Evaluate model accuracy + confusion matrix
├── requirements.txt  # Dependencies
└── README.md
```

---

## ⚙️ Setup

```bash
git clone https://github.com/aaron-241606/handwritten-digit-recognizer.git
cd handwritten-digit-recognizer
pip install -r requirements.txt
```

---

## 🚀 Usage

### Train the model
```bash
python train.py --epochs 10 --batch_size 64 --output ./mnist_cnn.pth
```

### Evaluate on test set
```bash
python evaluate.py --model ./mnist_cnn.pth
```

### Predict a single image
```bash
python predict.py --model ./mnist_cnn.pth --image path/to/digit.png
```

---

## 🧠 Model Architecture

| Layer         | Details                        |
|---------------|--------------------------------|
| Conv2D + ReLU | 32 filters, 3×3 kernel         |
| MaxPool2D     | 2×2                            |
| Conv2D + ReLU | 64 filters, 3×3 kernel         |
| MaxPool2D     | 2×2                            |
| Flatten       | —                              |
| Linear + ReLU | 128 units                      |
| Dropout       | 0.5                            |
| Linear        | 10 units (output classes)      |

---

## 📊 Results

| Metric        | Value   |
|---------------|---------|
| Test Accuracy | ~99.2%  |
| Parameters    | ~421K   |
| Dataset       | MNIST   |
| Epochs        | 10      |

---

## 📚 References

- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- [PyTorch CNN Tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)

---

## 🏢 Credits

**CODEC TECHNOLOGIES** – Task-03 Internship Project
