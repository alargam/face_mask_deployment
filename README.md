# Face Mask Detection Project 🤖😷

This project implements a **Face Mask Detection system** using a **Convolutional Neural Network (CNN)** trained on the Kaggle Face Mask Dataset.  
It can detect whether a person is wearing a mask or not in images. The project is designed to be easily deployed and retrained.

---

## 📂 Project Structure
```text
face_mask_deployment/
├─ model/ # Folder to save trained model
├─ src/ # Source code
│ ├─ train_model.py # Training script
│ └─ inference.py # Prediction / inference script
├─ images/ # Example images for testing
├─ data/ # Dataset folder
│ └─ data/with_mask
│ └─ data/without_mask
├─ requirements.txt # Python dependencies
├─ README.md
└─ .gitignore
```

---

## 🛠 Setup & Installation

1. **Create virtual environment (Linux / Ubuntu):**

```bash
sudo apt update
sudo apt install python3-venv python3-pip -y
python3 -m venv venv
source venv/bin/activate
```

2. **Install required Python libraries:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3. **Download dataset from Kaggle:**
```bash
kaggle datasets download -d omkargurav/face-mask-dataset -p data
unzip data/face-mask-dataset.zip -d data/
```

4. **Dataset structure after extraction:**
```bash
data/data/with_mask
data/data/without_mask
```

## 🏗 Training the Model
Run the training script:
```bash
python3 src/train_model.py
```

This will:

Load and preprocess images (128x128 resizing)

Assign labels: with_mask = 1, without_mask = 0

Split data into Train/Test sets (80/20)

Train a CNN with 5 epochs

Save the trained model to model/face_mask_model.h5

Training Example Output

```text
Epoch 1/5 - train_acc: 0.7274 - val_acc: 0.8926
Epoch 2/5 - train_acc: 0.8661 - val_acc: 0.9091
Epoch 3/5 - train_acc: 0.8943 - val_acc: 0.9025
Epoch 4/5 - train_acc: 0.9020 - val_acc: 0.9174
Epoch 5/5 - train_acc: 0.9254 - val_acc: 0.9240
Test Accuracy = 0.9245
```

## 🔍 Inference / Prediction

Run the prediction script:
```bash
python3 src/inference.py
```

You will be prompted to enter the path of an image:

Path of the image to be predicted: images/test_image.jpg