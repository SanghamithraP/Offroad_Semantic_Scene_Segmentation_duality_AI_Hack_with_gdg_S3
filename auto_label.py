import torch
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn
from PIL import Image
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

# Define classes
classes = ["tree","sky","lush_bush","dry_bush","dry_grass","ground_clutter","flower","rock","log"]

# --- Load trained model ---
model = models.resnet50(pretrained=False)
model.fc = nn.Linear(model.fc.in_features,len(classes))
model.load_state_dict(torch.load("multilabel_model_resnet50.pth"))
model.eval()

# --- Image transform ---
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# --- Load labels ---
labels_df = pd.read_csv("labels.csv")
y_true, y_pred = [], []

# --- Prediction loop ---
for i in range(len(labels_df)):
    img = Image.open(os.path.join("train",labels_df.iloc[i,0])).convert("RGB")
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img)
        preds = (torch.sigmoid(outputs)>0.5).int().numpy()[0]
    y_true.append(labels_df.iloc[i,1:].values.astype("int"))
    y_pred.append(preds)

# --- Classification report ---
print(classification_report(y_true,y_pred,target_names=classes))

# --- IoU Score ---
def iou_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    intersection = (y_true & y_pred).sum(axis=1)
    union = (y_true | y_pred).sum(axis=1)
    return (intersection / np.clip(union, a_min=1, a_max=None)).mean()

print("Average IoU Score:", iou_score(y_true, y_pred))

# --- Loss Graph ---
try:
    loss_values = np.load("loss_values.npy")
    plt.plot(range(1, len(loss_values)+1), loss_values, marker='o')
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.show()
except:
    print("No loss_values.npy found. Run train.py with saving enabled.")

# --- Failure Case Analysis ---
print("\nFailure Cases:")
for i in range(len(y_true)):
    if not np.array_equal(y_true[i], y_pred[i]):
        print("Image:", labels_df.iloc[i,0])
        print("True:", [classes[j] for j,v in enumerate(y_true[i]) if v==1])
        print("Pred:", [classes[j] for j,v in enumerate(y_pred[i]) if v==1])
        print("---")