import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models
import torch.nn as nn
import os
import random

# Define classes
classes = ["tree","sky","lush_bush","dry_bush","dry_grass","ground_clutter","flower","rock","log"]

# Load trained model
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features,len(classes))
model.load_state_dict(torch.load("multilabel_model.pth"))
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

def predict_from_test():
    test_folder = "test"
    # Pick a random image from test folder
    img_file = random.choice([f for f in os.listdir(test_folder) if f.lower().endswith((".jpg",".png"))])
    img_path = os.path.join(test_folder, img_file)

    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        preds = (torch.sigmoid(outputs)>0.5).int().numpy()[0]

    present = [classes[i] for i,p in enumerate(preds) if p==1]
    print(f"Testing image: {img_file}")
    print("Classes detected:", present)

if __name__ == "__main__":
    predict_from_test()