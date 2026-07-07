from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import os

# Define your classes
classes = ["tree","sky","lush_bush","dry_bush","dry_grass","ground_clutter","flower","rock","log"]

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def label_images(input_folder, output_file="labels.csv"):
    with open(output_file, "w") as f:
        f.write("image," + ",".join(classes) + "\n")
        for img_file in os.listdir(input_folder):
            if img_file.lower().endswith((".jpg",".png")):
                image = Image.open(os.path.join(input_folder,img_file)).convert("RGB")
                inputs = processor(text=classes, images=image, return_tensors="pt", padding=True).to(device)
                outputs = model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=-1).detach().cpu().numpy()[0]
                labels = [1 if p>0.2 else 0 for p in probs]  # threshold
                f.write(img_file + "," + ",".join(map(str,labels)) + "\n")

if __name__ == "__main__":
    label_images("train")