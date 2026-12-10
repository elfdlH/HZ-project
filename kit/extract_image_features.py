import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path

# Configuration
DATA_DIR = Path("data")
IMAGES_DIR = DATA_DIR / "images"
OUTPUT_CSV = DATA_DIR / "image_embeddings.csv"

# 1. Charger le modèle pré-entraîné (ResNet18 est léger et rapide)
# On supprime la dernière couche pour avoir les "features" (512 dimensions)
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model = torch.nn.Sequential(*(list(model.children())[:-1])) # Enlève la couche de classification
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 2. Définir les transformations d'image (standard pour ResNet)
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. Charger les données pour savoir quelles images appartiennent à quelle annonce
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
df_all = pd.concat([train[["id", "image_files"]], test[["id", "image_files"]]], ignore_index=True)

# 4. Extraire les features
embeddings = []
ad_ids = []

for _, row in tqdm(df_all.iterrows(), total=len(df_all), desc="Processing ads"):
    ad_id = row["id"]
    files = row["image_files"]
    
    if pd.isna(files) or not files:
        # Si pas d'image, on met un vecteur de zéros
        embeddings.append(np.zeros(512))
    else:
        file_list = [f for f in files.split(";") if f]
        img_embeds = []
        for f in file_list:
            img_path = IMAGES_DIR / f
            if img_path.exists():
                try:
                    img = Image.open(img_path).convert("RGB")
                    img_tensor = preprocess(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        emb = model(img_tensor).cpu().numpy().flatten()
                    img_embeds.append(emb)
                except Exception:
                    pass # Ignore les images corrompues
                    
        if img_embeds:
            # Moyenne des embeddings de toutes les images de l'annonce
            avg_emb = np.mean(img_embeds, axis=0)
            embeddings.append(avg_emb)
        else:
            embeddings.append(np.zeros(512))
            
    ad_ids.append(ad_id)

# 5. Sauvegarder dans un DataFrame
cols = [f"img_{i}" for i in range(512)]
df_emb = pd.DataFrame(embeddings, columns=cols)
df_emb.insert(0, "id", ad_ids)
df_emb.to_csv(OUTPUT_CSV, index=False)
print(f"Saved to {OUTPUT_CSV}")