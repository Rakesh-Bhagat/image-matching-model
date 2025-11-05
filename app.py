from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from PIL import Image
from io import BytesIO
import requests
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import CLIPProcessor, CLIPModel

app = FastAPI(title="CLIP Image Matching API")

# -------------------
# 🔹 Load CLIP Model
# -------------------
print("🔄 Loading CLIP model (openai/clip-vit-base-patch32)...")
model_name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)
model.eval()
print("✅ CLIP model loaded successfully")

# -------------------
# 🔹 Data Models
# -------------------
class ImageItem(BaseModel):
    id: str
    image_url: str | None = None
    title: str | None = None
    description: str | None = None
    email: str | None = None
    location: str | None = None
    createdAt: str | None = None

class ImageMatchRequest(BaseModel):
    new_item: ImageItem
    existing_items: List[ImageItem]

# -------------------
# 🔹 Helper Function
# -------------------
def get_image_embedding(image_url: str):
    try:
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")
    except Exception as e:
        print(f"❌ Error fetching image: {image_url} -> {e}")
        return None

    with torch.no_grad():
        inputs = processor(images=image, return_tensors="pt", padding=True)
        image_features = model.get_image_features(**inputs)
        embedding = image_features.squeeze().float().numpy()

    return embedding

# -------------------
# 🔹 API Endpoint
# -------------------
@app.post("/image-match")
async def image_match(request: ImageMatchRequest):
    new_item = request.new_item
    existing_items = request.existing_items

    # Get embedding for new item
    new_embedding = get_image_embedding(new_item.image_url)
    if new_embedding is None:
        return {"match_found": False, "error": "Could not load new item image"}

    existing_embeddings = []
    valid_items = []

    # Get embeddings for existing items
    for item in existing_items:
        emb = get_image_embedding(item.image_url)
        if emb is not None:
            existing_embeddings.append(emb)
            valid_items.append(item)

    if not existing_embeddings:
        return {"match_found": False, "error": "No valid existing images"}

    # Compute cosine similarity
    sims = cosine_similarity([new_embedding], existing_embeddings)[0]

    # Get best match
    best_idx = sims.argmax()
    best_score = float(sims[best_idx])
    threshold = 0.8  # Tune based on real-world testing

    if best_score >= threshold:
        matched_item = valid_items[best_idx]
        return {
            "match_found": True,
            "matched_item": {
                "id": matched_item.id,
                "title": matched_item.title,
                "description": matched_item.description,
                "imageUrl": matched_item.image_url,
                "email": matched_item.email,
                "location": matched_item.location,
                "createdAt": matched_item.createdAt,
                "similarity_score": best_score,
    },
        }

    return {"match_found": False}

import uvicorn

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
