from facenet_pytorch import MTCNN, InceptionResnetV1
import torch
import numpy as np
from PIL import Image
import os

# Load models once
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, margin=20, device=device)
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Global cache for registered embeddings to ensure speed during movement
known_embeddings = {}

def load_registered_faces(user_dir):
    """Pre-loads embeddings to avoid slow disk I/O during live streaming."""
    global known_embeddings
    if not os.path.exists(user_dir):
        return
    
    for user in os.listdir(user_dir):
        user_path = os.path.join(user_dir, user)
        if os.path.isdir(user_path):
            embeddings = []
            for file in os.listdir(user_path):
                img_path = os.path.join(user_path, file)
                img = Image.open(img_path).convert('RGB')
                face = mtcnn(img)
                if face is not None:
                    with torch.no_grad():
                        emb = model(face.unsqueeze(0).to(device)).squeeze().cpu().numpy()
                        embeddings.append(emb)
            if embeddings:
                known_embeddings[user] = embeddings

def preprocess(image):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype("uint8")).convert('RGB')
    
    face = mtcnn(image)
    if face is None:
        return None
    with torch.no_grad():
        embedding = model(face.unsqueeze(0).to(device)).squeeze().cpu().numpy()
    return embedding

def verify_identity(input_image, user_dir, threshold=0.6):
    input_embedding = preprocess(input_image)
    if input_embedding is None:
        return "❌ No face detected."

    # If cache is empty, try to load it
    if not known_embeddings:
        load_registered_faces(user_dir)

    best_match = "Unknown"
    best_score = 0

    for user, embeddings in known_embeddings.items():
        for emb in embeddings:
            # Cosine similarity
            score = np.dot(input_embedding, emb) / (np.linalg.norm(input_embedding) * np.linalg.norm(emb))
            if score > best_score:
                best_match, best_score = user, score

    if best_score >= threshold:
        return f"✅ Match: {best_match} (Similarity: {best_score:.2f})"
    else:
        return f"❌ Unknown (Best Similarity: {best_score:.2f})"