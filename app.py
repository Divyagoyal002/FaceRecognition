import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models
import torch.nn.functional as F
import streamlit as st
from sklearn.decomposition import PCA
import numpy as np

# Load pre-trained ResNet50 model
@st.cache_resource
def load_model():
    model = models.resnet50(pretrained=True)
    model = torch.nn.Sequential(*list(model.children())[:-1])  # Remove final classification layer
    model.eval()  # Set to evaluation mode
    return model

model = load_model()

# Define image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Global list to store embeddings for PCA fitting
stored_embeddings = []

def get_embedding(image):
    """Extract, normalize, and apply PCA to feature embedding."""
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        embedding = model(image).squeeze().numpy()  # Convert to NumPy

    # Normalize feature vector
    embedding = F.normalize(torch.tensor(embedding), p=2, dim=0).numpy()

    # Fit PCA dynamically using real embeddings
    global stored_embeddings
    stored_embeddings.append(embedding)

    # Apply PCA if we have enough samples
    if len(stored_embeddings) >= 10:  # Fit PCA when we have 10+ embeddings
        pca = PCA(n_components=min(50, 2048))
        pca.fit(np.array(stored_embeddings))
        embedding = pca.transform(embedding.reshape(1, -1)).squeeze()
    else:
        embedding = embedding[:50]  # Use first 50 features if PCA is not yet fitted

    return torch.tensor(embedding)

def cosine_similarity(emb1, emb2):
    """Compute cosine similarity between two embeddings."""
    return F.cosine_similarity(emb1, emb2, dim=0).item()

def euclidean_distance(emb1, emb2):
    """Compute Euclidean distance between two embeddings."""
    return torch.norm(emb1 - emb2, p=2).item()

# Streamlit UI
st.title("🔍 Image Similarity Checker")
st.write("Upload two images to check their similarity using **ResNet50 feature extraction**.")

# File upload
col1, col2 = st.columns(2)
with col1:
    file1 = st.file_uploader("Upload First Image", type=["jpg", "png", "jpeg"])
with col2:
    file2 = st.file_uploader("Upload Second Image", type=["jpg", "png", "jpeg"])

# Process images when both are uploaded
if file1 and file2:
    image1 = Image.open(file1).convert("RGB")
    image2 = Image.open(file2).convert("RGB")

    col1.image(image1, caption="Image 1", use_column_width=True)
    col2.image(image2, caption="Image 2", use_column_width=True)

    # Get embeddings
    emb1 = get_embedding(image1)
    emb2 = get_embedding(image2)

    # Compute similarity scores
    cos_sim = cosine_similarity(emb1, emb2)
    euc_dist = euclidean_distance(emb1, emb2)

    # Display results
    st.subheader("📊 Similarity Scores")
    st.write(f"**Cosine Similarity:** {cos_sim:.4f} _(Closer to 1 → More Similar)_")
    st.write(f"**Euclidean Distance:** {euc_dist:.4f} _(Closer to 0 → More Similar)_")

    # Define thresholds
    cosine_threshold = 0.7
    euclidean_threshold = 2.5

    if cos_sim > cosine_threshold and euc_dist < euclidean_threshold:
        st.success("✅ The images are **Similar**!")
    else:
        st.error("❌ The images are **Different**!")
