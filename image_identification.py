import streamlit as st
import cv2
import torch
import numpy as np
from mtcnn import MTCNN
from torchvision import transforms
from PIL import Image
from facenet_pytorch import InceptionResnetV1
from scipy.spatial.distance import cosine

# Load MTCNN for face detection
detector = MTCNN()

# Load FaceNet model for feature extraction
model = InceptionResnetV1(pretrained='vggface2').eval()

# Detect face and extract it
def detect_face(image):
    faces = detector.detect_faces(image)
    if faces:
        x, y, w, h = faces[0]['box']
        face = image[y:y+h, x:x+w]
        return face
    return None

# Preprocess face for model input
def preprocess_face(face):
    face = cv2.resize(face, (160, 160))
    face = Image.fromarray(face)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    return transform(face).unsqueeze(0)

# Extract embeddings from face
def extract_embedding(face):
    with torch.no_grad():
        embedding = model(face)
    return torch.nn.functional.normalize(embedding).numpy().flatten()  # L2 normalization

# Calculate similarity
def calculate_similarity(embedding1, embedding2, threshold=0.75):
    similarity = 1 - cosine(embedding1, embedding2)
    return similarity, similarity > threshold

# Streamlit UI
def main():
    st.title("🔍 Face Similarity Detector")
    st.write("Upload two images to check if they belong to the same person.")

    # Upload images
    uploaded_file1 = st.file_uploader("Upload First Image", type=["jpg", "png", "jpeg"])
    uploaded_file2 = st.file_uploader("Upload Second Image", type=["jpg", "png", "jpeg"])

    if uploaded_file1 and uploaded_file2:
        image1 = np.array(Image.open(uploaded_file1))
        image2 = np.array(Image.open(uploaded_file2))

        st.image([image1, image2], caption=["Image 1", "Image 2"], width=300)

        # Button to compare faces
        if st.button("Compare Faces"):
            face1 = detect_face(image1)
            face2 = detect_face(image2)

            if face1 is not None and face2 is not None:
                face1_tensor = preprocess_face(face1)
                face2_tensor = preprocess_face(face2)

                embedding1 = extract_embedding(face1_tensor)
                embedding2 = extract_embedding(face2_tensor)

                similarity, is_same = calculate_similarity(embedding1, embedding2)

                st.write(f"**Similarity Score:** {similarity:.2f}")
                st.write("✅ Same Person" if is_same else "❌ Different Persons")
            else:
                st.write("⚠️ Could not detect faces in one or both images.")

if __name__ == "__main__":
    main()
