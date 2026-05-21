import streamlit as st
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalMaxPool2D
from sklearn.neighbors import NearestNeighbors
import numpy as np
import pickle
from numpy.linalg import norm
from PIL import Image
import os

# Load saved data
feature_list = np.load("model/embeddings.npy", allow_pickle=True)
with open("model/filenames.pkl", "rb") as f:
    filenames = pickle.load(f)

# Load ResNet50 model
model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
model = Model(inputs=model.input, outputs=GlobalMaxPool2D()(model.output))

def save_uploaded_file(uploaded_file):
    upload_dir = "uploads"
    if not os.path.exists(upload_dir):
        os.makedirs(upload_dir)
    file_path = os.path.join(upload_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path

def extract_features(img_path, model):
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    expanded_img = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img)
    result = model.predict(preprocessed_img).flatten()
    normalized = result / norm(result)
    return normalized

def recommend(features, feature_list):
    neighbors = NearestNeighbors(n_neighbors=5, algorithm='brute', metric='euclidean')
    neighbors.fit(feature_list)
    distances, indices = neighbors.kneighbors([features])
    return indices

st.title("Fashion Product Recommender")

uploaded_file = st.file_uploader("Upload a fashion item image", type=["jpg", "jpeg", "png"])
if uploaded_file:
    img_path = save_uploaded_file(uploaded_file)
    image_features = extract_features(img_path, model)
    indices = recommend(image_features, feature_list)

    st.image(uploaded_file, caption="Your Uploaded Image")
    st.subheader("Similar Products:")

    for file_index in indices[0]:
        st.image(filenames[file_index])