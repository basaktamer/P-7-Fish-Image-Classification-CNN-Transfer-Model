import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# --- CONFIG ---
st.set_page_config(page_title="Fish AI: Custom CNN", page_icon="🐟")
labels = ['Black Sea Sprat', 'Gilt-Head Bream', 'Hourse Mackerel', 'Red Mullet', 
          'Red Sea Bream', 'Sea Bass', 'Shrimp', 'Striped Red Mullet', 'Trout']

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('fish_cnnmodel.keras')

model = load_model()

st.title("🐟 Fish Classifier (Custom CNN)")
st.info("Architecture: 5-Layer Custom CNN | Accuracy: 98.56%")

file = st.file_uploader("Upload Fish Image", type=["jpg", "png", "jpeg"])

if file:
    img = Image.open(file).convert("RGB").resize((224, 224))
    st.image(img, use_container_width=True)
    
    # Preprocessing
    x = np.array(img).astype('float32')
    x = np.expand_dims(x, axis=0)
    x = x / 255.0 # Standard scaling for custom models
    
    # Predict
    preds = model.predict(x)
    idx = np.argmax(preds)
    
    st.success(f"Prediction: **{labels[idx]}**")
    st.metric("Confidence", f"{preds[0][idx]*100:.2f}%")