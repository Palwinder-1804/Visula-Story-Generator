# app.py
"""
Visual Story Generator - Streamlit App
Combines Transformers-based image captioning, story generation, summarization, emotion detection, and voice narration.
"""

import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration, pipeline
from textblob import TextBlob
import pyttsx3
from PIL import Image
import torch
import tempfile
import os

# -------------------------------
# Load Models
# -------------------------------
@st.cache_resource
def load_models():
    caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    story_gen = pipeline("text-generation", model="gpt2")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    return caption_processor, caption_model, story_gen, summarizer

caption_processor, caption_model, story_gen, summarizer = load_models()

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 160)

# -------------------------------
# Helper Functions
# -------------------------------
def generate_caption(image):
    """Generate caption for uploaded image."""
    inputs = caption_processor(image, return_tensors="pt")
    out = caption_model.generate(**inputs, max_length=50)
    caption = caption_processor.decode(out[0], skip_special_tokens=True)
    return caption

def generate_story(prompt, mood):
    """Generate a story using GPT-2."""
    text = f"Write a {mood}-themed short story about {prompt}:"
    result = story_gen(text, max_length=250, temperature=0.8, num_return_sequences=1)
    return result[0]["generated_text"]

def summarize_text(text):
    """Summarize the story using BART."""
    result = summarizer(text, max_length=80, min_length=30, do_sample=False)
    return result[0]["summary_text"]

def detect_emotion(text):
    """Analyze basic sentiment using TextBlob."""
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.2:
        return "😊 Positive"
    elif polarity < -0.2:
        return "😔 Negative"
    else:
        return "😐 Neutral"

def speak_text(text):
    """Save narration as audio and play."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        temp_audio = fp.name
        engine.save_to_file(text, temp_audio)
        engine.runAndWait()
    return temp_audio

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Visual Story Generator", page_icon="🎨", layout="wide")

st.title("🎨 Visual Story Generator")
st.markdown("**Transform an image into a narrated story with deep learning and transformers!**")

# Upload section
uploaded_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

mood = st.selectbox("🎭 Choose the mood of your story", ["romantic", "funny", "dark", "adventurous", "mysterious", "inspirational"])

if uploaded_image:
    image = Image.open(uploaded_image).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("🧠 Generating image caption..."):
        caption = generate_caption(image)
        st.success(f"**Image Caption:** {caption}")

    with st.spinner("✍️ Creating story..."):
        story = generate_story(caption, mood)
        st.markdown("### 📖 Generated Story")
        st.write(story)

    with st.spinner("🎭 Detecting emotion..."):
        emotion = detect_emotion(story)
        st.info(f"**Emotion Detected:** {emotion}")

    with st.spinner("📝 Summarizing story..."):
        summary = summarize_text(story)
        st.markdown("### 🧾 Story Summary")
        st.write(summary)

    if st.button("🔊 Narrate Story"):
        with st.spinner("Generating voice..."):
            audio_path = speak_text(story)
            audio_file = open(audio_path, "rb")
            audio_bytes = audio_file.read()
            st.audio(audio_bytes, format="audio/mp3")
            audio_file.close()
            os.remove(audio_path)

st.markdown("---")
st.caption("Developed with ❤️ using Transformers, Streamlit, and Deep Learning")
