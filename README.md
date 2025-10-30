# 🎨 Visual Story Generator

Transform your **images into narrated stories** using the power of **Transformers**, **Deep Learning**, and **Generative AI**.  
This project combines **Computer Vision**, **Natural Language Processing**, and **Speech Synthesis** to create immersive storytelling experiences.

---

## 🚀 Features

✅ **Image Captioning (Vision + Transformers)**  
- Uses **BLIP (Salesforce/blip-image-captioning-base)** to understand and describe uploaded images.

✅ **Story Generation (NLP + GenAI)**  
- Generates creative short stories using **GPT-2** based on the image caption and mood.

✅ **Story Summarization**  
- Condenses long stories into crisp summaries using **BART (facebook/bart-large-cnn)**.

✅ **Emotion Detection**  
- Analyzes the emotional tone of generated stories via **TextBlob** sentiment analysis.

✅ **Voice Narration (Text-to-Speech)**  
- Converts the generated story into natural-sounding audio using **pyttsx3**.

✅ **Streamlit Interface**  
- Clean and interactive UI for uploading images, selecting mood, and listening to generated stories.

---

## 🧠 Tech Stack

| Domain | Technology |
|--------|-------------|
| Deep Learning | **PyTorch**, **Hugging Face Transformers** |
| Vision | **BLIP Model** for image captioning |
| NLP | **GPT-2** for story generation, **BART** for summarization |
| Emotion Detection | **TextBlob** sentiment polarity |
| Speech | **pyttsx3** (offline TTS engine) |
| UI | **Streamlit** |
| Language | **Python 3.9+** |

---

## ⚙️ Installation

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/visual-story-generator.git
cd visual-story-generator
