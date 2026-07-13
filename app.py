import os
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load environment variables
load_dotenv()

API_TOKEN = os.getenv("HF_API_TOKEN")

# Initialize Hugging Face client
client = InferenceClient(
    provider="hf-inference",
    api_key=API_TOKEN
)

MODEL = "black-forest-labs/FLUX.1-schnell"

# Streamlit page configuration
st.set_page_config(
    page_title="AI Image Generator",
    page_icon="🎨",
    layout="centered"
)

st.title("🎨 AI Image Generator")
st.write("Generate beautiful AI images using FLUX.1-schnell")

# Prompt input
prompt = st.text_area(
    "Enter your prompt",
    placeholder="A futuristic city at sunset with flying cars"
)

# Generate button
if st.button("Generate Image"):

    if not prompt.strip():
        st.warning("Please enter a prompt.")
        st.stop()

    if not API_TOKEN:
        st.error("HF_API_TOKEN not found in your .env file.")
        st.stop()

    try:
        with st.spinner("Generating image... Please wait..."):

            # Generate image
            image = client.text_to_image(
                prompt,
                model=MODEL
            )

            # Display image
            st.image(
                image,
                caption="Generated Image",
                use_container_width=True
            )

            # Convert image to bytes
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            buffer.seek(0)

            # Download button
            st.download_button(
                label="📥 Download Image",
                data=buffer,
                file_name="generated_image.png",
                mime="image/png"
            )

    except Exception as e:
        st.error(f"Error: {e}")