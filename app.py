import streamlit as st
import os
from asr import transcribe_audio
from utils import clean_text
from summarizer import generate_summary, chunk_text, combine_chunk_summaries
from quiz_generator import generate_flashcards, generate_mcqs

# ============ PAGE CONFIG + CUSTOM STYLING ============
st.set_page_config(
    page_title="Lecture Voice-to-Notes AI",
    page_icon="🎙️",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
        .main {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            min-height: 100vh;
        }
        .title {
            text-align: center;
            font-size: 48px;
            font-weight: 700;
            background: linear-gradient(45deg, #4f46e5, #9333ea);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #555;
            margin-bottom: 30px;
        }
        .card {
            padding: 20px;
            border-radius: 15px;
            background-color: white;
            box-shadow: 0 4px 20px rgba(0,0,0,0.05);
            border-left: 5px solid #4f46e5;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 20px;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 12px 24px;
            border-radius: 10px;
            background: white;
            border: 1px solid #e5e7eb;
        }
    </style>
""", unsafe_allow_html=True)

# ============ HEADER SECTION ============
st.markdown('<p class="title">🎙️ Lecture Voice-to-Notes AI</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload lecture audio and instantly generate summaries, flashcards, and MCQs.</p>', unsafe_allow_html=True)
st.markdown("---")

# ============ SIDEBAR CONTROLS ============
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    whisper_model = st.selectbox("Whisper Model", ["base", "small", "medium"], help="Larger models are more accurate but slower")
    language = st.selectbox("Language", ["Auto Detect", "english", "hindi"], help="Force transcription language")
    num_flashcards = st.slider("Flashcards Count", 5, 20, 10)
    num_mcqs = st.slider("MCQs Count", 3, 10, 5)

# ============ FEATURE CARDS ============
st.markdown("### 🚀 What This Tool Does")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="card">📄 <b>Smart Summaries</b><br>Clear structured lecture notes with key concepts.</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">🧠 <b>Flashcards</b><br>Auto-generated Q&A study cards for revision.</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="card">📝 <b>MCQs</b><br>Practice questions with correct answers.</div>', unsafe_allow_html=True)

st.markdown("---")

# ============ FILE UPLOADER SECTION ============
col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader("📤 Upload Your Lecture Audio", type=["mp3", "wav", "m4a", "ogg"], help="Supported formats: MP3, WAV, M4A, OGG")

with col2:
    st.markdown("### 🎯 Quick Links")
    st.markdown("- [Whisper Docs](https://github.com/openai/whisper)")
    st.markdown("- [Supported Languages](https://github.com/openai/whisper/blob/main/whisper/tokenizer.py)")

# ============ PROCESSING LOGIC ============
if uploaded_file is not None:
    # Save temp file
    with open("temp_audio", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Determine language parameter
    lang_param = None if language == "Auto Detect" else language

    with st.spinner("🔄 Transcribing audio... This may take a moment."):
        try:
            transcript = transcribe_audio("temp_audio", model_name=whisper_model, language=lang_param, fp16=False)
            st.success("✅ Transcription complete!")
        except Exception as e:
            st.error(f"❌ Error during transcription: {str(e)}")
            st.stop()

    # Display transcript in expander
    with st.expander("📜 View Full Transcript", expanded=False):
        st.info(transcript)

    # Clean transcript
    cleaned = clean_text(transcript)

    st.markdown("---")
    st.subheader("📊 Processing Results")

    # Start processing
    if st.button("🚀 Generate Study Materials", key="generate_btn"):
        with st.spinner("⏳ Generating summaries, flashcards, and MCQs..."):
            try:
                # Summary generation with chunking
                chunks = chunk_text(cleaned, max_tokens=1500)
                summary = combine_chunk_summaries(chunks, generate_summary, recurse=True)
                
                # Quiz generation
                flashcards_text = generate_flashcards(cleaned, num_cards=num_flashcards)
                mcqs_text = generate_mcqs(cleaned, num_questions=num_mcqs)

                st.success("✅ Study materials generated successfully!")

                # Display in tabs
                tab1, tab2, tab3, tab4 = st.tabs(["📄 Summary", "🧠 Flashcards", "📝 MCQs", "✨ Quick Stats"])

                with tab1:
                    st.markdown("### 📄 Lecture Summary")
                    st.write(summary)
                    st.download_button(
                        label="📥 Download Summary",
                        data=summary,
                        file_name="lecture_summary.txt",
                        mime="text/plain"
                    )

                with tab2:
                    st.markdown("### 🧠 Study Flashcards")
                    st.write(flashcards_text)
                    st.download_button(
                        label="📥 Download Flashcards",
                        data=flashcards_text,
                        file_name="flashcards.txt",
                        mime="text/plain"
                    )

                with tab3:
                    st.markdown("### 📝 Multiple Choice Questions")
                    st.write(mcqs_text)
                    st.download_button(
                        label="📥 Download MCQs",
                        data=mcqs_text,
                        file_name="mcqs.txt",
                        mime="text/plain"
                    )

                with tab4:
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Words Transcribed", len(cleaned.split()))
                    with col2:
                        st.metric("Flashcards", num_flashcards)
                    with col3:
                        st.metric("MCQs", num_mcqs)
                    with col4:
                        st.metric("Chunks Processed", len(chunks))

            except Exception as e:
                st.error(f"❌ Error generating materials: {str(e)}")

# ============ FOOTER ============
st.markdown("---")
st.markdown(
    "<center style='padding: 20px; color: #666;'><b>Built with ❤️ using Whisper + OpenAI LLM | AI-Powered Study Assistant</b></center>",
    unsafe_allow_html=True
)
