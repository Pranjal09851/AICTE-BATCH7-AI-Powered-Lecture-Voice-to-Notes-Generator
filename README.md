# Lecture Voice-to-Notes Generator

This project converts lecture audio into study materials using ASR and LLMs.

## Features

1. Speech-to-text with OpenAI Whisper (see `asr.py`) – test with clean/noisy,
   English/Hindi audio. Try different models (`tiny`, `base`, `small`,
   `medium`, `large`), set `language` and `fp16=False` on CPU.
2. Transcript cleaning (remove fillers, normalize spacing) in `utils.py`.
3. Summary, flashcards, and MCQ generation using OpenAI ChatCompletion;
   wrappers live in `summarizer.py` and `quiz_generator.py`.
4. Simple Streamlit interface (`app.py`) and optional FastAPI backend
   (`api.py`).
5. Text chunking and recursive summarization to handle long lectures.
6. (Optional) semantic search with embeddings, FAISS and RAG helper
   (`semantic_search.py`)
