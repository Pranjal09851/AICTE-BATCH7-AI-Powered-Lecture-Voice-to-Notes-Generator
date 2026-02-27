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
   (`semantic_search.py`).

## Getting Started

1. **Install dependencies**
   ```sh
   pip install -r requirements.txt
   ```
   You also need to install `ffmpeg` on your system path.

2. **Verify ASR quality**
   - Put a few sample audio files (clean/noisy, English/Hindi) in the project
     folder.
   - Run the provided script:
     ```sh
     python -m tests.test_asr
     ```
   - Inspect the printed output; try different models (`small`, `medium`) and
     toggle `--no-fp16` if you're on CPU. Adjust parameters until you obtain a
     stable transcript.

2. **Run Streamlit app**
   ```sh
   streamlit run app.py
   ```

3. **Upload an audio file** and click the button to generate study materials.

This scaffold follows the phase breakdown described in the project outline.

## API Endpoints (if using FastAPI)

- `POST /process` – send an audio file as multipart/form-data, returns
  transcript, cleaned text, summary, flashcards and MCQs.
- `POST /ask` – provide JSON with `q` (question string) and
  `transcript`; responds with a context‑aware answer using semantic search.

These endpoints can be called from a React frontend or other client.

## Next Steps / Advanced Features

- Add semantic search using embeddings + FAISS (see `semantic_search.py`)
- Cache Whisper models and use GPU if available
- Build a FastAPI backend with React frontend for production
- Use OpenAI or other LLMs for final generation
- Improve chunking logic and combine summaries recursively

Enjoy building your AI-powered note generator!
