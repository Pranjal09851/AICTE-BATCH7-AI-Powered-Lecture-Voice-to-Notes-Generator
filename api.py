from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import shutil
import os

from asr import transcribe_audio
from utils import clean_text
from summarizer import generate_summary, chunk_text, combine_chunk_summaries
from quiz_generator import generate_flashcards, generate_mcqs
from semantic_search import answer_query

app = FastAPI(title="Lecture Voice-to-Notes Generator API")

@app.post("/process")
async def process_audio(file: UploadFile = File(...)):
    temp_path = "temp_audio"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    transcript = transcribe_audio(temp_path)
    cleaned = clean_text(transcript)
    chunks = chunk_text(cleaned, max_tokens=1500)
    summary = combine_chunk_summaries(chunks, generate_summary)

    return JSONResponse({
        "transcript": transcript,
        "cleaned": cleaned,
        "summary": summary,
        "flashcards": generate_flashcards(cleaned),
        "mcqs": generate_mcqs(cleaned),
    })


@app.post("/ask")
async def ask_question(q: str, transcript: str):
    """Answer a user query against the lecture transcript using semantic retrieval."""
    # split the transcript into chunks for embedding
    chunks = chunk_text(transcript, max_tokens=1500)
    answer = answer_query(q, chunks)
    return JSONResponse({"question": q, "answer": answer})
