from fastapi import FastAPI, UploadFile, File
import os
import shutil

from utils.audio import preprocess_audio, transcribe_audio
from utils.llm import summarize_text, answer_with_context
from utils.rag import AudioRAG

app = FastAPI()
rag = AudioRAG()

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def chunk_text(text, chunk_size=300):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))

    return chunks


@app.post("/upload-audio/")
async def upload_audio(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Preprocess
    processed_audio = preprocess_audio(file_path)

    # Transcription
    transcript = transcribe_audio(processed_audio)

    # Chunk + RAG index
    chunks = chunk_text(transcript)
    rag.build_index(chunks)

    # Summary
    summary = summarize_text(transcript)

    return {
        "transcript": transcript,
        "summary": summary,
        "chunks": len(chunks)
    }


@app.post("/ask/")
async def ask_question(query: str):
    context = rag.query(query)

    answer = answer_with_context(query, context)

    return {
        "answer": answer,
        "context_used": context
    }