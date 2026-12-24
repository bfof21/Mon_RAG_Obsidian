from fastapi import FastAPI
from pydantic import BaseModel

from retriever import rechercher
from generator import filtrer_passages
app = FastAPI()


class QuestionRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(payload: QuestionRequest):
    question = payload.question.strip()

    passages = rechercher(question)
    passages = filtrer_passages(passages)

    if not passages:
        return {
            "question_recue": question,
            "sources": [],
            "passages": [],
        }

    sources = list(dict.fromkeys(p["fichier"] for p in passages))

    return {
        "question_recue": question,
        "sources": sources,
        "passages": passages,
    }