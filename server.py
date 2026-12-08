"""HTTP wrapper around the research agent, so the iMessage bridge can call it.

Run with:  uvicorn server:app --port 8000
"""
from fastapi import FastAPI
from pydantic import BaseModel

from flow import run_agent

app = FastAPI(title="flow.py research agent")

class Query(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"ok": True}

# A plain `def` endpoint: FastAPI runs it in a worker thread, so one slow
# research run (several web fetches plus Gemini calls) does not block others.
@app.post("/research")
def research(q: Query):
    return {"answer": run_agent(q.question)}
