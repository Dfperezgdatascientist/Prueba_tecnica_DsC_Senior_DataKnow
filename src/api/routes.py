"""API REST (FastAPI) y página de chat."""
from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agent.agent import CostAgent
from src.agent.memory import Memory

app = FastAPI(title="Agente de costos de equipos", version="1.0.0")


class Question(BaseModel):
    pregunta: str = Field(min_length=2, max_length=1000)
    sesion: str = Field(default="demo", pattern=r"^[A-Za-z0-9_-]{1,40}$")


@lru_cache(maxsize=1)
def base_agent() -> CostAgent:
    return CostAgent()


@lru_cache(maxsize=200)
def session_memory(session: str) -> Memory:
    return Memory()


def require_key(x_api_key: str = Header(default="")) -> None:
    """Si se define ``API_KEY`` en el entorno, las peticiones deben enviarla en ``X-API-Key``."""
    expected = os.getenv("API_KEY")
    if expected and not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(401, "API key inválida")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (Path(__file__).parent / "chat.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"estado": "ok"}


@app.post("/ask", dependencies=[Depends(require_key)])
def ask(body: Question) -> dict:
    base = base_agent()
    agent = CostAgent(llm=base.llm, memory=session_memory(body.sesion), results=base.results,
                      retriever=base.toolbox.retriever)
    return agent.ask(body.pregunta)


@app.get("/forecast/{equipo}", dependencies=[Depends(require_key)])
def forecast(equipo: str, meses: int = Query(default=6, ge=1, le=12)) -> dict:
    output = base_agent().toolbox.run("consultar_proyeccion", {"equipo": equipo, "meses": meses})
    if "error" in output:
        raise HTTPException(404, output["error"])
    return output
