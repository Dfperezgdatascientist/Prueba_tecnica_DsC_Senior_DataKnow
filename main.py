"""Punto de entrada: pipeline | ask | chat | serve | docs | all."""
from __future__ import annotations

import argparse

from src.utils.helpers import load_config, path_for


def main() -> None:
    load_config()
    parser = argparse.ArgumentParser(description="Costos de equipos: análisis, proyección y agente")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pipeline", help="Ejecuta análisis y proyección")
    ask = sub.add_parser("ask", help="Una pregunta al agente")
    ask.add_argument("pregunta")
    sub.add_parser("chat", help="Conversación en consola")
    serve = sub.add_parser("serve", help="API + chat web")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("docs", help="Genera informe, presentación y diagrama")
    sub.add_parser("all", help="pipeline + docs")
    args = parser.parse_args()

    if args.cmd in ("pipeline", "all"):
        from src.analysis.pipeline import run_pipeline

        run_pipeline()
        print(f"Resultados en {path_for('outputs')}")
    if args.cmd in ("docs", "all"):
        from src.reporting.build import build_all

        print("\n".join(str(p) for p in build_all()))
    if args.cmd in ("ask", "chat"):
        from src.agent.agent import CostAgent
        from src.agent.memory import Memory

        agent = CostAgent(memory=Memory(path_for("memory")))
        if args.cmd == "ask":
            print(agent.ask(args.pregunta)["respuesta"])
            return
        print(f"Motor: {agent.llm.name}. Escribe 'salir' para terminar.")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in ("salir", "exit"):
                break
            if question:
                print(agent.ask(question)["respuesta"])
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("src.api.routes:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
