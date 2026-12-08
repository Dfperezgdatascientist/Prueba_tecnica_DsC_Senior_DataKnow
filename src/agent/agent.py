"""Agente: percibe la pregunta y su memoria, decide, actúa con herramientas y recuerda."""
from __future__ import annotations

from datetime import date

from src.agent.memory import Memory
from src.agent.tools import TOOL_SCHEMAS, Toolbox
from src.llm.llm_client import OfflineClient, build_client
from src.prompts.prompt_templates import SYSTEM_PROMPT
from src.retrieval.retriever import Retriever
from src.utils.helpers import get_logger, load_results

log = get_logger("agent")


class CostAgent:
    def __init__(self, llm=None, memory: Memory | None = None, results: dict | None = None,
                 retriever: Retriever | None = None) -> None:
        self.results = results or load_results()
        self.toolbox = Toolbox(self.results, retriever or Retriever())
        self.llm = llm or build_client()
        self.memory = memory or Memory()

    def ask(self, question: str) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("La pregunta está vacía")
        trace: list[dict] = []

        def runner(name: str, args: dict) -> dict:
            output = self.toolbox.run(name, args)
            trace.append({"herramienta": name, "argumentos": args, "ok": "error" not in output})
            if "equipo" in args and "error" not in output:
                self.memory.remember("equipo", args["equipo"])
            log.info("herramienta=%s ok=%s", name, "error" not in output)
            return output

        system = SYSTEM_PROMPT.format(data_end=self.results["datos"]["historico"]["hasta"], today=date.today())
        args = (system, self.memory.turns, question, TOOL_SCHEMAS, runner)
        engine = self.llm.name
        try:
            if isinstance(self.llm, OfflineClient):
                answer = self.llm.run(*args, facts=self.memory.facts)
            else:
                answer = self.llm.run(*args)
        except Exception as exc:  # red, clave o cuota: se degrada al modo local
            log.exception("Fallo del proveedor LLM")
            trace.clear()
            answer = OfflineClient().run(*args, facts=self.memory.facts)
            engine = f"offline (falló {self.llm.name}: {type(exc).__name__})"
        self.memory.add(question, answer)
        return {"respuesta": answer, "motor": engine, "pasos": trace}
