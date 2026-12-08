"""Motores de decisión del agente: Claude (uso de herramientas) o reglas locales sin conexión."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from collections.abc import Callable

from src.utils.helpers import get_logger, load_config

log = get_logger("llm")
ToolRunner = Callable[[str, dict], dict]


class AnthropicClient:
    """Ciclo agéntico: el modelo decide qué herramienta usar, observa el resultado y repite."""

    name = "anthropic"

    def __init__(self, client=None) -> None:
        self.cfg = load_config()["llm"]
        if client is None:
            from anthropic import Anthropic

            client = Anthropic()
        self.client = client

    def run(self, system: str, history: list[dict], question: str, tools: list[dict], runner: ToolRunner) -> str:
        messages = []
        for turn in history:
            messages += [{"role": "user", "content": turn["pregunta"]},
                         {"role": "assistant", "content": turn["respuesta"]}]
        messages.append({"role": "user", "content": question})
        all_tools = list(tools)
        if self.cfg.get("web_search"):
            all_tools.append({"type": "web_search_20250305", "name": "web_search", "max_uses": 3})

        for _ in range(self.cfg["max_tool_rounds"]):
            reply = self.client.messages.create(model=self.cfg["model"], max_tokens=self.cfg["max_tokens"],
                                                system=system, messages=messages, tools=all_tools)
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason == "pause_turn":  # herramienta del servidor aún en curso
                continue
            if reply.stop_reason != "tool_use":
                return self._text(reply.content)
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    output = runner(block.name, dict(block.input))
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": json.dumps(output, ensure_ascii=False, default=float),
                                    "is_error": "error" in output})
            messages.append({"role": "user", "content": results})
        return "No logré completar la consulta dentro del límite de pasos. Intenta una pregunta más concreta."

    @staticmethod
    def _text(blocks) -> str:
        text, urls = [], []
        for block in blocks:
            if block.type == "text":
                text.append(block.text)
                urls += [c.url for c in (getattr(block, "citations", None) or []) if getattr(c, "url", None)]
        answer = "".join(text)
        if urls:
            answer += "\n\nFuentes web:\n" + "\n".join(f"- {u}" for u in dict.fromkeys(urls))
        return answer


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


def _number(text: str) -> float:
    return float(text.replace(",", "."))


class OfflineClient:
    """Enrutador determinista por intención. No es un LLM: permite demostrar y probar sin claves."""

    name = "offline"

    def run(self, system: str, history: list[dict], question: str, tools: list[dict], runner: ToolRunner,
            facts: dict | None = None) -> str:
        calls = self.plan(question, facts or {})
        return "\n\n".join(self.render(name, runner(name, args)) for name, args in calls)

    def plan(self, question: str, facts: dict) -> list[tuple[str, dict]]:
        q = _plain(question)
        found = [f"Equipo{n}" for n in re.findall(r"equipos?\s*([12])", q)]
        if re.search(r"equipos?\s*1\s*y\s*(el\s*)?2|ambos|los dos", q):
            found = ["Equipo1", "Equipo2"]
        equipments = list(dict.fromkeys(found)) or [facts.get("equipo", "Equipo1")]
        months = re.search(r"(\d+)\s*mes", q)
        n_months = min(max(int(months.group(1)), 1), 12) if months else 6
        month = re.search(r"20\d\d-(0[1-9]|1[0-2])", q)
        extra = {"mes": month.group(0)} if month else {}
        shocks = {}
        for verb, material, value in re.findall(
                r"(sub\w*|aument\w*|baj\w*|ca[ey]\w*)\s+(?:el\s+)?(?:insumo\s+)?([xyz])\s+(?:un\s+|en\s+)?"
                r"(\d+(?:[.,]\d+)?)\s*%", q):
            shocks[material.upper()] = _number(value) * (-1 if verb.startswith(("baj", "ca")) else 1)

        if shocks:
            return [("simular_escenario", {"equipo": e, "variacion_pct": shocks, **extra}) for e in equipments]
        quote = re.search(r"(?:cotiz\w*|ofrec\w*|oferta)\D*?(?<![\d-])(\d{2,6}(?:[.,]\d+)?)(?![\d-])",
                          re.sub(r"equipos?\s*[12]|20\d\d-\d\d", "", q))
        if quote:
            prices = {m.upper(): _number(v) for m, v in re.findall(r"\b([xyz])\s*=\s*(\d+(?:[.,]\d+)?)", q)}
            args = {"equipo": equipments[0], "precio_cotizado": _number(quote.group(1)), **extra}
            return [("evaluar_proveedor", {**args, **({"precios_insumos": prices} if prices else {})})]
        units = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:unidades|equipos al mes|und)", q)
        if units:
            return [("presupuestar", {"equipo": e, "unidades_por_mes": _number(units.group(1)),
                                      "meses": n_months}) for e in equipments]
        if re.search(r"mercado|noticia|brent|aluminio|acero|petroleo|externo|contexto|agente|arquitectura|"
                     r"supuesto|mejora|horizonte|por que", q):
            return [("buscar_conocimiento", {"consulta": question})]
        if re.search(r"proyecc|pronost|costara|costo|precio|presupuest|esperad", q):
            return [("consultar_proyeccion", {"equipo": e, "meses": n_months}) for e in equipments]
        if re.search(r"materia|variable|insumo|coefic|modelo|explica|depende|relacion|metric|error", q):
            return [("consultar_modelo", {"equipo": e}) for e in equipments]
        if re.search(r"calidad|dato", q):
            return [("calidad_datos", {})]
        return [("buscar_conocimiento", {"consulta": question})]

    def render(self, name: str, out: dict) -> str:
        if "error" in out:
            return f"No pude ejecutar la consulta: {out['error']}"
        if name == "consultar_modelo":
            terms = " + ".join(f"{b:.3f}·{m}" for m, b in out["coeficientes"].items())
            m = out["metricas"]
            return (f"{out['equipo']} ≈ {terms}\nDescartadas: {', '.join(out['descartadas']) or 'ninguna'}. "
                    f"R²={m['r2']:.4f}, MAPE={m['mape']:.2f}%.")
        if name == "consultar_proyeccion":
            lines = [f"Proyección {out['equipo']} (datos hasta {out['datos_hasta']}):"]
            lines += [f"  {month}: {r['central']:.1f}  [80%: {r['li80']:.1f} – {r['ls80']:.1f}]  "
                      f"[95%: {r['li95']:.1f} – {r['ls95']:.1f}]" for month, r in out["proyeccion"].items()]
            return "\n".join(lines)
        if name == "presupuestar":
            t = out["total"]
            return (f"Presupuesto {out['equipo']}, {out['unidades_por_mes']:g} und/mes × {out['meses']} meses: "
                    f"{t['central']:,.0f} (banda conservadora 80%: {t['li80']:,.0f} – {t['ls80']:,.0f}).")
        if name == "simular_escenario":
            return (f"{out['equipo']} en {out['mes']} con {out['variacion_insumos_pct']} (%): "
                    f"{out['precio_base']} → {out['precio_escenario']} ({out['impacto_pct']:+.2f}%).")
        if name == "evaluar_proveedor":
            return (f"Cotización {out['cotizacion']:g} para {out['equipo']}: precio justo {out['precio_justo']} "
                    f"({out['base']}); desviación {out['desviacion_pct']:+.2f}%, {out['veredicto']} "
                    f"{out['rango_normal_pct']}%.")
        if name == "calidad_datos":
            return "Calidad de datos:\n" + json.dumps(out["calidad"], indent=1, ensure_ascii=False)
        parts = [f"[{f['fuente']} · {f['titulo']}]\n{f['texto']}" for f in out["fragmentos"][:3]]
        return "Fragmentos más relevantes de la base documental:\n\n" + "\n\n".join(parts)


def build_client(provider: str | None = None):
    provider = provider or load_config()["llm"]["provider"]
    if provider == "auto":
        provider = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "offline"
    if provider == "anthropic":
        return AnthropicClient()
    if provider == "offline":
        return OfflineClient()
    raise ValueError(f"Proveedor no soportado: {provider}")
