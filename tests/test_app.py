"""Pruebas unitarias y de integración."""
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.agent.agent import CostAgent
from src.agent.memory import Memory
from src.analysis import forecasting as fc
from src.analysis.relationships import fit_relative_ls, select_variables
from src.api.routes import app, base_agent
from src.chunking.chunker import chunk_markdown
from src.ingestion.loader import check_consistency, load_history, load_material
from src.llm.llm_client import AnthropicClient, OfflineClient
from src.utils.helpers import load_results


@pytest.fixture(scope="module")
def agent():
    return CostAgent(llm=OfflineClient())


def test_loaders_parse_every_format():
    series = {name: load_material(name)[0] for name in "XYZ"}
    for s in series.values():
        assert s.index.is_monotonic_increasing and s.index.is_unique and (s > 0).all()
        assert (s.index.dayofweek < 5).all()
    assert all(v == {"sin_fuente": 0, "diferencias": 0} for v in check_consistency(load_history(), series).values())


def test_loader_rejects_bad_columns(tmp_path):
    (tmp_path / "X.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        load_material("X", tmp_path)


def test_relative_ls_recovers_known_weights():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.uniform(50, 500, (2000, 2)), columns=["a", "b"])
    y = (0.3 * x.a + 0.7 * x.b) * (1 + rng.uniform(-0.03, 0.03, 2000))
    np.testing.assert_allclose(fit_relative_ls(x, y).params, [0.3, 0.7], atol=0.01)


def test_parsimony_prefers_smaller_model():
    table = pd.DataFrame({"variables": ["a+b", "a"], "n": [2, 1], "cv_mape": [1.000, 1.005]})
    assert select_variables(table, 0.01) == ["a"]


def test_backtest_does_not_use_future():
    dates = pd.bdate_range("2012-01-01", "2018-12-31")
    base = pd.DataFrame({c: 100 + np.random.default_rng(i).normal(0, 1, len(dates)).cumsum()
                         for i, c in enumerate("ab")}, index=dates)
    changed = base.copy()
    changed.loc["2018-07-01":] *= 3
    first, second = (fc.backtest(d, 2, "2018-04-01") for d in (base, changed))
    mask = first.origen < "2018-06-01"
    np.testing.assert_allclose(first.pred[mask], second.pred[second.origen < "2018-06-01"])


def test_projection_is_ordered_and_widens():
    for table in load_results()["pronostico"]["equipos"].values():
        rows = list(table.values())
        assert len(rows) == 12
        assert all(r["li95"] <= r["li80"] <= r["central"] <= r["ls80"] <= r["ls95"] for r in rows)
        assert rows[-1]["ls95"] - rows[-1]["li95"] > rows[0]["ls95"] - rows[0]["li95"]


def test_chunker_keeps_titles_and_limits_size():
    chunks = chunk_markdown("d.md", "# T\n" + "palabra " * 500, size=300, overlap=50)
    assert len(chunks) > 1 and all(c.title == "T" and len(c.text) <= 300 for c in chunks)
    with pytest.raises(ValueError):
        chunk_markdown("d.md", "x", size=10, overlap=10)


def test_retrieval_finds_relevant_document(agent):
    hits = agent.toolbox.retriever.retrieve("diferencia entre agente de IA y sistema convencional")
    assert hits[0]["fuente"] == "agente_vs_ia.md"


@pytest.mark.parametrize("question, tool", [
    ("Proyección del equipo 2 a 3 meses", "consultar_proyeccion"),
    ("¿Qué materias primas explican el equipo 1?", "consultar_modelo"),
    ("¿Qué pasa con el equipo 1 si sube Y 10%?", "simular_escenario"),
    ("Me cotizan 480 el equipo 1", "evaluar_proveedor"),
    ("Presupuesto de 5 unidades al mes del equipo 2 por 4 meses", "presupuestar"),
    ("¿Qué dicen las noticias del Brent?", "buscar_conocimiento"),
])
def test_agent_routes_to_tool(agent, question, tool):
    out = agent.ask(question)
    assert out["pasos"][0] == {**out["pasos"][0], "herramienta": tool, "ok": True}


def test_agent_remembers_equipment(tmp_path):
    memory = Memory(tmp_path / "m.json")
    a = CostAgent(llm=OfflineClient(), memory=memory)
    a.ask("Proyección del equipo 2")
    assert a.ask("¿Y el precio a 3 meses?")["pasos"][0]["argumentos"]["equipo"] == "Equipo2"
    assert Memory(tmp_path / "m.json").facts["equipo"] == "Equipo2"


def test_supplier_verdict(agent):
    run = lambda price: agent.toolbox.run("evaluar_proveedor", {  # noqa: E731
        "equipo": "Equipo1", "precio_cotizado": price, "precios_insumos": {"X": 100, "Y": 500}})
    fair = run(1)["precio_justo"]
    assert run(fair)["veredicto"].startswith("dentro")
    assert run(fair * 1.1)["veredicto"].startswith("por encima")


def test_tools_return_errors_instead_of_raising(agent):
    assert "error" in agent.toolbox.run("borrar", {})
    assert "error" in agent.toolbox.run("consultar_proyeccion", {"equipo": "Equipo9"})


def test_claude_loop_executes_tools_then_answers():
    replies = iter([
        NS(stop_reason="tool_use", content=[NS(type="tool_use", id="1", name="consultar_modelo",
                                              input={"equipo": "Equipo1"})]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="listo", citations=None)]),
    ])
    fake = NS(messages=NS(create=lambda **_: next(replies)))
    out = CostAgent(llm=AnthropicClient(client=fake)).ask("modelo")
    assert out["respuesta"] == "listo" and out["pasos"][0]["ok"]


def test_agent_falls_back_when_provider_fails():
    def boom(**_):
        raise ConnectionError("sin red")

    out = CostAgent(llm=AnthropicClient(client=NS(messages=NS(create=boom)))).ask("proyección equipo 1")
    assert out["motor"].startswith("offline") and out["pasos"]


def test_api(monkeypatch):
    monkeypatch.setattr("src.agent.agent.build_client", OfflineClient)
    base_agent.cache_clear()
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert len(client.get("/forecast/Equipo1?meses=2").json()["proyeccion"]) == 2
    assert client.get("/forecast/Nada").status_code == 404
    assert client.post("/ask", json={"pregunta": "proyección equipo 1"}).status_code == 200
    monkeypatch.setenv("API_KEY", "secreto")
    assert client.post("/ask", json={"pregunta": "hola"}).status_code == 401
