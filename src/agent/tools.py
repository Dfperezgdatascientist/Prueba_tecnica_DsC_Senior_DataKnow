"""Herramientas que el agente puede ejecutar. Cada una devuelve datos serializables."""
from __future__ import annotations

from src.retrieval.retriever import Retriever

EQUIPMENTS = ("Equipo1", "Equipo2")
MATERIALS = ("X", "Y", "Z")


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": properties, "required": required}}


_EQ = {"type": "string", "enum": list(EQUIPMENTS)}
_MONTH = {"type": "string", "description": "Mes en formato AAAA-MM"}

TOOL_SCHEMAS = [
    _schema("consultar_modelo", "Variables, coeficientes, métricas y diagnóstico del modelo de un equipo.",
            {"equipo": _EQ}, ["equipo"]),
    _schema("consultar_proyeccion", "Proyección mensual con intervalos 80% y 95%.",
            {"equipo": _EQ, "meses": {"type": "integer", "minimum": 1, "maximum": 12}}, ["equipo"]),
    _schema("presupuestar", "Presupuesto esperado al comprar unidades mensuales durante N meses.",
            {"equipo": _EQ, "unidades_por_mes": {"type": "number", "minimum": 0},
             "meses": {"type": "integer", "minimum": 1, "maximum": 12}}, ["equipo", "unidades_por_mes"]),
    _schema("simular_escenario", "Precio del equipo ante variaciones porcentuales de los insumos "
            "respecto a un mes proyectado (sirve para combinar con pronósticos externos).",
            {"equipo": _EQ, "variacion_pct": {"type": "object", "properties": {
                m: {"type": "number"} for m in MATERIALS}}, "mes": _MONTH}, ["equipo", "variacion_pct"]),
    _schema("evaluar_proveedor", "Compara una cotización contra el precio justo según insumos de ese momento.",
            {"equipo": _EQ, "precio_cotizado": {"type": "number", "exclusiveMinimum": 0},
             "precios_insumos": {"type": "object", "description": "Precios X, Y, Z vigentes; si se omiten "
                                 "se usa la proyección del mes", "properties": {
                                     m: {"type": "number"} for m in MATERIALS}}, "mes": _MONTH},
            ["equipo", "precio_cotizado"]),
    _schema("calidad_datos", "Reporte de calidad de las fuentes.", {}, []),
    _schema("buscar_conocimiento", "Busca en la base documental (metodología, supuestos, mercado, conceptos).",
            {"consulta": {"type": "string"}}, ["consulta"]),
]


class Toolbox:
    def __init__(self, results: dict, retriever: Retriever) -> None:
        self.results, self.retriever = results, retriever

    def run(self, name: str, arguments: dict) -> dict:
        """Ejecuta una herramienta; los errores se devuelven para que el agente pueda corregirse."""
        allowed = {t["name"] for t in TOOL_SCHEMAS}
        if name not in allowed:
            return {"error": f"Herramienta desconocida: {name}"}
        try:
            return getattr(self, name)(**arguments)
        except (TypeError, ValueError, KeyError) as exc:
            return {"error": str(exc)}

    def _model(self, equipo: str) -> dict:
        if equipo not in EQUIPMENTS:
            raise ValueError(f"Equipo no válido: {equipo}")
        return self.results["modelos"][equipo]

    def _month(self, mes: str | None) -> str:
        months = list(self.results["pronostico"]["insumos"]["X"])
        if mes is None:
            return months[0]
        if mes not in months:
            raise ValueError(f"Mes fuera del horizonte ({months[0]} a {months[-1]}): {mes}")
        return mes

    def _fair_price(self, equipo: str, prices: dict) -> float:
        return sum(prices[m] * b for m, b in self._model(equipo)["coeficientes"].items())

    def consultar_modelo(self, equipo: str) -> dict:
        keys = ("variables", "descartadas", "coeficientes", "ic95", "metricas", "residuo_relativo",
                "cointegracion_p", "benchmarks_cv_mape")
        return {"equipo": equipo, **{k: self._model(equipo)[k] for k in keys}}

    def consultar_proyeccion(self, equipo: str, meses: int = 6) -> dict:
        self._model(equipo)
        if not 1 <= meses <= 12:
            raise ValueError("meses debe estar entre 1 y 12")
        table = self.results["pronostico"]["equipos"][equipo]
        validation = self.results["pronostico"]["validacion_equipos"][equipo][str(meses)]
        return {"equipo": equipo, "datos_hasta": self.results["datos"]["historico"]["hasta"],
                "proyeccion": {m: {k: round(v, 2) for k, v in row.items()}
                               for m, row in list(table.items())[:meses]},
                "validacion_en_el_ultimo_horizonte": {k: round(v, 3) for k, v in validation.items()}}

    def presupuestar(self, equipo: str, unidades_por_mes: float, meses: int = 6) -> dict:
        if unidades_por_mes < 0:
            raise ValueError("unidades_por_mes no puede ser negativo")
        rows = self.consultar_proyeccion(equipo, meses)["proyeccion"].values()
        total = {k: round(sum(r[k] for r in rows) * unidades_por_mes, 2) for k in ("li80", "central", "ls80")}
        return {"equipo": equipo, "meses": meses, "unidades_por_mes": unidades_por_mes, "total": total,
                "nota": "Los límites suman los límites mensuales (supone dependencia total entre meses); "
                        "es una banda conservadora, no un intervalo exacto del total."}

    def simular_escenario(self, equipo: str, variacion_pct: dict, mes: str | None = None) -> dict:
        unknown = set(variacion_pct) - set(MATERIALS)
        if unknown:
            raise ValueError(f"Insumos no válidos: {unknown}")
        mes = self._month(mes)
        base = {m: self.results["pronostico"]["insumos"][m][mes]["central"] for m in MATERIALS}
        shocked = {m: v * (1 + variacion_pct.get(m, 0) / 100) for m, v in base.items()}
        before, after = self._fair_price(equipo, base), self._fair_price(equipo, shocked)
        return {"equipo": equipo, "mes": mes, "variacion_insumos_pct": variacion_pct,
                "precio_base": round(before, 2), "precio_escenario": round(after, 2),
                "impacto_pct": round((after / before - 1) * 100, 2)}

    def evaluar_proveedor(self, equipo: str, precio_cotizado: float,
                          precios_insumos: dict | None = None, mes: str | None = None) -> dict:
        if precio_cotizado <= 0:
            raise ValueError("precio_cotizado debe ser positivo")
        model = self._model(equipo)
        if precios_insumos:
            missing = set(model["variables"]) - set(precios_insumos)
            if missing:
                raise ValueError(f"Faltan precios de {sorted(missing)}")
            prices, basis = precios_insumos, "precios suministrados"
        else:
            mes = self._month(mes)
            prices = {m: self.results["pronostico"]["insumos"][m][mes]["central"] for m in MATERIALS}
            basis = f"proyección {mes} (referencia incierta)"
        fair = self._fair_price(equipo, prices)
        gap = precio_cotizado / fair - 1
        low, high = model["residuo_relativo"]["min"], model["residuo_relativo"]["max"]
        verdict = "por encima del rango histórico" if gap > high else (
            "por debajo del rango histórico" if gap < low else "dentro del rango histórico")
        return {"equipo": equipo, "base": basis, "precio_justo": round(fair, 2), "cotizacion": precio_cotizado,
                "desviacion_pct": round(gap * 100, 2),
                "rango_normal_pct": [round(low * 100, 2), round(high * 100, 2)], "veredicto": verdict}

    def calidad_datos(self) -> dict:
        return self.results["datos"]

    def buscar_conocimiento(self, consulta: str) -> dict:
        return {"fragmentos": self.retriever.retrieve(consulta)}
