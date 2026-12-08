<img src="./imagenes/dataknow.png" width="350" height="150" />

<div style="text-align: justify">


**Candidato:** Daniel Felipe Pérez Grajales . danielperezdsc.ml.ai@gmail.com<br>

---

# Costos de equipos en construcción: análisis, proyección y agente RAG

Prueba técnica de ciencia de datos desarrollada en Python. El proyecto analiza la relación entre tres insumos (X, Y, Z) y dos equipos, estima sus costos, proyecta los insumos con incertidumbre y expone resultados mediante un agente con herramientas y recuperación documental (RAG).

## Principales hallazgos

El histórico conjunto contiene **3.530 días hábiles**, desde el 4 de enero de 2010 hasta el 31 de agosto de 2023. Los precios de los insumos incluidos en el histórico coinciden con sus archivos fuente.

| Equipo | Relación estimada | Insumos | MAPE en validación temporal |
|---|---|---|---:|
| Equipo 1 | ≈ 0,201·X + 0,800·Y | X e Y; Z no mejora el modelo | 1,51 % |
| Equipo 2 | ≈ 0,337·X + 0,335·Y + 0,332·Z | X, Y y Z | 1,50 % |

El ajuste histórico es alto (R² de 0,9947 para el Equipo 1 y 0,9915 para el Equipo 2), con errores relativos cercanos a ±3 %. Esto describe la estimación cuando se conocen los precios de los insumos; **no equivale a la precisión de una proyección futura**.

La mayor fuente de incertidumbre es el pronóstico de los insumos. En la validación del costo de los equipos, el error medio es aproximadamente **10,4 % y 8,2 % a 3 meses** (Equipos 1 y 2) y **23,2 % y 19,6 % a 12 meses**. La cobertura de los intervalos también queda por debajo de su nivel nominal en varios horizontes, sobre todo para el Equipo 2 a largo plazo. Se recomienda usar 1–3 meses para decisiones de compra y los horizontes mayores solo como rangos de planeación.

Los datos de los equipos terminan en agosto de 2023. Los resultados sirven para demostrar la metodología, no como cotización vigente: actualiza las series y vuelve a ejecutar el pipeline antes de tomar decisiones actuales.

El informe detallado está disponible en [DOCX](docs/informe_final_prueba_Dataknow.docx) y [PDF](docs/informe_final_prueba_Dataknow.docx.pdf); la presentación, en [PPTX](docs/Presentacion_Gestion-de-costos-operativos-en-construccion.pptx) y [PDF](docs/Presentacion_Gestion-de-costos-operativos-en-construccion.pdf).

## Instalación con uv

Se recomienda **Python 3.12** y [uv](https://docs.astral.sh/uv/). En Windows, desde PowerShell y la raíz del repositorio:

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
```

En macOS/Linux, cambia la ruta del intérprete:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-dev.txt
```

Las dependencias de ejecución están en `requirements.txt`; `requirements-dev.txt` las incluye junto con pytest, httpx y Ruff. Como las dependencias se declaran en los archivos `requirements*.txt` y no como dependencias del proyecto en `pyproject.toml`, instálalas con `uv pip` (no hace falta ejecutar `uv init` ni `uv sync`).

Para usar Claude o proteger la API, copia `.env.example` a `.env` y configura `ANTHROPIC_API_KEY` y/o `API_KEY`. Sin clave de Anthropic, el agente utiliza el modo local por reglas.

Para regenerar el diagrama de arquitectura también se requiere [Graphviz](https://graphviz.org/) y que el ejecutable `dot` esté disponible en el `PATH`. Si Graphviz no está instalado, la generación de documentos solo puede reutilizar un diagrama PNG ya existente.

## Ejecución

Los siguientes comandos usan el entorno virtual creado por uv:

```powershell
# Análisis, validación y proyección; guarda los resultados en outputs/
uv run --no-sync python main.py pipeline

# Genera informe, presentación y diagrama en docs/
uv run --no-sync python main.py docs

# Pipeline seguido de generación de documentos
uv run --no-sync python main.py all

# Agente en consola o una pregunta puntual
uv run --no-sync python main.py chat
uv run --no-sync python main.py ask "¿Qué materias primas explican el equipo 1?"

# API y chat web en http://127.0.0.1:8000 (documentación en /docs)
uv run --no-sync python main.py serve

# Pruebas y lint
uv run --no-sync pytest -q
uv run --no-sync ruff check .
```

La generación de documentos desde el código produce `docs/informe.docx` y `docs/presentacion.pptx`; las versiones finales incluidas en el repositorio tienen los nombres indicados en la sección anterior. Si aún no existen resultados y figuras generados, ejecuta primero `pipeline` o usa `all`.

Preguntas de ejemplo:

- `Proyección del equipo 1 y 2 a 3 meses`
- `¿Qué materias primas explican los dos equipos?`
- `¿Qué pasa con el equipo 2 si baja X 29%?`
- `Me cotizan 480 el equipo 1 en 2023-10`
- `Presupuesto de 5 unidades del equipo 2 por 12 meses`

## Arquitectura del agente

```mermaid
flowchart LR
  U[Usuario] --> A[CostAgent]
  A <--> M[(Memoria)]
  A <--> L[Claude o enrutador local]
  L --> T[Herramientas]
  T --> R[(outputs/results.json)]
  T --> G[Retriever] --> V[(Índice vectorial)]
  K[knowledge/*.md] --> C[Chunker] --> E[Embeddings léxicos] --> V
```

## Estructura del repositorio

```text
Prueba_tecnica_DsC_Senior_DataKnow/
├── README.md
├── main.py                    # CLI: pipeline, docs, ask, chat, serve y all
├── config.yaml                # Rutas, modelado, pronóstico, RAG y LLM
├── pyproject.toml             # Configuración de pytest y Ruff
├── requirements.txt
├── requirements-dev.txt
├── uv.lock
├── .env.example
├── Dockerfile
├── data/
│   ├── raw/                   # X.csv, Y.csv, Z.csv e historico_equipos.csv
│   ├── processed/             # Resultados procesados disponibles
│   └── knowledge/             # Caso de negocio y hallazgos
├── knowledge/                 # Notas Markdown consultadas por el RAG
├── src/
│   ├── analysis/              # Relaciones, pronósticos y pipeline analítico
│   ├── analytics/             # Modelos y pipeline analítico adicionales
│   ├── agent/                 # Agente, memoria y herramientas
│   ├── ingestion/             # Carga y validación de datos
│   ├── chunking/ embeddings/ retrieval/ vectordb/
│   ├── llm/ prompts/ api/     # Integración LLM, prompts y API web
│   ├── reporting/             # Informe, presentación y diagrama
│   └── utils/
├── tests/                     # Pruebas unitarias y de integración
├── Notebooks/                 # Notebook exploratorio y resultados
├── outputs/                   # results.json, proyecciones, backtest e índice
├── reports/                   # Tablas y figuras del análisis
├── docs/                      # Informe, presentación y arquitectura
└── logs/                      # Registro de ejecución
```

Las rutas de datos y artefactos se configuran en `config.yaml`. El pipeline guarda su resultado principal en `outputs/results.json`; el agente lee ese archivo, el índice vectorial en `outputs/vector_index.npz` y los documentos Markdown de `knowledge/`.

## Limitaciones y supuestos

- X, Y y Z son etiquetas de insumos; no se confirma su identidad comercial. Asociarlas con materias primas específicas es solo una hipótesis.
- Los datos no declaran moneda ni unidad, y no incluyen cantidades, fletes ni órdenes de compra.
- La proyección de los equipos depende tanto de la relación estimada como del pronóstico de cada insumo.
- Sin clave de API, el modo local enruta preguntas con reglas; no es un LLM. La integración con Anthropic se probó con un cliente simulado, no con una clave real.
- Los embeddings son léxicos (TF-IDF por hashing), adecuados para una colección documental pequeña.
- La memoria de la API vive en el proceso y `API_KEY` es una protección básica.
- La arquitectura AWS es una propuesta; no está desplegada.

</div>
