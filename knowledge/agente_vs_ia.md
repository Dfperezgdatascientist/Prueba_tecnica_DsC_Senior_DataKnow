# IA convencional y agente de IA

## Sistema de IA convencional
Un modelo que predice, clasifica o genera a partir de datos. Recibe una entrada y devuelve una salida en un solo
paso. No decide qué hacer después, no usa herramientas por sí mismo y no conserva estado. En este proyecto, la
regresión que estima el precio de un equipo es IA convencional.

## Agente de IA
Sistema que percibe su entorno, decide, ejecuta acciones y observa sus efectos para cumplir un objetivo.
Autonomía: elige la secuencia de pasos. Herramientas: consulta modelos, simula escenarios, evalúa cotizaciones y
busca documentos o noticias. Memoria: conserva el diálogo y datos como el equipo consultado. Capacidad de acción:
ejecuta funciones y corrige su plan ante errores.

## Qué hace agente a esta solución y sus límites
Con Claude, el modelo decide en un ciclo qué herramientas llamar, hasta un máximo de pasos, y puede buscar en la
web. Sin clave de API opera un enrutador por reglas: usa las mismas herramientas y memoria, pero no razona ni es
autónomo. El agente solo lee y calcula; no compra ni modifica sistemas, y las decisiones siguen siendo humanas.

## Comparación
IA convencional: una predicción, sin estado, sin herramientas, la acción la toma una persona. Agente: varios pasos,
memoria, herramientas, decide el camino y actúa dentro de permisos definidos. El agente suele usar modelos
convencionales como herramientas.
