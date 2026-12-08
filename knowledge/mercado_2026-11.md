# Contexto externo de mercado (consultado el 2026-11-26)

Estas notas son conocimiento externo; no se usaron para entrenar el modelo. La equivalencia X≈Brent y
Z≈aluminio LME es una hipótesis (por niveles y fechas de picos) que el dueño de los datos debe confirmar.

## Petróleo Brent: pronóstico EIA de noviembre 2026
Según el STEO de la EIA del 10-nov-2026 recogido por Rigzone, el Brent promediaría 97,44 USD/barril en 2026 y
85,78 en 2027. Trayectoria trimestral: T4-2026 109,13; T1-2027 94,90; T2-2027 89,00; T3-2027 83,03;
T4-2027 76,94. Entre T4-2026 y T4-2027 la caída implícita es cercana al 29%. Petroleum News (15-nov-2026)
resume el T4-2026 como "cerca de 100" y reporta un promedio de octubre 2026 de unos 124 USD; las cifras
difieren entre fuentes y conviene verificarlas en el informe original de la EIA.
Fuentes: https://www.rigzone.com/news/eia_raises_2026_2027_oil_price_forecasts_yet_again-12-nov-2026-185067-article/
y https://www.petroleumnews.com/story/2026/11/15/finance/eia-forecasts-100-brent-in-fourth-quarter/50516.html

## Petróleo: riesgos
Los factores citados son la interrupción de suministro en Medio Oriente, ataques a buques en el Golfo Pérsico y
variación de inventarios. BMI (Fitch) estima 81 USD en 2027. Un conflicto renovado puede producir picos.

## Aluminio LME (noviembre 2026)
Discovery Alert (16-nov-2026) reporta el contrato a 3 meses cerca de 3.019-3.025 USD/t y una backwardation
contado-3M de 176,80 USD/t el 12-nov, la mayor desde 1990: el metal inmediato está escaso, mientras se
proyectan superávits futuros. Fuente: https://discoveryalert.com/analysis/aluminium-price-outlook-november-2026/

## Acero: demanda mundial (worldsteel, octubre 2026)
Demanda mundial estable en 2026 (unos 1.720 Mt) y +1,7% en 2027; China -2% en 2026 y -1% en 2027; India +7,9%
y +8%. Sirve de contexto para construcción; no se ha establecido que el insumo Y sea acero.
Fuente: https://www.engineeringnews.co.za/article/global-steel-demand-to-remain-flat-this-year-on-china-slowdown-2026-10-12

## Cómo combinar el contexto con el modelo
Usar simular_escenario con variaciones porcentuales (por ejemplo X -29% para reflejar la senda EIA) y no mezclar
niveles externos con las unidades internas mientras no se confirme la definición de cada serie. La senda externa
corresponde a 2026-2027 y la proyección base a 2023-2024: es un ejercicio de sensibilidad, no un pronóstico.
