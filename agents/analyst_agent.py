"""Agente de Análisis/Cómputo.

Herramientas deterministas: el LLM decide qué calcular, Python hace la cuenta.
No tiene acceso a ninguna herramienta de búsqueda.
"""

from langchain_core.tools import tool

from agents.base import crear_react, ejecutar
from state import State


@tool
def variacion_porcentual(valor_inicial: float, valor_final: float) -> str:
    """Calcula la variación porcentual entre un valor inicial y uno final."""
    if valor_inicial == 0:
        return "ERROR: el valor inicial no puede ser 0."
    return f"{(valor_final - valor_inicial) / valor_inicial * 100:.2f}%"


@tool
def tasa_crecimiento_anual_compuesta(valor_inicial: float, valor_final: float, anios: int) -> str:
    """Calcula el CAGR (tasa de crecimiento anual compuesta). `anios` es la cantidad
    de períodos transcurridos: de 2022 a 2024 son 2."""
    if valor_inicial <= 0 or valor_final < 0 or anios <= 0:
        return "ERROR: se requiere valor_inicial > 0, valor_final >= 0 y anios > 0."
    return f"{((valor_final / valor_inicial) ** (1 / anios) - 1) * 100:.2f}%"


@tool
def participacion_porcentual(parte: float, total: float) -> str:
    """Calcula qué porcentaje representa `parte` sobre `total` (p. ej. cuota de mercado)."""
    if total == 0:
        return "ERROR: el total no puede ser 0."
    return f"{parte / total * 100:.2f}%"


TOOLS = [variacion_porcentual, tasa_crecimiento_anual_compuesta, participacion_porcentual]

PROMPT = """Sos el agente ANALISTA. Procesás los datos que te entrega el Investigador.

Reglas:
- Todo número derivado debe salir de una herramienta. No hagas cuentas de memoria.
- Usá únicamente los datos recibidos. Si falta uno necesario, escribí "FALTA DATO: <cuál>"
  y no lo supongas.
- Si detectás datos contradictorios o inconsistentes, señalalo explícitamente.
- Respondé con los resultados, el dato de entrada de cada cálculo y una interpretación breve.
"""


def crear_nodo_analista(llm):
    agente = crear_react(llm, TOOLS, PROMPT)

    async def analista(state: State) -> dict:
        contribuciones = state.get("contribuciones", [])
        previas = [c for c in contribuciones if c["agente"] == "analista"]
        datos = [c for c in contribuciones if c["agente"] == "investigador"]

        # Contexto mínimo: instrucción + última versión de los datos. Nada del historial global.
        entrada = f"Instrucción: {state['instruccion']}\n\nDatos del Investigador:\n"
        entrada += datos[-1]["contenido"] if datos else "(sin datos)"
        if previas:
            entrada += f"\n\nTu análisis anterior (debés corregirlo o completarlo):\n{previas[-1]['contenido']}"

        contenido, usadas = await ejecutar(agente, entrada)
        return {
            "contribuciones": [{
                "agente": "analista",
                "intento": len(previas) + 1,
                "instruccion": state["instruccion"],
                "contenido": contenido,
                "herramientas": usadas,
            }]
        }

    return analista
