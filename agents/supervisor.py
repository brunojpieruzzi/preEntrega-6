"""Supervisor (router + validador) y nodo de síntesis final."""

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from state import State

MAX_PASOS = 6  # decisiones del Supervisor por consulta
MAX_INTENTOS = 2  # ejecuciones por especialista: la original + un refinamiento


class DecisionSupervisor(BaseModel):
    """Decisión de ruteo del Supervisor."""

    razon: str = Field(description="Evaluación contra la rúbrica y motivo de la decisión, en 1-3 oraciones.")
    siguiente: Literal["investigador", "analista", "FINALIZAR"] = Field(
        description="Quién debe intervenir ahora, o FINALIZAR si la tarea está completa."
    )
    instruccion: str = Field(
        default="",
        description="Instrucción autocontenida para el especialista elegido. Vacía si se finaliza.",
    )


PROMPT = """Sos el SUPERVISOR de un equipo de dos especialistas:
- investigador: busca datos en fuentes externas. No calcula.
- analista: hace cálculos e interpreta los datos que trajo el investigador. No busca.

Dada la tarea y lo aportado hasta ahora, ¿quién debe intervenir ahora o es momento de finalizar?

Rúbrica de validación. Solo podés elegir FINALIZAR si se cumplen TODOS los puntos:
1. COBERTURA: están todos los datos que la tarea pide (o figuran como NO ENCONTRADO tras buscarlos).
2. TRAZABILIDAD: cada dato tiene fuente.
3. CÓMPUTO: cada número derivado fue calculado por el analista con sus herramientas.
4. COHERENCIA: el análisis usa los mismos valores que reportó el investigador.

Si un punto falla, mandá la tarea al especialista responsable indicando exactamente qué
refinar. Criterio de suficiencia: no pidas mejoras de estilo ni datos que la tarea no exige.
El especialista NO ve esta conversación: la instrucción debe ser autocontenida.
"""


def _resumen(state: State) -> str:
    contribuciones = state.get("contribuciones", [])
    texto = f"Tarea del usuario:\n{state['tarea']}\n\nAportes hasta ahora:\n"
    if not contribuciones:
        return texto + "(ninguno)"
    for c in contribuciones:
        texto += (
            f"\n--- {c['agente']} (intento {c['intento']}/{MAX_INTENTOS}) | "
            f"tools: {', '.join(c['herramientas']) or 'ninguna'}\n{c['contenido']}\n"
        )
    return texto


def _aplicar_guardas(state: State, d: DecisionSupervisor, paso: int) -> DecisionSupervisor:
    """Invariantes del flujo que no se delegan al LLM."""
    intentos = {"investigador": 0, "analista": 0}
    for c in state.get("contribuciones", []):
        intentos[c["agente"]] += 1

    def forzar(siguiente, razon, instruccion=""):
        return DecisionSupervisor(siguiente=siguiente, razon=f"[guarda] {razon}", instruccion=instruccion)

    if paso > MAX_PASOS:
        return forzar("FINALIZAR", f"Se alcanzó el máximo de {MAX_PASOS} pasos.")
    if intentos["investigador"] == 0 and d.siguiente != "investigador":
        return forzar("investigador", "No se puede analizar ni cerrar sin investigar antes.", state["tarea"])
    if intentos["analista"] == 0 and d.siguiente == "FINALIZAR":
        return forzar("analista", "No se puede cerrar sin pasar por el analista.", state["tarea"])
    if d.siguiente != "FINALIZAR" and intentos[d.siguiente] >= MAX_INTENTOS:
        if intentos["analista"] == 0:
            return forzar("analista", "El investigador agotó sus intentos; se analiza con lo disponible.", state["tarea"])
        return forzar("FINALIZAR", f"'{d.siguiente}' agotó sus {MAX_INTENTOS} intentos.")
    return d


def crear_nodo_supervisor(llm):
    # json_schema: el tool calling forzado (default en Anthropic) no es compatible con thinking.
    router = llm.with_structured_output(DecisionSupervisor, method="json_schema")

    async def supervisor(state: State) -> dict:
        actualizacion = {}
        if state.get("pasos", 0) == 0:
            # Primer paso: la consulta es el último mensaje humano.
            tarea = next(m.text for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
            state = {**state, "tarea": str(tarea)}
            actualizacion["tarea"] = state["tarea"]

        paso = state.get("pasos", 0) + 1
        if paso > MAX_PASOS:  # no gastamos una llamada al LLM si ya sabemos que hay que parar
            propuesta = DecisionSupervisor(siguiente="FINALIZAR", razon="")
        else:
            propuesta = await router.ainvoke([SystemMessage(PROMPT), HumanMessage(_resumen(state))])
        d = _aplicar_guardas(state, propuesta, paso)

        destino = "sintesis" if d.siguiente == "FINALIZAR" else d.siguiente
        return {
            **actualizacion,
            "pasos": paso,
            "next_agent": destino,
            "instruccion": d.instruccion or state["tarea"],
            "task_completed": destino == "sintesis",
            "decisiones": [{"paso": paso, "destino": destino, "instruccion": d.instruccion, "razon": d.razon}],
        }

    return supervisor


def enrutar(state: State) -> Literal["investigador", "analista", "sintesis"]:
    return state["next_agent"]


PROMPT_SINTESIS = """Redactá la respuesta final para el usuario integrando los aportes de los especialistas.
- Usá la última versión de cada especialista; ante un conflicto, los datos con fuente del
  investigador mandan sobre los valores y las herramientas del analista mandan sobre los cálculos.
- Citá las fuentes. Si quedó algo sin encontrar o sin resolver, decilo.
- No agregues datos ni cálculos nuevos. Sé conciso."""


def crear_nodo_sintesis(llm):
    async def sintesis(state: State) -> dict:
        ultimas = {c["agente"]: c["contenido"] for c in state.get("contribuciones", [])}
        entrada = f"Tarea:\n{state['tarea']}\n\n"
        entrada += "\n\n".join(f"## {agente}\n{texto}" for agente, texto in ultimas.items())
        entrada += f"\n\nMotivo de cierre del Supervisor: {state['decisiones'][-1]['razon']}"
        respuesta = await llm.ainvoke([SystemMessage(PROMPT_SINTESIS), HumanMessage(entrada)])
        return {"messages": [AIMessage(str(respuesta.text), name="sintesis")]}

    return sintesis
