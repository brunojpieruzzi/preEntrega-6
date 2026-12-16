"""Estado compartido del orquestador multi-agente."""

import operator
from typing import Annotated, Literal

from langgraph.graph import MessagesState
from typing_extensions import TypedDict

Especialista = Literal["investigador", "analista"]
Destino = Literal["investigador", "analista", "sintesis"]


class Contribucion(TypedDict):
    """Un aporte de un especialista. Se conserva quién, cuándo, por qué y con qué."""

    agente: Especialista
    intento: int  # 1 = primera versión, 2+ = refinamientos
    instruccion: str  # qué le pidió el Supervisor
    contenido: str  # qué respondió
    herramientas: list[str]  # qué tools usó, con sus argumentos


class Decision(TypedDict):
    """Registro de una decisión de ruteo del Supervisor (auditoría del flujo)."""

    paso: int
    destino: Destino
    instruccion: str
    razon: str


class State(MessagesState):
    # Consulta original del usuario: no cambia durante la ejecución.
    tarea: str
    # Salida del Supervisor, leída por la arista condicional.
    next_agent: Destino
    instruccion: str
    task_completed: bool
    # Contador de decisiones del Supervisor (condición de parada).
    pasos: int
    # Listas append-only: el reducer `operator.add` hace que ningún nodo
    # pise lo que escribió otro.
    contribuciones: Annotated[list[Contribucion], operator.add]
    decisiones: Annotated[list[Decision], operator.add]
