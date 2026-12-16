"""Grafo principal: topología jerárquica con Supervisor."""

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agents.analyst_agent import crear_nodo_analista
from agents.research_agent import crear_nodo_investigador
from agents.supervisor import crear_nodo_sintesis, crear_nodo_supervisor, enrutar
from llm import get_llm
from state import State


def construir_grafo(llm: BaseChatModel | None = None):
    llm = llm or get_llm()

    grafo = StateGraph(State)
    grafo.add_node("supervisor", crear_nodo_supervisor(llm))
    grafo.add_node("investigador", crear_nodo_investigador(llm))
    grafo.add_node("analista", crear_nodo_analista(llm))
    grafo.add_node("sintesis", crear_nodo_sintesis(llm))

    grafo.add_edge(START, "supervisor")
    # Los destinos se infieren del `Literal` que retorna `enrutar`.
    grafo.add_conditional_edges("supervisor", enrutar)
    grafo.add_edge("investigador", "supervisor")
    grafo.add_edge("analista", "supervisor")
    grafo.add_edge("sintesis", END)

    return grafo.compile()
