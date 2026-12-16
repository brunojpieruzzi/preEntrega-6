"""Utilidades comunes a los especialistas."""

import json
import warnings

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

# Techo de la sub-ejecución ReAct de cada especialista (LLM <-> tools).
LIMITE_REACT = 12


def crear_react(llm, tools, prompt: str):
    from langgraph.prebuilt import create_react_agent

    with warnings.catch_warnings():
        # LangGraph 1.x sugiere migrar a langchain.agents.create_agent;
        # la consigna pide create_react_agent, que sigue soportado en 1.x.
        warnings.simplefilter("ignore", DeprecationWarning)
        return create_react_agent(llm, tools, prompt=prompt)


async def ejecutar(agente, entrada: str) -> tuple[str, list[str]]:
    """Corre un agente ReAct con contexto aislado.

    Devuelve solo la respuesta final y las tools usadas: el historial interno
    (razonamiento, resultados crudos de tools) no sale hacia el estado global.
    """
    try:
        resultado = await agente.ainvoke(
            {"messages": [HumanMessage(entrada)]},
            {"recursion_limit": LIMITE_REACT},
        )
    except GraphRecursionError:
        return "ERROR: el especialista agotó su límite de pasos sin producir una respuesta.", []

    mensajes = resultado["messages"]
    herramientas = [
        f"{tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})"
        for m in mensajes
        if isinstance(m, AIMessage)
        for tc in m.tool_calls
    ]
    return str(mensajes[-1].text), herramientas
