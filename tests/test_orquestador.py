"""Tests del orquestador con un LLM guionado: no requieren API key ni red."""

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from agents.analyst_agent import tasa_crecimiento_anual_compuesta  # noqa: E402
from agents.research_agent import buscar_base_documental  # noqa: E402
from agents.supervisor import MAX_INTENTOS, DecisionSupervisor  # noqa: E402
from graph import construir_grafo  # noqa: E402


class LLMGuionado(BaseChatModel):
    """Modelo falso: el router devuelve `decisiones` en orden y cada agente llama una tool."""

    decisiones: list[Any]
    llamadas: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "guionado"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def decidir(_):
            # Si se acaba el guion repite la última: simula un Supervisor que nunca cede.
            siguiente = self.decisiones.pop(0) if len(self.decisiones) > 1 else self.decisiones[0]
            return DecisionSupervisor(razon="guion", siguiente=siguiente, instruccion=f"trabajá: {siguiente}")

        return RunnableLambda(decidir)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.llamadas.append(list(messages))
        sistema = messages[0].text
        if "INVESTIGADOR" in sistema or "ANALISTA" in sistema:
            if isinstance(messages[-1], ToolMessage):
                msg = AIMessage(f"resultado: {messages[-1].text}")
            elif "INVESTIGADOR" in sistema:
                msg = self._tool("buscar_base_documental", {"consulta": "Andina 2024"})
            else:
                msg = self._tool(
                    "tasa_crecimiento_anual_compuesta",
                    {"valor_inicial": 12400, "valor_final": 24273, "anios": 2},
                )
        else:
            msg = AIMessage("respuesta final")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    @staticmethod
    def _tool(nombre, args):
        return AIMessage("", tool_calls=[{"name": nombre, "args": args, "id": "t1"}])


async def correr(decisiones):
    llm = LLMGuionado(decisiones=decisiones, llamadas=[])
    estado = await construir_grafo(llm).ainvoke(
        {"messages": [HumanMessage("consulta de prueba")]}, {"recursion_limit": 25}
    )
    return estado, llm


@pytest.mark.asyncio
async def test_flujo_completo():
    estado, _ = await correr(["investigador", "analista", "FINALIZAR"])
    assert [d["destino"] for d in estado["decisiones"]] == ["investigador", "analista", "sintesis"]
    assert [c["agente"] for c in estado["contribuciones"]] == ["investigador", "analista"]
    assert estado["task_completed"]
    assert estado["messages"][-1].text == "respuesta final"


@pytest.mark.asyncio
async def test_refinamiento():
    estado, _ = await correr(["investigador", "investigador", "analista", "FINALIZAR"])
    assert [(c["agente"], c["intento"]) for c in estado["contribuciones"]] == [
        ("investigador", 1), ("investigador", 2), ("analista", 1),
    ]


@pytest.mark.asyncio
async def test_no_cierra_sin_los_dos_especialistas():
    estado, _ = await correr(["FINALIZAR"])
    assert [d["destino"] for d in estado["decisiones"]] == ["investigador", "analista", "sintesis"]


@pytest.mark.asyncio
@pytest.mark.parametrize("terco", ["investigador", "analista"])
async def test_corta_el_supervisor_infinito(terco):
    estado, _ = await correr([terco])
    agentes = [c["agente"] for c in estado["contribuciones"]]
    assert agentes.count("investigador") <= MAX_INTENTOS
    assert agentes.count("analista") <= MAX_INTENTOS
    assert estado["decisiones"][-1]["destino"] == "sintesis"


@pytest.mark.asyncio
async def test_contexto_aislado():
    _, llm = await correr(["investigador", "analista", "FINALIZAR"])
    for mensajes in llm.llamadas:
        if "INVESTIGADOR" in mensajes[0].text or "ANALISTA" in mensajes[0].text:
            assert "consulta de prueba" not in "".join(m.text for m in mensajes)


def test_tool_busqueda():
    assert "24.273" in buscar_base_documental.invoke({"consulta": "Andina ventas 2024"})
    assert "Sin resultados" in buscar_base_documental.invoke({"consulta": "xilofonos"})


def test_tool_cagr():
    args = {"valor_inicial": 12400, "valor_final": 24273, "anios": 2}
    assert tasa_crecimiento_anual_compuesta.invoke(args) == "39.91%"
