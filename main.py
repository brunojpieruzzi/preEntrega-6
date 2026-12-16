"""Ejecuta el orquestador y muestra la delegación en vivo.

Uso:
    python main.py
    python main.py "tu consulta"
"""

import asyncio
import sys

from langchain_core.messages import HumanMessage

from graph import construir_grafo

CONSULTA_DEMO = (
    "Investigá cuántos vehículos eléctricos vendió Andina Movilidad en 2022 y en 2024, "
    "y el tamaño del mercado regional en 2024. Después calculá el crecimiento anual compuesto "
    "de sus ventas y su cuota de mercado en 2024."
)


async def correr(grafo, consulta: str) -> str:
    print(f"USUARIO: {consulta}\n")
    final = ""
    async for evento in grafo.astream(
        {"messages": [HumanMessage(consulta)]},
        {"recursion_limit": 25},
        stream_mode="updates",
    ):
        for nodo, cambio in evento.items():
            if nodo == "supervisor":
                d = cambio["decisiones"][-1]
                print(f"[supervisor · paso {d['paso']}] -> {d['destino']}")
                print(f"  razón: {d['razon']}")
                if d["destino"] != "sintesis":
                    print(f"  instrucción: {d['instruccion']}")
            elif nodo == "sintesis":
                final = cambio["messages"][-1].text
                print(f"[sintesis]\n{final}")
            else:
                c = cambio["contribuciones"][-1]
                print(f"[{nodo} · intento {c['intento']}]")
                for h in c["herramientas"]:
                    print(f"  tool: {h}")
                print("  " + c["contenido"].replace("\n", "\n  "))
            print()
    return final


if __name__ == "__main__":
    for flujo in (sys.stdout, sys.stderr):
        flujo.reconfigure(encoding="utf-8")
    try:
        grafo = construir_grafo()
    except (RuntimeError, ValueError) as error:
        sys.exit(f"Error de configuración: {error}")
    asyncio.run(correr(grafo, " ".join(sys.argv[1:]) or CONSULTA_DEMO))
