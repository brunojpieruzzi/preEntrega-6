"""Agente de Búsqueda/Investigación.

Herramientas:
- `buscar_base_documental`: búsqueda full-text (SQLite FTS5, ranking BM25) sobre data/corpus.json.
- `TavilySearch`: búsqueda web, solo si hay TAVILY_API_KEY en el entorno.
"""

import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from langchain_core.tools import tool

from agents.base import crear_react, ejecutar
from state import State

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus.json"


@tool
def buscar_base_documental(consulta: str) -> str:
    """Busca documentos en la base de conocimiento interna (empresas, ventas,
    ingresos, mercado, encuestas). Usá palabras clave, por ejemplo: 'Andina ventas 2023'.
    """
    palabras = re.findall(r"\w+", consulta)
    if not palabras:
        return "Consulta vacía."

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5("
            "id UNINDEXED, titulo, contenido, tokenize='unicode61 remove_diacritics 2')"
        )
        documentos = json.loads(CORPUS.read_text(encoding="utf-8"))
        db.executemany("INSERT INTO docs VALUES (:id, :titulo, :contenido)", documentos)
        filas = db.execute(
            "SELECT id, titulo, contenido FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 5",
            (" OR ".join(f'"{p}"' for p in palabras),),
        ).fetchall()

    if not filas:
        return "Sin resultados en la base documental."
    return "\n\n".join(f"[{id_}] {titulo}\n{contenido}" for id_, titulo, contenido in filas)


def herramientas_investigacion() -> list:
    tools = [buscar_base_documental]
    if os.getenv("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch

        tools.append(TavilySearch(max_results=3))
    return tools


PROMPT = """Sos el agente INVESTIGADOR. Tu único trabajo es conseguir datos con tus herramientas.

Reglas:
- Buscá siempre antes de responder. Priorizá la base documental interna.
- Reportá cada dato con su valor exacto, unidad, período y fuente (id del documento o URL).
- No calcules ni interpretes: de eso se ocupa el agente Analista.
- Si un dato no aparece, escribí "NO ENCONTRADO: <dato>". Nunca lo inventes ni lo estimes.
"""


def crear_nodo_investigador(llm):
    agente = crear_react(llm, herramientas_investigacion(), PROMPT)

    async def investigador(state: State) -> dict:
        previas = [c for c in state.get("contribuciones", []) if c["agente"] == "investigador"]

        # Contexto mínimo: la instrucción y, si es un refinamiento, su propio intento anterior.
        entrada = f"Instrucción: {state['instruccion']}"
        if previas:
            entrada += f"\n\nTu respuesta anterior (debés corregirla o completarla):\n{previas[-1]['contenido']}"

        contenido, usadas = await ejecutar(agente, entrada)
        return {
            "contribuciones": [{
                "agente": "investigador",
                "intento": len(previas) + 1,
                "instruccion": state["instruccion"],
                "contenido": contenido,
                "herramientas": usadas,
            }]
        }

    return investigador
