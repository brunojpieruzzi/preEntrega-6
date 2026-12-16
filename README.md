# Orquestador multi-agente de análisis e investigación

Pre-entrega 6. Prototipo con **LangGraph**: un Supervisor recibe la consulta, delega en un agente **Investigador** y en un agente **Analista**, valida lo que devuelven contra una rúbrica y recién entonces pasa a la **síntesis** final.

## Topología

![Grafo del orquestador](docs/grafo.png)

```mermaid
graph TD;
    __start__([__start__]) --> supervisor
    supervisor -.-> investigador
    supervisor -.-> analista
    supervisor -.-> sintesis
    investigador --> supervisor
    analista --> supervisor
    sintesis --> __end__([__end__])
```

| Nodo | Rol | Herramientas | Qué contexto recibe |
|---|---|---|---|
| `supervisor` | Router y validador | Ninguna (salida estructurada) | La tarea y todos los aportes |
| `investigador` | Consigue datos con su fuente | `buscar_base_documental` (SQLite FTS5) y, opcional, `TavilySearch` | La instrucción y su propio intento anterior |
| `analista` | Calcula e interpreta | `variacion_porcentual`, `tasa_crecimiento_anual_compuesta`, `participacion_porcentual` | La instrucción, los últimos datos del Investigador y su intento anterior |
| `sintesis` | Redacta la respuesta | Ninguna | La tarea y la última versión de cada especialista |

## Por qué esta topología

Elegí una topología **jerárquica con supervisor central** (hub and spoke) por tres motivos:

1. **El flujo no es siempre lineal.** Una cadena fija `investigar -> analizar` no puede volver atrás si falta un dato. Acá todo especialista devuelve el control al Supervisor, que puede avanzar o pedir un refinamiento.
2. **Hay un único punto de decisión.** Los especialistas no se conocen ni se llaman entre sí. El criterio de validación y la condición de parada viven en un solo lugar, y agregar otro especialista no obliga a tocar los existentes.
3. **Permite aislar el contexto.** Cada especialista corre como un agente ReAct (`create_react_agent`) con sus propios mensajes. Al estado global solo sube su respuesta final y la lista de tools que usó.

## Estado compartido

Definido en [`state.py`](state.py). `State` hereda de `MessagesState` y agrega:

- `tarea`: la consulta original.
- `next_agent` / `instruccion`: a quién le toca y qué tiene que hacer.
- `contribuciones`: lista *append-only* (`operator.add`) con agente, número de intento, instrucción recibida, contenido y herramientas usadas. Permite saber **quién aportó qué**.
- `decisiones`: lista *append-only* con cada decisión del Supervisor y su razón.
- `pasos` / `task_completed`: control del ciclo.

Todos los nodos son `async`. Cada uno devuelve solo su actualización parcial y LangGraph la combina con los reducers, así que ningún nodo pisa lo que escribió otro.

## Validación y condición de parada

El Supervisor tiene en su prompt una rúbrica y solo puede finalizar si se cumple entera:

1. **Cobertura**: están todos los datos pedidos (o marcados `NO ENCONTRADO`).
2. **Trazabilidad**: cada dato tiene fuente.
3. **Cómputo**: cada número derivado salió de una herramienta del Analista.
4. **Coherencia**: el análisis usa los mismos valores que trajo el Investigador.

Además, para evitar el "supervisor infinito", hay guardas en código que no dependen del LLM (`_aplicar_guardas` en [`agents/supervisor.py`](agents/supervisor.py)):

- No se puede analizar sin haber investigado, ni cerrar sin haber pasado por ambos especialistas.
- Máximo 2 intentos por especialista (el original y un refinamiento).
- Máximo 6 decisiones del Supervisor.
- Cada agente ReAct tiene su propio `recursion_limit`.

## Manejo de conflictos entre agentes

| Conflicto | Cómo se resuelve |
|---|---|
| El Analista necesita un dato que no está | Responde `FALTA DATO` y el Supervisor reenvía la tarea al Investigador |
| El análisis usa valores distintos a los investigados | Falla el punto de coherencia de la rúbrica y el Supervisor pide refinar |
| Dos versiones del mismo especialista | Se conservan ambas en el estado para auditoría; la síntesis usa la última |
| Investigador y Analista discrepan | Sobre los **valores** manda el dato con fuente; sobre los **cálculos** manda la herramienta |
| Un agente nunca queda conforme | Se agotan los intentos, se cierra con lo disponible y la respuesta declara qué quedó sin resolver |

## Estructura

```
├── state.py               # esquema del estado compartido
├── graph.py               # StateGraph: nodos y aristas
├── main.py                # CLI con la traza de delegación
├── llm.py                 # proveedor del LLM (Anthropic u OpenAI)
├── agents/
│   ├── base.py            # ejecución ReAct con contexto aislado
│   ├── research_agent.py  # Investigador + tool de búsqueda
│   ├── analyst_agent.py   # Analista + tools de cómputo
│   └── supervisor.py      # Supervisor, guardas, router y síntesis
├── data/corpus.json       # base documental de ejemplo (datos ficticios)
├── demo.ipynb             # demostración del flujo de delegación
├── docs/grafo.png         # generado con graph.get_graph().draw_mermaid_png()
└── tests/
```

## Cómo correrlo

Requiere Python 3.12 y una API key de Anthropic o de OpenAI. Los comandos son para PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # completar la API key
python main.py                # consulta de demo
python main.py "¿Cuánto crecieron los ingresos de Andina Movilidad entre 2022 y 2024?"
```

La demo paso a paso está en [`demo.ipynb`](demo.ipynb).

### Tests

```powershell
pytest -v
```

Usan un LLM guionado, así que no necesitan API key ni red. Cubren el flujo completo, el refinamiento, las guardas contra bucles infinitos, el aislamiento de contexto y las herramientas.

> Las empresas y cifras de `data/corpus.json` son ficticias y existen solo para la demo.
