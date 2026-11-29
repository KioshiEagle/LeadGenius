# Guide LangGraph — Documentation vérifiée

> **Sources** : Documentation officielle LangGraph (janvier 2026)
> - https://docs.langchain.com/oss/python/langgraph/overview
> - https://docs.langchain.com/oss/python/langgraph/graph-api
> - https://docs.langchain.com/oss/python/langgraph/quickstart
> - https://docs.langchain.com/oss/python/langgraph/persistence
> - https://docs.langchain.com/oss/python/langgraph/streaming

---

## 1. Introduction

LangGraph est un framework d'orchestration bas-niveau pour construire des agents et workflows longs, stateful et durables. Il est construit par LangChain Inc mais peut être utilisé indépendamment de LangChain.

**Quand utiliser LangGraph vs LangChain ?**

| Besoin | Solution |
|--------|----------|
| Agent simple, démarrage rapide | `langchain.agents.create_agent()` |
| Workflow personnalisé, contrôle total | LangGraph |
| Human-in-the-loop, interruptions | LangGraph |
| Workflows multi-agents complexes | LangGraph |

---

## 2. Installation

```bash
pip install -U langgraph
```

Pour utiliser avec LangChain (recommandé pour les modèles et outils) :

```bash
pip install -U langgraph langchain langchain-openai
# ou
pip install -U langgraph langchain langchain-anthropic
```

---

## 3. Concepts fondamentaux

LangGraph modélise les workflows comme des **graphes** avec trois composants :

| Composant | Description |
|-----------|-------------|
| **State** | Structure de données partagée représentant l'état actuel |
| **Nodes** | Fonctions qui reçoivent l'état et retournent des mises à jour |
| **Edges** | Connexions qui déterminent quel nœud exécuter ensuite |

---

## 4. Premier graphe (Hello World)

```python
from langgraph.graph import StateGraph, MessagesState, START, END

def mock_llm(state: MessagesState):
    return {"messages": [{"role": "ai", "content": "hello world"}]}

graph = StateGraph(MessagesState)
graph.add_node(mock_llm)
graph.add_edge(START, "mock_llm")
graph.add_edge("mock_llm", END)

graph = graph.compile()

result = graph.invoke({"messages": [{"role": "user", "content": "hi!"}]})
print(result)
```

---

## 5. Définir l'état (State)

### 5.1 Avec TypedDict (recommandé)

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    topic: str
    joke: str
    score: int

def generate_joke(state: State):
    return {"joke": f"Joke about {state['topic']}"}

def score_joke(state: State):
    return {"score": 10}

builder = StateGraph(State)
builder.add_node(generate_joke)
builder.add_node(score_joke)
builder.add_edge(START, "generate_joke")
builder.add_edge("generate_joke", "score_joke")
builder.add_edge("score_joke", END)

graph = builder.compile()
result = graph.invoke({"topic": "cats"})
```

### 5.2 MessagesState (pour les conversations)

`MessagesState` est un état pré-construit avec une clé `messages` qui utilise un reducer pour accumuler les messages :

```python
from langgraph.graph import StateGraph, MessagesState, START, END

class MyState(MessagesState):
    # Hériter de MessagesState pour avoir `messages` automatiquement
    user_name: str
    context: str

def chatbot(state: MyState):
    # state["messages"] contient l'historique
    return {"messages": [{"role": "ai", "content": f"Hello {state['user_name']}!"}]}

builder = StateGraph(MyState)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()
```

### 5.3 Reducers (accumulateurs)

Par défaut, une mise à jour d'état **écrase** la valeur précédente. Pour **accumuler** des valeurs (comme les messages), utilisez un reducer :

```python
from typing import Annotated
from langgraph.graph.message import add_messages

class State(TypedDict):
    # add_messages est un reducer qui ajoute les messages au lieu de les remplacer
    messages: Annotated[list, add_messages]
    counter: int  # Pas de reducer = écrasement
```

---

## 6. Nœuds (Nodes)

### 6.1 Nœud simple

Un nœud est une fonction Python qui reçoit l'état et retourne une mise à jour :

```python
def my_node(state: State):
    # Lire l'état
    topic = state["topic"]
    
    # Faire quelque chose
    result = f"Processed: {topic}"
    
    # Retourner la mise à jour (pas l'état complet!)
    return {"result": result}
```

### 6.2 Nœud avec Runtime (accès au contexte)

```python
from dataclasses import dataclass
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime

class State(TypedDict):
    input: str
    results: str

@dataclass
class Context:
    user_id: str

def node_with_runtime(state: State, runtime: Runtime[Context]) -> dict:
    user_id = runtime.context.user_id
    return {"results": f"Hello user {user_id}!"}

builder = StateGraph(State)
builder.add_node("my_node", node_with_runtime)
# ...
```

### 6.3 Nœud avec Config (pour thread_id, tags, etc.)

```python
from langchain_core.runnables import RunnableConfig

def node_with_config(state: State, config: RunnableConfig) -> dict:
    thread_id = config["configurable"].get("thread_id")
    return {"results": f"Thread: {thread_id}"}
```

---

## 7. Edges (connexions)

### 7.1 Edge simple (fixe)

```python
builder.add_edge(START, "node_a")      # Entrée → node_a
builder.add_edge("node_a", "node_b")   # node_a → node_b
builder.add_edge("node_b", END)        # node_b → Sortie
```

### 7.2 Edge conditionnel (routage dynamique)

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END

def router(state: State) -> Literal["path_a", "path_b", END]:
    """Décide du prochain nœud basé sur l'état."""
    if state["score"] > 5:
        return "path_a"
    elif state["score"] > 0:
        return "path_b"
    else:
        return END

builder = StateGraph(State)
builder.add_node("evaluate", evaluate_node)
builder.add_node("path_a", path_a_node)
builder.add_node("path_b", path_b_node)

builder.add_edge(START, "evaluate")
builder.add_conditional_edges(
    "evaluate",
    router,
    ["path_a", "path_b", END]  # Destinations possibles
)
builder.add_edge("path_a", END)
builder.add_edge("path_b", END)
```

---

## 8. Exemple complet : Agent ReAct avec outils

```python
from typing import Literal, Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.messages import ToolMessage

# 1. Définir l'état
class State(TypedDict):
    messages: Annotated[list, add_messages]

# 2. Définir les outils
@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

tools = [add, multiply]
tools_by_name = {t.name: t for t in tools}

# 3. Initialiser le modèle avec les outils
model = init_chat_model("claude-sonnet-4-5-20250929")
model_with_tools = model.bind_tools(tools)

# 4. Définir le nœud LLM
def llm_call(state: State):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# 5. Définir le nœud d'exécution des outils
def tool_node(state: State):
    results = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        result = tool.invoke(tool_call["args"])
        results.append(ToolMessage(
            content=str(result),
            tool_call_id=tool_call["id"]
        ))
    return {"messages": results}

# 6. Définir le routeur
def should_continue(state: State) -> Literal["tool_node", END]:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tool_node"
    return END

# 7. Construire le graphe
builder = StateGraph(State)
builder.add_node("llm_call", llm_call)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "llm_call")
builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
builder.add_edge("tool_node", "llm_call")  # Boucle retour vers le LLM

agent = builder.compile()

# 8. Exécuter
result = agent.invoke({
    "messages": [{"role": "user", "content": "What is 3 + 4, then multiply by 2?"}]
})

for msg in result["messages"]:
    print(f"{msg.type}: {msg.content}")
```

---

## 9. Persistence (Checkpointing)

La persistence permet de sauvegarder l'état du graphe à chaque étape, ce qui active :
- **Mémoire conversationnelle** (multi-tour)
- **Human-in-the-loop** (interruptions)
- **Reprise après erreur**
- **Time travel** (revenir en arrière)

### 9.1 InMemorySaver (développement/test)

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph

checkpointer = InMemorySaver()

builder = StateGraph(State)
# ... ajouter nœuds et edges ...

graph = builder.compile(checkpointer=checkpointer)

# Utiliser un thread_id pour identifier la conversation
config = {"configurable": {"thread_id": "conversation_1"}}

# Premier message
result1 = graph.invoke(
    {"messages": [{"role": "user", "content": "Hi, I'm Alice"}]},
    config=config
)

# Deuxième message — le graphe se souvient du contexte
result2 = graph.invoke(
    {"messages": [{"role": "user", "content": "What's my name?"}]},
    config=config
)
```

### 9.2 PostgresSaver (production)

```bash
pip install langgraph-checkpoint-postgres "psycopg[binary,pool]"
```

```python
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://user:password@localhost:5432/mydb"

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)
    # ...
```

### 9.3 Checkpointers disponibles

| Package | Checkpointer | Usage |
|---------|-------------|-------|
| `langgraph` (inclus) | `InMemorySaver` | Test/dev |
| `langgraph-checkpoint-sqlite` | `SqliteSaver` | Local |
| `langgraph-checkpoint-postgres` | `PostgresSaver` | Production |
| `langgraph-checkpoint-cosmosdb` | `CosmosDBSaver` | Azure |

---

## 10. Streaming

### 10.1 Modes de streaming

| Mode | Description |
|------|-------------|
| `"values"` | État complet après chaque étape |
| `"updates"` | Uniquement les mises à jour de chaque nœud |
| `"messages"` | Tokens LLM en temps réel + métadonnées |
| `"custom"` | Données personnalisées via `get_stream_writer()` |

### 10.2 Streaming des étapes (`updates`)

```python
for chunk in graph.stream(
    {"messages": [{"role": "user", "content": "Hello"}]},
    stream_mode="updates"
):
    print(chunk)
    # {'llm_call': {'messages': [AIMessage(...)]}}
    # {'tool_node': {'messages': [ToolMessage(...)]}}
```

### 10.3 Streaming des tokens LLM (`messages`)

```python
for token, metadata in graph.stream(
    {"messages": [{"role": "user", "content": "Write a poem"}]},
    stream_mode="messages"
):
    if token.content:
        print(token.content, end="", flush=True)
    
    # metadata contient:
    # - langgraph_node: nom du nœud qui a émis le token
    # - tags, run_id, etc.
```

### 10.4 Filtrer par nœud

```python
for token, metadata in graph.stream(inputs, stream_mode="messages"):
    # Afficher uniquement les tokens du nœud "writer"
    if metadata["langgraph_node"] == "writer":
        print(token.content, end="")
```

### 10.5 Combiner plusieurs modes

```python
for chunk in graph.stream(
    inputs,
    stream_mode=["updates", "messages"]
):
    # chunk peut être un update ou un tuple (token, metadata)
    pass
```

---

## 11. Interruptions (Human-in-the-loop)

### 11.1 Concept

Les interruptions permettent de **pauser** l'exécution du graphe pour :
- Demander une approbation humaine
- Modifier l'état avant de continuer
- Valider des actions sensibles

### 11.2 Avec interrupt_before / interrupt_after

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["sensitive_action"]  # Pause AVANT ce nœud
)

config = {"configurable": {"thread_id": "1"}}

# Exécution jusqu'à l'interruption
result = graph.invoke({"input": "delete all files"}, config)

# Vérifier l'état
state = graph.get_state(config)
print(state.next)  # ['sensitive_action']

# Option 1: Continuer
graph.invoke(None, config)  # Reprend depuis l'interruption

# Option 2: Modifier l'état puis continuer
graph.update_state(config, {"input": "delete temporary files only"})
graph.invoke(None, config)
```

### 11.3 Avec le middleware HumanInTheLoop (LangChain)

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="gpt-5",
    tools=[write_file, execute_sql],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "write_file": True,  # Toutes les décisions permises
                "execute_sql": {"allowed_decisions": ["approve", "reject"]},
            }
        )
    ],
    checkpointer=InMemorySaver()
)
```

---

## 12. Subgraphs (sous-graphes)

Les subgraphs permettent de composer des graphes dans d'autres graphes.

### 12.1 Subgraph avec état différent

```python
from langgraph.graph import StateGraph, START

# Sous-graphe avec son propre état
class SubgraphState(TypedDict):
    bar: str

def subgraph_node(state: SubgraphState):
    return {"bar": state["bar"] + "_processed"}

subgraph_builder = StateGraph(SubgraphState)
subgraph_builder.add_node("process", subgraph_node)
subgraph_builder.add_edge(START, "process")
subgraph = subgraph_builder.compile()

# Graphe parent
class ParentState(TypedDict):
    foo: str

def call_subgraph(state: ParentState):
    # Transformer l'état parent → état subgraph
    result = subgraph.invoke({"bar": state["foo"]})
    # Transformer le résultat → état parent
    return {"foo": result["bar"]}

parent_builder = StateGraph(ParentState)
parent_builder.add_node("subgraph_call", call_subgraph)
parent_builder.add_edge(START, "subgraph_call")
parent_graph = parent_builder.compile()
```

### 12.2 Streamer depuis les subgraphs

```python
for chunk in parent_graph.stream(
    {"foo": "input"},
    subgraphs=True,  # Inclure les outputs des subgraphs
    stream_mode="updates"
):
    print(chunk)
```

---

## 13. Patterns courants

### 13.1 Prompt chaining (séquentiel)

```python
builder.add_edge(START, "step_1")
builder.add_edge("step_1", "step_2")
builder.add_edge("step_2", "step_3")
builder.add_edge("step_3", END)
```

### 13.2 Parallélisation

```python
from langgraph.graph import Send

def fan_out(state: State):
    # Envoyer à plusieurs workers en parallèle
    return [
        Send("worker", {"task": task})
        for task in state["tasks"]
    ]

builder.add_conditional_edges("orchestrator", fan_out)
```

### 13.3 Routing (aiguillage)

```python
def route(state: State) -> Literal["agent_a", "agent_b", "agent_c"]:
    if "code" in state["query"]:
        return "agent_a"
    elif "math" in state["query"]:
        return "agent_b"
    else:
        return "agent_c"

builder.add_conditional_edges("classifier", route)
```

### 13.4 Boucle avec condition d'arrêt

```python
def should_loop(state: State) -> Literal["continue", END]:
    if state["iterations"] < 3 and not state["done"]:
        return "continue"
    return END

builder.add_conditional_edges("worker", should_loop)
builder.add_edge("continue", "worker")  # Reboucle
```

---

## 14. Visualisation du graphe

```python
from IPython.display import Image, display

# Générer l'image du graphe
image = graph.get_graph().draw_mermaid_png()
display(Image(image))

# Ou obtenir le code Mermaid
mermaid_code = graph.get_graph().draw_mermaid()
print(mermaid_code)
```

---

## 15. Exemple complet : Workflow de génération de blagues

```python
from typing import TypedDict, Literal
from typing_extensions import NotRequired
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain.chat_models import init_chat_model

# État
class State(TypedDict):
    topic: str
    joke: NotRequired[str]
    score: NotRequired[int]
    improved_joke: NotRequired[str]

# Modèle
model = init_chat_model("claude-sonnet-4-5-20250929", temperature=0.7)

# Nœuds
def generate_joke(state: State) -> dict:
    response = model.invoke(f"Write a short joke about {state['topic']}")
    return {"joke": response.content}

def score_joke(state: State) -> dict:
    response = model.invoke(
        f"Rate this joke from 1-10: {state['joke']}. Reply with just the number."
    )
    return {"score": int(response.content.strip())}

def improve_joke(state: State) -> dict:
    response = model.invoke(f"Make this joke funnier: {state['joke']}")
    return {"improved_joke": response.content}

# Routeur
def check_quality(state: State) -> Literal["improve", END]:
    if state["score"] < 7:
        return "improve"
    return END

# Construction du graphe
builder = StateGraph(State)

builder.add_node("generate", generate_joke)
builder.add_node("score", score_joke)
builder.add_node("improve", improve_joke)

builder.add_edge(START, "generate")
builder.add_edge("generate", "score")
builder.add_conditional_edges("score", check_quality, ["improve", END])
builder.add_edge("improve", "score")  # Re-évaluer après amélioration

# Compiler avec persistence
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# Exécuter
config = {"configurable": {"thread_id": "joke_1"}}
result = graph.invoke({"topic": "programmers"}, config)

print(f"Final joke: {result.get('improved_joke') or result['joke']}")
print(f"Score: {result['score']}")
```

---

## 16. Cheat Sheet

```python
# === IMPORTS ===
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from typing import TypedDict, Annotated, Literal

# === DÉFINIR L'ÉTAT ===
class State(TypedDict):
    messages: Annotated[list, add_messages]  # Avec reducer
    counter: int                              # Sans reducer (écrasement)

# === CRÉER LE GRAPHE ===
builder = StateGraph(State)

# === AJOUTER DES NŒUDS ===
builder.add_node("node_name", node_function)
builder.add_node(node_function)  # Nom = nom de la fonction

# === AJOUTER DES EDGES ===
builder.add_edge(START, "first_node")
builder.add_edge("node_a", "node_b")
builder.add_edge("last_node", END)

# === EDGE CONDITIONNEL ===
def router(state) -> Literal["a", "b", END]:
    ...

builder.add_conditional_edges("source", router, ["a", "b", END])

# === COMPILER ===
graph = builder.compile()
graph = builder.compile(checkpointer=InMemorySaver())
graph = builder.compile(interrupt_before=["sensitive_node"])

# === INVOQUER ===
result = graph.invoke({"messages": [...]})
result = graph.invoke(inputs, config={"configurable": {"thread_id": "1"}})

# === STREAMER ===
for chunk in graph.stream(inputs, stream_mode="updates"):
    print(chunk)

for token, meta in graph.stream(inputs, stream_mode="messages"):
    print(token.content, end="")

# === ÉTAT & TIME TRAVEL ===
state = graph.get_state(config)
history = list(graph.get_state_history(config))
graph.update_state(config, {"key": "new_value"})
```

---

## 17. Ressources

- Documentation : https://docs.langchain.com/oss/python/langgraph/overview
- Graph API : https://docs.langchain.com/oss/python/langgraph/graph-api
- Patterns : https://docs.langchain.com/oss/python/langgraph/workflows-agents
