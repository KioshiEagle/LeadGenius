# Guide LangChain — Documentation vérifiée

> **Sources** : Ce guide est basé sur la documentation officielle de LangChain (janvier 2026)
> - https://docs.langchain.com/oss/python/langchain/overview
> - https://docs.langchain.com/oss/python/langchain/quickstart
> - https://docs.langchain.com/oss/python/langchain/agents
> - https://docs.langchain.com/oss/python/langchain/tools

---

## 1. Installation

### 1.1 Prérequis

LangChain requiert **Python 3.10 ou supérieur**.

### 1.2 Installation de base

```bash
pip install -U langchain
```

### 1.3 Installation des intégrations par fournisseur

Les intégrations avec les différents fournisseurs de LLM sont dans des packages séparés :

```bash
# Pour OpenAI (GPT-5, GPT-5-mini, etc.)
pip install -U langchain-openai

# Pour Anthropic (Claude)
pip install -U langchain-anthropic

# Pour Google (Gemini)
pip install -U langchain-google-genai

# Pour Azure OpenAI
pip install -U langchain-openai
```

Vous pouvez aussi utiliser la syntaxe avec extras :

```bash
pip install -U "langchain[openai]"
pip install -U "langchain[anthropic]"
```

### 1.4 Fichier requirements.txt recommandé

```text
langchain>=1.0.0
langchain-openai>=1.0.0
langchain-anthropic>=0.3.21
langgraph>=1.0.0
python-dotenv>=1.0.0
```

---

## 2. Créer votre premier agent

### 2.1 Agent minimal (10 lignes de code)

```python
from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="claude-sonnet-4-5-20250929",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

# Exécuter l'agent
result = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
)
```

---

## 3. Configurer les modèles

### 3.1 Avec une chaîne d'identification

Le format est `"provider:model"` — LangChain peut aussi inférer le provider automatiquement.

```python
from langchain.agents import create_agent

# Format explicite provider:model
agent = create_agent("openai:gpt-5", tools=tools)

# Inférence automatique du provider
agent = create_agent("gpt-5", tools=tools)  # Détecte OpenAI
agent = create_agent("claude-sonnet-4-5-20250929", tools=tools)  # Détecte Anthropic
```

### 3.2 Avec une instance de modèle (plus de contrôle)

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-5",
    temperature=0.1,
    max_tokens=1000,
    timeout=30
)

agent = create_agent(model, tools=tools)
```

### 3.3 Avec init_chat_model (recommandé)

```python
from langchain.chat_models import init_chat_model

# OpenAI
model = init_chat_model("gpt-5", temperature=0.5)

# Anthropic
model = init_chat_model("claude-sonnet-4-5-20250929", temperature=0)

# Azure OpenAI
import os
os.environ["AZURE_OPENAI_API_KEY"] = "..."
os.environ["AZURE_OPENAI_ENDPOINT"] = "..."
os.environ["OPENAI_API_VERSION"] = "2025-03-01-preview"

model = init_chat_model(
    "azure_openai:gpt-5-mini",
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
)
```

### 3.4 Modèles disponibles (janvier 2026)

| Provider | Modèles |
|----------|---------|
| OpenAI | `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `o3`, `o4-mini` |
| Anthropic | `claude-sonnet-4-5-20250929`, `claude-haiku-4-5` |
| Google | `gemini-2.5-flash-lite` |

---

## 4. Définir des outils (Tools)

### 4.1 Fonction simple

Une fonction Python avec des type hints et une docstring devient automatiquement un outil :

```python
from langchain.agents import create_agent

def search_database(query: str, limit: int = 10) -> str:
    """Search the customer database for records matching the query.
    
    Args:
        query: Search terms to look for
        limit: Maximum number of results to return
    """
    return f"Found {limit} results for '{query}'"

agent = create_agent(
    model="gpt-5",
    tools=[search_database]
)
```

### 4.2 Avec le décorateur @tool

Le décorateur `@tool` permet de personnaliser le nom et la description :

```python
from langchain.tools import tool

@tool
def search(query: str) -> str:
    """Search for information on the web."""
    return f"Results for: {query}"

@tool("calculator", description="Performs arithmetic calculations. Use for any math.")
def calc(expression: str) -> str:
    """Evaluate mathematical expressions."""
    return str(eval(expression))

@tool("web_search")  # Nom personnalisé
def my_search_function(query: str) -> str:
    """Search the web for information."""
    return f"Results for: {query}"
```

### 4.3 Avec un schéma Pydantic (entrées complexes)

```python
from pydantic import BaseModel, Field
from typing import Literal
from langchain.tools import tool

class WeatherInput(BaseModel):
    """Input for weather queries."""
    location: str = Field(description="City name or coordinates")
    units: Literal["celsius", "fahrenheit"] = Field(
        default="celsius",
        description="Temperature unit preference"
    )
    include_forecast: bool = Field(
        default=False,
        description="Include 5-day forecast"
    )

@tool(args_schema=WeatherInput)
def get_weather(location: str, units: str = "celsius", include_forecast: bool = False) -> str:
    """Get current weather and optional forecast."""
    temp = 22 if units == "celsius" else 72
    result = f"Current weather in {location}: {temp}°{units[0].upper()}"
    if include_forecast:
        result += "\nNext 5 days: Sunny"
    return result
```

### 4.4 Accéder au contexte runtime dans un outil

Pour accéder à des informations de contexte (user_id, config, etc.), utilisez `ToolRuntime` :

```python
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime

@dataclass
class Context:
    """Custom runtime context schema."""
    user_id: str

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """Retrieve user location based on user ID."""
    user_id = runtime.context.user_id
    # Logique pour récupérer la localisation
    return "Paris" if user_id == "fr_user" else "New York"

agent = create_agent(
    model="gpt-5",
    tools=[get_user_location],
    context_schema=Context
)

# Invocation avec contexte
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Where am I?"}]},
    context=Context(user_id="fr_user")
)
```

### 4.5 Noms de paramètres réservés

**Attention** : Les noms suivants sont réservés et ne peuvent pas être utilisés comme arguments d'outils :
- `config`
- `runtime`

---

## 5. Prompt système

### 5.1 Prompt statique (chaîne)

```python
agent = create_agent(
    model="gpt-5",
    tools=tools,
    system_prompt="You are a helpful assistant. Be concise and accurate."
)
```

### 5.2 Prompt avec SystemMessage (pour fonctionnalités avancées)

Utile pour le prompt caching d'Anthropic :

```python
from langchain.agents import create_agent
from langchain.messages import SystemMessage

agent = create_agent(
    model="anthropic:claude-sonnet-4-5",
    system_prompt=SystemMessage(
        content=[
            {
                "type": "text",
                "text": "You are an AI assistant tasked with analyzing documents.",
            },
            {
                "type": "text",
                "text": "<contenu volumineux à mettre en cache>",
                "cache_control": {"type": "ephemeral"}
            }
        ]
    )
)
```

### 5.3 Prompt dynamique avec middleware

```python
from typing import TypedDict
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest

class Context(TypedDict):
    user_role: str

@dynamic_prompt
def user_role_prompt(request: ModelRequest) -> str:
    """Generate system prompt based on user role."""
    user_role = request.runtime.context.get("user_role", "user")
    base_prompt = "You are a helpful assistant."
    
    if user_role == "expert":
        return f"{base_prompt} Provide detailed technical responses."
    elif user_role == "beginner":
        return f"{base_prompt} Explain concepts simply and avoid jargon."
    
    return base_prompt

agent = create_agent(
    model="gpt-5",
    tools=[web_search],
    middleware=[user_role_prompt],
    context_schema=Context
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Explain machine learning"}]},
    context={"user_role": "beginner"}
)
```

---

## 6. Mémoire conversationnelle (Short-term memory)

### 6.1 Avec InMemorySaver

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

agent = create_agent(
    model="gpt-5",
    tools=tools,
    system_prompt="You are a helpful assistant",
    checkpointer=checkpointer
)

# thread_id identifie une conversation
config = {"configurable": {"thread_id": "conversation_1"}}

# Premier message
response1 = agent.invoke(
    {"messages": [{"role": "user", "content": "My name is Alice"}]},
    config=config
)

# Deuxième message — l'agent se souvient du contexte
response2 = agent.invoke(
    {"messages": [{"role": "user", "content": "What's my name?"}]},
    config=config
)
# L'agent répondra "Alice"
```

### 6.2 État personnalisé (Custom State)

Pour stocker des informations supplémentaires au-delà des messages :

```python
from langchain.agents import AgentState, create_agent

# IMPORTANT : AgentState est un TypedDict, pas un Pydantic model
class CustomAgentState(AgentState):
    user_preferences: dict

agent = create_agent(
    model="gpt-5",
    tools=tools,
    state_schema=CustomAgentState
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "I prefer technical explanations"}],
    "user_preferences": {"style": "technical", "verbosity": "detailed"},
})
```

---

## 7. Sorties structurées (Structured Output)

### 7.1 Avec ToolStrategy (recommandé, fonctionne avec tous les modèles)

```python
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

class ContactInfo(BaseModel):
    name: str
    email: str
    phone: str

agent = create_agent(
    model="gpt-5-mini",
    tools=[search_tool],
    response_format=ToolStrategy(ContactInfo)
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Extract: John Doe, john@example.com, 555-1234"}]
})

# Accéder à la réponse structurée
contact = result["structured_response"]
print(contact.name)   # "John Doe"
print(contact.email)  # "john@example.com"
```

### 7.2 Avec ProviderStrategy (utilise les capacités natives du provider)

```python
from langchain.agents.structured_output import ProviderStrategy

agent = create_agent(
    model="gpt-5",
    response_format=ProviderStrategy(ContactInfo)
)
```

### 7.3 Avec dataclass (alternative à Pydantic)

```python
from dataclasses import dataclass
from langchain.agents.structured_output import ToolStrategy

@dataclass
class ResponseFormat:
    """Response schema for the agent."""
    summary: str
    confidence: float
    sources: list[str] | None = None

agent = create_agent(
    model="gpt-5",
    tools=tools,
    response_format=ToolStrategy(ResponseFormat)
)
```

---

## 8. Streaming

### 8.1 Streaming des étapes

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Search for AI news and summarize"}]},
    stream_mode="values"
):
    latest_message = chunk["messages"][-1]
    
    if latest_message.content:
        print(f"Agent: {latest_message.content}")
    elif latest_message.tool_calls:
        print(f"Calling tools: {[tc['name'] for tc in latest_message.tool_calls]}")
```

### 8.2 Streaming des tokens (pour affichage en temps réel)

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Write a poem"}]},
    stream_mode="messages"
):
    # Chaque chunk contient un fragment de la réponse
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

---

## 9. Middleware

Les middleware permettent de personnaliser le comportement de l'agent à différentes étapes.

### 9.1 Types de hooks disponibles

| Hook | Description |
|------|-------------|
| `@before_model` | Exécuté avant chaque appel au modèle |
| `@after_model` | Exécuté après chaque réponse du modèle |
| `@wrap_model_call` | Enveloppe l'appel au modèle (pour retry, logging, etc.) |
| `@wrap_tool_call` | Enveloppe l'exécution des outils |
| `@dynamic_prompt` | Génère le prompt système dynamiquement |

### 9.2 Exemple : Gestion des erreurs d'outils

```python
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage

@wrap_tool_call
def handle_tool_errors(request, handler):
    """Handle tool execution errors with custom messages."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool error: Please check your input. ({str(e)})",
            tool_call_id=request.tool_call["id"]
        )

agent = create_agent(
    model="gpt-5",
    tools=[search, calculator],
    middleware=[handle_tool_errors]
)
```

### 9.3 Exemple : Logging avant le modèle

```python
from langchain.agents.middleware import before_model
from langchain.agents import AgentState
from langgraph.runtime import Runtime

@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> dict | None:
    print(f"Calling model with {len(state['messages'])} messages")
    return None  # None = continuer normalement
```

### 9.4 Classe middleware complète

```python
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import AgentMiddleware
from typing import Any

class CustomState(AgentState):
    request_count: int

class LoggingMiddleware(AgentMiddleware):
    state_schema = CustomState
    
    def before_model(self, state: CustomState, runtime) -> dict[str, Any] | None:
        print(f"Request #{state.get('request_count', 0)}")
        return None
    
    def after_model(self, state: CustomState, runtime) -> dict[str, Any] | None:
        # Incrémenter le compteur
        return {"request_count": state.get("request_count", 0) + 1}

agent = create_agent(
    model="gpt-5",
    tools=tools,
    middleware=[LoggingMiddleware()]
)
```

---

## 10. RAG (Retrieval-Augmented Generation)

### 10.1 Créer un outil de retrieval

```python
from langchain.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Supposons que vector_store est déjà créé et indexé
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vector_store = FAISS.from_texts(texts, embeddings)

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=3)
    serialized = "\n\n".join(
        f"Source: {doc.metadata}\nContent: {doc.page_content}"
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs  # content, artifact

from langchain.agents import create_agent

agent = create_agent(
    model="gpt-5",
    tools=[retrieve_context],
    system_prompt="You have access to a tool that retrieves context. Use it to answer questions."
)
```

### 10.2 RAG avec catégorisation

```python
from typing import Literal

@tool
def retrieve_context(query: str, section: Literal["introduction", "methods", "results"]):
    """Retrieve information from a specific section of documents."""
    # Filtrer par section
    docs = vector_store.similarity_search(
        query, 
        k=3,
        filter={"section": section}
    )
    return "\n\n".join(doc.page_content for doc in docs)
```

---

## 11. Exemple complet : Agent météo de production

```python
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langchain.agents.structured_output import ToolStrategy
from langgraph.checkpoint.memory import InMemorySaver

# 1. Définir le prompt système
SYSTEM_PROMPT = """You are an expert weather forecaster.

You have access to two tools:
- get_weather_for_location: get weather for a specific location
- get_user_location: get the user's current location

If the user asks about "the weather" without specifying a location, 
use get_user_location first to find where they are."""

# 2. Définir le contexte
@dataclass
class Context:
    user_id: str

# 3. Définir les outils
@tool
def get_weather_for_location(city: str) -> str:
    """Get weather for a given city."""
    # En production, appeler une vraie API météo
    return f"Weather in {city}: Sunny, 22°C"

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """Get the user's current location."""
    user_id = runtime.context.user_id
    # En production, lookup dans une base de données
    locations = {"user_1": "Paris", "user_2": "London"}
    return locations.get(user_id, "Unknown")

# 4. Définir le format de réponse
@dataclass
class WeatherResponse:
    location: str
    temperature: str
    conditions: str
    recommendation: str | None = None

# 5. Configurer le modèle
model = init_chat_model("claude-sonnet-4-5-20250929", temperature=0)

# 6. Configurer la mémoire
checkpointer = InMemorySaver()

# 7. Créer l'agent
agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[get_weather_for_location, get_user_location],
    context_schema=Context,
    response_format=ToolStrategy(WeatherResponse),
    checkpointer=checkpointer
)

# 8. Utiliser l'agent
config = {"configurable": {"thread_id": "weather_chat_1"}}

response = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather like?"}]},
    config=config,
    context=Context(user_id="user_1")
)

print(response["structured_response"])
# WeatherResponse(
#     location="Paris",
#     temperature="22°C",
#     conditions="Sunny",
#     recommendation="Great day for a walk!"
# )
```

---

## 12. Cheat Sheet

```python
# === IMPORTS ===
from langchain.agents import create_agent, AgentState
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langchain.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain.agents.middleware import (
    before_model, after_model, wrap_model_call, 
    wrap_tool_call, dynamic_prompt, AgentMiddleware
)
from langchain.agents.structured_output import ToolStrategy, ProviderStrategy
from langgraph.checkpoint.memory import InMemorySaver

# === CRÉER UN AGENT ===
agent = create_agent(
    model="gpt-5",                    # Modèle (string ou instance)
    tools=[tool1, tool2],             # Liste d'outils
    system_prompt="...",              # Prompt système
    checkpointer=InMemorySaver(),     # Mémoire
    context_schema=MyContext,         # Schéma de contexte
    state_schema=MyState,             # État personnalisé
    response_format=ToolStrategy(X),  # Sortie structurée
    middleware=[middleware1],         # Middleware
)

# === INVOQUER ===
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Hello"}]},
    config={"configurable": {"thread_id": "123"}},
    context=MyContext(user_id="abc")
)

# === STREAMER ===
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Hello"}]},
    stream_mode="values"  # ou "messages"
):
    print(chunk["messages"][-1])
```

---

## 13. Ressources officielles

- Documentation LangChain : https://docs.langchain.com/oss/python/langchain/overview
- Documentation LangGraph : https://docs.langchain.com/oss/python/langgraph/overview
- Référence API : https://reference.langchain.com/python/langchain/agents/
