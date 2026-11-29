# LeadGenius : qualification intelligente des demandes commerciales

> Des agents IA orchestrés par LangGraph qui filtrent, comprennent et scorent les demandes clients entrantes, avant qu'elles n'arrivent sur le bureau d'un commercial.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/LLM-gpt--oss--120b%20via%20Groq-F55036)](https://groq.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-cache%20s%C3%A9mantique-orange)](https://www.trychroma.com)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)
![Statut](https://img.shields.io/badge/statut-prototype%20de%20hackathon-lightgrey)

![Dashboard LeadGenius](docs/screenshots/dashboard.png)

---

## Contexte

Projet réalisé en équipe de quatre lors d'un **hackathon d'une journée (janvier 2026)**, sur une problématique
proposée par **Adista**, opérateur de services informatiques et télécoms.

**Le problème** : une ESN reçoit chaque jour des demandes par formulaire ou par mail. Beaucoup sont vagues
(« je voudrais un devis cloud »), certaines ne la concernent pas, et certaines sont malveillantes. Les commerciaux
perdent du temps à trier, à relancer pour obtenir les informations manquantes et à deviner quelles demandes sont prioritaires.

**La réponse** : un assistant qui, pour chaque message :

1. **bloque les tentatives de prompt injection** (regex, puis validation par LLM) ;
2. **classe la pertinence** : `clair`, `peu clair` ou `non pertinent` ;
3. **liste les informations manquantes** et propose les questions à poser au client ;
4. **score la demande** : maturité (0-100), potentiel business, urgence ;
5. **propose une reformulation** exploitable directement par l'équipe commerciale.

Le client ne voit que la conversation. Le commercial dispose d'un dashboard interne avec l'analyse complète, exportable en Excel.

---

## Aperçu

| Demande analysée | Prompt injection bloquée |
|---|---|
| ![Demande analysée](docs/screenshots/dashboard.png) | ![Message bloqué](docs/screenshots/blocked.png) |

**Exemple de réponse de l'API :**

```json
{
  "ai_response": "Combien d'utilisateurs sont concernés ?\nQuel est votre budget estimé ?",
  "relevance": "peu_clair",
  "relevance_reason": "Demande de cloud pertinente mais sans volumétrie ni contexte technique.",
  "raw_data": {
    "is_safe": true,
    "maturity_score": 45,
    "business_potential": "moyen",
    "urgency": "faible",
    "missing_info": ["Nombre d'utilisateurs", "Budget estimé"],
    "suggested_reformulation": "Je souhaite un devis pour une solution cloud pour 50 utilisateurs..."
  }
}
```

---

## Architecture

```mermaid
flowchart LR
    U([Message client]) --> S[security<br/>regex + LLM]
    S -- sûr --> R[relevant<br/>pertinence]
    S -- suspect --> B[blocked]
    R -- clair / peu clair --> C[criteria<br/>infos manquantes]
    R -- non pertinent --> B
    R -. cache hit .-> E([Fin])
    C --> SC[scores<br/>maturité, potentiel, urgence]
    SC --> K[save_to_cache]
    K --> E
    B --> E
```

- **Orchestration** : un `StateGraph` LangGraph dont chaque nœud est un agent spécialisé. L'état est partagé
  entre les nœuds, et un `MemorySaver` conserve l'historique d'une conversation par `thread_id`.
- **LLM** : `openai/gpt-oss-120b` via l'API Groq (offre gratuite suffisante pour tester). Le hackathon utilisait
  Llama 3.3 70B, retiré depuis par Groq ; tout modèle de chat Groq fonctionne via `GROQ_MODEL`.
- **Cache sémantique (optionnel)** : ChromaDB et embeddings locaux `all-MiniLM-L6-v2`. Une demande très proche
  d'une demande déjà traitée (similarité cosinus ≥ 0,85) renvoie l'analyse en cache : seul le contrôle de sécurité
  est rejoué, les agents d'analyse et de scoring ne sont pas rappelés.
- **API** : FastAPI expose le graphe ; **interface** : Streamlit appelle l'API.

```
LeadGenius/
├── graph.py            # Workflow LangGraph : agents, routage, état
├── db.py               # Cache sémantique ChromaDB
├── api.py              # API FastAPI
├── app.py              # Dashboard Streamlit
├── tests/              # Tests pytest (LLM simulé, sans clé API)
├── docs/               # Guides LangChain / LangGraph rédigés pendant le hackathon
├── .env.example        # Variables de configuration
└── requirements.txt
```

---

## Installation

**Prérequis** : Python 3.10 ou plus, et une clé API Groq gratuite ([console.groq.com/keys](https://console.groq.com/keys)).

```bash
git clone https://github.com/KioshiEagle/LeadGenius.git
cd LeadGenius

python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # puis renseigner GROQ_API_KEY dans .env
```

### Configuration

| Variable | Défaut | Rôle |
|---|---|---|
| `GROQ_API_KEY` | (obligatoire) | Clé API Groq |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Modèle utilisé |
| `COMPANY_DESCRIPTION` | `une entreprise de services numériques (ESN)` | Entreprise décrite dans les prompts |
| `ENABLE_CACHE` | `false` | Active le cache sémantique ChromaDB |
| `CACHE_SIMILARITY_THRESHOLD` | `0.85` | Seuil de similarité pour réutiliser une réponse |
| `LEADGENIUS_API_URL` | `http://127.0.0.1:8000/` | URL de l'API appelée par Streamlit |

---

## Utilisation

```bash
# Terminal 1 : API
uvicorn api:app --reload --port 8000

# Terminal 2 : dashboard
streamlit run app.py
```

Puis ouvrir [http://localhost:8501](http://localhost:8501). La documentation interactive de l'API est sur
[http://localhost:8000/docs](http://localhost:8000/docs).

Appel direct de l'API :

```bash
curl -X POST "http://localhost:8000/new_thread?message=Je%20voudrais%20un%20devis%20cloud"
```

Démonstration en ligne de commande, sans interface : `python graph.py`.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Les tests remplacent le LLM par un faux modèle et ChromaDB par des mocks : ils tournent en moins d'une seconde,
sans clé API ni réseau. Ils couvrent le blocage des prompt injections, le parcours complet du graphe, la
normalisation des scores, le blocage des demandes hors sujet, l'isolation entre requêtes et le cache.

---

## Sécurité et limites

La détection de prompt injection est une **première ligne de défense de démonstration**, pas une protection complète :

- **Regex** : rapides et sans coût, mais contournables (paraphrase, autre langue, encodage, homoglyphes). Elles
  produisent aussi des faux positifs : le motif `hack|exploit` bloque une demande légitime comme « audit de
  sécurité contre les exploits ».
- **Validation par LLM** : le modèle qui juge la sécurité peut lui-même être manipulé par le message analysé.
  En cas d'erreur ou de doute, le système bloque (*fail closed*).
- **Isolation** : le message client est injecté dans des prompts délimités, mais sans séparation stricte
  système / utilisateur. Une version de production utiliserait des messages de rôle distincts et un classifieur dédié.
- **Prototype** : historique de conversation en mémoire (perdu au redémarrage), API sans authentification ni
  limitation de débit, à ne pas exposer sur Internet en l'état.
- **Scores** : maturité, potentiel et urgence sont des estimations du LLM, sans données historiques. Ce sont des aides au tri, pas des décisions.

---

## Équipe

Projet réalisé par **Alexis Borne**, **Arthur Saltel**, **Robin Petit** et **Jean-Charles Vente**.

Ma contribution (Jean-Charles) : première version du dashboard Streamlit, export Excel du rapport agent,
gestion des dépendances, et les guides LangChain / LangGraph ([docs/](docs/)) qui ont servi de référence à l'équipe.
Après le hackathon, j'ai remis le projet au propre pour cette publication : configuration par variables d'environnement,
cache sémantique réactivé, correction de l'isolation entre requêtes, ajout de tests.

## Licence

[MIT](LICENSE)
