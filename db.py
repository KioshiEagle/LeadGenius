import chromadb
from chromadb.utils import embedding_functions
import hashlib
from typing import Optional


class VectorRequestCache:
    def __init__(self, collection_name: str = "chat_history"):
        """
        Initialise une base de données vectorielle locale avec ChromaDB.
        Utilise SentenceTransformer localement (gratuit, pas d'API).
        """
        # Client persistant : les données sont sauvegardées dans le dossier ./chroma_db
        self.client = chromadb.PersistentClient(path="./chroma_db")
        
        # Utiliser SentenceTransformer localement (gratuit et rapide)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"  # Modèle léger et efficace
        )
        
        # Création ou récupération de la collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}  # Utilise la distance cosinus
        )

    def add_interaction(self, user_query: str, ai_response: str) -> None:
        """Sauvegarde le message d'entrée (vectorisé automatiquement) et la réponse."""
        # Création d'un ID unique basé sur le contenu de la question
        id_hash = hashlib.md5(user_query.encode()).hexdigest()
        
        # Vérifier si l'ID existe déjà pour éviter les doublons
        try:
            existing = self.collection.get(ids=[id_hash])
            if existing and existing['ids']:
                return  # Déjà présent
        except Exception:
            pass
        
        self.collection.add(
            documents=[user_query],                # Le texte à vectoriser et indexer
            metadatas=[{"response": ai_response}], # Les métadonnées à stocker (la réponse)
            ids=[id_hash]
        )

    def get_cached_response(self, query: str, similarity_threshold: float = 0.8) -> tuple[Optional[str], float]:
        """
        Cherche dans la base si une question similaire existe.
        Retourne (réponse, similarité) si trouvé, (None, 0.0) sinon.
        """
        # Vérifier si la collection est vide
        if self.collection.count() == 0:
            return None, 0.0
        
        results = self.collection.query(
            query_texts=[query],
            n_results=1
        )
        
        # Vérification si un résultat a été trouvé
        if not results['distances'] or not results['distances'][0]:
            return None, 0.0
            
        distance = results['distances'][0][0]
        similarity = 1.0 - distance  # Convertir distance en similarité
        
        # En distance Cosine (ChromaDB) : 0 = identique, 1 = orthogonal, 2 = opposé.
        # Conversion du seuil de "similarité" (ex: 0.8) en seuil de "distance" (ex: 0.2)
        distance_limit = 1.0 - similarity_threshold
        
        if distance <= distance_limit:
            return results['metadatas'][0][0]['response'], similarity
            
        return None, similarity