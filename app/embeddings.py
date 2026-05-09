"""
Embeddings con NVIDIA API.

Implementa la interfaz de LangChain para usar NVIDIA embeddings
en lugar de OpenAI.
"""
import httpx
from typing import List
from langchain.embeddings.base import Embeddings

from app.config import settings


class NvidiaEmbeddings(Embeddings):
    """
    Embeddings usando NVIDIA API.
    Modelo: nvidia/nv-embedqa-e5-v5 (dimensión 1024)
    """
    
    def __init__(self):
        self.api_key = settings.nvidia_api_key
        self.model = settings.nvidia_embed_model
        self.api_url = "https://integrate.api.nvidia.com/v1/embeddings"
    
    def _call_api(self, texts: List[str], input_type: str = "passage") -> List[List[float]]:
        """Llama a la API de NVIDIA para obtener embeddings."""
        with httpx.Client(timeout=60) as client:
            response = client.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "input": texts,
                    "input_type": input_type,
                }
            )
            response.raise_for_status()
            data = response.json()
            
            # Ordenar por índice para mantener el orden
            embeddings = sorted(data["data"], key=lambda x: x["index"])
            return [e["embedding"] for e in embeddings]
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Genera embeddings para una lista de documentos.
        Usa input_type="passage" para documentos.
        """
        # NVIDIA API tiene límite de batch, procesamos en chunks de 50
        all_embeddings = []
        batch_size = 50
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self._call_api(batch, input_type="passage")
            all_embeddings.extend(embeddings)
            
        return all_embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """
        Genera embedding para una consulta.
        Usa input_type="query" para consultas.
        """
        embeddings = self._call_api([text], input_type="query")
        return embeddings[0]
