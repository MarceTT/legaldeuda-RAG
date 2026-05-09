"""
Configuración centralizada del RAG Service.
Usa pydantic-settings para cargar variables de entorno.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # APIs
    openai_api_key: str
    anthropic_api_key: str

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "legislacion_chilena"

    # RAG config
    rag_top_k: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 100

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
