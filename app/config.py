"""
Configuración centralizada del RAG Service.
Usa pydantic-settings para cargar variables de entorno.
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # NVIDIA API - para LLM y Embeddings
    nvidia_api_key: str
    nvidia_llm_model: str = "meta/llama-3.3-70b-instruct"
    nvidia_embed_model: str = "nvidia/nv-embedqa-e5-v5"
    
    # OpenAI (opcional, legacy)
    openai_api_key: Optional[str] = None
    
    # Anthropic (opcional, fallback)
    anthropic_api_key: Optional[str] = None

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "legislacion_chilena_nvidia"  # Nueva colección para NVIDIA embeddings

    # RAG config
    rag_top_k: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 100
    
    # Embedding dimension (NVIDIA = 1024, OpenAI = 1536)
    embedding_dimension: int = 1024
    
    # LLM provider: "nvidia" | "anthropic"
    llm_provider: str = "nvidia"
    
    # Embedding provider: "nvidia" | "openai"
    embedding_provider: str = "nvidia"
    
    # PostgreSQL para persistencia de hashes
    database_url: str = "postgresql://n8n_user:n8n_password_local@localhost:5434/legaldeuda_db"
    
    # Monitoreo automático de leyes
    resend_api_key: str = ""
    admin_email: str = ""
    monitor_hora: int = 7  # Hora del día (Chile) para ejecutar el monitoreo
    
    # Stats del sistema de aprendizaje
    stats_min_sample: int = 10  # Mínimo de casos para considerar stats significativas
    enable_real_stats: bool = True  # Feature flag para inyección de stats en prompts
    
    # Seguimiento de outcomes
    seguimiento_hora: int = 10  # Hora del día (Chile) para enviar emails de seguimiento
    
    # Casos citables (RAG dual)
    casos_collection: str = "casos_citables"  # Colección de Qdrant para casos
    enable_case_rag: bool = False  # Feature flag para dual RAG (legislación + casos)
    min_casos_threshold: int = 10  # Mínimo de casos para inyectar en prompt
    max_casos_prompt: int = 3  # Máximo de casos a incluir en prompt
    caso_min_rating: int = 4  # Rating mínimo para considerar caso citable
    caso_min_quita: int = 50  # Quita mínima (%) para considerar caso citable

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
