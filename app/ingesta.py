"""
Pipeline de ingestión de documentos legales.

Replica exactamente los nodos de n8n:
- HTTP Request → HTML Parser → Text Splitter → Embeddings → Qdrant
- Read File → PDF Loader → Text Splitter → Embeddings → Qdrant
"""
import httpx
from pathlib import Path
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.document_loaders import PyPDFLoader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.config import settings


def _get_embeddings():
    """Retorna el modelo de embeddings (mismo que usaba n8n)."""
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=settings.openai_api_key
    )


def _get_splitter():
    """Retorna el text splitter con la misma configuración que n8n."""
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )


def _get_qdrant_store(embeddings):
    """Retorna el vector store conectado a la colección existente."""
    client = QdrantClient(url=settings.qdrant_url)

    # Crear colección si no existe
    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
        )

    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
        embedding=embeddings
    )


async def ingestar_url(url: str) -> dict:
    """
    Ingesta un documento desde una URL web.

    Replica del flujo n8n:
    HTTP Request → HTML Parser → Text Splitter → Embeddings → Qdrant
    """
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(url)
        response.raise_for_status()

    # Parsear HTML y extraer texto limpio
    soup = BeautifulSoup(response.text, "html.parser")

    # Remover elementos no relevantes
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    texto = soup.get_text(separator="\n", strip=True)

    if not texto.strip():
        return {"error": "No se pudo extraer texto de la URL", "url": url}

    # Trocear y almacenar
    splitter = _get_splitter()
    docs = splitter.create_documents(
        texts=[texto],
        metadatas=[{"fuente": url, "tipo": "web"}]
    )

    embeddings = _get_embeddings()
    store = _get_qdrant_store(embeddings)
    store.add_documents(docs)

    return {
        "url": url,
        "chunks": len(docs),
        "estado": "ok"
    }


async def ingestar_pdf(ruta_pdf: str) -> dict:
    """
    Ingesta un documento PDF.

    Replica del flujo n8n para PDFs:
    Read File → PDF Loader → Text Splitter → Embeddings → Qdrant
    """
    path = Path(ruta_pdf)
    if not path.exists():
        return {"error": f"Archivo no encontrado: {ruta_pdf}"}

    loader = PyPDFLoader(str(path))
    pages = loader.load()

    splitter = _get_splitter()
    docs = splitter.split_documents(pages)

    # Agregar metadata
    for doc in docs:
        doc.metadata["fuente"] = path.name
        doc.metadata["tipo"] = "pdf"

    embeddings = _get_embeddings()
    store = _get_qdrant_store(embeddings)
    store.add_documents(docs)

    return {
        "archivo": path.name,
        "paginas": len(pages),
        "chunks": len(docs),
        "estado": "ok"
    }


def get_collection_stats() -> dict:
    """Retorna estadísticas de la colección de Qdrant."""
    client = QdrantClient(url=settings.qdrant_url)

    if not client.collection_exists(settings.qdrant_collection):
        return {"error": "La colección no existe", "collection": settings.qdrant_collection}

    info = client.get_collection(settings.qdrant_collection)

    return {
        "collection": settings.qdrant_collection,
        "vectors_count": info.vectors_count,
        "points_count": info.points_count,
        "status": info.status.value,
    }
