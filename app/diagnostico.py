"""
Motor de diagnóstico RAG.

Este es el corazón del sistema:
1. Construye consulta desde el formulario
2. Busca contexto legal en Qdrant (búsqueda semántica)
3. Llama a Claude con el contexto
4. Parsea y retorna el JSON estructurado
"""
import json
import re
from langchain_openai import OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_qdrant import QdrantVectorStore
from langchain.schema import HumanMessage
from qdrant_client import QdrantClient

from app.config import settings
from app.prompts import SYSTEM_PROMPT, construir_consulta


def _get_vector_store():
    """Retorna el vector store para búsqueda semántica."""
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=settings.openai_api_key
    )
    client = QdrantClient(url=settings.qdrant_url)

    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
        embedding=embeddings
    )


def _get_llm():
    """Retorna el LLM configurado (Claude Sonnet)."""
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        api_key=settings.anthropic_api_key,
        temperature=0,
        max_tokens=2000
    )


async def generar_diagnostico(formulario: dict) -> dict:
    """
    Flujo completo del diagnóstico RAG.

    Args:
        formulario: Datos del deudor desde el wizard

    Returns:
        Dict con perfil_interno, parte_gratuita, parte_paga, fuentes_legales
    """

    # Paso 1 — Construir la consulta en lenguaje natural
    consulta = construir_consulta(formulario)

    # Paso 2 — Búsqueda semántica en Qdrant
    store = _get_vector_store()
    docs_relevantes = store.similarity_search(
        query=consulta,
        k=settings.rag_top_k
    )

    # Construir el contexto con los fragmentos recuperados
    contexto = "\n\n---\n\n".join([
        f"[Fuente: {doc.metadata.get('fuente', 'legislación chilena')}]\n{doc.page_content}"
        for doc in docs_relevantes
    ])

    # Paso 3 — Llamar a Claude con el contexto legal
    llm = _get_llm()
    prompt_con_contexto = SYSTEM_PROMPT.format(
        contexto=contexto,
        situacion=consulta
    )

    respuesta = llm.invoke([
        HumanMessage(content=prompt_con_contexto)
    ])

    # Paso 4 — Parsear el JSON de respuesta
    resultado = _parse_json_response(respuesta.content)

    # Agregar metadata de fuentes usadas
    resultado["fuentes_legales"] = list(set([
        doc.metadata.get("fuente", "legislación chilena")
        for doc in docs_relevantes
    ]))

    return resultado


def _parse_json_response(content: str) -> dict:
    """
    Parsea la respuesta de Claude a JSON.
    Incluye fallbacks para casos donde el JSON no está limpio.
    """
    # Intento 1: parsear directo
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Intento 2: extraer JSON del texto (por si hay texto antes/después)
    match = re.search(r'\{.*\}', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Intento 3: limpiar backticks de markdown
    cleaned = content.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]

    try:
        return json.loads(cleaned.strip())
    except json.JSONDecodeError:
        raise ValueError(f"Claude no devolvió JSON válido: {content[:500]}")
