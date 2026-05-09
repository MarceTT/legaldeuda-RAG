"""
Motor de diagnóstico RAG.

Este es el corazón del sistema:
1. Construye consulta desde el formulario
2. Busca contexto legal en Qdrant (búsqueda semántica)
3. Llama al LLM (NVIDIA o Claude) con el contexto
4. Parsea y retorna el JSON estructurado
"""
import json
import re
import httpx
import asyncio
from typing import AsyncGenerator
from langchain_qdrant import QdrantVectorStore
from langchain.schema import HumanMessage
from qdrant_client import QdrantClient

from app.config import settings
from app.prompts import SYSTEM_PROMPT, construir_consulta, format_stats_block, format_casos_block
from app.embeddings import NvidiaEmbeddings
from app.stats import get_stats_por_perfil
from app.casos import get_casos_similares


def _get_embeddings():
    """Retorna el modelo de embeddings según la configuración."""
    if settings.embedding_provider == "nvidia":
        return NvidiaEmbeddings()
    else:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=settings.openai_api_key
        )


def _get_vector_store():
    """Retorna el vector store para búsqueda semántica."""
    embeddings = _get_embeddings()
    client = QdrantClient(url=settings.qdrant_url)

    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
        embedding=embeddings
    )


async def _call_nvidia_llm(prompt: str) -> str:
    """
    Llama al LLM de NVIDIA via su API compatible con OpenAI.
    """
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.nvidia_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.nvidia_llm_model,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0,
                "max_tokens": 4000,
            }
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


async def _call_anthropic_llm(prompt: str) -> str:
    """
    Llama a Claude de Anthropic (fallback).
    """
    from langchain_anthropic import ChatAnthropic
    
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        api_key=settings.anthropic_api_key,
        temperature=0,
        max_tokens=2000
    )
    respuesta = llm.invoke([HumanMessage(content=prompt)])
    return respuesta.content


def _get_rango_monto(monto_str: str) -> str | None:
    """Convert monto string to rango category for casos filtering."""
    try:
        # Remove non-numeric chars and parse
        monto_clean = ''.join(c for c in monto_str if c.isdigit())
        if not monto_clean:
            return None
        monto = int(monto_clean)
        
        if monto < 1_000_000:
            return "menos_1m"
        elif monto < 5_000_000:
            return "1m_5m"
        elif monto < 10_000_000:
            return "5m_10m"
        else:
            return "mas_10m"
    except (ValueError, TypeError):
        return None


async def generar_diagnostico(formulario: dict) -> dict:
    """
    Flujo completo del diagnóstico RAG con dual retrieval.

    Args:
        formulario: Datos del deudor desde el wizard

    Returns:
        Dict con perfil_interno, parte_gratuita, parte_paga, fuentes_legales
    """

    # Paso 1 — Construir la consulta en lenguaje natural
    consulta = construir_consulta(formulario)

    # Paso 2 — Búsqueda semántica dual: legislación + casos (DUAL-1, DUAL-2)
    print(f"[RAG] Buscando en colección: {settings.qdrant_collection}")
    
    # Extract info for filtering
    tipo_deuda = formulario.get("tipo_deuda")
    monto_str = formulario.get("monto", "")
    rango_monto = _get_rango_monto(monto_str)
    
    # Parallel retrieval: legislación y casos (DUAL-2)
    async def get_legislacion():
        store = _get_vector_store()
        return store.similarity_search(query=consulta, k=settings.rag_top_k)
    
    async def get_casos_with_timeout():
        """Retrieve casos with 500ms timeout (DUAL-3, DUAL-5)."""
        if not settings.enable_case_rag:
            return []
        try:
            return await asyncio.wait_for(
                get_casos_similares(
                    consulta=consulta,
                    tipo_deuda=tipo_deuda,
                    rango_monto=rango_monto,
                    limit=settings.max_casos_prompt
                ),
                timeout=0.5  # 500ms timeout (DUAL-3)
            )
        except asyncio.TimeoutError:
            print("[RAG] Casos retrieval timed out (>500ms), continuing without casos")
            return []
        except Exception as e:
            print(f"[RAG] Error retrieving casos: {e}")
            return []
    
    # Run both in parallel
    docs_relevantes, casos_similares = await asyncio.gather(
        get_legislacion(),
        get_casos_with_timeout()
    )
    
    print(f"[RAG] Encontrados {len(docs_relevantes)} documentos de legislación")
    if casos_similares:
        print(f"[RAG] Encontrados {len(casos_similares)} casos citables similares")

    # Construir el contexto con los fragmentos recuperados
    contexto = "\n\n---\n\n".join([
        f"[Fuente: {doc.metadata.get('fuente', 'legislación chilena')}]\n{doc.page_content}"
        for doc in docs_relevantes
    ])

    # Paso 3 — Obtener stats reales si están habilitadas
    stats_block = ""
    stats_data = None
    if settings.enable_real_stats:
        stats_data = await get_stats_por_perfil(tipo_deuda=tipo_deuda)
        stats_block = format_stats_block(stats_data)
        if stats_block:
            print(f"[RAG] Stats inyectadas: {stats_data.get('total_casos')} casos similares")
        else:
            print("[RAG] Stats no inyectadas (muestra insuficiente o no disponibles)")
    
    # Paso 3.5 — Formatear casos citables (si hay suficientes)
    casos_block = format_casos_block(casos_similares)
    if casos_block:
        print(f"[RAG] Casos citables inyectados: {len(casos_similares)} casos")
    
    # Paso 4 — Construir el prompt completo
    prompt_con_contexto = SYSTEM_PROMPT.format(
        contexto=contexto,
        situacion=consulta,
        stats_reales=stats_block,
        casos_citables=casos_block,
    )

    # Paso 5 — Llamar al LLM según el provider configurado
    if settings.llm_provider == "nvidia":
        print(f"[RAG] Using NVIDIA LLM: {settings.nvidia_llm_model}")
        respuesta_content = await _call_nvidia_llm(prompt_con_contexto)
    else:
        print("[RAG] Using Anthropic Claude")
        respuesta_content = await _call_anthropic_llm(prompt_con_contexto)

    # Paso 6 — Parsear el JSON de respuesta
    resultado = _parse_json_response(respuesta_content)

    # Agregar metadata de fuentes usadas
    resultado["fuentes_legales"] = list(set([
        doc.metadata.get("fuente", "legislación chilena")
        for doc in docs_relevantes
    ]))
    
    # Agregar info del modelo usado
    resultado["modelo_usado"] = settings.nvidia_llm_model if settings.llm_provider == "nvidia" else "claude-sonnet-4"
    resultado["embedding_provider"] = settings.embedding_provider
    
    # Agregar info de stats si se usaron
    if stats_data and stats_data.get("muestra_suficiente"):
        resultado["stats_usadas"] = {
            "total_casos": stats_data.get("total_casos"),
            "tasa_exito": stats_data.get("tasa_exito"),
        }
    
    # Agregar info de casos citables si se usaron
    if casos_similares:
        resultado["casos_citables_usados"] = len(casos_similares)

    return resultado


def _parse_json_response(content: str) -> dict:
    """
    Parsea la respuesta del LLM a JSON.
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
        raise ValueError(f"LLM no devolvió JSON válido: {content[:500]}")


def _format_sse_event(event_type: str, data: dict) -> str:
    """Format data as a Server-Sent Event."""
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def generar_diagnostico_streaming(formulario: dict) -> AsyncGenerator[str, None]:
    """
    Streaming version of generar_diagnostico with dual RAG.
    
    Yields SSE events with progress updates:
    - step 1: normalizing (validating input)
    - step 2: classifying (classifying debt profile)
    - step 3: searching (RAG search in Qdrant - legislación + casos)
    - step 4: generating (LLM generating response)
    - step 5: complete (done, includes full response)
    
    On error, yields an error event and stops.
    """
    try:
        # Step 1: Normalizing/Validating input
        yield _format_sse_event("step", {
            "step": 1, 
            "status": "normalizing",
            "message": "Validando datos del formulario"
        })
        await asyncio.sleep(0.3)  # Small delay for UX
        
        # Build the query from the form data
        consulta = construir_consulta(formulario)
        
        # Step 2: Classifying debt profile
        yield _format_sse_event("step", {
            "step": 2,
            "status": "classifying", 
            "message": "Clasificando perfil de deuda"
        })
        await asyncio.sleep(0.2)
        
        # Extract info for filtering
        tipo_deuda = formulario.get("tipo_deuda")
        monto_str = formulario.get("monto", "")
        rango_monto = _get_rango_monto(monto_str)
        
        # Step 3: RAG search in Qdrant (dual: legislación + casos)
        yield _format_sse_event("step", {
            "step": 3,
            "status": "searching",
            "message": f"Buscando en colección: {settings.qdrant_collection}"
        })
        
        # Parallel retrieval: legislación y casos
        async def get_legislacion():
            store = _get_vector_store()
            return store.similarity_search(query=consulta, k=settings.rag_top_k)
        
        async def get_casos_with_timeout():
            if not settings.enable_case_rag:
                return []
            try:
                return await asyncio.wait_for(
                    get_casos_similares(
                        consulta=consulta,
                        tipo_deuda=tipo_deuda,
                        rango_monto=rango_monto,
                        limit=settings.max_casos_prompt
                    ),
                    timeout=0.5
                )
            except asyncio.TimeoutError:
                return []
            except Exception:
                return []
        
        docs_relevantes, casos_similares = await asyncio.gather(
            get_legislacion(),
            get_casos_with_timeout()
        )
        
        # Emit found count
        message = f"Encontrados {len(docs_relevantes)} documentos"
        if casos_similares:
            message += f" + {len(casos_similares)} casos similares"
        
        yield _format_sse_event("step", {
            "step": 3,
            "status": "searching",
            "message": message,
            "found": len(docs_relevantes),
            "casos_found": len(casos_similares)
        })
        
        # Build context from retrieved documents
        contexto = "\n\n---\n\n".join([
            f"[Fuente: {doc.metadata.get('fuente', 'legislación chilena')}]\n{doc.page_content}"
            for doc in docs_relevantes
        ])
        
        # Fetch real stats if enabled
        stats_block = ""
        stats_data = None
        if settings.enable_real_stats:
            stats_data = await get_stats_por_perfil(tipo_deuda=tipo_deuda)
            stats_block = format_stats_block(stats_data)
        
        # Format casos citables
        casos_block = format_casos_block(casos_similares)
        
        # Step 4: LLM generating response
        yield _format_sse_event("step", {
            "step": 4,
            "status": "generating",
            "message": f"Generando diagnóstico con {settings.nvidia_llm_model if settings.llm_provider == 'nvidia' else 'Claude'}"
        })
        
        # Build the full prompt
        prompt_con_contexto = SYSTEM_PROMPT.format(
            contexto=contexto,
            situacion=consulta,
            stats_reales=stats_block,
            casos_citables=casos_block,
        )
        
        # Call the LLM
        if settings.llm_provider == "nvidia":
            respuesta_content = await _call_nvidia_llm(prompt_con_contexto)
        else:
            respuesta_content = await _call_anthropic_llm(prompt_con_contexto)
        
        # Parse the response
        resultado = _parse_json_response(respuesta_content)
        
        # Add metadata
        resultado["fuentes_legales"] = list(set([
            doc.metadata.get("fuente", "legislación chilena")
            for doc in docs_relevantes
        ]))
        resultado["modelo_usado"] = settings.nvidia_llm_model if settings.llm_provider == "nvidia" else "claude-sonnet-4"
        resultado["embedding_provider"] = settings.embedding_provider
        
        # Add stats info if used
        if stats_data and stats_data.get("muestra_suficiente"):
            resultado["stats_usadas"] = {
                "total_casos": stats_data.get("total_casos"),
                "tasa_exito": stats_data.get("tasa_exito"),
            }
        
        # Add casos info if used
        if casos_similares:
            resultado["casos_citables_usados"] = len(casos_similares)
        
        # Step 5: Complete
        yield _format_sse_event("complete", resultado)
        
    except ValueError as e:
        # JSON parsing error
        yield _format_sse_event("error", {
            "step": 5,
            "status": "error",
            "message": str(e),
            "type": "parse_error"
        })
    except Exception as e:
        # General error
        yield _format_sse_event("error", {
            "step": 0,
            "status": "error", 
            "message": str(e),
            "type": "general_error"
        })
