"""
Casos Citables — Anonymization, Vectorization and Retrieval.

This module handles:
1. Anonymization of successful outcomes (PII removal, rounding)
2. Vectorization into Qdrant collection 'casos_citables'
3. Retrieval of similar cases for prompt injection
"""
import re
from typing import Optional
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue

from app.config import settings
from app.embeddings import NvidiaEmbeddings
from app.database import _pool
from app.ingesta import ensure_casos_collection_exists


# ══════════════════════════════════════════════════════════════
# ELIGIBILITY CHECK
# ══════════════════════════════════════════════════════════════

def is_caso_eligible(outcome: dict) -> bool:
    """
    Check if an outcome is eligible to become a caso citable.
    
    VEC-1: resultado=EXITOSO, rating>=4, quita_obtenida>=50
    """
    if outcome.get("resultado") != "EXITOSO":
        return False
    
    rating = outcome.get("rating")
    if rating is None or rating < settings.caso_min_rating:
        return False
    
    quita = outcome.get("quita_obtenida")
    if quita is None or quita < settings.caso_min_quita:
        return False
    
    return True


# ══════════════════════════════════════════════════════════════
# ANONYMIZATION (PRI-1, PRI-2, PRI-3, PRI-4)
# ══════════════════════════════════════════════════════════════

def _round_to_nearest(value: float, nearest: int) -> int:
    """Round a value to the nearest multiple."""
    return round(value / nearest) * nearest


def _get_rango_monto(monto: int) -> str:
    """Map monto to range category."""
    if monto < 1_000_000:
        return "menos_1m"
    elif monto < 5_000_000:
        return "1m_5m"
    elif monto < 10_000_000:
        return "5m_10m"
    else:
        return "mas_10m"


def _scrub_pii(text: str) -> str:
    """
    Remove PII from text (PRI-1, PRI-4).
    - Emails
    - Phone numbers (Chilean format)
    - RUT (Chilean ID)
    - Names (common patterns)
    """
    if not text:
        return ""
    
    # Remove emails
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
    
    # Remove Chilean phone numbers (+56, 9xxxx, etc)
    text = re.sub(r'(\+?56)?[\s.-]?9[\s.-]?\d{4}[\s.-]?\d{4}', '[TELEFONO]', text)
    text = re.sub(r'\b\d{9}\b', '[TELEFONO]', text)  # 9 digit phone
    
    # Remove RUT (Chilean ID): XX.XXX.XXX-X or XXXXXXXX-X
    text = re.sub(r'\b\d{1,2}\.?\d{3}\.?\d{3}-?[\dkK]\b', '[RUT]', text)
    
    # Remove common name patterns (capitalized words that look like names)
    # This is conservative - only removes obvious patterns like "mi nombre es Juan"
    text = re.sub(r'(?i)(mi nombre es|me llamo|soy)\s+[A-Z][a-záéíóú]+(\s+[A-Z][a-záéíóú]+)?', r'\1 [NOMBRE]', text)
    
    return text.strip()


def anonymize_outcome(outcome: dict, diagnostico: dict) -> dict:
    """
    Anonymize an outcome for vectorization.
    
    Returns a dict ready for Qdrant payload with:
    - caso_texto: Anonymized narrative for embedding
    - Metadata fields for filtering
    
    PRI-2: Montos rounded to nearest 100k
    PRI-3: Tiempos rounded to nearest 5 days
    """
    # Get original values
    monto = diagnostico.get("montoDeuda") or diagnostico.get("monto_deuda") or 0
    tipo_deuda = diagnostico.get("tipoDeuda") or diagnostico.get("tipo_deuda") or "desconocido"
    alternativa = outcome.get("alternativa_usada") or outcome.get("alternativaUsada") or "no_especificada"
    quita = outcome.get("quita_obtenida") or outcome.get("quitaObtenida") or 0
    tiempo = outcome.get("tiempo_resolucion") or outcome.get("tiempoResolucion") or 0
    salida_dicom = outcome.get("salida_dicom") or outcome.get("salidaDicom") or False
    comentario = outcome.get("comentario") or ""
    
    # Apply anonymization rules
    monto_rounded = _round_to_nearest(monto, 100_000)  # PRI-2
    rango_monto = _get_rango_monto(monto)
    quita_rounded = _round_to_nearest(quita, 5)  # Round to 5%
    tiempo_rounded = _round_to_nearest(tiempo, 5) if tiempo else 0  # PRI-3
    comentario_scrubbed = _scrub_pii(comentario)  # PRI-1, PRI-4
    
    # Build narrative text for embedding
    caso_texto = f"""Caso de deuda {tipo_deuda} por aproximadamente ${monto_rounded:,} CLP.
El usuario utilizó la alternativa de {alternativa}.
Resultado: logró una quita del {quita_rounded}% sobre la deuda original.
Tiempo de resolución: aproximadamente {tiempo_rounded} días.
Salida de DICOM: {"Sí" if salida_dicom else "No"}.
{f"Comentario: {comentario_scrubbed}" if comentario_scrubbed else ""}""".strip()
    
    return {
        "caso_texto": caso_texto,
        "tipo_deuda": tipo_deuda,
        "rango_monto": rango_monto,
        "alternativa_usada": alternativa,
        "quita_lograda": quita_rounded,
        "tiempo_dias": tiempo_rounded,
        "salida_dicom": salida_dicom,
    }


# ══════════════════════════════════════════════════════════════
# VECTORIZATION PIPELINE
# ══════════════════════════════════════════════════════════════

async def get_outcome_with_diagnostico(outcome_id: str) -> Optional[dict]:
    """
    Fetch outcome and associated diagnostico from database.
    """
    if not _pool:
        print("[Casos] No database connection")
        return None
    
    try:
        async with _pool.acquire() as conn:
            row = await conn.fetchrow("""
                SELECT 
                    o.id, o.resultado, o."alternativaUsada", o."quitaObtenida",
                    o."tiempoResolucion", o."salidaDicom", o.comentario, o.rating,
                    d."tipoDeuda", d."montoDeuda"
                FROM "Outcome" o
                JOIN "Diagnostico" d ON o."diagnosticoId" = d.id
                WHERE o.id = $1
            """, outcome_id)
            
            if not row:
                return None
            
            return {
                "outcome": {
                    "id": row["id"],
                    "resultado": row["resultado"],
                    "alternativa_usada": row["alternativaUsada"],
                    "quita_obtenida": row["quitaObtenida"],
                    "tiempo_resolucion": row["tiempoResolucion"],
                    "salida_dicom": row["salidaDicom"],
                    "comentario": row["comentario"],
                    "rating": row["rating"],
                },
                "diagnostico": {
                    "tipo_deuda": row["tipoDeuda"],
                    "monto_deuda": row["montoDeuda"],
                },
            }
    except Exception as e:
        print(f"[Casos] Error fetching outcome: {e}")
        return None


async def vectorize_caso(outcome_id: str) -> bool:
    """
    Vectorize an outcome as a caso citable (VEC-2, VEC-3, VEC-5).
    
    - Checks eligibility (VEC-1)
    - Anonymizes the outcome
    - Embeds the text
    - Upserts to Qdrant (by outcome_id to handle updates)
    
    Returns True if vectorized, False otherwise.
    """
    print(f"[Casos] Vectorizing outcome: {outcome_id}")
    
    # Fetch outcome data
    data = await get_outcome_with_diagnostico(outcome_id)
    if not data:
        print(f"[Casos] Outcome not found: {outcome_id}")
        return False
    
    outcome = data["outcome"]
    diagnostico = data["diagnostico"]
    
    # Check eligibility
    if not is_caso_eligible(outcome):
        print(f"[Casos] Outcome not eligible: {outcome_id}")
        return False
    
    # Anonymize
    caso = anonymize_outcome(outcome, diagnostico)
    
    # Ensure collection exists
    ensure_casos_collection_exists()
    
    # Generate embedding
    embeddings = NvidiaEmbeddings()
    vector = embeddings.embed_documents([caso["caso_texto"]])[0]
    
    # Upsert to Qdrant (using outcome_id hash as point id for updates)
    client = QdrantClient(url=settings.qdrant_url)
    
    # Use outcome_id hash as numeric point ID (Qdrant requires int or UUID)
    point_id = abs(hash(outcome_id)) % (2**63)
    
    point = PointStruct(
        id=point_id,
        vector=vector,
        payload={
            **caso,
            "outcome_id": outcome_id,  # Store original ID for reference
        }
    )
    
    client.upsert(
        collection_name=settings.casos_collection,
        points=[point]
    )
    
    print(f"[Casos] Vectorized caso for outcome: {outcome_id}")
    return True


# ══════════════════════════════════════════════════════════════
# RETRIEVAL
# ══════════════════════════════════════════════════════════════

async def get_casos_similares(
    consulta: str,
    tipo_deuda: Optional[str] = None,
    rango_monto: Optional[str] = None,
    limit: int = 3
) -> list[dict]:
    """
    Retrieve similar casos for prompt injection (RET-1, RET-2, RET-3, RET-4).
    
    Args:
        consulta: User's debt situation description (for semantic search)
        tipo_deuda: Filter by debt type (exact match)
        rango_monto: Filter by amount range (optional)
        limit: Max casos to return (default 3, RET-4)
    
    Returns:
        List of caso dicts with metadata, empty if below threshold
    """
    if not settings.enable_case_rag:
        return []
    
    try:
        client = QdrantClient(url=settings.qdrant_url)
        
        # Check if collection exists
        if not client.collection_exists(settings.casos_collection):
            print(f"[Casos] Collection {settings.casos_collection} not found")
            return []
        
        # Check total count first (RET-5)
        collection_info = client.get_collection(settings.casos_collection)
        total_count = collection_info.points_count or 0
        
        if total_count < settings.min_casos_threshold:
            print(f"[Casos] Below threshold: {total_count} < {settings.min_casos_threshold}")
            return []
        
        # Build filter (RET-2: tipo_deuda, RET-3: rango_monto)
        must_conditions = []
        if tipo_deuda:
            must_conditions.append(
                FieldCondition(key="tipo_deuda", match=MatchValue(value=tipo_deuda))
            )
        if rango_monto:
            must_conditions.append(
                FieldCondition(key="rango_monto", match=MatchValue(value=rango_monto))
            )
        
        search_filter = Filter(must=must_conditions) if must_conditions else None
        
        # Generate query embedding
        embeddings = NvidiaEmbeddings()
        query_vector = embeddings.embed_query(consulta)
        
        # Semantic search
        results = client.search(
            collection_name=settings.casos_collection,
            query_vector=query_vector,
            query_filter=search_filter,
            limit=limit,
            with_payload=True,
        )
        
        # Format results
        casos = []
        for hit in results:
            payload = hit.payload or {}
            casos.append({
                "caso_texto": payload.get("caso_texto", ""),
                "tipo_deuda": payload.get("tipo_deuda", ""),
                "rango_monto": payload.get("rango_monto", ""),
                "alternativa_usada": payload.get("alternativa_usada", ""),
                "quita_lograda": payload.get("quita_lograda", 0),
                "tiempo_dias": payload.get("tiempo_dias", 0),
                "salida_dicom": payload.get("salida_dicom", False),
                "score": hit.score,
            })
        
        print(f"[Casos] Retrieved {len(casos)} casos similares")
        return casos
        
    except Exception as e:
        print(f"[Casos] Error retrieving casos: {e}")
        return []


async def get_casos_count(tipo_deuda: Optional[str] = None) -> int:
    """
    Get total count of casos (optionally filtered by tipo_deuda).
    Used for threshold checks.
    """
    try:
        client = QdrantClient(url=settings.qdrant_url)
        
        if not client.collection_exists(settings.casos_collection):
            return 0
        
        if tipo_deuda:
            # Count with filter
            result = client.count(
                collection_name=settings.casos_collection,
                count_filter=Filter(
                    must=[FieldCondition(key="tipo_deuda", match=MatchValue(value=tipo_deuda))]
                )
            )
            return result.count
        else:
            info = client.get_collection(settings.casos_collection)
            return info.points_count or 0
            
    except Exception as e:
        print(f"[Casos] Error counting casos: {e}")
        return 0
