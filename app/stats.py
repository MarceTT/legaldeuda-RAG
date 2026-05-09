"""
Stats aggregation para el sistema de aprendizaje RAG.

Calcula estadísticas reales de outcomes por perfil de deuda.
Estas stats se inyectan en el prompt del LLM cuando hay suficientes casos.
"""
from typing import Optional
from app.database import _pool
from app.config import settings


async def get_stats_por_perfil(
    clasificacion: Optional[str] = None,
    alternativa: Optional[str] = None,
    tipo_deuda: Optional[str] = None,
    rango_monto: Optional[str] = None,
) -> dict:
    """
    Calcula estadísticas agregadas de outcomes filtradas por perfil.
    
    Args:
        clasificacion: Clasificación del perfil (deudor_buena_fe_con_capacidad, etc.)
        alternativa: Alternativa recomendada (prescripcion, renegociacion_directa, etc.)
        tipo_deuda: Tipo de deuda (consumo, hipotecario, tributario, etc.)
        rango_monto: Rango de monto (menos_1m, 1m_5m, 5m_10m, mas_10m)
    
    Returns:
        Dict con estadísticas agregadas y flag muestra_suficiente
    """
    if not _pool:
        return {
            "total_casos": 0,
            "tasa_exito": 0.0,
            "quita_promedio": 0.0,
            "tiempo_promedio_dias": 0,
            "salida_dicom_pct": 0.0,
            "muestra_suficiente": False,
            "error": "No hay conexión a la base de datos",
        }
    
    try:
        async with _pool.acquire() as conn:
            # Build dynamic WHERE clause based on filters
            conditions = ["o.responded_at IS NOT NULL"]
            params = []
            param_idx = 1
            
            if clasificacion:
                # Join with diagnostico to get paywallData -> perfil_interno -> clasificacion
                # Note: PostgreSQL JSON access syntax
                conditions.append(f"""
                    d."paywallData"::jsonb->'perfil_interno'->>'clasificacion' = ${param_idx}
                """)
                params.append(clasificacion)
                param_idx += 1
            
            if alternativa:
                conditions.append(f"o.alternativa_usada = ${param_idx}")
                params.append(alternativa)
                param_idx += 1
            
            if tipo_deuda:
                conditions.append(f'd."tipoDeuda" = ${param_idx}')
                params.append(tipo_deuda)
                param_idx += 1
            
            if rango_monto:
                # Map rango_monto to SQL range
                monto_ranges = {
                    "menos_1m": (0, 1000000),
                    "1m_5m": (1000000, 5000000),
                    "5m_10m": (5000000, 10000000),
                    "mas_10m": (10000000, 999999999999),
                }
                if rango_monto in monto_ranges:
                    min_monto, max_monto = monto_ranges[rango_monto]
                    conditions.append(f'd."montoDeuda" >= ${param_idx} AND d."montoDeuda" < ${param_idx + 1}')
                    params.extend([min_monto, max_monto])
                    param_idx += 2
            
            where_clause = " AND ".join(conditions)
            
            # Main query with aggregations
            query = f"""
                SELECT 
                    COUNT(*) as total_casos,
                    COUNT(*) FILTER (WHERE o.resultado IN ('EXITOSO', 'PARCIAL')) as casos_exito,
                    AVG(o.quita_obtenida) FILTER (WHERE o.quita_obtenida IS NOT NULL) as quita_promedio,
                    AVG(o.tiempo_resolucion) FILTER (WHERE o.tiempo_resolucion IS NOT NULL) as tiempo_promedio,
                    COUNT(*) FILTER (WHERE o.salida_dicom = true) as casos_salida_dicom,
                    COUNT(*) FILTER (WHERE o.salida_dicom IS NOT NULL) as casos_con_dicom_info
                FROM "Outcome" o
                JOIN "Diagnostico" d ON o."diagnosticoId" = d.id
                WHERE {where_clause}
            """
            
            row = await conn.fetchrow(query, *params)
            
            total = row["total_casos"] or 0
            exitos = row["casos_exito"] or 0
            quita = row["quita_promedio"] or 0
            tiempo = row["tiempo_promedio"] or 0
            casos_dicom = row["casos_salida_dicom"] or 0
            casos_dicom_info = row["casos_con_dicom_info"] or 0
            
            # Calculate percentages
            tasa_exito = (exitos / total * 100) if total > 0 else 0
            salida_dicom_pct = (casos_dicom / casos_dicom_info * 100) if casos_dicom_info > 0 else 0
            
            return {
                "total_casos": total,
                "tasa_exito": round(tasa_exito, 1),
                "quita_promedio": round(float(quita), 1),
                "tiempo_promedio_dias": round(float(tiempo)) if tiempo else 0,
                "salida_dicom_pct": round(salida_dicom_pct, 1),
                "muestra_suficiente": total >= settings.stats_min_sample,
                "filtros_aplicados": {
                    "clasificacion": clasificacion,
                    "alternativa": alternativa,
                    "tipo_deuda": tipo_deuda,
                    "rango_monto": rango_monto,
                },
            }
            
    except Exception as e:
        print(f"[Stats] Error calculando stats: {e}")
        return {
            "total_casos": 0,
            "tasa_exito": 0.0,
            "quita_promedio": 0.0,
            "tiempo_promedio_dias": 0,
            "salida_dicom_pct": 0.0,
            "muestra_suficiente": False,
            "error": str(e),
        }
