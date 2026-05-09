"""
LegalDeuda RAG Service — FastAPI Application

Motor de diagnóstico legal con RAG para deudores en Chile.
Reemplaza el workflow de n8n con un servicio Python standalone.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional

from app.ingesta import ingestar_url, ingestar_pdf, get_collection_stats, ensure_casos_collection_exists
from app.diagnostico import generar_diagnostico, generar_diagnostico_streaming
from app.casos import vectorize_caso
from app.scheduler import (
    iniciar_scheduler,
    cargar_hashes_desde_bd,
    hashes_conocidos,
    guardar_novedad_en_bd,
)
from app.monitor import ejecutar_monitoreo
from app.stats import get_stats_por_perfil


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager: inicia DB, scheduler al arrancar; los cierra al cerrar."""
    from app.database import init_db, close_db
    from app.config import settings
    
    # Iniciar conexión a PostgreSQL
    await init_db()
    
    # Cargar hashes desde BD (o vacío si no hay conexión)
    await cargar_hashes_desde_bd()
    
    # Iniciar scheduler de monitoreo
    scheduler = iniciar_scheduler()
    
    # Asegurar que la colección de casos citables existe (para dual RAG)
    if settings.enable_case_rag:
        try:
            ensure_casos_collection_exists()
            print(f"✅ Colección '{settings.casos_collection}' lista para casos citables")
        except Exception as e:
            print(f"⚠️  Error inicializando colección de casos: {e}")
    
    yield
    
    # Cleanup
    scheduler.shutdown()
    await close_db()
    print("⏹️  Scheduler y conexión a DB cerrados")


app = FastAPI(
    title="LegalDeuda RAG Service",
    description="Motor de diagnóstico legal con RAG para deudores en Chile",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — permitir llamadas desde el backend Next.js
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        "https://legaldeuda.cl",
        "https://www.legaldeuda.cl",
    ],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


# ══════════════════════════════════════════════════════════════
# MODELOS
# ══════════════════════════════════════════════════════════════

class FormularioDeudor(BaseModel):
    """Datos del formulario del wizard de diagnóstico."""

    # Perfil de la deuda
    tipo_deuda: str
    monto: str
    num_acreedores: Optional[str] = None
    anos_mora: str
    tiene_pagare: Optional[str] = None

    # Situación judicial
    demandado: str
    tiene_embargo: Optional[str] = None
    notificado_receptor: Optional[str] = None
    ultima_cobranza: Optional[str] = None

    # Capacidad de pago
    tiene_ingresos: str
    ingresos_monto: Optional[str] = None
    tipo_trabajo: Optional[str] = None
    ingresos_planilla: Optional[str] = None
    puede_pagar_algo: Optional[str] = None

    # Patrimonio
    tiene_bienes_raices: str
    tiene_vehiculo: Optional[str] = None
    tiene_cuenta: Optional[str] = None
    tiene_empresa: Optional[str] = None

    # Contacto (opcional, para logging)
    nombre: Optional[str] = None
    email: Optional[str] = None
    telefono: Optional[str] = None


class IngestarURLRequest(BaseModel):
    url: str


class IngestarPDFRequest(BaseModel):
    ruta_pdf: str


# ══════════════════════════════════════════════════════════════
# ENDPOINTS DE INGESTIÓN
# ══════════════════════════════════════════════════════════════

@app.post("/ingestar/url")
async def endpoint_ingestar_url(req: IngestarURLRequest):
    """
    Ingesta un documento desde una URL web.
    Equivale al flujo de n8n: HTTP Request → HTML → Qdrant
    """
    try:
        resultado = await ingestar_url(req.url)
        return resultado
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingestar/pdf")
async def endpoint_ingestar_pdf(req: IngestarPDFRequest):
    """
    Ingesta un PDF desde el sistema de archivos.
    Equivale al flujo de n8n: Read File → PDF → Qdrant
    """
    try:
        resultado = await ingestar_pdf(req.ruta_pdf)
        return resultado
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/coleccion/stats")
async def endpoint_stats():
    """Retorna estadísticas de la colección de Qdrant."""
    try:
        return get_collection_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════
# MONITOREO AUTOMÁTICO DE LEYES
# ══════════════════════════════════════════════════════════════

@app.post("/monitoreo/ejecutar")
async def endpoint_ejecutar_monitoreo():
    """
    Fuerza la ejecución del monitoreo de nuevas leyes ahora.
    
    Útil para testing o actualizaciones manuales fuera del horario programado.
    El scheduler corre automáticamente a las 7am Chile todos los días.
    """
    try:
        procesadas = await ejecutar_monitoreo(hashes_conocidos)

        for novedad in procesadas:
            if novedad["estado"] == "ok":
                hashes_conocidos.add(novedad["hash"])
                await guardar_novedad_en_bd(novedad)

        return {
            "procesadas": len(procesadas),
            "ok": sum(1 for n in procesadas if n["estado"] == "ok"),
            "errores": sum(1 for n in procesadas if n["estado"] != "ok"),
            "detalle": procesadas
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/monitoreo/status")
async def endpoint_monitoreo_status():
    """Retorna el estado actual del monitoreo."""
    from app.config import settings
    from app.database import obtener_stats
    
    db_stats = await obtener_stats()
    
    return {
        "hashes_en_memoria": len(hashes_conocidos),
        "monitor_hora": settings.monitor_hora,
        "timezone": "America/Santiago",
        "notificaciones_habilitadas": bool(settings.resend_api_key and settings.admin_email),
        "database": db_stats,
    }


# ══════════════════════════════════════════════════════════════
# ENDPOINT PRINCIPAL — DIAGNÓSTICO
# ══════════════════════════════════════════════════════════════

@app.post("/diagnostico")
async def endpoint_diagnostico(formulario: FormularioDeudor):
    """
    Endpoint principal del sistema RAG.

    Recibe el formulario del deudor y retorna el diagnóstico JSON.
    El backend Next.js llama a este endpoint internamente.
    El frontend NUNCA llama aquí directamente.

    Response:
    {
        "perfil_interno": {...},   ← solo para BD interna, nunca al usuario
        "parte_gratuita": {...},   ← visible sin pagar
        "parte_paga": {...},       ← visible solo tras pago
        "fuentes_legales": [...]   ← para debugging/transparency
    }
    """
    try:
        resultado = await generar_diagnostico(formulario.model_dump())
        return resultado
    except ValueError as e:
        # Error de parsing del JSON de Claude
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/diagnostico/stream")
async def endpoint_diagnostico_stream(formulario: FormularioDeudor):
    """
    Streaming endpoint del sistema RAG.
    
    Retorna Server-Sent Events (SSE) con progreso del diagnóstico.
    Cada evento tiene un step (1-5) y data opcional.
    
    Steps:
    - 1: normalizing - Validando input
    - 2: classifying - Clasificando perfil de deuda
    - 3: searching - Búsqueda RAG en Qdrant
    - 4: generating - LLM generando respuesta
    - 5: complete - Terminado, incluye respuesta completa
    
    Event format:
        event: step
        data: {"step": 1, "status": "normalizing"}
        
        event: complete
        data: {"perfil_interno": {...}, ...}
    """
    return StreamingResponse(
        generar_diagnostico_streaming(formulario.model_dump()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        }
    )


# ══════════════════════════════════════════════════════════════
# STATS — Sistema de Aprendizaje RAG
# ══════════════════════════════════════════════════════════════

@app.get("/stats/por-perfil")
async def endpoint_stats_por_perfil(
    clasificacion: Optional[str] = None,
    alternativa: Optional[str] = None,
    tipo_deuda: Optional[str] = None,
    rango_monto: Optional[str] = None,
):
    """
    Retorna estadísticas agregadas de outcomes filtradas por perfil de deuda.
    
    Query params (todos opcionales):
    - clasificacion: deudor_buena_fe_con_capacidad, deudor_buena_fe_sin_capacidad, etc.
    - alternativa: prescripcion, renegociacion_directa, renegociacion_superir, liquidacion_voluntaria, defensa_judicial
    - tipo_deuda: consumo, hipotecario, tributario, etc.
    - rango_monto: menos_1m, 1m_5m, 5m_10m, mas_10m
    
    Response:
    {
        "total_casos": int,
        "tasa_exito": float (0-100),
        "quita_promedio": float (0-100),
        "tiempo_promedio_dias": int,
        "salida_dicom_pct": float (0-100),
        "muestra_suficiente": bool
    }
    """
    stats = await get_stats_por_perfil(
        clasificacion=clasificacion,
        alternativa=alternativa,
        tipo_deuda=tipo_deuda,
        rango_monto=rango_monto,
    )
    return stats


# ══════════════════════════════════════════════════════════════
# CASOS CITABLES — Vectorization Pipeline
# ══════════════════════════════════════════════════════════════

class VectorizeCasoRequest(BaseModel):
    outcome_id: str


@app.post("/internal/vectorize-caso")
async def endpoint_vectorize_caso(
    req: VectorizeCasoRequest,
    background_tasks: BackgroundTasks
):
    """
    Internal endpoint to vectorize a caso citable (VEC-4).
    
    Called by Next.js backend after feedback submission.
    Runs vectorization async in background (non-blocking).
    
    The outcome is checked for eligibility:
    - resultado = EXITOSO
    - rating >= 4
    - quita_obtenida >= 50%
    
    If eligible, it's anonymized and vectorized into Qdrant.
    If not eligible, silently skipped (no error).
    """
    from app.config import settings
    
    if not settings.enable_case_rag:
        return {
            "status": "skipped",
            "reason": "case_rag_disabled",
            "outcome_id": req.outcome_id
        }
    
    # Queue vectorization in background (VEC-4: async, non-blocking)
    background_tasks.add_task(vectorize_caso, req.outcome_id)
    
    return {
        "status": "queued",
        "outcome_id": req.outcome_id
    }


# ══════════════════════════════════════════════════════════════
# HEALTH CHECK
# ══════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    """Health check para Railway y monitoreo."""
    return {"status": "ok", "service": "legaldeuda-rag"}


@app.get("/")
async def root():
    """Root endpoint con info del servicio."""
    return {
        "service": "LegalDeuda RAG Service",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


# ══════════════════════════════════════════════════════════════
# ENDPOINT DE PRUEBA (sin Qdrant)
# ══════════════════════════════════════════════════════════════

@app.post("/diagnostico/test")
async def endpoint_diagnostico_test(formulario: FormularioDeudor):
    """
    Endpoint de prueba que NO usa Qdrant.
    Útil para testear el LLM sin tener la base de datos vectorial.
    
    Usa un contexto legal hardcodeado para simular el RAG.
    """
    from app.diagnostico import _call_nvidia_llm, _parse_json_response
    from app.prompts import SYSTEM_PROMPT, construir_consulta
    from app.config import settings
    
    # Contexto legal de prueba (fragmentos reales de la Ley 20.720)
    contexto_prueba = """
[Fuente: Ley 20.720 de Insolvencia y Reemprendimiento]
Artículo 1°.- Ámbito de aplicación. Esta ley regula los procedimientos concursales destinados a reorganizar y/o liquidar los pasivos y activos de una Empresa Deudora, y a repactar los pasivos y/o liquidar los activos de una Persona Deudora.

---

[Fuente: Ley 20.720 - Liquidación Voluntaria]
Artículo 273.- Procedimiento Concursal de Liquidación Voluntaria de la Persona Deudora. La Persona Deudora podrá solicitar su liquidación voluntaria cuando se encuentre en insolvencia, entendiendo por tal cuando cese en el pago de una o más de sus obligaciones.

---

[Fuente: Ley 20.720 - Efectos de la liquidación]
Artículo 255.- Efectos de la Resolución de Liquidación. Dictada la Resolución de Liquidación, el Deudor quedará inhibido de pleno derecho de la administración de todos sus bienes presentes, con excepción de aquellos que la ley declare inembargables.

---

[Fuente: Código Civil - Prescripción]
Artículo 2515.- Este tiempo es en general de tres años para las acciones ejecutivas y de cinco años para las ordinarias. La acción ejecutiva se convierte en ordinaria por el lapso de tres años, y convertida en ordinaria durará solamente otros dos.
"""
    
    try:
        consulta = construir_consulta(formulario.model_dump())
        
        prompt_con_contexto = SYSTEM_PROMPT.format(
            contexto=contexto_prueba,
            situacion=consulta
        )
        
        print(f"[TEST] Using NVIDIA LLM: {settings.nvidia_model}")
        respuesta_content = await _call_nvidia_llm(prompt_con_contexto)
        
        resultado = _parse_json_response(respuesta_content)
        resultado["fuentes_legales"] = ["Ley 20.720", "Código Civil (Art. 2515)"]
        resultado["modelo_usado"] = settings.nvidia_model
        resultado["modo"] = "test (sin Qdrant)"
        
        return resultado
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
