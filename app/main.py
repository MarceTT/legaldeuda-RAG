"""
LegalDeuda RAG Service — FastAPI Application

Motor de diagnóstico legal con RAG para deudores en Chile.
Reemplaza el workflow de n8n con un servicio Python standalone.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from app.ingesta import ingestar_url, ingestar_pdf, get_collection_stats
from app.diagnostico import generar_diagnostico

app = FastAPI(
    title="LegalDeuda RAG Service",
    description="Motor de diagnóstico legal con RAG para deudores en Chile",
    version="1.0.0"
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
