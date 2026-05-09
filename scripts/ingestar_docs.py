#!/usr/bin/env python3
"""
Script de ingestión masiva de documentos legales.

Uso:
    cd legaldeuda-rag
    python scripts/ingestar_docs.py

Carga todos los PDFs de la carpeta /documentos y los URLs web
definidos en este script.
"""
import asyncio
import sys
from pathlib import Path

# Agregar el directorio raíz al path para importar app
sys.path.append(str(Path(__file__).parent.parent))

from app.ingesta import ingestar_pdf, ingestar_url, get_collection_stats


# ══════════════════════════════════════════════════════════════
# DOCUMENTOS A INGESTAR
# ══════════════════════════════════════════════════════════════

# PDFs a ingestar (ajustar rutas según donde estén los archivos)
PDFS = [
    "documentos/Ley-20720_09-ENE-2014-ACTUALIZADA.pdf",  # Insolvencia
    "documentos/DFL-1_30-MAY-2000.pdf",                   # Código Civil
    "documentos/Ley-19496_07-MAR-1997.pdf",               # Consumidor
    "documentos/Ley-18092_letras_cambio_pagares.pdf",     # Pagarés ← CRÍTICO
    "documentos/Ley-19628_DICOM_datos.pdf",               # DICOM ← CRÍTICO
    "documentos/Ley-20027_CAE_educacion_superior.pdf",    # CAE ← CRÍTICO
    "documentos/Ley-18010_operaciones_credito_dinero.pdf",
    "documentos/CPC_juicio_ejecutivo.pdf",
]

# URLs web a ingestar (FAQs y documentación oficial)
URLS = [
    "https://www.superir.gob.cl/preguntas-frecuentes/preguntas-frecuentes-ley-n20-720/",
]


async def main():
    print("🚀 LegalDeuda — Ingestión masiva de documentos legales\n")
    print("=" * 60)

    # Mostrar estado actual de la colección
    print("\n📊 Estado actual de Qdrant:")
    stats = get_collection_stats()
    if "error" in stats:
        print(f"   ⚠️  {stats['error']}")
    else:
        print(f"   Colección: {stats['collection']}")
        print(f"   Vectores: {stats['vectors_count']}")
        print(f"   Estado: {stats['status']}")

    print("\n" + "=" * 60)

    # Ingestar PDFs
    print("\n📄 INGESTA DE PDFs\n")
    pdfs_ok = 0
    pdfs_skip = 0

    for ruta in PDFS:
        path = Path(ruta)
        if path.exists():
            print(f"   📄 {path.name}")
            try:
                resultado = await ingestar_pdf(str(path))
                if "error" in resultado:
                    print(f"      ❌ Error: {resultado['error']}")
                else:
                    print(f"      ✅ {resultado['chunks']} fragmentos ({resultado['paginas']} páginas)")
                    pdfs_ok += 1
            except Exception as e:
                print(f"      ❌ Error: {e}")
        else:
            print(f"   ⏭️  {path.name} — no encontrado, saltando")
            pdfs_skip += 1

    # Ingestar URLs
    print("\n🌐 INGESTA DE URLs\n")
    urls_ok = 0

    for url in URLS:
        print(f"   🔗 {url[:50]}...")
        try:
            resultado = await ingestar_url(url)
            if "error" in resultado:
                print(f"      ❌ Error: {resultado['error']}")
            else:
                print(f"      ✅ {resultado['chunks']} fragmentos")
                urls_ok += 1
        except Exception as e:
            print(f"      ❌ Error: {e}")

    # Resumen final
    print("\n" + "=" * 60)
    print("\n📊 RESUMEN\n")
    print(f"   PDFs procesados: {pdfs_ok}")
    print(f"   PDFs saltados: {pdfs_skip}")
    print(f"   URLs procesadas: {urls_ok}")

    # Estado final
    print("\n📊 Estado final de Qdrant:")
    stats = get_collection_stats()
    if "error" not in stats:
        print(f"   Vectores totales: {stats['vectors_count']}")

    print("\n✅ Ingestión completada\n")


if __name__ == "__main__":
    asyncio.run(main())
