# app/monitor.py
"""
Módulo de monitoreo automático de nuevas leyes chilenas.

Revisa fuentes oficiales (BCN, SUPERIR, CMF, Diario Oficial)
y detecta publicaciones nuevas relevantes para deudas.
"""
import httpx
import hashlib
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from app.ingesta import ingestar_url, ingestar_pdf


# ── Palabras clave del rubro ─────────────────────────────────
PALABRAS_CLAVE = [
    "deuda", "prescripción", "insolvencia", "liquidación",
    "cobranza", "consumidor", "DICOM", "CAE", "morosidad",
    "embargo", "ejecutivo", "renegociación", "interés",
    "pagaré", "letra de cambio", "moroso", "acreedor",
    "deudor", "crédito", "financiero", "Ley 20.720",
    "Ley 19.496", "Ley 18.092", "Ley 18.010", "SUPERIR"
]

# ── Fuentes oficiales a monitorear ───────────────────────────
FUENTES = [
    {
        "nombre": "BCN — Últimas leyes promulgadas",
        "url": "https://www.bcn.cl/leychile/Navegar?tipoVersion=0",
        "tipo": "web",
        "selector_links": "a[href*='idNorma']"
    },
    {
        "nombre": "SUPERIR — Noticias y circulares",
        "url": "https://www.superir.gob.cl/category/noticias/",
        "tipo": "web",
        "selector_links": "article a"
    },
    {
        "nombre": "CMF — Normativa financiera",
        "url": "https://www.cmfchile.cl/portal/principal/613/w3-propertyvalue-20140.html",
        "tipo": "web",
        "selector_links": "a[href$='.pdf']"
    },
    {
        "nombre": "Diario Oficial — Promulgación de leyes",
        "url": "https://www.diariooficial.interior.gob.cl/",
        "tipo": "web",
        "selector_links": "a[href*='pdf']"
    },
]


def es_relevante(texto: str) -> bool:
    """Verifica si el texto contiene palabras clave del rubro."""
    texto_lower = texto.lower()
    return any(kw.lower() in texto_lower for kw in PALABRAS_CLAVE)


def hash_url(url: str) -> str:
    """Hash SHA-256 de la URL para detectar si ya fue procesada."""
    return hashlib.sha256(url.encode()).hexdigest()


def normalizar_url(href: str, base_url: str) -> str:
    """Convierte hrefs relativos en URLs absolutas."""
    if href.startswith("http"):
        return href
    if href.startswith("//"):
        return f"https:{href}"
    if href.startswith("/"):
        parsed = urlparse(base_url)
        return f"{parsed.scheme}://{parsed.netloc}{href}"
    return href


async def revisar_fuente(fuente: dict, hashes_conocidos: set) -> list:
    """Revisa una fuente oficial y retorna URLs nuevas y relevantes."""
    novedades = []

    try:
        async with httpx.AsyncClient(
            timeout=30,
            headers={"User-Agent": "Mozilla/5.0 LegalDeuda Monitor"}
        ) as client:
            response = await client.get(fuente["url"])
            response.raise_for_status()
    except Exception as e:
        print(f"⚠️  Error revisando {fuente['nombre']}: {e}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    selector = fuente.get("selector_links", "a[href]")
    links = soup.select(selector)

    for link in links:
        href = link.get("href", "")
        if not href:
            continue

        url_completa = normalizar_url(href, fuente["url"])
        titulo = link.get_text(strip=True)

        if not es_relevante(titulo) and not es_relevante(url_completa):
            continue

        hash_doc = hash_url(url_completa)
        if hash_doc in hashes_conocidos:
            continue

        novedades.append({
            "fuente": fuente["nombre"],
            "titulo": titulo or url_completa,
            "url": url_completa,
            "hash": hash_doc,
            "es_pdf": url_completa.lower().endswith(".pdf")
        })

    return novedades


async def descargar_pdf_temporal(url: str, hash_doc: str) -> str:
    """Descarga un PDF a /tmp y retorna la ruta."""
    ruta = f"/tmp/legaldeuda_{hash_doc[:12]}.pdf"

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.get(url)
        response.raise_for_status()

    with open(ruta, "wb") as f:
        f.write(response.content)

    return ruta


async def procesar_novedad(novedad: dict) -> dict:
    """Ingesta automáticamente una novedad detectada."""
    try:
        if novedad["es_pdf"]:
            ruta_temp = await descargar_pdf_temporal(novedad["url"], novedad["hash"])
            resultado = await ingestar_pdf(ruta_temp)
            Path(ruta_temp).unlink(missing_ok=True)
        else:
            resultado = await ingestar_url(novedad["url"])

        return {
            **novedad,
            "chunks_agregados": resultado.get("chunks", 0),
            "estado": "ok",
            "procesado_en": datetime.now().isoformat()
        }

    except Exception as e:
        return {
            **novedad,
            "chunks_agregados": 0,
            "estado": f"error: {str(e)}",
            "procesado_en": datetime.now().isoformat()
        }


async def ejecutar_monitoreo(hashes_conocidos: set) -> list:
    """Punto de entrada principal del monitoreo."""
    todas_las_novedades = []

    for fuente in FUENTES:
        print(f"🔍 Revisando: {fuente['nombre']}")
        novedades = await revisar_fuente(fuente, hashes_conocidos)

        for novedad in novedades:
            print(f"   → Nueva norma detectada: {novedad['titulo'][:80]}")
            resultado = await procesar_novedad(novedad)
            todas_las_novedades.append(resultado)

            if resultado["estado"] == "ok":
                print(f"   ✅ {resultado['chunks_agregados']} fragmentos agregados")
            else:
                print(f"   ❌ {resultado['estado']}")

    return todas_las_novedades
