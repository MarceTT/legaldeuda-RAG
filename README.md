# LegalDeuda RAG Service

Motor de diagnóstico legal con RAG (Retrieval Augmented Generation) para deudores en Chile.

## Arquitectura

```
┌─────────────────────────────────────────────────────┐
│              FRONTEND (Next.js)                      │
│         Formulario 4 pasos + Portal resultado        │
└──────────────────────┬──────────────────────────────┘
                       │ POST /api/diagnostico
┌──────────────────────▼──────────────────────────────┐
│              BACKEND PRINCIPAL (Next.js API)         │
│    Auth · Rate limiting · Paywall · Transbank        │
└──────────────────────┬──────────────────────────────┘
                       │ POST /diagnostico (interno)
┌──────────────────────▼──────────────────────────────┐
│              RAG SERVICE (FastAPI / Python)          │  ◄── Este servicio
│                                                      │
│  /ingestar   → Pipeline de ingestión de documentos  │
│  /diagnostico → RAG + Claude → JSON estructurado    │
└──────┬───────────────────────┬───────────────────────┘
       │                       │
┌──────▼───────┐     ┌─────────▼─────────────────────┐
│    QDRANT    │     │        ANTHROPIC API            │
│ legislacion  │     │    claude-sonnet-4-20250514     │
│  _chilena    │     │                                 │
└──────────────┘     └─────────────────────────────────┘
```

## Setup local

```bash
# 1. Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# .\venv\Scripts\activate  # Windows

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar variables de entorno
cp .env.example .env
# Editar .env con tus API keys

# 4. Iniciar el servicio
uvicorn app.main:app --reload --port 8000
```

## Endpoints

### Diagnóstico (principal)

```bash
POST /diagnostico
Content-Type: application/json

{
  "tipo_deuda": "bancaria",
  "monto": "4500000",
  "anos_mora": "3-5 años",
  "demandado": "no",
  "tiene_ingresos": "si",
  "ingresos_monto": "600000",
  "tiene_bienes_raices": "no",
  ...
}
```

Response:
```json
{
  "perfil_interno": {
    "clasificacion": "deudor_buena_fe_sin_capacidad",
    "score_riesgo": "medio",
    "score_capacidad_pago": "baja",
    "alternativa_recomendada": "liquidacion_voluntaria",
    "urgencia": "moderada"
  },
  "parte_gratuita": {
    "perfil_deudor": "...",
    "evaluacion_riesgo": "...",
    "diagnostico_legal": "..."
  },
  "parte_paga": {
    "alternativa_recomendada": "...",
    "pasos_concretos": "...",
    "documentos_necesarios": "..."
  },
  "fuentes_legales": ["Ley-20720_09-ENE-2014-ACTUALIZADA.pdf", ...]
}
```

### Ingestión de documentos

```bash
# Ingestar PDF
POST /ingestar/pdf
{"ruta_pdf": "documentos/Ley-20720.pdf"}

# Ingestar URL
POST /ingestar/url
{"url": "https://www.superir.gob.cl/preguntas-frecuentes/..."}

# Ver estadísticas de la colección
GET /coleccion/stats
```

### Health check

```bash
GET /health
{"status": "ok", "service": "legaldeuda-rag"}
```

## Ingestión masiva

Para cargar todos los documentos legales de una vez:

```bash
# Colocar PDFs en la carpeta documentos/
python scripts/ingestar_docs.py
```

## Docker

```bash
# Build
docker build -t legaldeuda-rag .

# Run
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=sk-... \
  -e ANTHROPIC_API_KEY=sk-ant-... \
  -e QDRANT_URL=http://qdrant:6333 \
  legaldeuda-rag
```

## Variables de entorno

| Variable | Descripción | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | API key para embeddings | (requerido) |
| `ANTHROPIC_API_KEY` | API key para Claude | (requerido) |
| `QDRANT_URL` | URL del servidor Qdrant | `http://localhost:6333` |
| `QDRANT_COLLECTION` | Nombre de la colección | `legislacion_chilena` |
| `RAG_TOP_K` | Fragmentos a recuperar | `4` |
| `CHUNK_SIZE` | Tamaño de fragmento | `800` |
| `CHUNK_OVERLAP` | Overlap entre fragmentos | `100` |

## Documentos en Qdrant

La colección `legislacion_chilena` contiene:

- **Código Civil (DFL-1)** — ~2.125 fragmentos
- **Ley 19.496 Consumidor** — ~380 fragmentos
- **Ley 20.720 Insolvencia** — ~937 fragmentos

Total: ~3.446 vectores (dimensión 1536, text-embedding-3-small)

## Deploy en Railway

1. Crear nuevo proyecto en Railway
2. Conectar repo de GitHub
3. Configurar variables de entorno
4. El Dockerfile se detecta automáticamente
