# app/database.py
"""
Conexión a PostgreSQL para persistencia de hashes procesados.

Usa asyncpg para conexiones async compatibles con FastAPI.
"""
import asyncpg
from typing import Optional
from app.config import settings


# Pool de conexiones (se inicializa en lifespan)
_pool: Optional[asyncpg.Pool] = None


async def init_db():
    """
    Inicializa el pool de conexiones y crea la tabla si no existe.
    Llamar desde el lifespan de FastAPI.
    """
    global _pool
    
    try:
        _pool = await asyncpg.create_pool(
            settings.database_url,
            min_size=1,
            max_size=5,
            command_timeout=30,
        )
        
        # Crear tabla si no existe
        async with _pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS normas_procesadas (
                    id SERIAL PRIMARY KEY,
                    hash VARCHAR(64) UNIQUE NOT NULL,
                    url TEXT,
                    titulo TEXT,
                    fuente VARCHAR(200),
                    chunks_agregados INTEGER DEFAULT 0,
                    estado VARCHAR(20) DEFAULT 'ok',
                    procesado_en TIMESTAMP DEFAULT NOW()
                );
                
                CREATE INDEX IF NOT EXISTS idx_normas_hash 
                ON normas_procesadas(hash);
            """)
        
        print("✅ Conexión a PostgreSQL establecida")
        return True
        
    except Exception as e:
        print(f"⚠️  Error conectando a PostgreSQL: {e}")
        print("   El monitoreo funcionará solo en memoria (sin persistencia)")
        _pool = None
        return False


async def close_db():
    """Cierra el pool de conexiones."""
    global _pool
    if _pool:
        await _pool.close()
        _pool = None
        print("🔌 Conexión a PostgreSQL cerrada")


async def cargar_hashes() -> set:
    """
    Carga todos los hashes ya procesados desde la BD.
    Retorna un set vacío si no hay conexión.
    """
    if not _pool:
        return set()
    
    try:
        async with _pool.acquire() as conn:
            rows = await conn.fetch("SELECT hash FROM normas_procesadas")
            return {row['hash'] for row in rows}
    except Exception as e:
        print(f"⚠️  Error cargando hashes: {e}")
        return set()


async def guardar_norma(novedad: dict) -> bool:
    """
    Guarda una norma procesada en la BD.
    Retorna True si se guardó correctamente.
    """
    if not _pool:
        return False
    
    try:
        # Convertir procesado_en de string ISO a datetime si es necesario
        procesado_en = novedad.get("procesado_en")
        if isinstance(procesado_en, str):
            from datetime import datetime as dt
            procesado_en = dt.fromisoformat(procesado_en)
        elif procesado_en is None:
            from datetime import datetime as dt
            procesado_en = dt.now()
        
        async with _pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO normas_procesadas 
                (hash, url, titulo, fuente, chunks_agregados, estado, procesado_en)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (hash) DO NOTHING
            """,
                novedad.get("hash"),
                novedad.get("url"),
                novedad.get("titulo"),
                novedad.get("fuente"),
                novedad.get("chunks_agregados", 0),
                novedad.get("estado", "ok"),
                procesado_en,
            )
            return True
    except Exception as e:
        print(f"⚠️  Error guardando norma: {e}")
        return False


async def obtener_stats() -> dict:
    """
    Retorna estadísticas de las normas procesadas.
    """
    if not _pool:
        return {"connected": False, "total": 0}
    
    try:
        async with _pool.acquire() as conn:
            total = await conn.fetchval("SELECT COUNT(*) FROM normas_procesadas")
            ok = await conn.fetchval("SELECT COUNT(*) FROM normas_procesadas WHERE estado = 'ok'")
            chunks = await conn.fetchval("SELECT COALESCE(SUM(chunks_agregados), 0) FROM normas_procesadas")
            ultima = await conn.fetchval("SELECT MAX(procesado_en) FROM normas_procesadas")
            
            return {
                "connected": True,
                "total": total,
                "ok": ok,
                "total_chunks": chunks,
                "ultima_actualizacion": str(ultima) if ultima else None,
            }
    except Exception as e:
        print(f"⚠️  Error obteniendo stats: {e}")
        return {"connected": False, "error": str(e)}
