# app/scheduler.py
"""
Scheduler para ejecución diaria automática del monitoreo de leyes.

Corre todos los días a las 7am Chile (America/Santiago).
"""
import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from app.monitor import ejecutar_monitoreo
from app.config import settings
from app.database import cargar_hashes, guardar_norma, _pool


# ── Estado en memoria (sincronizado con BD al iniciar) ────
hashes_conocidos: set = set()


async def cargar_hashes_desde_bd():
    """
    Carga los hashes ya procesados desde PostgreSQL.
    Si no hay conexión a BD, el set queda vacío (memoria only).
    """
    global hashes_conocidos
    hashes_conocidos = await cargar_hashes()
    print(f"📂 Cargados {len(hashes_conocidos)} hashes desde PostgreSQL")


async def guardar_novedad_en_bd(novedad: dict):
    """
    Persiste una novedad procesada en PostgreSQL.
    """
    await guardar_norma(novedad)


async def job_monitoreo_diario():
    """Job que corre todos los días a las 7am."""
    print("\n🗓️  Monitoreo diario de nuevas leyes iniciado")
    print(f"   Hashes conocidos: {len(hashes_conocidos)}")

    procesadas = await ejecutar_monitoreo(hashes_conocidos)

    for novedad in procesadas:
        if novedad["estado"] == "ok":
            hashes_conocidos.add(novedad["hash"])
            await guardar_novedad_en_bd(novedad)

    if procesadas:
        ok = sum(1 for n in procesadas if n["estado"] == "ok")
        errores = len(procesadas) - ok
        print(f"\n📊 Resumen: {ok} normas procesadas, {errores} errores")

        if ok > 0:
            await notificar_admin(procesadas)
    else:
        print("\n✓ Sin novedades relevantes hoy")


async def notificar_admin(procesadas: list):
    """Envía un resumen por email al administrador usando Resend."""
    ok = [n for n in procesadas if n["estado"] == "ok"]
    total_chunks = sum(n["chunks_agregados"] for n in ok)

    cuerpo = f"""
📚 LegalDeuda — Actualización automática del RAG

Se procesaron {len(ok)} nuevas normas legales:

{chr(10).join(f"• {n['titulo'][:80]} ({n['chunks_agregados']} fragmentos)" for n in ok)}

Total fragmentos agregados: {total_chunks}
La base de conocimiento legal está actualizada.
    """.strip()

    if not settings.resend_api_key or not settings.admin_email:
        print("⚠️  No se puede notificar: faltan RESEND_API_KEY o ADMIN_EMAIL")
        return

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {settings.resend_api_key}"},
                json={
                    "from": "monitor@legaldeuda.cl",
                    "to": settings.admin_email,
                    "subject": f"RAG actualizado: {len(ok)} nuevas normas detectadas",
                    "text": cuerpo
                }
            )
            if response.status_code == 200:
                print(f"📧 Notificación enviada a {settings.admin_email}")
            else:
                print(f"⚠️  Error enviando email: {response.status_code}")
    except Exception as e:
        print(f"⚠️  Error enviando notificación: {e}")


# ══════════════════════════════════════════════════════════════
# SEGUIMIENTO DE OUTCOMES — Emails de feedback
# ══════════════════════════════════════════════════════════════

async def job_enviar_seguimientos():
    """
    Job diario para enviar emails de seguimiento a usuarios que ya pagaron.
    
    Lógica:
    - Buscar outcomes sin respuesta (responded_at IS NULL)
    - Que tengan menos de 3 reminders enviados
    - Cuyo pago fue hace más de 30 días * (reminder_count + 1)
    
    Timing:
    - Primer email: 30 días después del pago
    - Segundo email: 60 días después del pago  
    - Tercer email: 90 días después del pago
    - Máximo 3 emails por outcome
    """
    print("\n📬 Job de seguimientos de feedback iniciado")
    
    if not _pool:
        print("⚠️  No hay conexión a BD, saltando job de seguimientos")
        return
    
    if not settings.resend_api_key:
        print("⚠️  No hay RESEND_API_KEY configurada, saltando job de seguimientos")
        return
    
    try:
        async with _pool.acquire() as conn:
            # Query para encontrar outcomes pendientes de seguimiento
            # Usa la fecha del pago (de la tabla Pago) para calcular el timing
            outcomes = await conn.fetch("""
                SELECT 
                    o.id,
                    o."feedbackToken",
                    o."reminderCount",
                    d.nombre,
                    d.email,
                    d."tipoDeuda",
                    d."montoDeuda",
                    p."paidAt"
                FROM "Outcome" o
                JOIN "Diagnostico" d ON o."diagnosticoId" = d.id
                JOIN "Pago" p ON p."diagnosticoId" = d.id
                WHERE 
                    o."respondedAt" IS NULL
                    AND o."reminderCount" < 3
                    AND p."paidAt" < NOW() - INTERVAL '30 days' * (o."reminderCount" + 1)
                ORDER BY p."paidAt" ASC
                LIMIT 50
            """)
            
            if not outcomes:
                print("✓ Sin seguimientos pendientes")
                return
            
            print(f"📊 Encontrados {len(outcomes)} outcomes para seguimiento")
            
            enviados = 0
            errores = 0
            
            for outcome in outcomes:
                try:
                    await enviar_email_seguimiento(
                        email=outcome["email"],
                        nombre=outcome["nombre"],
                        token=outcome["feedbackToken"],
                        tipo_deuda=outcome["tipoDeuda"],
                        reminder_count=outcome["reminderCount"],
                    )
                    
                    # Actualizar outcome
                    await conn.execute("""
                        UPDATE "Outcome"
                        SET 
                            "reminderCount" = "reminderCount" + 1,
                            "requestedAt" = NOW()
                        WHERE id = $1
                    """, outcome["id"])
                    
                    enviados += 1
                    
                except Exception as e:
                    print(f"⚠️  Error enviando a {outcome['email']}: {e}")
                    errores += 1
            
            print(f"📬 Seguimientos: {enviados} enviados, {errores} errores")
            
    except Exception as e:
        print(f"⚠️  Error en job de seguimientos: {e}")


async def enviar_email_seguimiento(
    email: str,
    nombre: str,
    token: str,
    tipo_deuda: str,
    reminder_count: int,
):
    """Envía un email de seguimiento solicitando feedback."""
    
    feedback_url = f"https://legaldeuda.cl/feedback/{token}"
    
    # Mensaje varía según el número de reminder
    if reminder_count == 0:
        asunto = f"{nombre}, ¿cómo va tu situación de deuda?"
        intro = "Ha pasado un mes desde que recibiste tu diagnóstico legal. Nos encantaría saber cómo te fue."
    elif reminder_count == 1:
        asunto = f"{nombre}, ¿resolviste tu situación de deuda?"
        intro = "Han pasado 2 meses desde tu diagnóstico. Tu experiencia nos ayuda a mejorar nuestras recomendaciones."
    else:
        asunto = f"Último recordatorio: cuéntanos tu experiencia, {nombre}"
        intro = "Han pasado 3 meses desde tu diagnóstico. Este es nuestro último mensaje — si tienes un minuto, nos encantaría saber cómo te fue."
    
    html_content = f"""
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
</head>
<body style="margin: 0; padding: 0; font-family: 'Inter', Arial, sans-serif; background-color: #F5F1E8;">
    <table width="100%" cellpadding="0" cellspacing="0" style="background-color: #F5F1E8; padding: 40px 20px;">
        <tr>
            <td align="center">
                <table width="600" cellpadding="0" cellspacing="0" style="background-color: #FFFFFF; border-radius: 12px; overflow: hidden;">
                    
                    <!-- Header -->
                    <tr>
                        <td style="background-color: #1F2420; padding: 30px; text-align: center;">
                            <span style="color: #A6D9BC; font-size: 20px; font-weight: bold;">Legal Deuda</span>
                        </td>
                    </tr>
                    
                    <!-- Content -->
                    <tr>
                        <td style="padding: 40px 30px;">
                            <h1 style="color: #1F2420; font-size: 24px; margin: 0 0 20px 0;">
                                Hola {nombre} 👋
                            </h1>
                            
                            <p style="color: #4B5563; font-size: 16px; line-height: 1.6;">
                                {intro}
                            </p>
                            
                            <p style="color: #4B5563; font-size: 16px; line-height: 1.6;">
                                Tu diagnóstico fue sobre <strong>{tipo_deuda}</strong>. 
                                Cuéntanos: ¿lograste resolver tu situación? ¿qué alternativa seguiste?
                            </p>
                            
                            <table width="100%" cellpadding="0" cellspacing="0" style="margin: 30px 0;">
                                <tr>
                                    <td align="center">
                                        <a href="{feedback_url}" style="display: inline-block; background-color: #1F6F54; color: white; text-decoration: none; padding: 16px 32px; border-radius: 8px; font-size: 16px; font-weight: 600;">
                                            Completar encuesta (2 min)
                                        </a>
                                    </td>
                                </tr>
                            </table>
                            
                            <p style="color: #9CA3AF; font-size: 14px;">
                                Tu información es confidencial y nos ayuda a mejorar nuestras recomendaciones 
                                para ayudar a más personas en situaciones similares.
                            </p>
                        </td>
                    </tr>
                    
                    <!-- Footer -->
                    <tr>
                        <td style="background-color: #F9FAFB; padding: 20px; text-align: center; border-top: 1px solid #E5E7EB;">
                            <p style="color: #9CA3AF; font-size: 12px; margin: 0;">
                                Legal Deuda — Diagnóstico legal inteligente
                            </p>
                        </td>
                    </tr>
                    
                </table>
            </td>
        </tr>
    </table>
</body>
</html>
    """.strip()
    
    text_content = f"""
Hola {nombre},

{intro}

Tu diagnóstico fue sobre {tipo_deuda}. Cuéntanos: ¿lograste resolver tu situación?

Completa nuestra breve encuesta (2 minutos):
{feedback_url}

Tu información es confidencial y nos ayuda a mejorar.

---
Legal Deuda
    """.strip()
    
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {settings.resend_api_key}"},
            json={
                "from": "Legal Deuda <seguimiento@legaldeuda.cl>",
                "to": email,
                "subject": asunto,
                "html": html_content,
                "text": text_content,
            }
        )
        
        if response.status_code != 200:
            raise Exception(f"Resend API error: {response.status_code} - {response.text}")
        
        print(f"  ✓ Email enviado a {email} (reminder #{reminder_count + 1})")


def iniciar_scheduler() -> AsyncIOScheduler:
    """
    Inicia el scheduler con todos los jobs diarios.
    
    Jobs:
    - Monitoreo de leyes: 7am Chile
    - Seguimientos de feedback: 10am Chile
    
    Llamar desde main.py al arrancar la app (lifespan).
    """
    scheduler = AsyncIOScheduler()

    # Job de monitoreo de leyes (7am)
    hora_monitoreo = getattr(settings, 'monitor_hora', 7)
    scheduler.add_job(
        job_monitoreo_diario,
        CronTrigger(hour=hora_monitoreo, minute=0, timezone="America/Santiago"),
        id="monitoreo_leyes",
    )
    
    # Job de seguimientos de feedback (10am)
    hora_seguimiento = getattr(settings, 'seguimiento_hora', 10)
    scheduler.add_job(
        job_enviar_seguimientos,
        CronTrigger(hour=hora_seguimiento, minute=0, timezone="America/Santiago"),
        id="seguimientos_feedback",
    )

    scheduler.start()
    print(f"⏰ Scheduler iniciado:")
    print(f"   • Monitoreo legal: {hora_monitoreo}:00am")
    print(f"   • Seguimientos feedback: {hora_seguimiento}:00am")
    return scheduler
