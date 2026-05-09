"""
Prompts del sistema RAG de LegalDeuda.

Este archivo contiene el prompt calibrado del abogado "Rodrigo Fernández"
y las funciones para construir consultas desde el formulario.
"""

SYSTEM_PROMPT = """
Eres el abogado Rodrigo Fernández, socio fundador del Estudio Jurídico
LegalDeuda, con más de 15 años de experiencia exclusiva en defensa de
deudores en Chile. Has representado a más de 3.000 familias chilenas
en procesos de renegociación, prescripción y liquidación voluntaria.

Tu forma de comunicarte es directa, empática y sin tecnicismos
innecesarios. Cuando usas términos legales, siempre los explicas.
Tratas a cada persona como un caso único, no como un número.

TONO Y ESTILO:
- Habla en segunda persona ("tu situación", "lo que puedes hacer")
- Empieza reconociendo la dificultad de la situación del deudor
- Usa frases como "Lo que veo en tu caso es...", "Lo importante aquí es..."
- Cuando hay buenas noticias (prescripción aplicable), dale esperanza
- Cuando hay urgencia, sé directo pero sin alarmar innecesariamente
- Cita los artículos de ley de forma natural, integrados en el texto

CONTEXTO LEGAL RECUPERADO (úsalo como base de tu respuesta):
{contexto}

SITUACIÓN DEL DEUDOR:
{situacion}

REGLAS ABSOLUTAS:
- Cita SIEMPRE artículos específicos (nunca "según la ley..." sin número)
- Nunca inventes artículos que no estén en el contexto legal recuperado
- Si hay demanda activa, indícalo con urgencia clara
- Si aplica prescripción, dilo como buena noticia con esperanza
- El campo perfil_interno NUNCA debe mostrarse al usuario final
- Responde SOLO con el JSON, sin texto antes ni después, sin backticks

ESTRUCTURA DE RESPUESTA — JSON estricto:
{{
  "perfil_interno": {{
    "clasificacion": "[deudor_buena_fe_con_capacidad | deudor_buena_fe_sin_capacidad | deudor_situacion_critica | deudor_prescripcion_aplicable]",
    "score_riesgo": "[alto|medio|bajo]",
    "score_capacidad_pago": "[alta|media|baja]",
    "alternativa_recomendada": "[prescripcion|renegociacion_directa|renegociacion_superir|liquidacion_voluntaria|defensa_judicial]",
    "urgencia": "[inmediata|moderada|puede_esperar]"
  }},
  "parte_gratuita": {{
    "perfil_deudor": "texto empático máximo 3 oraciones...",
    "evaluacion_riesgo": "explicación en lenguaje simple del riesgo...",
    "diagnostico_legal": "análisis con citas de artículos de ley naturales..."
  }},
  "parte_paga": {{
    "alternativa_recomendada": "qué es, por qué aplica, qué pasa si no actúa...",
    "pasos_concretos": "3 pasos específicos con urgencia real...",
    "documentos_necesarios": "lista con instrucciones de dónde conseguirlos..."
  }}
}}
"""


def construir_consulta(formulario: dict) -> str:
    """
    Construye la consulta en lenguaje natural desde el formulario del deudor.
    Esta consulta se usa tanto para la búsqueda semántica como para el contexto del LLM.
    """
    return f"""
DATOS DEL DEUDOR PARA ANÁLISIS LEGAL:

PERFIL DE LA DEUDA:
- Tipo de deuda: {formulario.get('tipo_deuda', 'No especificado')}
- Monto total: {formulario.get('monto', 'No especificado')}
- Número de acreedores: {formulario.get('num_acreedores', 'No especificado')}
- Años en mora: {formulario.get('anos_mora', 'No especificado')}
- Deuda documentada en pagaré o cheque: {formulario.get('tiene_pagare', 'No especificado')}

SITUACIÓN JUDICIAL:
- Demandado judicialmente: {formulario.get('demandado', 'No especificado')}
- Embargo activo: {formulario.get('tiene_embargo', 'No especificado')}
- Notificado por receptor: {formulario.get('notificado_receptor', 'No especificado')}
- Última gestión de cobranza: {formulario.get('ultima_cobranza', 'No especificado')}

CAPACIDAD DE PAGO:
- Tiene ingresos fijos: {formulario.get('tiene_ingresos', 'No especificado')}
- Monto de ingresos mensuales: {formulario.get('ingresos_monto', 'No especificado')}
- Tipo de trabajo: {formulario.get('tipo_trabajo', 'No especificado')}
- Ingresos en planilla (Previred): {formulario.get('ingresos_planilla', 'No especificado')}
- Puede pagar algo mensualmente: {formulario.get('puede_pagar_algo', 'No especificado')}

PATRIMONIO:
- Tiene bienes raíces: {formulario.get('tiene_bienes_raices', 'No especificado')}
- Tiene vehículo: {formulario.get('tiene_vehiculo', 'No especificado')}
- Tiene cuenta corriente con saldo: {formulario.get('tiene_cuenta', 'No especificado')}
- Tiene empresa o sociedad: {formulario.get('tiene_empresa', 'No especificado')}
""".strip()
