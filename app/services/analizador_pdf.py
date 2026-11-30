"""Análisis de recibos virtuales en PDF usando pypdf + Google AI Studio (Gemini)."""

from __future__ import annotations

import io
import json
import logging
import time

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

from ..core.config import get_settings
from ..schemas.recibo import (
    EMPRESA_A_IDENTIFICADOR,
    EMPRESA_A_SERVICIO,
    EMPRESA_A_UNIDAD,
    Empresa,
    Identificador,
    ReciboExtraido,
    ResultadoAnalisis,
)
from .analizador import EmpresaNoReconocidaError

logger = logging.getLogger(__name__)

_CAMPOS_CLAVE = (
    "identificador",
    "numeroFactura",
    "periodoFacturado",
    "fechaLimitePago",
    "valorTotal",
    "consumoActual",
)


class PdfInvalidoError(ValueError):
    """El archivo recibido no es un PDF válido o no se puede leer."""


class GeminiNoDisponibleError(RuntimeError):
    """No está configurada la API key de Google AI Studio (GEMINI_API_KEY)."""


class GeminiAnalisisError(RuntimeError):
    """Error al comunicarse con Gemini o al interpretar su respuesta."""


class _RespuestaGeminiPdf(BaseModel):
    empresaReconocida: bool = Field(
        True,
        description="True si el PDF corresponde a un recibo de AFINIA, AGUAS_DE_CARTAGENA o SURTIGAS.",
    )
    recibo: ReciboExtraido | None = Field(
        None,
        description="Datos extraídos del recibo siguiendo el esquema oficial.",
    )
    advertencias: list[str] = Field(
        default_factory=list,
        description="Advertencias sobre datos ilegibles, incompletos o dudosos en el PDF.",
    )


def _validar_y_leer_pdf(contenido: bytes) -> tuple[int, str]:
    """Valida que los bytes correspondan a un PDF legible y extrae texto auxiliar."""
    if b"%PDF-" not in contenido[:1024]:
        raise PdfInvalidoError("El archivo enviado no tiene una cabecera PDF válida.")

    try:
        lector = PdfReader(io.BytesIO(contenido))
        if lector.is_encrypted:
            try:
                lector.decrypt("")
            except Exception as exc:
                raise PdfInvalidoError("El PDF está protegido con contraseña y no se puede leer.") from exc

        num_paginas = len(lector.pages)
        if num_paginas == 0:
            raise PdfInvalidoError("El PDF no contiene páginas.")

        fragmentos: list[str] = []
        for pagina in lector.pages[:5]:
            texto = (pagina.extract_text() or "").strip()
            if texto:
                fragmentos.append(texto)
        texto_extraido = "\n".join(fragmentos)[:8000]
        return num_paginas, texto_extraido
    except PdfInvalidoError:
        raise
    except Exception as exc:
        raise PdfInvalidoError("No se pudo abrir el archivo PDF. Verifica que no esté dañado.") from exc


def _construir_prompt(empresa_forzada: Empresa | None, texto_pdf: str) -> str:
    instruccion_empresa = (
        f"La empresa del recibo fue indicada explícitamente como: {empresa_forzada.value}."
        if empresa_forzada
        else "Identifica la empresa entre: AFINIA (energía, identificador NIC), "
        "AGUAS_DE_CARTAGENA (agua, identificador POLIZA) o SURTIGAS (gas, identificador CONTRATO). "
        "Si el PDF no corresponde a ninguna de estas tres empresas, pon empresaReconocida=false y recibo=null."
    )

    contexto_texto = (
        f"\n\nTexto auxiliar extraído del PDF (úsaló solo como apoyo junto al PDF visual):\n{texto_pdf}"
        if texto_pdf
        else ""
    )

    return (
        "Eres un extractor experto de facturas/recibos de servicios públicos domiciliarios de Cartagena, Colombia.\n"
        f"{instruccion_empresa}\n\n"
        "Reglas estrictas de extracción:\n"
        "1. Devuelve fechas en formato ISO YYYY-MM-DD (por ejemplo 2026-09-17) o null si no aparece.\n"
        "2. periodoFacturado debe estar en formato YYYY-MM (por ejemplo 2026-09).\n"
        "3. valorTotal y conceptos[].valor deben ser enteros en pesos colombianos (sin puntos, comas ni signo $).\n"
        "4. identificador.valor debe contener solo el número del NIC, Póliza o Contrato (sin espacios ni guiones).\n"
        "5. estrato debe ser un entero entre 1 y 6, o null si es comercial/no aparece.\n"
        "6. En historialConsumos incluye todos los meses de la gráfica/tabla histórica ordenados del más antiguo al actual "
        "(periodo YYYY-MM, consumo numérico, esActual=true solo para el mes facturado actual).\n"
        "7. No inventes datos: si un campo no es visible en el recibo, déjalo en null o lista vacía."
        f"{contexto_texto}"
    )


def _normalizar_recibo(recibo: ReciboExtraido, empresa_forzada: Empresa | None) -> ReciboExtraido:
    empresa = empresa_forzada or recibo.empresa
    tipo_servicio = EMPRESA_A_SERVICIO[empresa]
    tipo_identificador = EMPRESA_A_IDENTIFICADOR[empresa]
    unidad = EMPRESA_A_UNIDAD[empresa]

    valor_id = recibo.identificador.valor.strip() if recibo.identificador and recibo.identificador.valor else None
    identificador = Identificador(tipo=tipo_identificador, valor=valor_id)

    historial = sorted(recibo.historialConsumos, key=lambda item: item.periodo)
    if recibo.periodoFacturado:
        for item in historial:
            item.esActual = item.periodo == recibo.periodoFacturado

    return recibo.model_copy(
        update={
            "empresa": empresa,
            "tipoServicio": tipo_servicio,
            "identificador": identificador,
            "unidadConsumo": unidad,
            "historialConsumos": historial,
        }
    )


def _calcular_confianza_y_faltantes(recibo: ReciboExtraido) -> tuple[dict[str, float], list[str]]:
    confianza: dict[str, float] = {
        "empresa": 0.98,
        "identificador": 0.95 if recibo.identificador.valor else 0.0,
        "numeroFactura": 0.95 if recibo.numeroFactura else 0.0,
        "titular": 0.92 if recibo.titular else 0.0,
        "direccion": 0.92 if recibo.direccion else 0.0,
        "barrio": 0.90 if recibo.barrio else 0.0,
        "estrato": 0.95 if recibo.estrato is not None else 0.0,
        "periodoFacturado": 0.95 if recibo.periodoFacturado else 0.0,
        "fechaEmision": 0.92 if recibo.fechaEmision else 0.0,
        "fechaLimitePago": 0.95 if recibo.fechaLimitePago else 0.0,
        "valorTotal": 0.95 if recibo.valorTotal is not None else 0.0,
        "consumoActual": 0.95 if recibo.consumoActual is not None else 0.0,
        "historialConsumos": 0.92 if recibo.historialConsumos else 0.0,
    }

    faltantes: list[str] = []
    for campo in _CAMPOS_CLAVE:
        valor = getattr(recibo, campo)
        if campo == "identificador":
            if not valor or not valor.valor:
                faltantes.append(campo)
        elif valor is None or valor == "":
            faltantes.append(campo)

    return confianza, faltantes


def analizar_recibo_pdf(contenido: bytes, empresa_forzada: Empresa | None = None) -> ResultadoAnalisis:
    """Analiza un recibo virtual en PDF usando Google AI Studio (Gemini) y devuelve el contrato JSON."""
    inicio = time.perf_counter()
    settings = get_settings()

    if not settings.gemini_api_key:
        raise GeminiNoDisponibleError(
            "El análisis de PDF con IA no está configurado (falta la variable GEMINI_API_KEY)."
        )

    num_paginas, texto_pdf = _validar_y_leer_pdf(contenido)
    prompt = _construir_prompt(empresa_forzada, texto_pdf)

    modelos_a_probar = list(
        dict.fromkeys(
            [
                settings.gemini_model,
                "gemini-2.5-flash-lite",
                "gemini-2.5-flash",
                "gemini-2.0-flash",
            ]
        )
    )

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )

    response = None
    ultimo_error: Exception | None = None
    modelo_usado = settings.gemini_model

    for modelo in modelos_a_probar:
        try:
            response = client.models.generate_content(
                model=modelo,
                contents=[
                    types.Part.from_bytes(data=contenido, mime_type="application/pdf"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_RespuestaGeminiPdf,
                    temperature=0.0,
                ),
            )
            modelo_usado = modelo
            break
        except Exception as exc:
            ultimo_error = exc
            mensaje_err = str(exc)
            if "404" in mensaje_err or "NOT_FOUND" in mensaje_err:
                logger.warning("Modelo %s no disponible (404), probando respaldo...", modelo)
                continue
            logger.exception("Error consultando Google AI Studio (%s)", modelo, exc_info=exc)
            raise GeminiAnalisisError(
                "No se pudo procesar el recibo PDF con el servicio de IA. Intenta de nuevo."
            ) from exc

    if response is None:
        logger.exception("Ningún modelo de Gemini respondió correctamente", exc_info=ultimo_error)
        raise GeminiAnalisisError(
            "El modelo de IA configurado no está disponible en este momento. Intenta de nuevo."
        ) from ultimo_error

    parsed = getattr(response, "parsed", None)
    if parsed is None:
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise GeminiAnalisisError("El modelo de IA no devolvió datos para el PDF.")
        try:
            parsed = _RespuestaGeminiPdf.model_validate(json.loads(raw_text))
        except Exception as exc:
            logger.warning("Respuesta JSON inválida de Gemini: %s", raw_text[:400])
            raise GeminiAnalisisError("No se pudo interpretar la respuesta estructurada del PDF.") from exc

    if not parsed.empresaReconocida or parsed.recibo is None:
        raise EmpresaNoReconocidaError(
            "No pudimos reconocer la empresa del recibo PDF (Afinia, Aguas de Cartagena o Surtigas). "
            "Verifica que el archivo sea un recibo válido o selecciona la empresa manualmente."
        )

    recibo = _normalizar_recibo(parsed.recibo, empresa_forzada)
    confianza, faltantes = _calcular_confianza_y_faltantes(recibo)
    advertencias = list(parsed.advertencias)
    if num_paginas > 2:
        advertencias.append(f"El PDF tiene {num_paginas} páginas; revisa que los datos correspondan al recibo.")

    ms = int((time.perf_counter() - inicio) * 1000)
    logger.info(
        "Recibo PDF %s analizado con %s en %d ms (faltantes: %s)",
        recibo.empresa.value,
        modelo_usado,
        ms,
        faltantes,
    )

    return ResultadoAnalisis(
        recibo=recibo,
        confianza=confianza,
        camposFaltantes=faltantes,
        advertencias=advertencias,
        tiempoProcesamientoMs=ms,
        versionExtractor=f"1.0.0-pdf-{modelo_usado}",
    )
