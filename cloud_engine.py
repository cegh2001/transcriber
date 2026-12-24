import os
import time
import wave
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_CLOUD_MODEL = "gemini-transcribe-1"
DEFAULT_FALLBACK_MODELS: List[str] = [
    "gemini-3.5-transcribe",
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
]
DIARIZATION_MAX_SECONDS = 870.0  # Margen de seguridad bajo el límite de 15 min
DEFAULT_TIMEOUT_MS = 120_000  # types.HttpOptions.timeout recibe milisegundos

MULTIMODAL_TRANSCRIPTION_PROMPT = """Procesa el archivo de audio adjunto y genera una transcripción con la MÁXIMA FIDELIDAD posible.
Instrucciones:
1. Proporciona la transcripción textual limpia y exacta en el idioma original hablado.
2. Si hay múltiples hablantes, identifícalos adecuadamente (Hablante 1, Hablante 2, etc.).
3. Incluye signos de puntuación y capitalización adecuados.
4. Al final, incluye la versión formateada en SRT con marcas de tiempo [HH:MM:SS,mmm --> HH:MM:SS,mmm].

Estructura tu respuesta exactamente así:
---TRANSCRIPCION_TEXTO---
[Aquí el texto plano completo]

---FORMATO_SRT---
[Aquí el bloque formateado en SRT]
"""


def _is_transcribe_model(model_name: str) -> bool:
    """Indica si el modelo corresponde a la familia dedicada de transcripción ASR."""
    return "transcribe" in model_name.lower()


def _get_audio_duration_seconds(audio_path: str) -> Optional[float]:
    """Obtiene la duración de un archivo WAV en segundos, o None si no puede leerse."""
    try:
        with wave.open(audio_path, "rb") as wf:
            framerate = wf.getframerate()
            if framerate <= 0:
                return None
            return wf.getnframes() / float(framerate)
    except Exception:
        return None


def _parse_offset_seconds(offset: Optional[str]) -> float:
    """Convierte cadenas de offset de la API (ej. '0.090s', '4s') a segundos float."""
    if offset is None:
        return 0.0
    text = str(offset).strip()
    if not text:
        return 0.0
    if text.endswith("s"):
        text = text[:-1].strip()
    try:
        return float(text)
    except ValueError:
        return 0.0


def _format_srt_timestamp(seconds: float) -> str:
    """Formatea segundos a timestamp SRT HH:MM:SS,mmm sin errores de redondeo."""
    total_ms = int(round(max(0.0, seconds) * 1000))
    total_seconds, ms = divmod(total_ms, 1000)
    total_minutes, secs = divmod(total_seconds, 60)
    hours, mins = divmod(total_minutes, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _build_outputs_from_transcription_parts(
    parts: List[Any],
) -> Tuple[str, str, Optional[str]]:
    """
    Construye texto plano, subtítulos SRT deterministas e idioma detectado a partir
    de las partes `audio_transcription` devueltas por modelos gemini-transcribe-*.
    """
    transcription_items: List[Any] = []
    speaker_map: Dict[str, str] = {}
    detected_language: Optional[str] = None

    for part in parts:
        at = getattr(part, "audio_transcription", None)
        if at is None:
            continue
        transcription_items.append(at)

        lang = getattr(at, "language_code", None)
        if not detected_language and lang:
            detected_language = str(lang)

        speaker_label = getattr(at, "speaker_label", None)
        if speaker_label and speaker_label not in speaker_map:
            speaker_map[speaker_label] = f"Hablante {len(speaker_map) + 1}"

    multi_speaker = len(speaker_map) > 1

    # Texto plano
    text_segments: List[str] = []
    for at in transcription_items:
        segment_text = (getattr(at, "text", None) or "").strip()
        if not segment_text:
            continue
        speaker_label = getattr(at, "speaker_label", None)
        if multi_speaker and speaker_label in speaker_map:
            text_segments.append(f"{speaker_map[speaker_label]}: {segment_text}")
        else:
            text_segments.append(segment_text)

    plain_text = "\n".join(text_segments) if multi_speaker else " ".join(text_segments)

    # Bloques SRT a partir de timestamps por palabra
    srt_blocks: List[str] = []
    cue_index = 1

    def flush_cue(
        words: List[str],
        start_s: float,
        end_s: float,
        speaker_name: Optional[str],
    ) -> None:
        nonlocal cue_index
        if not words:
            return
        cue_text = " ".join(words).strip()
        if not cue_text:
            return
        if multi_speaker and speaker_name:
            cue_text = f"[{speaker_name}] {cue_text}"
        srt_blocks.append(
            f"{cue_index}\n"
            f"{_format_srt_timestamp(start_s)} --> {_format_srt_timestamp(end_s)}\n"
            f"{cue_text}\n"
        )
        cue_index += 1

    for at in transcription_items:
        words_raw = getattr(at, "words", None) or []
        if not words_raw:
            continue

        speaker_label = getattr(at, "speaker_label", None)
        speaker_name = speaker_map.get(speaker_label) if speaker_label else None

        cue_words: List[str] = []
        cue_start: Optional[float] = None
        cue_end: float = 0.0

        for idx, word_info in enumerate(words_raw):
            word_text = (getattr(word_info, "word", None) or "").strip()
            if not word_text:
                continue

            word_start = _parse_offset_seconds(getattr(word_info, "start_offset", None))
            word_end = _parse_offset_seconds(getattr(word_info, "end_offset", None))
            if word_end < word_start:
                word_end = word_start

            if cue_start is None:
                cue_start = word_start
            cue_words.append(word_text)
            cue_end = word_end

            ends_sentence = word_text[-1] in ".?!"
            too_many_words = len(cue_words) >= 10
            too_long_chars = len(" ".join(cue_words)) >= 80
            too_long_duration = (cue_end - cue_start) >= 5.0

            has_long_gap = False
            if idx + 1 < len(words_raw):
                next_start = _parse_offset_seconds(
                    getattr(words_raw[idx + 1], "start_offset", None)
                )
                has_long_gap = (next_start - cue_end) > 1.2

            if (
                ends_sentence
                or too_many_words
                or too_long_chars
                or too_long_duration
                or has_long_gap
            ):
                flush_cue(cue_words, cue_start, cue_end, speaker_name)
                cue_words = []
                cue_start = None
                cue_end = 0.0

        if cue_words and cue_start is not None:
            flush_cue(cue_words, cue_start, cue_end, speaker_name)

    return plain_text, "\n".join(srt_blocks), detected_language


def _is_diarization_limit_error(error: Exception) -> bool:
    """Detecta errores 400/INVALID_ARGUMENT relacionados con diarización o duración."""
    msg = str(error).lower()
    is_invalid = "invalid_argument" in msg or "400" in msg
    mentions_diarization = "diariz" in msg or "duration" in msg or "15" in msg
    return is_invalid and mentions_diarization


def _transcribe_with_dedicated_model(
    client: Any,
    types_mod: Any,
    model_name: str,
    audio_file: Any,
    enable_diarization: bool,
) -> Dict[str, Any]:
    """Ejecuta transcripción dedicada usando AudioTranscriptionConfig."""
    def call_model(diarization_flag: bool) -> Any:
        config = types_mod.GenerateContentConfig(
            audio_transcription_config=types_mod.AudioTranscriptionConfig(
                word_timestamp=True,
                diarization=diarization_flag,
            )
        )
        return client.models.generate_content(
            model=model_name,
            contents=[audio_file],
            config=config,
        )

    try:
        response = call_model(enable_diarization)
    except Exception as exc:
        if enable_diarization and _is_diarization_limit_error(exc):
            response = call_model(False)
        else:
            raise

    candidates = getattr(response, "candidates", None) or []
    content = getattr(candidates[0], "content", None) if candidates else None
    parts = getattr(content, "parts", None) or []
    if not parts:
        raise RuntimeError("Respuesta vacía del modelo de transcripción")

    plain_text, srt_text, language = _build_outputs_from_transcription_parts(parts)
    if not plain_text and not srt_text:
        raise RuntimeError("Respuesta vacía del modelo de transcripción")

    return {
        "text": plain_text,
        "srt": srt_text,
        "raw_response": plain_text,
        "language": language,
    }


def _transcribe_with_multimodal_model(
    client: Any,
    model_name: str,
    audio_file: Any,
) -> Dict[str, Any]:
    """Ejecuta transcripción mediante prompt multimodal con salida texto + SRT."""
    response = client.models.generate_content(
        model=model_name,
        contents=[audio_file, MULTIMODAL_TRANSCRIPTION_PROMPT],
    )
    if not response or not response.text:
        raise RuntimeError("Respuesta vacía del modelo multimodal")

    full_output = response.text or ""
    text_part = full_output
    srt_part = ""

    if "---TRANSCRIPCION_TEXTO---" in full_output and "---FORMATO_SRT---" in full_output:
        parts = full_output.split("---FORMATO_SRT---")
        text_part = parts[0].replace("---TRANSCRIPCION_TEXTO---", "").strip()
        srt_part = parts[1].strip()

    return {
        "text": text_part,
        "srt": srt_part,
        "raw_response": full_output,
        "language": None,
    }


def _summarize_error(error: Exception, max_len: int = 180) -> str:
    """Resume un mensaje de excepción en una sola línea legible."""
    msg = " ".join(str(error).split())
    if len(msg) > max_len:
        return msg[:max_len] + "..."
    return msg


def transcribe_cloud(
    audio_path: str,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_CLOUD_MODEL,
    fallback_models: Optional[List[str]] = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    on_attempt: Optional[Callable[[str, str, Optional[str]], None]] = None,
) -> Dict[str, Any]:
    """
    Transcribe un archivo de audio utilizando la API de Google Gemini con cascada
    automática de modelos (ASR dedicado primero, luego multimodales estables).
    """
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "No se encontró GEMINI_API_KEY. Definila en el archivo .env o como variable de entorno."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise ImportError(
            "Librería google-genai no encontrada. Instalala con 'pip install google-genai'."
        )

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )

    duration = _get_audio_duration_seconds(audio_path)
    enable_diarization = duration is None or duration <= DIARIZATION_MAX_SECONDS

    models_to_try: List[str] = [model_name]
    fallbacks = fallback_models if fallback_models is not None else DEFAULT_FALLBACK_MODELS
    for fb in fallbacks:
        if fb not in models_to_try:
            models_to_try.append(fb)

    # Subir archivo de audio una sola vez para toda la cascada
    audio_file = client.files.upload(file=audio_path)
    attempts: List[Dict[str, Any]] = []
    result_payload: Optional[Dict[str, Any]] = None
    successful_model: Optional[str] = None

    try:
        while audio_file.state.name == "PROCESSING":
            time.sleep(2)
            audio_file = client.files.get(name=audio_file.name)

        if audio_file.state.name == "FAILED":
            err_detail = getattr(getattr(audio_file, "error", None), "message", "error desconocido")
            raise RuntimeError(f"Error procesando el archivo de audio en Gemini: {err_detail}")

        for m in models_to_try:
            if on_attempt:
                on_attempt(m, "trying", None)
            t0 = time.monotonic()
            try:
                if _is_transcribe_model(m):
                    result_payload = _transcribe_with_dedicated_model(
                        client, types, m, audio_file, enable_diarization
                    )
                else:
                    result_payload = _transcribe_with_multimodal_model(
                        client, m, audio_file
                    )
                elapsed_s = round(time.monotonic() - t0, 3)
                attempts.append(
                    {"model": m, "status": "ok", "elapsed_s": elapsed_s, "error": None}
                )
                successful_model = m
                if on_attempt:
                    on_attempt(m, "succeeded", None)
                break
            except Exception as e:
                elapsed_s = round(time.monotonic() - t0, 3)
                err_summary = _summarize_error(e)
                attempts.append(
                    {"model": m, "status": "failed", "elapsed_s": elapsed_s, "error": err_summary}
                )
                if on_attempt:
                    on_attempt(m, "failed", err_summary)
                continue
    finally:
        # Limpiar archivo en servidores de Gemini incluso si fallan todos los modelos
        try:
            client.files.delete(name=audio_file.name)
        except Exception:
            pass

    if not result_payload or not successful_model:
        details = "; ".join(
            f"{a['model']}: {a['error']}" for a in attempts
        )
        raise RuntimeError(f"Todos los modelos fallaron. Detalle: {details}")

    return {
        "text": result_payload["text"],
        "srt": result_payload["srt"],
        "raw_response": result_payload["raw_response"],
        "engine": f"Google Gemini ({successful_model})",
        "model": successful_model,
        "language": result_payload["language"],
        "attempts": attempts,
    }
