"""Kokoro neural TTS synthesis service."""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import soundfile as sf

from tts_service.config import Settings
from tts_service.domain import (
    EngineNotReadyError,
    Language,
    SynthesisError,
    SynthesisResult,
    ValidationError,
    VoiceRole,
)

logger = logging.getLogger(__name__)

MIN_SPEED = 0.25
MAX_SPEED = 4.0
STREAM_CHUNK_SAMPLES = 24000  # 1 second of 24kHz mono audio


def normalize_audio(speech: np.ndarray, peak_target: float = 0.95) -> np.ndarray:
    """Peak-normalize a float waveform to [-peak_target, peak_target]."""
    arr = np.asarray(speech, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 0.0:
        arr = arr * (peak_target / peak)
    return arr


def encode_wav(speech: np.ndarray, sample_rate: int) -> bytes:
    """Encode a float waveform into a 16-bit PCM WAV byte payload."""
    buf = io.BytesIO()
    sf.write(buf, speech, sample_rate, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def float_to_pcm16(speech: np.ndarray) -> bytes:
    """Convert normalized float32 samples in [-1, 1] to little-endian int16 PCM bytes."""
    clipped = np.clip(np.asarray(speech, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    return pcm.tobytes()


class TTSService:
    """Manages Kokoro TTS engines and executes bounded concurrent synthesis."""

    def __init__(
        self,
        settings: Settings,
        engines: dict[str, Any] | None = None,
    ) -> None:
        self._settings = settings
        self._engines: dict[str, Any] = engines if engines is not None else {}
        self._en_voices: dict[VoiceRole, str] = {
            VoiceRole.A: settings.en_voice_a,
            VoiceRole.B: settings.en_voice_b,
        }
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_tts)
        self._ready = engines is not None and len(engines) > 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def sample_rate(self) -> int:
        return self._settings.sample_rate

    def load(self) -> None:
        """Load Vietnamese and English Kokoro models into memory."""
        if self._ready:
            return

        device = self._settings.resolve_device()
        logger.info("Loading Kokoro TTS engines on device=%s", device)

        from kokoro import KPipeline
        from kokoro_vietnamese import KokoroVietnamese

        self._engines = {
            "vi_a": KokoroVietnamese(device=device, voice=self._settings.vi_voice_a),
            "vi_b": KokoroVietnamese(device=device, voice=self._settings.vi_voice_b),
            "en": KPipeline(lang_code="a"),
        }
        self._ready = True
        logger.info("Kokoro TTS engines loaded successfully")

    def _validate_inputs(self, text: str, speed: float) -> str:
        cleaned = text.strip()
        if not cleaned:
            raise ValidationError("Empty text prompt")
        if not (MIN_SPEED <= speed <= MAX_SPEED):
            raise ValidationError(
                f"Speed must be between {MIN_SPEED} and {MAX_SPEED}, got {speed}"
            )
        if not self._ready:
            raise EngineNotReadyError("TTS engines are not loaded yet")
        return cleaned

    def _render_sync(
        self,
        text: str,
        lang: Language,
        role: VoiceRole,
        speed: float,
    ) -> np.ndarray:
        if lang == Language.EN:
            pipeline = self._engines["en"]
            voice = self._en_voices[role]
            generator = pipeline(text, voice=voice, speed=speed)
            chunks = [audio for _, _, audio in generator if audio is not None]
            if not chunks:
                raise SynthesisError("English TTS rendering produced no audio")
            return np.concatenate(chunks)

        engine_key = "vi_a" if role == VoiceRole.A else "vi_b"
        engine = self._engines[engine_key]
        speech, _ = engine.synthesize(text, speed=speed)
        if speech is None or len(speech) == 0:
            raise SynthesisError("Vietnamese TTS rendering produced no audio")
        return np.asarray(speech, dtype=np.float32)

    async def synthesize(
        self,
        text: str,
        lang: Language = Language.VI,
        role: VoiceRole = VoiceRole.A,
        speed: float = 1.0,
    ) -> SynthesisResult:
        """Synthesize text into a complete 24kHz 16-bit PCM WAV payload."""
        cleaned = self._validate_inputs(text, speed)

        async with self._semaphore:
            try:
                speech = await asyncio.to_thread(
                    self._render_sync, cleaned, lang, role, speed
                )
                normalized = normalize_audio(speech, self._settings.peak_target)
                wav_bytes = await asyncio.to_thread(
                    encode_wav, normalized, self._settings.sample_rate
                )
                duration = float(len(normalized)) / float(self._settings.sample_rate)
                return SynthesisResult(
                    audio_wav=wav_bytes,
                    sample_rate=self._settings.sample_rate,
                    duration_seconds=duration,
                )
            except (ValidationError, EngineNotReadyError, SynthesisError):
                raise
            except Exception as exc:
                logger.exception("TTS synthesis failed for text=%r", cleaned[:40])
                raise SynthesisError(str(exc)) from exc

    async def synthesize_stream(
        self,
        text: str,
        lang: Language = Language.VI,
        role: VoiceRole = VoiceRole.A,
        speed: float = 1.0,
    ) -> AsyncIterator[bytes]:
        """Yield raw 24kHz signed 16-bit little-endian mono PCM chunks."""
        cleaned = self._validate_inputs(text, speed)

        async with self._semaphore:
            if lang == Language.EN:
                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()

                def _produce_en() -> None:
                    try:
                        pipeline = self._engines["en"]
                        voice = self._en_voices[role]
                        emitted = False
                        for _, _, audio in pipeline(cleaned, voice=voice, speed=speed):
                            if audio is None:
                                continue
                            emitted = True
                            chunk_pcm = float_to_pcm16(
                                normalize_audio(audio, self._settings.peak_target)
                            )
                            loop.call_soon_threadsafe(queue.put_nowait, chunk_pcm)
                        if not emitted:
                            raise SynthesisError("English TTS rendering produced no audio")
                        loop.call_soon_threadsafe(queue.put_nowait, None)
                    except Exception as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, exc)

                producer_task = asyncio.create_task(asyncio.to_thread(_produce_en))
                try:
                    while True:
                        item = await queue.get()
                        if item is None:
                            break
                        if isinstance(item, Exception):
                            if isinstance(item, SynthesisError):
                                raise item
                            logger.exception("Streaming EN TTS failed for text=%r", cleaned[:40])
                            raise SynthesisError(str(item)) from item
                        yield item
                finally:
                    await producer_task
            else:
                try:
                    speech = await asyncio.to_thread(
                        self._render_sync, cleaned, lang, role, speed
                    )
                    normalized = normalize_audio(speech, self._settings.peak_target)
                    for start in range(0, len(normalized), STREAM_CHUNK_SAMPLES):
                        chunk = normalized[start : start + STREAM_CHUNK_SAMPLES]
                        yield float_to_pcm16(chunk)
                except (ValidationError, EngineNotReadyError, SynthesisError):
                    raise
                except Exception as exc:
                    logger.exception("Streaming VI TTS failed for text=%r", cleaned[:40])
                    raise SynthesisError(str(exc)) from exc
