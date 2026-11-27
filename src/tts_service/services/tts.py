"""Kokoro neural TTS synthesis service."""

from __future__ import annotations

import asyncio
import io
import logging
import threading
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
    VoiceInfo,
    VoiceRole,
)

logger = logging.getLogger(__name__)

MIN_SPEED = 0.25
MAX_SPEED = 4.0
STREAM_CHUNK_SAMPLES = 24000  # 1 second of 24kHz mono audio

# Curated English voices from hexgrad/Kokoro-82M (American & British English).
KOKORO_EN_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="af_heart", name="Heart", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_bella", name="Bella", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_nicole", name="Nicole", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_aoede", name="Aoede", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_kore", name="Kore", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_sarah", name="Sarah", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_nova", name="Nova", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_sky", name="Sky", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_alloy", name="Alloy", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_jessica", name="Jessica", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="af_river", name="River", languages=("en",), gender="female", description="American English · Female"),
    VoiceInfo(id="am_michael", name="Michael", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="am_fenrir", name="Fenrir", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="am_puck", name="Puck", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="am_echo", name="Echo", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="am_eric", name="Eric", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="am_liam", name="Liam", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="am_onyx", name="Onyx", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="am_adam", name="Adam", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="am_santa", name="Santa", languages=("en",), gender="male", description="American English · Male"),
    VoiceInfo(id="bf_emma", name="Emma", languages=("en",), gender="female", description="British English · Female"),
    VoiceInfo(id="bf_isabella", name="Isabella", languages=("en",), gender="female", description="British English · Female"),
    VoiceInfo(id="bf_alice", name="Alice", languages=("en",), gender="female", description="British English · Female"),
    VoiceInfo(id="bf_lily", name="Lily", languages=("en",), gender="female", description="British English · Female"),
    VoiceInfo(id="bm_george", name="George", languages=("en",), gender="male", description="British English · Male"),
    VoiceInfo(id="bm_fable", name="Fable", languages=("en",), gender="male", description="British English · Male"),
    VoiceInfo(id="bm_lewis", name="Lewis", languages=("en",), gender="male", description="British English · Male"),
    VoiceInfo(id="bm_daniel", name="Daniel", languages=("en",), gender="male", description="British English · Male"),
)

_FALLBACK_VI_VOICES: tuple[tuple[str, str], ...] = (
    ("duc_duy", "Đức Duy"),
    ("hung_thinh", "Hưng Thịnh"),
    ("diem_trinh", "Diễm Trinh"),
    ("duc_an", "Đức An"),
    ("mai_linh", "Mai Linh"),
    ("mai_loan", "Mai Loan"),
    ("manh_dung", "Mạnh Dũng"),
    ("my_yen", "Mỹ Yến"),
    ("ngoc_huyen", "Ngọc Huyền"),
    ("phat_tai", "Phát Tài"),
    ("storyvert", "Storyvert"),
    ("thanh_dat", "Thành Đạt"),
    ("thuc_trinh", "Thục Trinh"),
    ("tuan_ngoc", "Tuấn Ngọc"),
)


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
        self._vi_voices: dict[VoiceRole, str] = {
            VoiceRole.A: settings.vi_voice_a,
            VoiceRole.B: settings.vi_voice_b,
        }
        self._vi_voicepacks: dict[str, Any] = {}
        self._vi_lock = threading.Lock()
        self._en_lock = threading.Lock()
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_tts)
        self._ready = engines is not None and len(engines) > 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def sample_rate(self) -> int:
        return self._settings.sample_rate

    def service_info(self) -> dict[str, Any]:
        """Return active TTS engine/model metadata and sample-rate configuration."""
        return {
            "engine": "kokoro",
            "model": "kokoro-v1",
            "sample_rate": self._settings.sample_rate,
            "native_sample_rate": 24000,
            "voices": {
                "vi_a": self._settings.vi_voice_a,
                "vi_b": self._settings.vi_voice_b,
                "en_a": self._settings.en_voice_a,
                "en_b": self._settings.en_voice_b,
            },
        }

    @staticmethod
    def _load_vi_voice_catalog() -> list[VoiceInfo]:
        try:
            import kokoro_vietnamese

            voices: list[VoiceInfo] = []
            for voice_id, meta in kokoro_vietnamese.VOICES.items():
                label = str(meta.get("label", voice_id)).strip()
                # Capitalize lowercase labels like "đức duy" -> "Đức Duy"
                if label == label.lower():
                    label = label.title()
                voices.append(
                    VoiceInfo(
                        id=voice_id,
                        name=label,
                        languages=("vi",),
                        gender="",
                        description="Vietnamese · Kokoro",
                    )
                )
            return voices
        except Exception:
            return [
                VoiceInfo(
                    id=vid,
                    name=label,
                    languages=("vi",),
                    gender="",
                    description="Vietnamese · Kokoro",
                )
                for vid, label in _FALLBACK_VI_VOICES
            ]

    def list_voices(self, lang: Language | None = None) -> dict[str, Any]:
        """Return available Kokoro voices (per-language) and defaults."""
        all_voices: list[VoiceInfo] = [*self._load_vi_voice_catalog(), *KOKORO_EN_VOICES]
        if lang is not None:
            filtered = [v for v in all_voices if lang.value in v.languages]
        else:
            filtered = all_voices

        return {
            "engine": "kokoro",
            "voices": filtered,
            "default_voices": {
                "vi": self._settings.vi_voice_a,
                "en": self._settings.en_voice_a,
            },
        }

    def load(self) -> None:
        """Load Vietnamese and English Kokoro models into memory."""
        if self._ready:
            return

        device = self._settings.resolve_device()
        logger.info("Loading Kokoro TTS engines on device=%s", device)

        from kokoro import KPipeline
        from kokoro_vietnamese import KokoroVietnamese

        vi_engine = KokoroVietnamese(device=device, voice=self._settings.vi_voice_a)
        self._vi_voicepacks[self._settings.vi_voice_a] = vi_engine.voicepack

        self._engines = {
            "vi": vi_engine,
            "en": KPipeline(lang_code="a"),
        }
        self._ready = True
        logger.info("Kokoro TTS engines loaded successfully")

    def _get_vi_voicepack(self, voice: str) -> Any:
        if voice in self._vi_voicepacks:
            return self._vi_voicepacks[voice]
        try:
            import torch
            from kokoro_vietnamese.core import (
                DEFAULT_HF_REPO_ID,
                DEFAULT_VOICEPACK_FILE,
                _download_or_resolve,
                resolve_voicepack_filename,
            )

            filename = resolve_voicepack_filename(voice, None)
            vp_path = _download_or_resolve(DEFAULT_HF_REPO_ID, DEFAULT_VOICEPACK_FILE, filename)
            vp = torch.load(vp_path, map_location="cpu", weights_only=True)
            self._vi_voicepacks[voice] = vp
            return vp
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    def _resolve_en_pipeline(self, voice: str) -> Any:
        if voice.startswith(("bf_", "bm_")):
            if "en_b" in self._engines:
                return self._engines["en_b"]
            with self._en_lock:
                if "en_b" not in self._engines:
                    base_en = self._engines.get("en")
                    # Only lazily load KPipeline(lang_code="b") when running with real Kokoro
                    if base_en is not None and type(base_en).__name__ == "KPipeline":
                        from kokoro import KPipeline

                        self._engines["en_b"] = KPipeline(lang_code="b")
                    else:
                        return base_en
                return self._engines["en_b"]
        return self._engines["en"]

    def _resolve_en_voice(self, role: VoiceRole, voice: str | None = None) -> str:
        if voice and voice.strip():
            return voice.strip()
        return self._en_voices[role]

    def _resolve_vi_voice(self, role: VoiceRole, voice: str | None = None) -> str:
        if voice and voice.strip():
            return voice.strip()
        return self._vi_voices[role]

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
        voice: str | None = None,
    ) -> np.ndarray:
        if lang == Language.EN:
            resolved_voice = self._resolve_en_voice(role, voice)
            pipeline = self._resolve_en_pipeline(resolved_voice)
            generator = pipeline(text, voice=resolved_voice, speed=speed)
            chunks = [audio for _, _, audio in generator if audio is not None]
            if not chunks:
                raise SynthesisError("English TTS rendering produced no audio")
            return np.concatenate(chunks)

        resolved_voice = self._resolve_vi_voice(role, voice)
        if "vi" in self._engines:
            engine = self._engines["vi"]
            with self._vi_lock:
                if hasattr(engine, "voicepack"):
                    engine.voicepack = self._get_vi_voicepack(resolved_voice)
                speech, _ = engine.synthesize(text, speed=speed)
        else:
            # Compatibility path for unit tests injecting separate vi_a / vi_b fakes
            if resolved_voice == self._settings.vi_voice_b and "vi_b" in self._engines:
                engine = self._engines["vi_b"]
            elif resolved_voice == self._settings.vi_voice_a and "vi_a" in self._engines:
                engine = self._engines["vi_a"]
            else:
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
        voice: str | None = None,
    ) -> SynthesisResult:
        """Synthesize text into a complete 24kHz 16-bit PCM WAV payload."""
        cleaned = self._validate_inputs(text, speed)

        async with self._semaphore:
            try:
                speech = await asyncio.to_thread(
                    self._render_sync, cleaned, lang, role, speed, voice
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
        voice: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Yield raw 24kHz signed 16-bit little-endian mono PCM chunks."""
        cleaned = self._validate_inputs(text, speed)

        async with self._semaphore:
            if lang == Language.EN:
                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()

                def _produce_en() -> None:
                    try:
                        resolved_voice = self._resolve_en_voice(role, voice)
                        pipeline = self._resolve_en_pipeline(resolved_voice)
                        emitted = False
                        for _, _, audio in pipeline(cleaned, voice=resolved_voice, speed=speed):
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
                        self._render_sync, cleaned, lang, role, speed, voice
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
