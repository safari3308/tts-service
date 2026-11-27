"""Unit tests for TTSService."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from tts_service.config import Settings
from tts_service.domain import EngineNotReadyError, Language, ValidationError, VoiceRole
from tts_service.services import TTSService


async def test_synthesize_vietnamese_wav(
    tts_service: TTSService, fake_engines: dict[str, Any]
) -> None:
    result = await tts_service.synthesize(
        text="Xin chao", lang=Language.VI, role=VoiceRole.B, speed=1.25
    )

    assert result.sample_rate == 24000
    assert result.duration_seconds == pytest.approx(0.5, abs=0.01)
    assert fake_engines["vi_b"].calls == [("Xin chao", 1.25)]

    samples, sr = sf.read(io.BytesIO(result.audio_wav))
    assert sr == 24000
    assert len(samples) == 12000
    assert float(np.max(np.abs(samples))) == pytest.approx(0.95, abs=0.02)


async def test_synthesize_english_wav(
    tts_service: TTSService, fake_engines: dict[str, Any]
) -> None:
    result = await tts_service.synthesize(
        text="Hello world", lang=Language.EN, role=VoiceRole.A, speed=1.0
    )

    assert result.sample_rate == 24000
    assert fake_engines["en"].calls == [("Hello world", "af_heart", 1.0)]
    samples, sr = sf.read(io.BytesIO(result.audio_wav))
    assert sr == 24000
    assert len(samples) == 12000


async def test_synthesize_stream_english_yields_multiple_chunks(
    tts_service: TTSService,
) -> None:
    chunks = [
        chunk
        async for chunk in tts_service.synthesize_stream(
            text="Streaming test", lang=Language.EN, role=VoiceRole.B, speed=1.0
        )
    ]
    assert len(chunks) == 2
    # Each chunk is 6000 int16 samples -> 12000 bytes
    assert all(len(c) == 12000 for c in chunks)


async def test_synthesize_validation_errors(tts_service: TTSService) -> None:
    with pytest.raises(ValidationError):
        await tts_service.synthesize(text="   ")

    with pytest.raises(ValidationError):
        await tts_service.synthesize(text="hello", speed=10.0)


async def test_synthesize_when_not_ready(test_settings: Settings) -> None:
    unloaded = TTSService(test_settings)
    with pytest.raises(EngineNotReadyError):
        await unloaded.synthesize(text="hello")


def test_list_voices_separates_vi_and_en(tts_service: TTSService) -> None:
    all_data = tts_service.list_voices()
    assert all_data["engine"] == "kokoro"
    assert all_data["default_voices"]["vi"] == "duc_duy"
    assert all_data["default_voices"]["en"] == "af_heart"

    vi_voices = tts_service.list_voices(lang=Language.VI)["voices"]
    en_voices = tts_service.list_voices(lang=Language.EN)["voices"]
    assert any(v.id == "duc_duy" for v in vi_voices)
    assert all("vi" in v.languages for v in vi_voices)
    assert any(v.id == "af_heart" for v in en_voices)
    assert any(v.id == "bf_emma" for v in en_voices)
    assert all("en" in v.languages for v in en_voices)


async def test_synthesize_explicit_en_voice(tts_service: TTSService) -> None:
    result = await tts_service.synthesize(
        text="Explicit voice test", lang=Language.EN, voice="bf_emma", speed=1.0
    )
    assert result.sample_rate == 24000
    assert result.audio_wav[:4] == b"RIFF"
