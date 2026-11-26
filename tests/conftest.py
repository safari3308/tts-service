"""Shared pytest fixtures and lightweight fake TTS engines."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tts_service.config import Settings
from tts_service.services import SubsyncService, TTSService


class FakeViEngine:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[tuple[str, float]] = []

    def synthesize(self, text: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        self.calls.append((text, speed))
        # 0.5 seconds of sine wave at 24kHz
        t = np.linspace(0, 0.5, 12000, endpoint=False, dtype=np.float32)
        wave = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        return wave, 24000


class FakeEnPipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, float]] = []

    def __call__(
        self, text: str, voice: str, speed: float = 1.0
    ) -> Iterator[tuple[str, str, np.ndarray]]:
        self.calls.append((text, voice, speed))
        chunk1 = np.full(6000, 0.25, dtype=np.float32)
        chunk2 = np.full(6000, -0.25, dtype=np.float32)
        yield ("g1", "p1", chunk1)
        yield ("g2", "p2", chunk2)


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        api_token="test-secret-token",
        device="cpu",
        sample_rate=24000,
        peak_target=0.95,
        grpc_reflection=True,
    )


@pytest.fixture
def fake_engines() -> dict[str, Any]:
    return {
        "vi_a": FakeViEngine("vi_a"),
        "vi_b": FakeViEngine("vi_b"),
        "en": FakeEnPipeline(),
    }


@pytest.fixture
def tts_service(test_settings: Settings, fake_engines: dict[str, Any]) -> TTSService:
    return TTSService(test_settings, engines=fake_engines)


class FakeSubsyncService(SubsyncService):
    """SubsyncService double that returns predictable synced SRT bytes."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls: list[tuple[str, int, int]] = []

    async def sync_files(
        self, target_path: Path, ref_path: Path, out_path: Path
    ) -> bytes:
        target_data = target_path.read_bytes()
        ref_data = ref_path.read_bytes()
        self.calls.append((ref_path.suffix, len(target_data), len(ref_data)))
        synced = b"1\n00:00:01,000 --> 00:00:02,000\nSynced line\n"
        out_path.write_bytes(synced)
        return synced


@pytest.fixture
def subsync_service(test_settings: Settings) -> FakeSubsyncService:
    return FakeSubsyncService(test_settings)
