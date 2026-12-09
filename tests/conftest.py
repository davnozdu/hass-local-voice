"""Shared fixtures.

Engine tests need host builds (./native/build.sh --host) and unpacked models in
$LOCAL_VOICE_MODELS (en-ru-uk.tzf, silero_vad.onnx, silero_v56_q8.bin); they are skipped otherwise.
"""

import os
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
HOST_BIN = ROOT / "native" / "host"
MODELS = Path(os.environ.get("LOCAL_VOICE_MODELS", ROOT / "models"))
NEEDED = ("en-ru-uk.tzf", "silero_vad.onnx", "silero_v56_q8.bin")


@pytest.fixture
def engines() -> tuple[Path, Path]:
    """(binary dir, model dir), or skip."""
    if not all((HOST_BIN / b).is_file() for b in ("lvasr", "xrealtts")):
        pytest.skip("host engine builds missing: run ./native/build.sh --host")
    if not all((MODELS / m).is_file() for m in NEEDED):
        pytest.skip(f"models missing in {MODELS}")
    return HOST_BIN, MODELS


def to_pcm16k(wav_bytes: bytes) -> bytes:
    """48 kHz s16 mono WAV -> 16 kHz s16 mono PCM (take every 3rd sample after a 3-tap average)."""
    import array
    import io

    with wave.open(io.BytesIO(wav_bytes)) as w:
        assert w.getframerate() == 48000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        s = array.array("h", w.readframes(w.getnframes()))
    out = array.array("h", ((s[i] + s[i + 1] + s[i + 2]) // 3 for i in range(0, len(s) - 2, 3)))
    return out.tobytes()
