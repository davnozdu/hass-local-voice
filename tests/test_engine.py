"""The engine wrappers against the real executables."""

import asyncio

import pytest

from custom_components.local_voice.engine import AsrServer, EngineError, binary_path, synthesize

from .conftest import to_pcm16k

PHRASE = "Включи свет в гостиной и выключи телевизор."


def test_binary_path_per_arch():
    assert binary_path("lvasr", "x86_64").parts[-2:] == ("x86_64", "lvasr")
    assert binary_path("xrealtts", "aarch64").parts[-2:] == ("aarch64", "xrealtts")
    assert binary_path("lvasr", "AMD64").parts[-2] == "x86_64"
    with pytest.raises(EngineError):
        binary_path("lvasr", "armv7l")


async def test_speak_then_recognize(engines):
    bins, models = engines
    wav = await synthesize(bins / "xrealtts", models / "silero_v56_q8.bin", PHRASE, "xenia", 1.0, 4)
    assert wav[:4] == b"RIFF" and len(wav) > 48000
    asr = AsrServer(bins / "lvasr", models / "en-ru-uk.tzf", models / "silero_vad.onnx", 4)
    await asr.start()
    try:
        assert asr.languages == ["en", "ru", "uk"]
        pcm = to_pcm16k(wav)
        for beam in (4, 1):
            text = await asr.recognize(pcm, "ru", beam)
            assert text.lower().rstrip(".") == PHRASE.lower().rstrip(".")
        assert await asr.recognize(b"", "ru", 4) == ""
        assert await asr.recognize(pcm[:1001], "ru", 4) == ""  # odd length, too short
    finally:
        await asr.stop()


async def test_recognizer_restarts_after_crash(engines):
    bins, models = engines
    wav = await synthesize(bins / "xrealtts", models / "silero_v56_q8.bin", "Привет", "aidar", 1.2, 2)
    asr = AsrServer(bins / "lvasr", models / "en-ru-uk.tzf", models / "silero_vad.onnx", 2)
    await asr.start()
    try:
        asr._proc.kill()
        await asr._proc.wait()
        assert "привет" in (await asr.recognize(to_pcm16k(wav), "ru", 1)).lower()
    finally:
        await asr.stop()


async def test_concurrent_requests_are_serialized(engines):
    bins, models = engines
    wav = await synthesize(bins / "xrealtts", models / "silero_v56_q8.bin", "Открой шторы", "baya", 1.0, 4)
    pcm = to_pcm16k(wav)
    asr = AsrServer(bins / "lvasr", models / "en-ru-uk.tzf", models / "silero_vad.onnx", 4)
    await asr.start()
    try:
        results = await asyncio.gather(*(asr.recognize(pcm, "ru", 1) for _ in range(3)))
        assert all("шторы" in r.lower() for r in results)
    finally:
        await asr.stop()


async def test_bad_model_fails_to_start(engines, tmp_path):
    bins, models = engines
    bad = tmp_path / "bad.tzf"
    bad.write_bytes(b"not a model")
    asr = AsrServer(bins / "lvasr", bad, models / "silero_vad.onnx", 1)
    with pytest.raises(EngineError):
        await asr.start()


async def test_synthesize_rejects_empty(engines):
    bins, models = engines
    with pytest.raises(EngineError):
        await synthesize(bins / "xrealtts", models / "silero_v56_q8.bin", "  \n ", "xenia", 1.0, 1)
