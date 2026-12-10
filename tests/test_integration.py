"""The integration inside Home Assistant: setup, settings, STT and TTS."""

from pathlib import Path
from unittest.mock import patch

import pytest

from homeassistant.components import stt, tts
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.local_voice.const import DEFAULTS, DOMAIN

from .conftest import to_pcm16k


@pytest.fixture(autouse=True)
async def _enable(enable_custom_integrations, hass: HomeAssistant):
    """The conversation platform needs the assistant's exposed-entity registry."""
    await async_setup_component(hass, "homeassistant", {})
    yield


@pytest.fixture
def installed(engines, hass: HomeAssistant, tmp_path):
    """Models linked into the config dir; host binaries instead of the Linux ones."""
    bins, models = engines
    target = Path(hass.config.path("local_voice"))
    target.mkdir(parents=True, exist_ok=True)
    for name in ("en-ru-uk.tzf", "silero_vad.onnx", "silero_v56_q8.bin"):
        if not (target / name).exists():
            (target / name).symlink_to(models / name)

    async def no_download(*_args):
        return None

    with (
        patch("custom_components.local_voice.ensure_models", no_download),
        patch("custom_components.local_voice.binary_path", lambda name: bins / name),
    ):
        yield


async def test_config_flow_defaults(hass: HomeAssistant):
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": "user"})
    assert result["type"] is FlowResultType.FORM
    schema = result["data_schema"]({})
    assert schema["asr_language"] == "ru"
    assert schema["asr_mode"] == "accurate"
    with patch("custom_components.local_voice.async_setup_entry", return_value=True):
        result = await hass.config_entries.flow.async_configure(result["flow_id"], dict(schema))
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["options"] == DEFAULTS
    again = await hass.config_entries.flow.async_init(DOMAIN, context={"source": "user"})
    assert again["type"] is FlowResultType.ABORT


async def test_stt_and_tts_in_home_assistant(hass: HomeAssistant, installed):
    entry = MockConfigEntry(domain=DOMAIN, options={**DEFAULTS, "intent_enabled": False})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED

    from homeassistant.components.tts.helper import get_engine_instance

    tts_entity = get_engine_instance(hass, "tts.local_voice_speech")
    stt_entity = stt.async_get_speech_to_text_entity(hass, "stt.local_voice_speech_recognition")
    assert tts_entity is not None and stt_entity is not None
    assert [v.voice_id for v in tts_entity.async_get_supported_voices("ru")][0] == "xenia"

    ext, wav = await tts_entity.async_get_tts_audio("Свет на кухне выключен.", "ru", {"voice": "eugene", "speed": "1,1"})
    assert ext == "wav" and wav[:4] == b"RIFF"

    # Through Home Assistant's own TTS manager, as the Assist pipeline uses it.
    result_stream = tts.async_create_stream(hass, "tts.local_voice_speech", "ru", {"voice": "aidar"})
    result_stream.async_set_message("Готово.")
    piped = b"".join([chunk async for chunk in result_stream.async_stream_result()])
    assert len(piped) > 1000

    async def stream():
        pcm = to_pcm16k(wav)
        for i in range(0, len(pcm), 4096):
            yield pcm[i : i + 4096]

    meta = stt.SpeechMetadata(
        language="ru",
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )
    assert stt_entity.check_metadata(meta)
    result = await stt_entity.async_process_audio_stream(meta, stream())
    assert result.result is stt.SpeechResultState.SUCCESS
    assert result.text.lower().rstrip(".") == "свет на кухне выключен"

    # Settings change reloads the entry with the new values.
    flow = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.config_entries.options.async_configure(
        flow["flow_id"], {**DEFAULTS, "asr_mode": "fast", "voice": "baya", "speed": 1.3, "threads": 2,
                          "intent_enabled": False}
    )
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.settings["asr_mode"] == "fast"
    assert entry.runtime_data.settings["threads"] == 2

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
