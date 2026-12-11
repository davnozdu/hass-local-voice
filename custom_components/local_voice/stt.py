"""Local speech-to-text entity (tinyasr)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterable

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import LocalVoiceConfigEntry, device_info
from .const import ASR_AUTO, ASR_BEAM, ASR_LANGUAGES, CONF_ASR_LANGUAGE, CONF_ASR_MODE
from .engine import EngineError

LOGGER = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 16000 * 2 * 120  # two minutes, the recognizer's limit


async def async_setup_entry(
    hass: HomeAssistant,
    entry: LocalVoiceConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the speech-to-text entity."""
    async_add_entities([LocalVoiceSTT(entry)])


def recognition_languages(setting: str) -> str:
    """The language list passed to the recognizer for a settings value."""
    return ",".join(ASR_LANGUAGES) if setting == ASR_AUTO else setting


class LocalVoiceSTT(SpeechToTextEntity):
    """Recognize speech on this machine."""

    _attr_has_entity_name = True
    _attr_translation_key = "stt"

    def __init__(self, entry: LocalVoiceConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_stt"
        self._attr_device_info = device_info(entry)

    @property
    def supported_languages(self) -> list[str]:
        return list(ASR_LANGUAGES)

    @property
    def supported_formats(self) -> list[AudioFormats]:
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        return [AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> SpeechResult:
        """Collect the phrase, then recognize it in the language chosen in the settings."""
        data = self._entry.runtime_data
        chunks: list[bytes] = []
        size = 0
        async for chunk in stream:
            if size + len(chunk) > MAX_AUDIO_BYTES:
                chunk = chunk[: MAX_AUDIO_BYTES - size]
            chunks.append(chunk)
            size += len(chunk)
            if size >= MAX_AUDIO_BYTES:
                break
        pcm = b"".join(chunks)
        # The audio may come as a WAV file (HTTP API) or as raw PCM (Assist pipeline).
        if pcm[:4] == b"RIFF" and (pos := pcm.find(b"data", 12)) != -1:
            pcm = pcm[pos + 8 :]
        settings = data.settings
        try:
            text = await data.asr.recognize(
                pcm,
                recognition_languages(settings[CONF_ASR_LANGUAGE]),
                ASR_BEAM.get(settings[CONF_ASR_MODE], 4),
            )
        except (EngineError, OSError) as err:
            LOGGER.error("%s", err)
            return SpeechResult(None, SpeechResultState.ERROR)
        return SpeechResult(text, SpeechResultState.SUCCESS)
