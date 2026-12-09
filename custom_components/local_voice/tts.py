"""Local text-to-speech entity (Silero v5.6, Russian)."""

from __future__ import annotations

from typing import Any

from homeassistant.components.tts import ATTR_VOICE, TextToSpeechEntity, Voice
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import LocalVoiceConfigEntry, device_info
from .const import CONF_SPEED, CONF_THREADS, CONF_VOICE, TTS_LANGUAGES, VOICES
from .engine import EngineError, synthesize

ATTR_SPEED = "speed"


async def async_setup_entry(
    hass: HomeAssistant,
    entry: LocalVoiceConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the text-to-speech entity."""
    async_add_entities([LocalVoiceTTS(entry)])


def parse_speed(value: Any, default: float) -> float:
    """Speech speed from an option: accepts 1.2 and "1,2", clamps to 0.5-2."""
    try:
        speed = float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return default
    return min(2.0, max(0.5, speed))


class LocalVoiceTTS(TextToSpeechEntity):
    """Speak answers on this machine."""

    _attr_has_entity_name = True
    _attr_translation_key = "tts"
    _attr_supported_languages = TTS_LANGUAGES
    _attr_default_language = "ru"
    _attr_supported_options = [ATTR_VOICE, ATTR_SPEED]

    def __init__(self, entry: LocalVoiceConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_tts"
        self._attr_device_info = device_info(entry)
        settings = entry.runtime_data.settings
        self._attr_default_options = {
            ATTR_VOICE: settings[CONF_VOICE],
            ATTR_SPEED: settings[CONF_SPEED],
        }

    @callback
    def async_get_supported_voices(self, language: str) -> list[Voice] | None:
        if language not in TTS_LANGUAGES:
            return None
        return [Voice(voice_id, name) for voice_id, name in VOICES.items()]

    async def async_get_tts_audio(
        self, message: str, language: str, options: dict[str, Any]
    ) -> tuple[str | None, bytes | None]:
        data = self._entry.runtime_data
        settings = data.settings
        voice = options.get(ATTR_VOICE) or settings[CONF_VOICE]
        if voice not in VOICES:
            voice = settings[CONF_VOICE]
        speed = parse_speed(options.get(ATTR_SPEED, settings[CONF_SPEED]), settings[CONF_SPEED])
        try:
            audio = await synthesize(
                data.tts_binary, data.tts_model, message, voice, speed, int(settings[CONF_THREADS])
            )
        except EngineError as err:
            raise HomeAssistantError(str(err)) from err
        return "wav", audio
