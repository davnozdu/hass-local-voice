"""Local Voice: on-device Russian speech recognition and synthesis for Assist."""

from __future__ import annotations

import logging

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo

from .const import (
    CONF_INTENT_EMBEDDED,
    CONF_INTENT_ENABLED,
    CONF_INTENT_URL,
    CONF_THREADS,
    DEFAULTS,
    DOMAIN,
    INTENT_DEFAULT_URL,
    MODEL_ASR,
    MODEL_INTENT,
    MODEL_TTS,
    MODEL_VAD,
    MODELS,
    MODELS_DIR,
)
from .engine import AsrServer, EngineError, binary_path
from .llama import LlamaError, LlamaServer
from .models import ModelError, ensure_models

PLATFORMS = [Platform.STT, Platform.TTS, Platform.CONVERSATION]

_LOGGER = logging.getLogger(__name__)


@dataclass
class LocalVoiceData:
    """Runtime state of a config entry."""

    settings: dict[str, Any]
    asr: AsrServer
    tts_binary: Path
    tts_model: Path
    llama: LlamaServer | None = None


type LocalVoiceConfigEntry = ConfigEntry[LocalVoiceData]


def device_info(entry: ConfigEntry) -> DeviceInfo:
    """One service device holding both entities."""
    return DeviceInfo(
        identifiers={(DOMAIN, entry.entry_id)},
        name="Local Voice",
        manufacturer="hass-local-voice",
        model="tinyasr en-ru-uk + Silero v5.6",
        entry_type=DeviceEntryType.SERVICE,
    )


def merged_settings(entry: ConfigEntry) -> dict[str, Any]:
    """Defaults, then setup data, then options."""
    return {**DEFAULTS, **entry.data, **entry.options}


async def async_setup_entry(hass: HomeAssistant, entry: LocalVoiceConfigEntry) -> bool:
    """Download models if needed, start the recognizer, add the STT and TTS entities."""
    settings = merged_settings(entry)
    directory = Path(hass.config.path(MODELS_DIR))
    try:
        await ensure_models(hass, async_get_clientsession(hass), directory, MODELS)
        asr_bin = await hass.async_add_executor_job(binary_path, "lvasr")
        tts_bin = await hass.async_add_executor_job(binary_path, "xrealtts")
    except (ModelError, EngineError) as err:
        raise ConfigEntryNotReady(str(err)) from err

    asr = AsrServer(
        asr_bin, directory / MODEL_ASR.name, directory / MODEL_VAD.name, int(settings[CONF_THREADS])
    )
    try:
        await asr.start()
    except (EngineError, OSError) as err:
        raise ConfigEntryNotReady(f"Speech recognition did not start: {err}") from err

    llama: LlamaServer | None = None
    if settings.get(CONF_INTENT_ENABLED) and settings.get(CONF_INTENT_URL) == INTENT_DEFAULT_URL:
        try:
            await ensure_models(hass, async_get_clientsession(hass), directory, (MODEL_INTENT,))
            llama_bin = await hass.async_add_executor_job(binary_path, "llama-server")
        except (ModelError, EngineError) as err:
            _LOGGER.error("Intent model is not available: %s", err)
        else:
            llama = LlamaServer(
                llama_bin,
                directory / MODEL_INTENT.name,
                int(settings[CONF_THREADS]),
            )
            try:
                await llama.start()
            except Exception as err:  # noqa: BLE001 — speech must work even if the model does not
                _LOGGER.error("Intent model did not start: %s", err)
                llama = None

    entry.runtime_data = LocalVoiceData(settings, asr, tts_bin, directory / MODEL_TTS.name, llama)
    try:
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except BaseException:
        # Setup failed halfway: stop the child processes, otherwise they outlive the entry.
        await asr.stop()
        if llama is not None:
            await llama.stop()
        raise
    entry.async_on_unload(entry.add_update_listener(_async_options_updated))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: LocalVoiceConfigEntry) -> bool:
    """Remove the entities and stop the recognizer."""
    unloaded = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unloaded:
        try:
            await entry.runtime_data.asr.stop()
        finally:
            if entry.runtime_data.llama is not None:
                await entry.runtime_data.llama.stop()
    return unloaded


async def _async_options_updated(hass: HomeAssistant, entry: ConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)
