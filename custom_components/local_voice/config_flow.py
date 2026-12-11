"""Setup and settings UI for Local Voice."""

from __future__ import annotations

from typing import Any

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry, ConfigFlow, ConfigFlowResult, OptionsFlow
from homeassistant.core import callback
from homeassistant.helpers.selector import (
    BooleanSelector,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from .const import (
    ASR_AUTO,
    ASR_LANGUAGES,
    ASR_MODE_ACCURATE,
    ASR_MODE_FAST,
    CONF_ASR_LANGUAGE,
    CONF_ASR_MODE,
    CONF_CLOUD_API_KEY,
    CONF_CLOUD_ENABLED,
    CONF_CLOUD_MODEL,
    CONF_CLOUD_URL,
    CONF_SPEED,
    CONF_INTENT_EMBEDDED,
    CONF_INTENT_ENABLED,
    CONF_INTENT_MODEL,
    CONF_INTENT_TIMEOUT,
    CONF_INTENT_URL,
    CONF_THREADS,
    CONF_VOICE,
    DEFAULTS,
    DOMAIN,
    VOICES,
)


def settings_schema(current: dict[str, Any]) -> vol.Schema:
    """The settings form, prefilled with current values."""
    values = {**DEFAULTS, **current}
    return vol.Schema(
        {
            vol.Required(CONF_ASR_LANGUAGE, default=values[CONF_ASR_LANGUAGE]): SelectSelector(
                SelectSelectorConfig(
                    options=[*ASR_LANGUAGES, ASR_AUTO],
                    translation_key=CONF_ASR_LANGUAGE,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(CONF_ASR_MODE, default=values[CONF_ASR_MODE]): SelectSelector(
                SelectSelectorConfig(
                    options=[ASR_MODE_ACCURATE, ASR_MODE_FAST],
                    translation_key=CONF_ASR_MODE,
                    mode=SelectSelectorMode.LIST,
                )
            ),
            vol.Required(CONF_VOICE, default=values[CONF_VOICE]): SelectSelector(
                SelectSelectorConfig(
                    options=[SelectOptionDict(value=k, label=v) for k, v in VOICES.items()],
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            vol.Required(CONF_SPEED, default=values[CONF_SPEED]): NumberSelector(
                NumberSelectorConfig(min=0.5, max=2.0, step=0.05, mode=NumberSelectorMode.SLIDER)
            ),
            vol.Required(CONF_THREADS, default=values[CONF_THREADS]): NumberSelector(
                NumberSelectorConfig(min=1, max=8, step=1, mode=NumberSelectorMode.BOX)
            ),
            vol.Required(CONF_INTENT_ENABLED, default=values[CONF_INTENT_ENABLED]): BooleanSelector(),
            vol.Required(CONF_INTENT_EMBEDDED, default=values[CONF_INTENT_EMBEDDED]): BooleanSelector(),
            vol.Required(CONF_INTENT_URL, default=values[CONF_INTENT_URL]): TextSelector(),
            vol.Required(CONF_INTENT_MODEL, default=values[CONF_INTENT_MODEL]): TextSelector(),
            vol.Required(CONF_INTENT_TIMEOUT, default=values[CONF_INTENT_TIMEOUT]): NumberSelector(
                NumberSelectorConfig(min=0.5, max=3, step=0.5, mode=NumberSelectorMode.BOX)
            ),
            vol.Required(CONF_CLOUD_ENABLED, default=values[CONF_CLOUD_ENABLED]): BooleanSelector(),
            vol.Required(CONF_CLOUD_URL, default=values[CONF_CLOUD_URL]): TextSelector(),
            vol.Required(CONF_CLOUD_MODEL, default=values[CONF_CLOUD_MODEL]): TextSelector(),
            vol.Required(CONF_CLOUD_API_KEY, default=values[CONF_CLOUD_API_KEY]): TextSelector(
                TextSelectorConfig(type=TextSelectorType.PASSWORD)
            ),
        }
    )


def clean(user_input: dict[str, Any]) -> dict[str, Any]:
    """Store numbers with the right types."""
    return {
        **user_input,
        CONF_SPEED: round(float(user_input[CONF_SPEED]), 2),
        CONF_THREADS: int(user_input[CONF_THREADS]),
        CONF_INTENT_ENABLED: bool(user_input[CONF_INTENT_ENABLED]),
        CONF_INTENT_EMBEDDED: bool(user_input[CONF_INTENT_EMBEDDED]),
        CONF_INTENT_URL: "embedded" if user_input[CONF_INTENT_EMBEDDED] else user_input[CONF_INTENT_URL],
        CONF_INTENT_TIMEOUT: float(user_input[CONF_INTENT_TIMEOUT]),
        CONF_CLOUD_ENABLED: bool(user_input[CONF_CLOUD_ENABLED]),
        CONF_CLOUD_URL: str(user_input[CONF_CLOUD_URL]).strip().rstrip("/"),
        CONF_CLOUD_MODEL: str(user_input[CONF_CLOUD_MODEL]).strip(),
        CONF_CLOUD_API_KEY: str(user_input[CONF_CLOUD_API_KEY]).strip(),
    }


class LocalVoiceConfigFlow(ConfigFlow, domain=DOMAIN):
    """Add Local Voice."""

    VERSION = 1

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        if self._async_current_entries():
            return self.async_abort(reason="single_instance_allowed")
        if user_input is not None:
            return self.async_create_entry(title="Local Voice", data={}, options=clean(user_input))
        return self.async_show_form(step_id="user", data_schema=settings_schema({}))

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return LocalVoiceOptionsFlow()


class LocalVoiceOptionsFlow(OptionsFlow):
    """Change Local Voice settings."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        if user_input is not None:
            return self.async_create_entry(data=clean(user_input))
        return self.async_show_form(
            step_id="init", data_schema=settings_schema(dict(self.config_entry.options))
        )
