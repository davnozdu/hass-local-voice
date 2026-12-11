"""Conversation agent that runs the FunctionGemma intent model in the local add-on."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from collections.abc import Callable
from typing import Any

import aiohttp

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import ATTR_ENTITY_ID
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import intent as intent_helper
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_call_later

from .const import (
    CONF_INTENT_ENABLED,
    CONF_INTENT_MODEL,
    CONF_INTENT_TIMEOUT,
    CONF_INTENT_URL,
    DEFAULTS,
    DOMAIN,
)
from .fast_path import match as fast_match
from .llama import LlamaError
from .commands import (
    COVER_SERVICES,
    MEDIA_SERVICES,
    SERVICES,
    Action,
    Entity,
    brightness_from_step,
    color_kwargs,
    ensure_local_url,
    openai_tools,
    parse_calls,
    pick_status_states,
    state_speech,
    summarize_states,
    system_prompt,
    tools_schema,
)

_LOGGER = logging.getLogger(__name__)

AGENT_ID = f"{DOMAIN}.intent"
MAX_HISTORY = 1
MAX_REMEMBERED = 64


@dataclass
class IntentSettings:
    """Where the model lives and how long to wait for it."""

    url: str
    model: str
    timeout: int
    fast: bool = True


class LocalLlamaError(Exception):
    """The add-on did not answer."""


class LocalLlamaClient:
    """Minimal OpenAI-compatible client for llama-server running next to Home Assistant."""

    def __init__(self, hass: HomeAssistant, settings: IntentSettings) -> None:
        self._hass = hass
        self._session = async_get_clientsession(hass)
        self._settings = settings

    async def async_chat(
        self, url: str, system: str, user: str, tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 160,
            # Схемы инструментов НЕ отправляем: FunctionGemma разворачивает их в 2000 токенов,
            # модель обучена на компактном текстовом описании из system-промпта.
            "stream": False,
        }
        try:
            async with asyncio.timeout(self._settings.timeout):
                response = await self._session.post(f"{url}/v1/chat/completions", json=payload)
                body = await response.json(content_type=None)
        except (TimeoutError, aiohttp.ClientError) as err:
            raise LocalLlamaError(f"model did not answer: {err}") from err
        if response.status != 200:
            raise LocalLlamaError(f"model answered HTTP {response.status}: {str(body)[:200]}")
        choices = body.get("choices") if isinstance(body, dict) else None
        if not choices or not isinstance(choices[0], dict) or not isinstance(choices[0].get("message"), dict):
            raise LocalLlamaError(f"unexpected answer: {str(body)[:200]}")
        return choices[0]["message"]


class LocalVoiceIntentAgent(conversation.ConversationEntity):
    """Russian speech -> Home Assistant service calls, fully on the local host."""

    _attr_has_entity_name = True
    _attr_name = "Local intent"
    _attr_supported_features = conversation.ConversationEntityFeature.CONTROL
    _attr_should_poll = False

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ConfigEntry,
        settings: IntentSettings,
        entities_provider: Callable[[], list[Entity]] | None = None,
        llama: Any = None,
    ) -> None:
        self.hass = hass
        self._entry = entry
        self._settings = settings
        self._entities_provider = entities_provider
        self._llama = llama
        self._client = LocalLlamaClient(hass, settings)
        self._last_entity: dict[str, str] = {}
        self._pending: set[Callable[[], None]] = set()
        self._attr_unique_id = f"{entry.entry_id}_intent"

    @property
    def supported_languages(self) -> list[str] | str:
        return ["ru", "en"]

    async def async_added_to_hass(self) -> None:
        """Register as the Assist agent."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self._entry, self)

    async def async_will_remove_from_hass(self) -> None:
        for cancel in list(self._pending):
            cancel()
        self._pending.clear()
        conversation.async_unset_agent(self.hass, self._entry)
        await super().async_will_remove_from_hass()

    async def async_process(self, user_input: conversation.ConversationInput) -> conversation.ConversationResult:
        """Handle one phrase: простой шаблон -> сразу, свободная формулировка -> модель."""
        entities = self._entities()

        fast = fast_match(user_input.text, entities) if self._settings.fast else None
        if fast:
            _LOGGER.debug("fast path: %s", user_input.text)
            speech = await self._async_execute(user_input.conversation_id, fast, entities)
            intent_response = intent_helper.IntentResponse(language=user_input.language)
            intent_response.async_set_speech(speech)
            return conversation.ConversationResult(
                response=intent_response, conversation_id=user_input.conversation_id
            )

        system = system_prompt(entities)
        tools = openai_tools(tools_schema(entities))
        try:
            url = str(self._settings.url)
            if self._llama is not None:
                url = await self._llama.ensure()
            message = await self._client.async_chat(url, system, user_input.text, tools)
        except (LocalLlamaError, LlamaError) as err:
            _LOGGER.warning("%s", err)
            intent_response = intent_helper.IntentResponse(language=user_input.language)
            intent_response.async_set_speech("Модель недоступна.")
            return conversation.ConversationResult(
                response=intent_response,
                conversation_id=user_input.conversation_id,
                continue_conversation=False,
            )

        raw_calls = message.get("tool_calls") or []
        actions = [self._action_from_tool_call(call) for call in raw_calls]
        actions = [action for action in actions if action is not None]
        if not actions:
            actions = parse_calls(str(message.get("content") or ""))

        speech = await self._async_execute(user_input.conversation_id, actions, entities)
        intent_response = intent_helper.IntentResponse(language=user_input.language)
        intent_response.async_set_speech(speech)
        return conversation.ConversationResult(response=intent_response, conversation_id=user_input.conversation_id)

    @callback
    def _action_from_tool_call(self, call: Any) -> Action | None:
        """Accept both `{"function": {...}}` and a flat shape."""
        function = call.get("function", call) if isinstance(call, dict) else None
        if not isinstance(function, dict) or "name" not in function:
            return None
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            import json

            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        return Action(function["name"], arguments) if isinstance(arguments, dict) else None

    def _entities(self) -> list[Entity]:
        """Everything the model may see: controllable devices, scripts, scenes, sensors."""
        if self._entities_provider is not None:
            return self._entities_provider()
        areas = ar.async_get(self.hass)
        registry = er.async_get(self.hass)
        from .commands import DOMAINS

        result: list[Entity] = []
        for state in self.hass.states.async_all(DOMAINS):
            if state.domain not in DOMAINS:
                continue
            entry = registry.async_get(state.entity_id)
            area_id = entry.area_id if entry else None
            area_name = areas.async_get_area(area_id).name if area_id else None
            result.append(
                Entity(
                    entity_id=state.entity_id,
                    name=entry.name or state.attributes.get("friendly_name") or state.entity_id,
                    area=area_name,
                    domain=state.domain,
                )
            )
        return sorted(result, key=lambda item: (item.domain, item.entity_id))

    async def _async_execute(
        self, conversation_id: str, actions: list[Action], entities: list[Entity]
    ) -> str:
        """Run the parsed calls and describe the outcome."""
        if not actions:
            return "Не понял команду."
        spoken: list[str] = []
        for action in actions:
            try:
                spoken.append(await self._async_run(conversation_id, action, entities))
            except (ValueError, KeyError, TypeError, AttributeError, HomeAssistantError) as err:
                _LOGGER.debug("bad call %s: %s", action, err)
                spoken.append("Не понял команду.")
        return " ".join(part for part in spoken if part)

    async def _async_run(self, conversation_id: str, action: Action, entities: list[Entity]) -> str:
        handlers = {
            "set_device_state": self._state,
            "set_brightness": self._brightness,
            "set_light_color": self._color,
            "set_device_value": self._value,
            "get_device_status": self._status,
            "media_control": self._media,
            "run_script": self._script,
            "activate_scene": self._scene,
        }
        handler = handlers.get(action.name)
        if handler is None:
            raise ValueError(action.name)
        return await handler(conversation_id, action.arguments, entities)

    def _remember(self, conversation_id: str, entity_id: str) -> None:
        """Remember the last device per conversation, bounded so it cannot grow forever."""
        self._last_entity.pop(conversation_id, None)
        self._last_entity[conversation_id] = entity_id
        while len(self._last_entity) > MAX_REMEMBERED:
            self._last_entity.pop(next(iter(self._last_entity)))

    def _resolve(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> list[str]:
        """entity_id / last / area / domain -> concrete entity ids."""
        by_id = {item.entity_id: item for item in entities}
        target = arguments.get("entity_id")
        if target == "last":
            last = self._last_entity.get(conversation_id)
            return [last] if last in by_id else []
        area = arguments.get("area")
        domain = arguments.get("domain")
        if target and target != "all" and target in by_id:
            return [target]
        if target == "all" and not domain:
            # «весь свет» — это лампы, а не всё, что есть в доме
            domain = "light"
        selected = list(by_id.values())
        if area:
            selected = [item for item in selected if item.area == area or area == "дом"]
        if domain:
            selected = [item for item in selected if item.domain == domain]
        elif area:
            selected = [item for item in selected if item.domain in ("light", "switch", "climate", "cover", "media_player")]
        if not area and not domain:
            selected = [item for item in selected if item.domain in ("light", "switch")]
        return [item.entity_id for item in selected]

    async def _state(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        service = arguments.get("service")
        targets = self._resolve(conversation_id, arguments, entities)
        if not targets:
            return "Не нашёл такой прибор."
        delay = arguments.get("delay_min")
        domain_map = {item.entity_id: item.domain for item in entities}

        done: list[str] = []

        async def call() -> None:
            for entity_id in targets:
                domain = domain_map.get(entity_id, entity_id.split(".", 1)[0])
                if domain == "cover":
                    # «включи/выключи» для штор — это открыть/закрыть
                    cover_service = {"turn_on": "open", "turn_off": "close"}.get(service, service)
                    if cover_service in COVER_SERVICES:
                        await self.hass.services.async_call(
                            "cover", COVER_SERVICES[cover_service], {ATTR_ENTITY_ID: entity_id}, blocking=True
                        )
                        done.append(entity_id)
                    continue
                # «открой/закрой» для света и розеток — это включить/выключить
                plain = {"open": "turn_on", "close": "turn_off"}.get(service, service)
                if plain in SERVICES:
                    await self.hass.services.async_call(
                        domain, SERVICES[plain], {ATTR_ENTITY_ID: entity_id}, blocking=True
                    )
                    done.append(entity_id)

        if service not in SERVICES and service not in COVER_SERVICES:
            return "Не понял команду."
        if delay:
            cancel_holder: list[Callable[[], None]] = []

            def fire(_now: Any) -> None:
                self._pending.discard(cancel_holder[0])
                self.hass.async_create_task(call())

            cancel_holder.append(async_call_later(self.hass, float(delay) * 60, fire))
            self._pending.add(cancel_holder[0])
            return f"Выполню через {int(float(delay))} мин."
        await call()
        if not done:
            return "Не понял команду."
        self._remember(conversation_id, done[0])
        names = [next((i.name for i in entities if i.entity_id == t), t) for t in done[:3]]
        verb = {"turn_on": "Включил", "turn_off": "Выключил", "toggle": "Переключил",
                "open": "Открыл", "close": "Закрыл"}.get(service, "Готово")
        return f"{verb}: {', '.join(names)}."

    async def _brightness(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        if not targets:
            return "Не нашёл свет."
        for entity_id in targets:
            state = self.hass.states.get(entity_id)
            if arguments.get("value") is not None:
                percent = max(0, min(100, int(float(arguments["value"]))))
            else:
                current = state.attributes.get("brightness") if state else None
                current_pct = round(current / 255 * 100) if current else None
                percent = brightness_from_step(current_pct, float(arguments.get("step", 0)))
            await self.hass.services.async_call(
                "light", "turn_on", {ATTR_ENTITY_ID: entity_id, "brightness_pct": percent}, blocking=True
            )
        self._remember(conversation_id, targets[0])
        return f"Яркость {percent}%."

    async def _color(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        if not targets:
            return "Не нашёл свет."
        payload = color_kwargs(arguments["color"])
        for entity_id in targets:
            await self.hass.services.async_call("light", "turn_on", {ATTR_ENTITY_ID: entity_id, **payload}, blocking=True)
        self._remember(conversation_id, targets[0])
        return "Готово."

    async def _value(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        if not targets:
            return "Не нашёл прибор."
        domain_map = {item.entity_id: item.domain for item in entities}
        changed = False
        for entity_id in targets:
            domain = domain_map.get(entity_id, entity_id.split(".", 1)[0])
            if domain == "climate":
                if arguments.get("value") is not None:
                    await self.hass.services.async_call(
                        "climate", "set_temperature",
                        {ATTR_ENTITY_ID: entity_id, "temperature": float(arguments["value"])}, blocking=True)
                    changed = True
                elif arguments.get("step") is not None:
                    state = self.hass.states.get(entity_id)
                    current = state.attributes.get("temperature") if state else None
                    if current is None:
                        continue
                    await self.hass.services.async_call(
                        "climate", "set_temperature",
                        {ATTR_ENTITY_ID: entity_id, "temperature": float(current) + float(arguments["step"])}, blocking=True)
                    changed = True
            elif domain == "cover":
                if arguments.get("value") is not None:
                    await self.hass.services.async_call(
                        "cover", "set_cover_position",
                        {ATTR_ENTITY_ID: entity_id, "position": int(float(arguments["value"]))}, blocking=True)
                    changed = True
        if not changed:
            return "Не понял команду."
        self._remember(conversation_id, targets[0])
        return "Готово."

    async def _status(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        targets = self._resolve(conversation_id, arguments, entities)
        states = [self.hass.states.get(entity_id) for entity_id in targets]
        states = [state for state in states if state is not None]
        kind = arguments.get("state")
        if len(states) == 1 and arguments.get("entity_id") not in (None, "all") and not arguments.get("area"):
            return state_speech(states[0])
        return summarize_states(pick_status_states(states, kind))

    async def _media(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        service = MEDIA_SERVICES.get(arguments.get("action") or "")
        targets = self._resolve(conversation_id, arguments, entities)
        if not service or not targets:
            return "Не понял."
        for entity_id in targets:
            await self.hass.services.async_call("media_player", service, {ATTR_ENTITY_ID: entity_id}, blocking=True)
        return "Готово."

    async def _script(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        script_id = str(arguments.get("script_id") or "")
        if not script_id.startswith("script."):
            return "Не нашёл сценарий."
        await self.hass.services.async_call("script", "turn_on", {ATTR_ENTITY_ID: script_id}, blocking=True)
        return "Запустил сценарий."

    async def _scene(self, conversation_id: str, arguments: dict[str, Any], entities: list[Entity]) -> str:
        scene_id = str(arguments.get("scene_id") or "")
        if not scene_id.startswith("scene."):
            return "Не нашёл сцену."
        await self.hass.services.async_call("scene", "turn_on", {ATTR_ENTITY_ID: scene_id}, blocking=True)
        return "Включил сцену."


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddEntitiesCallback
) -> None:
    """Add the intent agent when the model address is configured."""
    settings = {**DEFAULTS, **entry.data, **entry.options}
    if not settings.get(CONF_INTENT_ENABLED):
        return
    llama = getattr(entry.runtime_data, "llama", None)
    if llama is not None:
        url = settings[CONF_INTENT_URL]
    else:
        try:
            url = ensure_local_url(str(settings[CONF_INTENT_URL]))
        except ValueError as err:
            _LOGGER.error("intent model address must stay local: %s", err)
            return
    async_add_entities(
        [
            LocalVoiceIntentAgent(
                hass,
                entry,
                IntentSettings(url=url, model=str(settings[CONF_INTENT_MODEL]), timeout=int(settings[CONF_INTENT_TIMEOUT])),
                llama=llama,
            )
        ]
    )
