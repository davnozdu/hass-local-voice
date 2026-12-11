"""FunctionGemma intent engine: turns a Russian phrase into Home Assistant service calls.

Everything here is either pure Python or plain Home Assistant objects, so the same code
feeds the conversation entity, the tests and the add-on smoke check. The language model
is never called anywhere but the local llama-server: `ensure_local_url` refuses anything
that is not loopback or the add-on host.
"""

from __future__ import annotations

import ipaddress
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

CALL_RE = re.compile(r"call:(\w+)(\{[^{}]*\})")
ESCAPE = "<escape>"


def _loose_dict(body: str) -> dict[str, Any]:
    """Parse the Gemma style `{entity_id:<escape>light.kitchen<escape>,service:<escape>turn_on<escape>}`."""
    text = body.strip()
    if not (text.startswith("{") and text.endswith("}")):
        raise ValueError("not a dict")
    result: dict[str, Any] = {}
    depth = 0
    chunk = ""
    parts: list[str] = []
    for char in text[1:-1]:
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(chunk)
            chunk = ""
            continue
        chunk += char
    parts.append(chunk)
    for part in parts:
        if ":" not in part:
            continue
        key, _, value = part.partition(":")
        key = key.strip().strip('"').strip("'")
        value = value.replace(ESCAPE, "").strip()
        if not key:
            continue
        if value.lower() in ("true", "false"):
            result[key] = value.lower() == "true"
            continue
        try:
            result[key] = json.loads(value)
            continue
        except json.JSONDecodeError:
            pass
        try:
            result[key] = int(value)
            continue
        except ValueError:
            pass
        try:
            result[key] = float(value)
            continue
        except ValueError:
            pass
        result[key] = value.strip('"').strip("'")
    return result

DOMAINS = ("light", "switch", "climate", "cover", "media_player", "sensor", "script", "scene", "weather")
WEATHER_RU = {
    "sunny": "солнечно", "clear-night": "ясно", "cloudy": "облачно", "partlycloudy": "переменная облачность",
    "rainy": "дождь", "pouring": "ливень", "snowy": "снег", "snowy-rainy": "мокрый снег", "fog": "туман",
    "windy": "ветрено", "windy-variant": "ветрено", "hail": "град", "lightning": "гроза",
    "lightning-rainy": "гроза с дождём", "exceptional": "необычная погода",
}
CONTROLLABLE = ("light", "switch", "climate", "cover", "media_player")
SENSOR_KINDS = {"temperature": "temp", "humidity": "humidity", "carbon_dioxide": "co2"}
TEMP_UNITS = {"°C": "градуса", "°F": "градуса"}

COLORS: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
}
WHITE: dict[str, int] = {"warm": 2200, "neutral": 4000, "cold": 6500}
SERVICES = {"turn_on": "turn_on", "turn_off": "turn_off", "toggle": "toggle"}
COVER_SERVICES = {"open": "open_cover", "close": "close_cover"}
MEDIA_SERVICES = {
    "play_pause": "media_play_pause",
    "next": "media_next_track",
    "prev": "media_previous_track",
    "volume_up": "volume_up",
    "volume_down": "volume_down",
}


@dataclass(frozen=True)
class Entity:
    """A device the model is allowed to see."""

    entity_id: str
    name: str
    area: str | None
    domain: str

    @property
    def kind(self) -> str:
        return self.domain


@dataclass
class Action:
    """One parsed function call."""

    name: str
    arguments: dict[str, Any]


def ensure_local_url(url: str) -> str:
    """Return the url if it can only be reached from this machine or the add-on network."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("empty host")
    if host in {"localhost", "127.0.0.1", "::1", "homeassistant", "local-llm", "supervisor"}:
        return url
    try:
        address = ipaddress.ip_address(host)
    except ValueError as err:
        raise ValueError(f"{host} is not a local address") from err
    if not address.is_loopback and not address.is_private:
        raise ValueError(f"{host} is not a local address")
    return url


def parse_calls(text: str) -> list[Action]:
    """Pull every `call:name{...}` out of the model answer, JSON or Gemma escapes."""
    actions: list[Action] = []
    for match in CALL_RE.finditer(text or ""):
        body = match.group(2)
        arguments: dict[str, Any] | None
        try:
            parsed = json.loads(body)
            arguments = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            try:
                arguments = _loose_dict(body)
            except ValueError:
                arguments = None
        if arguments:
            actions.append(Action(match.group(1), arguments))
    return actions


def describe_entities(entities: Iterable[Entity]) -> str:
    """The device list the model grounds on: `name — entity_id`."""
    return "; ".join(f"{item.name} — {item.entity_id}" for item in entities)


def area_names(entities: Iterable[Entity]) -> list[str]:
    """Areas plus `дом`, always present so the model can ask for the whole house."""
    areas = sorted({item.area for item in entities if item.area})
    return ["дом", *areas]


def split_by_domain(entities: Sequence[Entity]) -> tuple[list[Entity], list[Entity], list[Entity]]:
    """(devices, scripts, scenes)."""
    devices = [e for e in entities if e.domain in CONTROLLABLE or e.domain == "sensor"]
    scripts = [e for e in entities if e.domain == "script"]
    scenes = [e for e in entities if e.domain == "scene"]
    return devices, scripts, scenes


def system_prompt(entities: Sequence[Entity]) -> str:
    """The same wording the model was trained on."""
    devices, scripts, scenes = split_by_domain(entities)
    parts = [f"Ты — голосовой ассистент умного дома. Устройства: {describe_entities(devices)}."]
    parts.append("Зоны: " + ", ".join(area_names(devices)) + ".")
    if scripts:
        parts.append("Сценарии: " + describe_entities(scripts) + ".")
    if scenes:
        parts.append("Сцены: " + describe_entities(scenes) + ".")
    return " ".join(parts)


def tools_schema(entities: Sequence[Entity]) -> list[dict[str, Any]]:
    """Function schemas, narrowed to the entity ids that actually exist."""
    devices, scripts, scenes = split_by_domain(entities)
    ids = [e.entity_id for e in devices]
    areas = area_names(devices)
    functions: list[dict[str, Any]] = [
        {
            "name": "set_device_state",
            "description": "Включить, выключить, переключить прибор; открыть или закрыть шторы и ворота",
            "parameters": {
                "entity_id": ids + ["all", "last"],
                "area": areas,
                "domain": ["light", "switch", "climate", "cover", "media_player"],
                "service": ["turn_on", "turn_off", "toggle", "open", "close"],
                "delay_min": "number",
            },
            "required": ["service"],
        },
        {
            "name": "set_brightness",
            "description": "Яркость света в процентах, шагом или отложенно",
            "parameters": {
                "entity_id": [e.entity_id for e in devices if e.domain == "light"] + ["all", "last"],
                "area": areas,
                "value": "number",
                "step": "number",
                "delay_min": "number",
            },
            "required": [],
        },
        {
            "name": "set_light_color",
            "description": "Цвет или температура света",
            "parameters": {
                "entity_id": [e.entity_id for e in devices if e.domain == "light"] + ["last"],
                "area": areas,
                "color": list(COLORS) + list(WHITE),
            },
            "required": ["color"],
        },
        {
            "name": "set_device_value",
            "description": "Температура кондиционера 16-30 или шаг, позиция штор 0-100 или шаг",
            "parameters": {
                "entity_id": [e.entity_id for e in devices if e.domain in ("climate", "cover")],
                "value": "number",
                "step": "number",
            },
            "required": ["entity_id"],
        },
        {
            "name": "get_device_status",
            "description": "Состояние прибора, зоны, типа приборов или показания датчика",
            "parameters": {
                "entity_id": ids + ["all", "last"],
                "area": areas,
                "domain": [*CONTROLLABLE, "sensor"],
                "state": ["on", "off"],
            },
            "required": [],
        },
        {
            "name": "media_control",
            "description": "Громкость и воспроизведение",
            "parameters": {
                "entity_id": [e.entity_id for e in devices if e.domain == "media_player"],
                "action": list(MEDIA_SERVICES),
            },
            "required": ["entity_id", "action"],
        },
    ]
    if scripts:
        functions.append(
            {
                "name": "run_script",
                "description": "Запустить сценарий (скрипт): последовательность действий",
                "parameters": {"script_id": [e.entity_id for e in scripts]},
                "required": ["script_id"],
            }
        )
    if scenes:
        functions.append(
            {
                "name": "activate_scene",
                "description": "Активировать сцену: сохранённый набор состояний приборов",
                "parameters": {"scene_id": [e.entity_id for e in scenes]},
                "required": ["scene_id"],
            }
        )
    return functions


def openai_tools(functions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """llama-server speaks the OpenAI tool format; json-schema is generated from our short form."""
    tools: list[dict[str, Any]] = []
    for function in functions:
        properties: dict[str, Any] = {}
        for key, spec in function["parameters"].items():
            if isinstance(spec, list):
                properties[key] = {"type": "string", "enum": spec}
            else:
                properties[key] = {"type": spec}
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": function["name"],
                    "description": function["description"],
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": function.get("required", []),
                    },
                },
            }
        )
    return tools


def brightness_from_step(current: int | None, step: float) -> int:
    """Relative dimming on top of the current level, clamped to 1..100."""
    base = 50 if current is None else current
    return max(1, min(100, round(base + step)))


def color_kwargs(color: str) -> dict[str, Any]:
    """Service payload for a colour name."""
    if color in COLORS:
        red, green, blue = COLORS[color]
        return {"rgb_color": [red, green, blue]}
    return {"color_temp_kelvin": WHITE[color]}


def state_speech(state: Any) -> str:
    """Russian sentence for a single entity state."""
    name = state.name
    domain = state.domain
    unit = state.attributes.get("unit_of_measurement", "")
    if domain == "sensor":
        value = state.state.replace(".", ",")
        return f"{name}: {value} {unit}".strip()
    if domain == "weather":
        temperature = state.attributes.get("temperature")
        text = WEATHER_RU.get(state.state, state.state)
        if temperature is not None:
            return f"Сейчас {text}, {str(temperature).replace('.', ',')} градусов."
        return f"Сейчас {text}."
    if domain == "climate":
        current = state.attributes.get("current_temperature")
        target = state.attributes.get("temperature")
        if current is not None:
            return f"{name}: сейчас {str(current).replace('.', ',')}, цель {str(target).replace('.', ',')}"
        return f"{name}: {state.state}"
    if domain == "cover":
        position = state.attributes.get("current_position")
        return f"{name}: {'открыто' if state.state == 'open' else 'закрыто'}" + (
            f", {position}%" if position is not None else ""
        )
    if domain == "light" and state.state == "on":
        brightness = state.attributes.get("brightness")
        if brightness:
            return f"{name}: включено, яркость {round(brightness / 255 * 100)}%"
        return f"{name}: включено"
    return f"{name}: {'включено' if state.state == 'on' else 'выключено'}"


def summarize_states(states: Sequence[Any]) -> str:
    """Short answer for zone or whole house queries."""
    if not states:
        return "Такого нет."
    on = [s for s in states if s.state == "on"]
    if not on:
        return "Всё выключено."
    return "Включено: " + ", ".join(s.name for s in on) + "."


def pick_status_states(states: Sequence[Any], kind: str | None) -> list[Any]:
    """Narrow a list of states to on/off devices or to plain sensors."""
    if kind in ("on", "off"):
        return [s for s in states if s.state == kind]
    return list(states)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_valid_action(action: Action, entities: Sequence[Entity]) -> bool:
    """Strict check of a model-proposed call against what really exists in this house.

    Used before running anything the model suggested, and mandatory for the cloud answer:
    unknown names, unknown devices and out-of-range numbers are rejected, never guessed.
    """
    args = action.arguments
    if not isinstance(args, dict):
        return False
    by_id = {item.entity_id: item for item in entities}
    areas = set(area_names([e for e in entities if e.domain in CONTROLLABLE or e.domain == "sensor"]))

    target = args.get("entity_id")
    if target is not None and target not in ("all", "last") and target not in by_id:
        return False
    if args.get("area") is not None and args["area"] not in areas:
        return False
    if args.get("domain") is not None and args["domain"] not in CONTROLLABLE:
        return False
    if args.get("delay_min") is not None and not (_number(args["delay_min"]) and 0 < args["delay_min"] <= 24 * 60):
        return False
    for key in ("value", "step"):
        if args.get(key) is not None and not _number(args[key]):
            return False
    if action.name == "set_brightness" and args.get("value") is not None and not 0 <= args["value"] <= 100:
        return False
    if action.name == "set_device_value" and args.get("value") is not None and not -100 <= args["value"] <= 100:
        return False
    for key in ("entity_id", "area", "domain", "service", "color", "action", "script_id", "scene_id"):
        if args.get(key) is not None and not isinstance(args[key], str):
            return False

    # Without any target the call would hit "everything": refuse.
    has_target = target is not None or args.get("area") is not None or args.get("domain") is not None

    if action.name == "set_device_state":
        service = args.get("service")
        return has_target and (service in SERVICES or service in COVER_SERVICES)
    if action.name == "set_brightness":
        return has_target and (_number(args.get("value")) or _number(args.get("step")))
    if action.name == "set_light_color":
        return has_target and (args.get("color") in COLORS or args.get("color") in WHITE)
    if action.name == "set_device_value":
        return has_target and (_number(args.get("value")) or _number(args.get("step")))
    if action.name == "get_device_status":
        return True
    if action.name == "media_control":
        return target in by_id and args.get("action") in MEDIA_SERVICES
    if action.name == "run_script":
        item = by_id.get(args.get("script_id"))
        return item is not None and item.domain == "script"
    if action.name == "activate_scene":
        item = by_id.get(args.get("scene_id"))
        return item is not None and item.domain == "scene"
    return False


def validated(actions: Sequence[Action], entities: Sequence[Entity]) -> list[Action]:
    """Keep only valid calls; if any call is invalid the whole answer is dropped (conservative)."""
    if not actions or not all(is_valid_action(action, entities) for action in actions):
        return []
    return list(actions)
