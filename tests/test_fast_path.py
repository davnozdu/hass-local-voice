"""Проверки быстрого пути: простые фразы не должны доходить до модели."""

from __future__ import annotations

from custom_components.local_voice.commands import Entity
from custom_components.local_voice.fast_path import match

ENTITIES = [
    Entity("light.zal", "свет в зале", "зал", "light"),
    Entity("light.spalnia", "свет в спальне", "спальня", "light"),
    Entity("light.svet_kukhnia_nightlight", "ночник на кухне", "кухня", "light"),
    Entity("media_player.televizor", "телевизор", "зал", "media_player"),
    Entity("sensor.zal_temperature", "температура в зале", "зал", "sensor"),
    Entity("switch.fountain_35l_power", "фонтан", "зал", "switch"),
]


def calls(text: str):
    actions = match(text, ENTITIES)
    return None if actions is None else [(action.name, action.arguments) for action in actions]


def test_turn_off_named_light():
    assert calls("выключи свет в зале") == [
        ("set_device_state", {"entity_id": "light.zal", "service": "turn_off"})
    ]


def test_synonym_and_case():
    assert calls("Погаси, пожалуйста, свет в спальне") == [
        ("set_device_state", {"entity_id": "light.spalnia", "service": "turn_off"})
    ]


def test_whole_house_lights_only():
    assert calls("выключи весь свет в доме") == [
        ("set_device_state", {"entity_id": "all", "area": "дом", "domain": "light", "service": "turn_off"})
    ]


def test_brightness_value():
    assert calls("яркость 30 в спальне") == [
        ("set_brightness", {"entity_id": "light.spalnia", "value": 30})
    ]


def test_brightness_step_down():
    assert calls("сделай тусклее на 20 в зале") == [
        ("set_brightness", {"entity_id": "light.zal", "step": -20})
    ]


def test_media_volume():
    assert calls("сделай громче телевизор") == [
        ("media_control", {"entity_id": "media_player.televizor", "action": "volume_up"})
    ]


def test_sensor_question():
    assert calls("какая температура в зале") == [
        ("get_device_status", {"entity_id": "sensor.zal_temperature"})
    ]


def test_delay_is_parsed():
    result = calls("выключи свет в зале через 10 минут")
    assert result == [
        ("set_device_state", {"entity_id": "light.zal", "service": "turn_off", "delay_min": 10})
    ]


def test_fallback_to_model():
    assert calls("сделай уютно как в кино") is None
