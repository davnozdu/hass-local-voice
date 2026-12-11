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


# ---- консервативность: сомнение -> None (решает модель), а не «первое попавшееся» --------

LIGHTS = [
    Entity("light.svet_zal", "Свет зал", "Зал", "light"),
    Entity("light.svet_spalnia", "Свет спальня", "Спальня", "light"),
    Entity("light.nightlight_spalnia", "Ночник", "Спальня", "light"),
    Entity("sensor.zal_temperature", "Температура зал", "Зал", "sensor"),
    Entity("sensor.zal_humidity", "Влажность зал", "Зал", "sensor"),
    Entity("cover.shtory_zal", "Шторы зал", "Зал", "cover"),
    Entity("media_player.google_spalnia", "Колонка спальня", "Спальня", "media_player"),
    Entity("weather.home", "Дом", None, "weather"),
]


def home(text: str):
    actions = match(text, LIGHTS)
    return None if actions is None else [(a.name, a.arguments) for a in actions]


import pytest  # noqa: E402


@pytest.mark.parametrize("phrase", [
    "не включай свет в зале",
    "не выключай свет в зале",
    "почему не включается свет в зале",
    "можно включить свет в зале",
    "выключи свет в зале на ночь",
    "включи свет в зале завтра в семь утра",
    "включи свет в зале на пять минут",
    "включи свет в зале в 7 часов",
    "выключи свет в зале и спальне",
    "выключи свет в зале и поставь будильник",
    "выключи свет в зале а ночник оставь",
    "выключи весь свет в спальне",
    "включи весь свет кроме спальни",
    "включи свет",  # какой именно — неизвестно
    "выключи свет на кухне",  # такой комнаты нет: не подставляем чужую
    "включи кухню",
    "включи спальню",  # только комната, без прибора
    "какая погода вечером",
    "какая будет погода",
    "погоди выключи свет в зале",
    "погоди",
    "громче",
    "включи 5 свет",
    "ярче на двадцатьпять в зале",
    "открой дверь",
])
def test_doubt_goes_to_the_model(phrase):
    assert home(phrase) is None


def test_room_word_picks_the_right_device():
    assert home("выключи свет в спальне") == [
        ("set_device_state", {"entity_id": "light.svet_spalnia", "service": "turn_off"})
    ]
    assert home("выключи ночник") == [
        ("set_device_state", {"entity_id": "light.nightlight_spalnia", "service": "turn_off"})
    ]


def test_status_question_does_not_answer_with_a_sensor():
    assert home("горит ли свет в зале") == [("get_device_status", {"entity_id": "light.svet_zal"})]
    assert home("какая влажность в зале") == [("get_device_status", {"entity_id": "sensor.zal_humidity"})]


def test_cover_is_opened_not_a_light_switched():
    assert home("открой шторы в зале") == [
        ("set_device_state", {"entity_id": "cover.shtory_zal", "service": "open"})
    ]
    assert home("включи шторы") is None


def test_compound_numbers():
    assert home("яркость двадцать пять процентов в зале") == [
        ("set_brightness", {"entity_id": "light.svet_zal", "value": 25})
    ]
    assert home("яркость сто пятьдесят процентов в зале") is None


def test_delay_words():
    assert home("выключи свет в зале через минуту") == [
        ("set_device_state", {"entity_id": "light.svet_zal", "service": "turn_off", "delay_min": 1})
    ]
    assert home("выключи свет в зале через полчаса") is None


def test_weather_now_only():
    assert home("какая погода") == [("get_device_status", {"entity_id": "weather.home"})]
    assert home("какая погода на улице сейчас") == [("get_device_status", {"entity_id": "weather.home"})]
