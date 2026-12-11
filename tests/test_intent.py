"""Tests for the intent agent: parsing, prompt building and service calls.

The model itself is not needed: every test feeds the answer the local llama-server
would return and checks what Home Assistant gets.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.local_voice import commands as intent
from custom_components.local_voice.conversation import IntentSettings, LocalVoiceIntentAgent

KITCHEN = intent.Entity("light.kitchen", "свет на кухне", "кухня", "light")
LIVING = intent.Entity("light.living_room", "свет в гостиной", "гостиная", "light")
BEDROOM = intent.Entity("light.bedroom", "свет в спальне", "спальня", "light")
BATH = intent.Entity("light.bathroom", "свет в ванной", "ванная", "light")
HALL = intent.Entity("light.hallway", "свет в коридоре", "коридор", "light")
SHELVES = intent.Entity("light.shelves", "подсветка полок", "гостиная", "light")
KETTLE = intent.Entity("switch.kettle", "чайник", "кухня", "switch")
CLIMATE = intent.Entity("climate.bedroom", "кондиционер в спальне", "спальня", "climate")
TEMP = intent.Entity("sensor.temp_living", "температура в гостиной", "гостиная", "sensor")
MOVIE = intent.Entity("script.movie_night", "режим кино", None, "script")
COZY = intent.Entity("scene.cozy", "уютно", None, "scene")
ENTITIES = [KITCHEN, LIVING, BEDROOM, BATH, HALL, SHELVES, KETTLE, CLIMATE, TEMP, MOVIE, COZY]


def test_parse_single_call():
    text = '<start_function_call>call:set_device_state{"entity_id":"light.kitchen","service":"turn_on"}<end_function_call>'
    assert intent.parse_calls(text) == [
        intent.Action("set_device_state", {"entity_id": "light.kitchen", "service": "turn_on"})
    ]


def test_parse_two_calls_in_one_answer():
    text = (
        '<start_function_call>call:set_device_state{"entity_id":"light.kitchen","service":"turn_off"}<end_function_call>'
        '<start_function_call>call:set_device_state{"entity_id":"cover.curtains","service":"close"}<end_function_call>'
    )
    calls = intent.parse_calls(text)
    assert [call.name for call in calls] == ["set_device_state", "set_device_state"]
    assert calls[1].arguments["service"] == "close"


def test_parse_gemma_escape_format():
    text = ("<start_function_call>call:set_device_state{entity_id:<escape>light.kitchen<escape>,"
            "service:<escape>turn_on<escape>}<end_function_call>")
    assert intent.parse_calls(text) == [
        intent.Action("set_device_state", {"entity_id": "light.kitchen", "service": "turn_on"})
    ]


def test_parse_numbers_in_escape_format():
    text = '<start_function_call>call:set_brightness{entity_id:<escape>light.shelves<escape>,value:40}<end_function_call>'
    assert intent.parse_calls(text) == [intent.Action("set_brightness", {"entity_id": "light.shelves", "value": 40})]


def test_parse_without_closing_tag():
    text = '<start_function_call>call:set_device_state{"entity_id":"light.kitchen","service":"turn_on"}'
    assert intent.parse_calls(text)[0].arguments["service"] == "turn_on"


async def test_embedded_server_is_asked_for_url():
    if True:
        agent, services = make_agent(ENTITIES)
        ensured = []

        class FakeLlama:
            alive = True
            url = "http://127.0.0.1:4242"

            def ensure_soon(self):
                ensured.append(True)

        agent._llama = FakeLlama()
        with patch.object(
            agent._client,
            "async_chat",
            AsyncMock(return_value={"content": "", "tool_calls": [
                {"function": {"name": "set_device_state", "arguments": {"entity_id": "light.kitchen", "service": "turn_on"}}}]}),
        ) as chat:
            await agent.async_process(SimpleNamespace(text="включи свет на кухне", language="ru",
                                                      conversation_id="c1", context=None))
        assert not ensured and chat.await_args.args[0] == "http://127.0.0.1:4242"
        assert services.calls == [("light", "turn_on", {"entity_id": "light.kitchen"})]


def test_parse_ignores_truncated_call():
    assert intent.parse_calls("<start_function_call>call:set_device_state{entity_id:") == []


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8080", "http://localhost:8080/v1", "http://local-llm:8080", "http://192.168.0.205:8091"],
)
def test_local_urls_are_allowed(url):
    assert intent.ensure_local_url(url) == url


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://8.8.8.8:8080", "http://example.com"])
def test_remote_urls_are_refused(url):
    with pytest.raises(ValueError):
        intent.ensure_local_url(url)


def test_prompt_lists_devices_areas_scripts_and_scenes():
    prompt = intent.system_prompt(ENTITIES)
    assert "свет на кухне — light.kitchen" in prompt
    assert "дом" in prompt and "гостиная" in prompt
    assert "режим кино — script.movie_night" in prompt
    assert "уютно — scene.cozy" in prompt


def test_tools_are_narrowed_to_existing_entities():
    tools = {tool["function"]["name"]: tool["function"] for tool in intent.openai_tools(intent.tools_schema(ENTITIES))}
    assert "run_script" in tools and "activate_scene" in tools
    lights = tools["set_brightness"]["parameters"]["properties"]["entity_id"]["enum"]
    assert "light.kitchen" in lights
    assert "switch.kettle" not in lights
    assert tools["run_script"]["parameters"]["properties"]["script_id"]["enum"] == ["script.movie_night"]


def test_tools_omit_scripts_when_there_are_none():
    names = [tool["function"]["name"] for tool in intent.openai_tools(intent.tools_schema([KITCHEN, TEMP]))]
    assert "run_script" not in names and "activate_scene" not in names
    assert "set_device_state" in names


def test_brightness_step_is_relative_and_clamped():
    assert intent.brightness_from_step(40, 20) == 60
    assert intent.brightness_from_step(40, -20) == 20
    assert intent.brightness_from_step(10, -50) == 1
    assert intent.brightness_from_step(90, 50) == 100
    assert intent.brightness_from_step(None, 0) == 50


def test_color_arguments():
    assert intent.color_kwargs("red") == {"rgb_color": [255, 0, 0]}
    assert intent.color_kwargs("warm") == {"color_temp_kelvin": 2200}


def test_status_speech():
    state = SimpleNamespace(
        entity_id="sensor.temp_living",
        domain="sensor",
        name="температура в гостиной",
        state="21.5",
        attributes={"unit_of_measurement": "°C"},
    )
    assert intent.state_speech(state) == "температура в гостиной: 21,5 °C"


def test_summary_lists_devices_that_are_on():
    states = [
        SimpleNamespace(name="свет в спальне", state="on"),
        SimpleNamespace(name="свет в ванной", state="off"),
    ]
    assert intent.summarize_states(states) == "Включено: свет в спальне."
    assert intent.summarize_states([SimpleNamespace(name="чайник", state="off")]) == "Всё выключено."


class FakeStates:
    """States registry with just enough surface for the agent."""

    def __init__(self, entities: list[intent.Entity]) -> None:
        self._items = {
            entity.entity_id: SimpleNamespace(
                entity_id=entity.entity_id,
                domain=entity.domain,
                name=entity.name,
                state="off",
                attributes={"friendly_name": entity.name},
            )
            for entity in entities
        }

    def async_all(self, domains=None):
        items = list(self._items.values())
        if domains:
            return [item for item in items if item.domain in domains]
        return items

    def get(self, entity_id):
        return self._items.get(entity_id)


class FakeServices:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []

    async def async_call(self, domain, service, data, blocking=True):
        self.calls.append((domain, service, data))


def make_agent(entities: list[intent.Entity]) -> tuple[LocalVoiceIntentAgent, FakeServices]:
    hass = SimpleNamespace(
        states=FakeStates(entities),
        services=FakeServices(),
        data={},
    )
    entry = SimpleNamespace(entry_id="test")
    settings = IntentSettings(url="http://127.0.0.1:8080", model="functiongemma-ha-ru", timeout=5, fast=False)
    with patch("custom_components.local_voice.conversation.async_get_clientsession", return_value=None):
        agent = LocalVoiceIntentAgent(hass, entry, settings, entities_provider=lambda: entities)  # type: ignore[arg-type]
    return agent, hass.services


def speech_of(result: Any) -> str:
    """IntentResponse.speech is {"plain": {"speech": ...}} in current Home Assistant."""
    speech = result.response.speech
    if isinstance(speech, dict):
        return str(speech.get("plain", {}).get("speech", ""))
    return str(speech)


async def run(agent: LocalVoiceIntentAgent, text: str, answer: dict[str, Any] | None = None,
              error: Exception | None = None) -> str:
    """Feed the agent one canned answer from the model and return its speech."""
    chat = AsyncMock(side_effect=error) if error else AsyncMock(
        return_value=answer or {"tool_calls": [], "content": ""})
    with patch.object(agent._client, "async_chat", chat):
        result = await agent.async_process(
            SimpleNamespace(text=text, language="ru", conversation_id="c1", context=None)  # type: ignore[arg-type]
        )
    return speech_of(result)


async def test_turn_on_single_device():
    agent, services = make_agent(ENTITIES)
    with patch.object(
        agent._client,
        "async_chat",
        AsyncMock(
            return_value={
                "content": "",
                "tool_calls": [
                    {"function": {"name": "set_device_state", "arguments": '{"entity_id":"light.kitchen","service":"turn_on"}'}}
                ],
            }
        ),
    ):
        result = await agent.async_process(SimpleNamespace(text="включи свет на кухне", language="ru",
                                                          conversation_id="c1", context=None))
    assert services.calls == [("light", "turn_on", {"entity_id": "light.kitchen"})]
    assert "Включил" in speech_of(result)


async def test_whole_house_turns_every_light_off():
    agent, services = make_agent(ENTITIES)
    with patch.object(
        agent._client,
        "async_chat",
        AsyncMock(
            return_value={
                "content": "",
                "tool_calls": [
                    {"function": {"name": "set_device_state",
                                  "arguments": {"area": "дом", "entity_id": "all", "service": "turn_off"}}}
                ],
            }
        ),
    ):
        await agent.async_process(SimpleNamespace(text="выключи весь свет в доме", language="ru",
                                                  conversation_id="c1", context=None))
    lights = {call[2]["entity_id"] for call in services.calls}
    assert lights == {"light.kitchen", "light.living_room", "light.bedroom", "light.bathroom",
                      "light.hallway", "light.shelves"}
    assert all(call[1] == "turn_off" for call in services.calls)


async def test_brightness_step_uses_current_level():
    agent, services = make_agent(ENTITIES)
    agent.hass.states._items["light.kitchen"].attributes["brightness"] = 102  # 40 %  # type: ignore[attr-defined]
    agent.hass.states._items["light.kitchen"].state = "on"  # type: ignore[attr-defined]
    with patch.object(
        agent._client,
        "async_chat",
        AsyncMock(
            return_value={
                "content": "",
                "tool_calls": [
                    {"function": {"name": "set_brightness", "arguments": {"entity_id": "light.kitchen", "step": 20}}}
                ],
            }
        ),
    ):
        await agent.async_process(SimpleNamespace(text="светлее на кухне", language="ru", conversation_id="c1", context=None))
    assert services.calls == [("light", "turn_on", {"entity_id": "light.kitchen", "brightness_pct": 60})]


async def test_scene_and_script_are_different_services():
    agent, services = make_agent(ENTITIES)
    with patch.object(
        agent._client,
        "async_chat",
        AsyncMock(
            return_value={
                "content": "",
                "tool_calls": [
                    {"function": {"name": "run_script", "arguments": {"script_id": "script.movie_night"}}},
                    {"function": {"name": "activate_scene", "arguments": {"scene_id": "scene.cozy"}}},
                ],
            }
        ),
    ):
        await agent.async_process(SimpleNamespace(text="запусти кино и включи уютно", language="ru",
                                                  conversation_id="c1", context=None))
    assert services.calls == [
        ("script", "turn_on", {"entity_id": "script.movie_night"}),
        ("scene", "turn_on", {"entity_id": "scene.cozy"}),
    ]


async def test_last_entity_memory():
    agent, services = make_agent(ENTITIES)
    answers = [
        {"content": "", "tool_calls": [{"function": {"name": "set_device_state",
                                                     "arguments": {"entity_id": "light.kitchen", "service": "turn_on"}}}]},
        {"content": "", "tool_calls": [{"function": {"name": "set_device_state",
                                                     "arguments": {"entity_id": "last", "service": "turn_off"}}}]},
    ]
    with patch.object(agent._client, "async_chat", AsyncMock(side_effect=answers)):
        await agent.async_process(SimpleNamespace(text="включи свет на кухне", language="ru", conversation_id="c1", context=None))
        await agent.async_process(SimpleNamespace(text="выключи его", language="ru", conversation_id="c1", context=None))
    assert services.calls[-1] == ("light", "turn_off", {"entity_id": "light.kitchen"})


async def test_delayed_command_is_scheduled():
    agent, services = make_agent(ENTITIES)
    scheduled = []
    answer = {"content": "", "tool_calls": [{"function": {"name": "set_device_state", "arguments": {
        "entity_id": "light.kitchen", "service": "turn_off", "delay_min": 10}}}]}
    with patch("custom_components.local_voice.conversation.async_call_later",
               lambda hass, delay, cb: scheduled.append((delay, cb))):
        speech = await run(agent, "выключи свет на кухне через 10 минут", answer=answer)
    assert scheduled and scheduled[0][0] == 600
    assert services.calls == []
    assert "через 10 мин" in speech


async def test_status_question_is_answered_with_state():
    agent, _ = make_agent(ENTITIES)
    agent.hass.states._items["sensor.temp_living"].state = "21.5"  # type: ignore[attr-defined]
    agent.hass.states._items["sensor.temp_living"].attributes["unit_of_measurement"] = "°C"  # type: ignore[attr-defined]
    answer = {"content": "", "tool_calls": [{"function": {"name": "get_device_status",
                                                          "arguments": {"entity_id": "sensor.temp_living"}}}]}
    speech = await run(agent, "какая температура в гостиной", answer=answer)
    assert "21,5" in speech


async def test_unreachable_model_is_reported():
    agent, services = make_agent(ENTITIES)
    from custom_components.local_voice.conversation import LocalLlamaError

    speech = await run(agent, "включи свет на кухне", error=LocalLlamaError("down"))
    assert speech == "Не смог выполнить команду."
    assert services.calls == []


# --- облако: последняя ступень конвейера -------------------------------------------------

GOOD = {"content": "", "tool_calls": [{"function": {"name": "set_device_state",
        "arguments": '{"entity_id":"light.kitchen","service":"turn_on"}'}}]}


def cloud_agent(ready: bool = True):
    agent, services = make_agent(ENTITIES)
    if ready:
        agent._settings.cloud_url = "https://ollama.com"
        agent._settings.cloud_model = "m"
        agent._settings.cloud_key = "k"
    return agent, services


async def run_chain(agent, local, cloud):
    """local / cloud: dict answer or Exception; returns (speech, chat mock)."""
    def side(url, *args, **kwargs):
        value = cloud if kwargs.get("model") else local
        if isinstance(value, Exception):
            raise value
        return value

    chat = AsyncMock(side_effect=side)
    with patch.object(agent._client, "async_chat", chat):
        result = await agent.async_process(
            SimpleNamespace(text="сделай уютно", language="ru", conversation_id="c1", context=None)  # type: ignore[arg-type]
        )
    return speech_of(result), chat


async def test_cloud_not_called_when_local_model_understood():
    agent, services = cloud_agent()
    speech, chat = await run_chain(agent, GOOD, GOOD)
    assert chat.await_count == 1
    assert services.calls


async def test_cloud_called_when_local_gives_nothing():
    from custom_components.local_voice.conversation import LocalLlamaError

    agent, services = cloud_agent()
    for local in ({"content": "", "tool_calls": []}, LocalLlamaError("down")):
        services.calls.clear()
        speech, chat = await run_chain(agent, local, GOOD)
        assert chat.await_count == 2
        assert services.calls


async def test_cloud_disabled_by_default():
    agent, services = cloud_agent(ready=False)
    speech, chat = await run_chain(agent, {"content": "", "tool_calls": []}, GOOD)
    assert chat.await_count == 1
    assert speech == "Не смог выполнить команду."
    assert services.calls == []


async def test_cloud_unknown_device_is_refused():
    agent, services = cloud_agent()
    bad = {"content": "", "tool_calls": [{"function": {"name": "set_device_state",
           "arguments": '{"entity_id":"lock.front_door","service":"turn_off"}'}}]}
    speech, _ = await run_chain(agent, {"content": "", "tool_calls": []}, bad)
    assert speech == "Не смог выполнить команду."
    assert services.calls == []


async def test_cloud_error_or_partial_garbage_does_nothing():
    from custom_components.local_voice.conversation import LocalLlamaError

    agent, services = cloud_agent()
    speech, _ = await run_chain(agent, {"content": "", "tool_calls": []}, LocalLlamaError("timeout"))
    assert speech == "Не смог выполнить команду."
    mixed = {"content": "", "tool_calls": GOOD["tool_calls"] + [{"function": {"name": "set_device_state",
             "arguments": '{"service":"turn_off"}'}}]}
    speech, _ = await run_chain(agent, {"content": "", "tool_calls": []}, mixed)
    assert speech == "Не смог выполнить команду."
    assert services.calls == []


def test_cloud_requires_https_model_and_key():
    ok = IntentSettings(url="x", model="m", timeout=1, cloud_url="https://h", cloud_model="m", cloud_key="k")
    assert ok.cloud_ready
    assert not IntentSettings(url="x", model="m", timeout=1, cloud_url="http://h", cloud_model="m", cloud_key="k").cloud_ready
    assert not IntentSettings(url="x", model="m", timeout=1, cloud_url="https://h", cloud_model="", cloud_key="k").cloud_ready
    assert not IntentSettings(url="x", model="m", timeout=1, cloud_url="https://h", cloud_model="m", cloud_key="").cloud_ready


# --- время: ассистент не должен ждать дольше бюджета ---------------------------------------

async def test_dead_local_server_is_restarted_in_background_not_awaited():
    agent, services = cloud_agent()
    restarts = []

    class DeadLlama:
        alive = False
        url = ""

        def ensure_soon(self):
            restarts.append(True)

    agent._llama = DeadLlama()
    speech, chat = await run_chain(agent, {"content": "", "tool_calls": []}, GOOD)
    assert restarts and chat.await_count == 1  # local skipped, straight to the cloud
    assert services.calls


async def test_slow_models_never_exceed_the_budget():
    import asyncio

    import custom_components.local_voice.conversation as conv

    agent, services = cloud_agent()
    seen = []

    async def slow(url, system, user, tools, **kwargs):
        seen.append(kwargs.get("timeout"))
        await asyncio.sleep(10)

    with patch.object(agent._client, "async_chat", slow), \
            patch.object(conv, "TOTAL_BUDGET", 0.3), patch.object(conv, "LOCAL_MAX_TIMEOUT", 0.1), \
            patch.object(conv, "MIN_CLOUD_TIME", 0.05):
        # The real client enforces `timeout`; emulate it so the test measures our budgets.
        async def bounded(url, system, user, tools, **kwargs):
            seen.append(kwargs.get("timeout"))
            await asyncio.sleep(kwargs["timeout"])
            raise conv.LocalLlamaError("timeout")

        with patch.object(agent._client, "async_chat", bounded):
            loop = asyncio.get_running_loop()
            start = loop.time()
            result = await agent.async_process(
                SimpleNamespace(text="сделай уютно", language="ru", conversation_id="c1", context=None)  # type: ignore[arg-type]
            )
            elapsed = loop.time() - start
    assert speech_of(result) == "Не смог выполнить команду."
    assert elapsed < 0.45 and len(seen) == 2 and seen[0] <= 0.1 and seen[1] <= 0.3
    assert services.calls == []


async def test_cloud_skipped_when_local_used_up_the_budget():
    import asyncio

    import custom_components.local_voice.conversation as conv

    agent, _ = cloud_agent()
    calls = []

    async def local_slow(url, system, user, tools, **kwargs):
        calls.append(kwargs.get("model"))
        await asyncio.sleep(0.12)
        raise conv.LocalLlamaError("timeout")

    with patch.object(agent._client, "async_chat", local_slow), \
            patch.object(conv, "TOTAL_BUDGET", 0.15), patch.object(conv, "MIN_CLOUD_TIME", 0.1):
        speech = speech_of(await agent.async_process(
            SimpleNamespace(text="сделай уютно", language="ru", conversation_id="c1", context=None)  # type: ignore[arg-type]
        ))
    assert speech == "Не смог выполнить команду." and calls == [None]


# --- вопросы не про дом: время локально, остальное прямо в облако --------------------------

from datetime import datetime  # noqa: E402

from custom_components.local_voice import fast_path  # noqa: E402
from custom_components.local_voice.general import clock_answer, is_general_question  # noqa: E402


def test_general_question_detection():
    assert is_general_question("Какая погода завтра?", ENTITIES)
    assert is_general_question("кто такой Эйнштейн", ENTITIES)
    assert is_general_question("расскажи анекдот", ENTITIES)
    # commands and questions about own devices are not general questions
    assert not is_general_question("выключи свет на кухне", ENTITIES)
    assert not is_general_question("какая температура в гостиной", ENTITIES)
    assert not is_general_question("сделай уютно", ENTITIES)


def test_clock_is_local():
    now = datetime(2026, 12, 11, 9, 5)
    assert clock_answer("сколько времени", now) == "Сейчас 9:05."
    assert clock_answer("какое сегодня число", now) == "Сегодня 11 декабря."
    assert clock_answer("какой сегодня день", now) == "Сегодня пятница."
    assert clock_answer("включи свет", now) is None


def test_weather_now_uses_local_entity_but_forecast_does_not():
    weather = intent.Entity("weather.home", "Дом", None, "weather")
    ents = [*ENTITIES, weather]
    now = fast_path.match("какая погода", ents)
    assert now and now[0].arguments["entity_id"] == "weather.home"
    assert fast_path.match("какая погода завтра", ents) is None
    assert fast_path.match("какая погода", ENTITIES) is None  # no local source


async def test_weather_question_goes_straight_to_cloud_without_local_model():
    agent, services = cloud_agent()
    answer = {"content": "Завтра облачно, около пяти градусов."}
    speech, chat = await run_chain(agent, {"content": "", "tool_calls": []}, answer)
    chat.reset_mock()

    def side(url, system, user, tools, **kwargs):
        assert kwargs.get("model") and tools == [] and "Устройства" not in system  # cloud only, no device list
        assert kwargs.get("reasoning_effort") == "none"
        return answer

    chat = AsyncMock(side_effect=side)
    with patch.object(agent._client, "async_chat", chat):
        result = await agent.async_process(
            SimpleNamespace(text="какая погода завтра", language="ru", conversation_id="c1", context=None)  # type: ignore[arg-type]
        )
    assert speech_of(result) == "Завтра облачно, около пяти градусов."
    assert chat.await_count == 1 and services.calls == []


async def test_general_question_without_cloud_does_not_reach_the_device_model():
    agent, _ = cloud_agent(ready=False)
    speech, chat = await run_chain(agent, GOOD, GOOD)  # would execute if it reached the model
    chat.reset_mock()
    with patch.object(agent._client, "async_chat", AsyncMock()) as chat:
        result = await agent.async_process(
            SimpleNamespace(text="кто такой Эйнштейн", language="ru", conversation_id="c1", context=None)  # type: ignore[arg-type]
        )
    assert speech_of(result) == "Не смог ответить." and chat.await_count == 0
