"""Self-learning: three successes make a scenario; weekly review cleans the cache."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from custom_components.local_voice.commands import Action
from custom_components.local_voice.learned import (
    REVIEW_EVERY,
    THRESHOLD,
    LearnedStore,
    learnable,
    parse_review,
    review_request,
)

from .test_intent import ENTITIES, GOOD, cloud_agent, make_agent, speech_of

PHRASE = "Выключи лампу в зале"
OFF = [Action("set_device_state", {"entity_id": "light.kitchen", "service": "turn_off"})]


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def test_three_identical_successes_make_a_scenario():
    store = LearnedStore(None)
    assert store.lookup(PHRASE, ENTITIES) is None
    for i in range(THRESHOLD):
        became = store.record(PHRASE, OFF, "local" if i % 2 else "cloud")
        assert became == (i == THRESHOLD - 1)
    # punctuation / case / ё do not matter
    assert store.lookup("выключи лампу в зале!", ENTITIES) == OFF


def test_changed_answer_restarts_the_count_and_proven_scenario_is_kept():
    store = LearnedStore(None)
    other = [Action("set_device_state", {"entity_id": "light.kitchen", "service": "turn_on"})]
    store.record(PHRASE, OFF, "local")
    store.record(PHRASE, OFF, "local")
    store.record(PHRASE, other, "cloud")  # disagreement: counting restarts
    assert store.lookup(PHRASE, ENTITIES) is None
    for _ in range(THRESHOLD):
        store.record(PHRASE, OFF, "local")
    assert store.lookup(PHRASE, ENTITIES) == OFF
    store.record(PHRASE, other, "cloud")  # a proven scenario is not overwritten
    assert store.lookup(PHRASE, ENTITIES) == OFF


def test_context_dependent_and_timed_commands_are_not_learned():
    assert not learnable("выключи его", [Action("set_device_state", {"entity_id": "last", "service": "turn_off"})])
    assert not learnable("выключи свет через пять минут", [Action("set_device_state", {
        "entity_id": "light.kitchen", "service": "turn_off", "delay_min": 5})])
    assert not learnable("", OFF)


def test_scenario_for_a_removed_device_is_not_used_and_gets_cleaned():
    store = LearnedStore(None)
    for _ in range(THRESHOLD):
        store.record(PHRASE, OFF, "local")
    without = [e for e in ENTITIES if e.entity_id != "light.kitchen"]
    assert store.lookup(PHRASE, without) is None
    assert store.clean(without) == 1
    assert store.entries == {}


def test_clean_drops_stale_candidates_and_merges_duplicates():
    clock = Clock()
    store = LearnedStore(None, clock)
    store.record("фраза один", OFF, "local")
    store.entries["Выключи ЛАМПУ!"] = dict(store.entries["фраза один"])  # same phrase written by hand
    store.entries["выключи лампу"] = dict(store.entries["фраза один"])
    clock.now += 61 * 86400
    assert store.clean(ENTITIES) == 3  # all stale candidates
    assert store.entries == {}
    for _ in range(THRESHOLD):
        store.record("выключи лампу", OFF, "local")
    store.entries["Выключи ЛАМПУ!"] = dict(store.entries["выключи лампу"])
    assert store.clean(ENTITIES) == 1
    assert list(store.entries) == ["выключи лампу"]


def test_persistence_roundtrip_and_damaged_file(tmp_path):
    path = tmp_path / "learned.json"
    store = LearnedStore(path)
    for _ in range(THRESHOLD):
        store.record(PHRASE, OFF, "local")
    store.save()
    again = LearnedStore(path)
    again.load()
    assert again.lookup(PHRASE, ENTITIES) == OFF
    path.write_text("{broken")
    broken = LearnedStore(path)
    broken.load()
    assert broken.entries == {}


def test_review_parsing_is_strict():
    batch = [("a", {"actions": []}), ("b", {"actions": []})]
    assert parse_review('```json\n{"results":[{"id":0,"ok":true},{"id":1,"ok":false}]}\n```', batch) == {"a": True, "b": False}
    assert parse_review("не знаю", batch) == {}
    assert parse_review('{"results":[{"id":5,"ok":true},{"id":0,"ok":"yes"}]}', batch) == {}
    assert json.loads(review_request([("a", {"actions": [1]})])) == [{"id": 0, "phrase": "a", "calls": [1]}]


def test_review_only_confirms_or_deletes():
    clock = Clock()
    store = LearnedStore(None, clock)
    for p in ("раз", "два"):
        for _ in range(THRESHOLD):
            store.record(p, OFF, "local")
    assert store.review_due()
    kept, dropped = store.apply_review({"раз": True, "два": False})
    assert (kept, dropped) == (1, 1) and list(store.entries) == ["раз"]
    assert store.review_batch() == []  # verified entries wait a week
    clock.now += REVIEW_EVERY + 1
    assert [k for k, _ in store.review_batch()] == ["раз"]


async def say(agent, text, local, cloud=None):
    def side(url, *args, **kwargs):
        value = cloud if kwargs.get("model") else local
        if isinstance(value, Exception):
            raise value
        return value

    chat = AsyncMock(side_effect=side)
    with patch.object(agent._client, "async_chat", chat):
        result = await agent.async_process(
            SimpleNamespace(text=text, language="ru", conversation_id="c1", context=None)  # type: ignore[arg-type]
        )
    return speech_of(result), chat


async def test_agent_learns_after_three_cloud_successes_then_skips_models():
    agent, services = cloud_agent()
    empty = {"content": "", "tool_calls": []}
    for _ in range(THRESHOLD):
        _, chat = await say(agent, "сделай как обычно", empty, GOOD)
        assert chat.await_count == 2
    services.calls.clear()
    speech, chat = await say(agent, "сделай как обычно", empty, GOOD)
    assert chat.await_count == 0  # served from the learned cache
    assert services.calls and speech


async def test_unsure_local_answer_goes_to_cloud():
    agent, services = cloud_agent()
    unsure = {**GOOD, "_min_prob": 0.3}
    _, chat = await say(agent, "сделай уютно", unsure, GOOD)
    assert chat.await_count == 2
    sure = {**GOOD, "_min_prob": 0.99}
    _, chat = await say(agent, "сделай уютно", sure, GOOD)
    assert chat.await_count == 1


async def test_failed_command_is_not_learned():
    agent, _ = cloud_agent()
    nothing = {"content": "", "tool_calls": [{"function": {"name": "set_device_value",
               "arguments": '{"entity_id":"light.kitchen","value":5}'}}]}
    for _ in range(THRESHOLD + 1):
        await say(agent, "странная фраза", nothing, nothing)
    assert agent._store.entries == {}


async def test_weekly_review_drops_wrong_entries():
    agent, _ = cloud_agent()
    for p in ("верная фраза", "неверная фраза"):
        for _ in range(THRESHOLD):
            agent._store.record(p, [Action("set_device_state", {"entity_id": "light.kitchen", "service": "turn_off"})], "cloud")
    keys = [k for k, _ in agent._store.review_batch()]
    answer = {"content": json.dumps({"results": [{"id": i, "ok": k == "верная фраза"} for i, k in enumerate(keys)]})}
    with patch.object(agent._client, "async_chat", AsyncMock(return_value=answer)):
        removed, kept, dropped = await agent.async_review()
    assert (kept, dropped) == (1, 1)
    assert list(agent._store.entries) == ["верная фраза"]
    assert not agent._store.review_due()


async def test_review_with_garbage_answer_changes_nothing_and_retries():
    agent, _ = cloud_agent()
    for _ in range(THRESHOLD):
        agent._store.record("фраза", OFF, "cloud")
    with patch.object(agent._client, "async_chat", AsyncMock(return_value={"content": "хм"})):
        assert await agent.async_review() == (0, 0, 0)
    assert "фраза" in agent._store.entries and agent._store.review_due()
