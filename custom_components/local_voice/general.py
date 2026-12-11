"""One-off questions that are not smart-home commands («какая погода завтра», «кто такой Эйнштейн»).

They never touch the device model: time and date are answered right here, everything else
goes straight to the cloud as plain text (and only the phrase leaves the house, no device list).
No Home Assistant imports, so it can be tested on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from .commands import Entity
from .fast_path import (
    DOWN_WORDS,
    FORECAST_WORDS,
    MEDIA_WORDS,
    OFF_WORDS,
    ON_WORDS,
    TOGGLE_WORDS,
    UP_WORDS,
    normalize,
    pick,
)

QUESTION_STARTS = (
    "какая", "какой", "какое", "какие", "сколько", "когда", "кто", "что такое", "что значит", "почему",
    "зачем", "где находится", "как называется", "как приготовить", "как сказать", "расскажи", "объясни",
    "посчитай", "переведи", "назови", "скажи",
)
TOPICS = ("погод", "новост", "анекдот", "курс доллар", "курс евро", "курс валют", "рецепт", "столица", "пробк")

MONTHS = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря")
WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")


def is_command_like(text: str) -> bool:
    """Imperative smart-home vocabulary: never treated as a general question."""
    words = ON_WORDS + OFF_WORDS + TOGGLE_WORDS + UP_WORDS + DOWN_WORDS + tuple(MEDIA_WORDS)
    return any(word in text for word in words)


def is_general_question(phrase: str, entities: Sequence[Entity]) -> bool:
    """A question about the world, not about a device of this house."""
    text = normalize(phrase)
    if not text or is_command_like(text):
        return False
    asks = text.startswith(QUESTION_STARTS) or any(topic in text for topic in TOPICS)
    if not asks:
        return False
    return pick(text, entities) is None  # no local device or sensor was named


def wants_forecast(phrase: str) -> bool:
    return any(word in normalize(phrase) for word in FORECAST_WORDS)


def clock_answer(phrase: str, now: datetime) -> str | None:
    """Time and date are known locally; asking the cloud for them would only add delay."""
    text = normalize(phrase)
    if "который час" in text or "сколько времени" in text or "время сейчас" in text:
        return f"Сейчас {now.hour}:{now.minute:02d}."
    if "какое сегодня число" in text or "какое число" in text or "какая сегодня дата" in text:
        return f"Сегодня {now.day} {MONTHS[now.month - 1]}."
    if "какой сегодня день" in text or "какой день недели" in text:
        return f"Сегодня {WEEKDAYS[now.weekday()]}."
    return None


QA_SYSTEM = (
    "Ты голосовой ассистент. Ответь по-русски кратко: одно-два предложения, без списков, без разметки, "
    "без эмодзи — ответ будет произнесён вслух. Если не знаешь или нужны данные реального времени, "
    "которых у тебя нет, так и скажи одной фразой."
)
