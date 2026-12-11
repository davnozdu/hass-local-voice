"""Мгновенный разбор простых команд без модели.

Идея: половина фраз — это шаблон («выключи свет в зале», «громче», «какая
температура в спальне»). Такие выполняем сразу, детерминированно, за микросекунды.
Модель спрашиваем только если шаблон не сработал — она и так наша страховка
на свободные формулировки.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .commands import Action, Entity

# Латиница из entity_id -> русские слова, которые люди реально произносят.
TRANSLIT = {
    "zal": "зал",
    "zale": "зал",
    "spalnia": "спальня",
    "spalne": "спальня",
    "spalnya": "спальня",
    "kukhnia": "кухня",
    "kuhne": "кухня",
    "vanna": "ванная",
    "vanne": "ванная",
    "koridor": "коридор",
    "koridore": "коридор",
    "tualet": "туалет",
    "tualete": "туалет",
    "svet": "свет",
    "televizor": "телевизор",
    "pristavka": "приставка",
    "rozetka": "розетка",
    "fountain": "фонтан",
    "sterilization": "стерилизатор",
    "fan": "вентилятор",
    "humidifier": "увлажнитель",
    "vacuum": "пылесос",
    "nightlight": "ночник",
    "google": "колонка",
    "sony": "сони",
    "ambilight": "амбилайт",
    "led": "подсветка",
    "ring": "кольцо",
    "power": "питание",
}

ON_WORDS = ("включи", "вруби", "зажги", "включ", "открой", "подсвети", "уключи", "вкючи", "включите")
OFF_WORDS = ("выключи", "погаси", "отключи", "выруби", "потуши", "выключ", "выкючи", "выключите", "закрой")
TOGGLE_WORDS = ("переключи", "переверни", "туда-сюда", "смени состояние")
STATUS_WORDS = ("включен", "включён", "выключен", "выключён", "горит", "работает", "статус", "состояние", "что с")
UP_WORDS = ("ярче", "поярче", "прибавь", "добавь")
DOWN_WORDS = ("тусклее", "потемнее", "убавь", "уменьши")
ALL_LIGHT = ("весь свет", "все светильники", "все лампы", "свет везде", "свет во всем", "весь свет в доме",
             "свет во всем доме", "все освещение", "вся иллюминация")
MEDIA_WORDS = {
    "громче": ("volume_up", ("прибавь", "увеличь", "сделай", "погромче")),
    "тише": ("volume_down", ("убавь", "уменьши", "сделай", "потише")),
    "пауза": ("play_pause", ("поставь", "на", "сделай")),
    "следующий": ("next", ("трек", "песню", "переключи", "дальше")),
    "предыдущий": ("prev", ("трек", "песню", "верни", "назад")),
}
NUMBERS = {
    "десять": 10, "пятнадцать": 15, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "пять": 5, "ноль": 0,
}


def normalize(text: str) -> str:
    """Нижний регистр, ё→е, без пунктуации, одиночные пробелы."""
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def number_from(text: str, default: int | None = None) -> int | None:
    """«тридцать», «30%», «30 процентов» -> 30."""
    digits = re.search(r"(\d{1,3})", text)
    if digits:
        return int(digits.group(1))
    for word, value in NUMBERS.items():
        if re.search(rf"\b{word}\b", text):
            return value
    return default


def aliases(entity: Entity) -> list[str]:
    """Все слова, по которым человек может назвать это устройство."""
    words: list[str] = []
    if entity.name:
        words.append(normalize(entity.name))
    slug = entity.entity_id.split(".", 1)[1]
    for token in re.split(r"[_0-9]+", slug):
        if not token or token in ("unknown", "home", "assistant", "voice"):
            continue
        words.append(TRANSLIT.get(token, token))
    if entity.area:
        words.append(f"{normalize(entity.area)} {entity.domain}")
    seen: list[str] = []
    for word in words:
        clean = normalize(word)
        if len(clean) > 2 and clean not in seen:
            seen.append(clean)
    return seen


def stem(word: str) -> str:
    """Отрезает окончание: «спальня» и «спальне» должны считаться одним словом."""
    return word[:-2] if len(word) > 5 else word


def score(entity: Entity, phrase: str) -> int:
    """Сколько символов названия устройства совпало; длиннее — точнее."""
    best = 0
    for alias in aliases(entity):
        if alias in phrase:
            best = max(best, len(alias))
            continue
        root = stem(alias)
        if len(root) >= 4 and root in phrase:
            best = max(best, len(root))
    return best


def pick(phrase: str, entities: Sequence[Entity], domain: str | None = None) -> Entity | None:
    """Самое длинное совпадение среди устройств, при равенстве — нужный домен."""
    candidates = [(score(entity, phrase), entity) for entity in entities]
    best = max((value for value, _ in candidates), default=0)
    if best == 0:
        return None
    top = [entity for value, entity in candidates if value == best]
    if domain:
        same_domain = [entity for entity in top if entity.domain == domain]
        if same_domain:
            return same_domain[0]
    return top[0]


def light_domain_only(entities: Sequence[Entity]) -> list[Entity]:
    return [entity for entity in entities if entity.domain == "light"]


def match(phrase: str, entities: Sequence[Entity]) -> list[Action] | None:
    """Вернуть действия, если фраза разбирается шаблоном. Иначе None -> модель."""
    text = normalize(phrase)
    if not text:
        return None

    # «весь свет» — единственная команда, которая намеренно не называет устройство
    if any(word in text for word in ALL_LIGHT):
        lights = light_domain_only(entities)
        if not lights:
            return None
        if any(word in text for word in OFF_WORDS):
            return [Action("set_device_state", {"entity_id": "all", "area": "дом", "domain": "light", "service": "turn_off"})]
        if any(word in text for word in ON_WORDS):
            return [Action("set_device_state", {"entity_id": "all", "area": "дом", "domain": "light", "service": "turn_on"})]
        return None

    delay = None
    if "через" in text or "спустя" in text:
        minutes = number_from(text)
        if minutes and "минут" in text:
            delay = minutes

    # Яркость: «яркость 30», «ярче», «тусклее на 20»
    if "громк" not in text and (
        "ярк" in text or "процент" in text or any(word in text for word in UP_WORDS + DOWN_WORDS)
    ):
        target = pick(text, entities, "light")
        if target is not None and target.domain == "light":
            if any(word in text for word in DOWN_WORDS):
                step = number_from(text, 20) or 20
                return [Action("set_brightness", {"entity_id": target.entity_id, "step": -abs(step)})]
            if any(word in text for word in UP_WORDS):
                step = number_from(text, 20) or 20
                return [Action("set_brightness", {"entity_id": target.entity_id, "step": abs(step)})]
            value = number_from(text)
            if value is not None:
                return [Action("set_brightness", {"entity_id": target.entity_id, "value": max(1, min(100, value))})]
        return None

    # Медиа
    for word, (action, _) in MEDIA_WORDS.items():
        if word in text:
            target = pick(text, entities, "media_player")
            if target is not None and target.domain == "media_player":
                return [Action("media_control", {"entity_id": target.entity_id, "action": action})]
            players = [entity for entity in entities if entity.domain == "media_player"]
            if not players:
                return None
            return None  # без имени плеера пусть решает модель

    # Вопрос о состоянии
    # Распознавание речи не ставит «?», поэтому вопрос определяем ещё и по частице «ли».
    is_question = "?" in phrase or re.search(r"\bли\b", text) is not None
    if (any(word in text for word in STATUS_WORDS) and is_question) or any(
        word in text for word in ("какая температура", "какая влажность", "сколько градусов")
    ):
        for entity in entities:
            if entity.domain == "sensor" and score(entity, text):
                return [Action("get_device_status", {"entity_id": entity.entity_id})]
        target = pick(text, entities)
        if target is not None:
            return [Action("get_device_status", {"entity_id": target.entity_id})]
        return None

    # Первая команда — до «и»/запятой, иначе глагол и устройство второй команды её перебьют.
    tail = re.split(r"\bи\b|,", text)
    first = tail[0]

    def service_of(chunk: str) -> str | None:
        if any(word in chunk for word in OFF_WORDS):
            return "turn_off"
        if any(word in chunk for word in TOGGLE_WORDS):
            return "toggle"
        if any(word in chunk for word in ON_WORDS):
            return "turn_on"
        return None

    service = service_of(first)
    if service is None:
        first = text
        service = service_of(text)
    if service is None:
        return None

    # «выключи свет в зале» -> сначала ищем свет, потом что угодно
    domain = "light" if "свет" in first else None
    target = pick(first, entities, domain or "light") or pick(first, entities)
    if target is None:
        return None
    arguments = {"entity_id": target.entity_id, "service": service}
    if delay:
        arguments["delay_min"] = delay
    actions = [Action("set_device_state", arguments)]

    # «и ещё ...» — вторая команда в той же фразе
    if len(tail) > 1 and first is not text:
        for chunk in tail[1:]:
            second_service = None
            if any(word in chunk for word in OFF_WORDS):
                second_service = "turn_off"
            elif any(word in chunk for word in ON_WORDS):
                second_service = "turn_on"
            if second_service is None:
                continue
            second = pick(chunk, entities, "light" if "свет" in chunk else None)
            if second is not None and second.entity_id != target.entity_id:
                actions.append(Action("set_device_state", {"entity_id": second.entity_id, "service": second_service}))
    return actions
