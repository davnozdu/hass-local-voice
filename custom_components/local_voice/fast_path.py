"""Мгновенный разбор простых команд без модели — максимально консервативный.

Правило одно: шаблон срабатывает, только если он понял **каждое слово** фразы.
Любое незнакомое слово («не», «кроме», «завтра», «а», «оставь», неизвестный номер…),
любая неоднозначность (два подходящих устройства, два глагола, команда + вопрос)
или несовпадение комнаты → возвращаем None, и решает локальная модель / облако.
Лучше отдать фразу дальше, чем включить не то.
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
    "temperature": "температура",
    "temp": "температура",
    "humidity": "влажность",
}
ROOMS = frozenset({"зал", "спальня", "кухня", "ванная", "коридор", "туалет"})

# Подстрочные кортежи нужны general.py (грубая проверка «похоже на команду»).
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
# Forecasts need the cloud even when a local weather entity exists: it only knows the present.
FORECAST_WORDS = ("завтра", "послезавтра", "на неделе", "на выходных", "на выходные", "через неделю", "прогноз")
NUMBERS = {
    "десять": 10, "пятнадцать": 15, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "пять": 5, "ноль": 0,
}

# ---- точные слова (целые слова, не подстроки) ------------------------------------------

VERB_GROUP = {
    **dict.fromkeys(("включи", "включите", "включай", "вруби", "врубай", "зажги", "уключи", "вкючи", "подсвети"), "on"),
    **dict.fromkeys(("выключи", "выключите", "выключай", "выруби", "погаси", "потуши", "отключи", "выкючи"), "off"),
    "переключи": "toggle",
    **dict.fromkeys(("открой", "открой"), "open"),
    "закрой": "close",
}
SERVICE_OF = {"on": "turn_on", "off": "turn_off", "toggle": "toggle", "open": "open", "close": "close"}
COMMAND_DOMAINS = ("light", "switch", "climate", "media_player")

FILLER = frozenset({
    "пожалуйста", "плиз", "ка", "мне", "нам", "давай", "ну", "а-ну", "быстро", "сейчас", "там", "тут",
    "в", "во", "на", "у", "по", "для", "с", "со", "до", "же",
})
STOP_NAME = frozenset({"в", "во", "на", "у", "и", "с", "со", "по", "для", "а", "the", "of", "to"})
GENERIC_SLUG = frozenset({"unknown", "home", "assistant", "voice"})
NEGATION = frozenset({"не", "ни", "нет", "без", "кроме", "нельзя", "если", "когда", "пока", "чтобы", "потом",
                      "затем", "после", "можно", "почему", "зачем", "тоже", "также", "еще", "ещё", "только"})

ALL_WORDS = frozenset({"весь", "все", "всё", "всем", "всех", "всей", "везде", "доме", "дома", "дом", "квартире",
                       "квартира", "квартиру"})
LIGHT_NOUNS = frozenset({"свет", "света", "светильники", "лампы", "освещение", "освещения", "лампочки"})

BR_UP = frozenset({"ярче", "поярче", "прибавь", "добавь"})
BR_DOWN = frozenset({"тусклее", "потемнее", "темнее", "убавь", "уменьши"})
BR_NOUN = frozenset({"яркость", "яркости", "яркостью"})
PERCENT = frozenset({"процент", "процента", "процентов", "%"})
BR_FILLER = frozenset({"сделай", "поставь", "установи", "задай", "выставь", "немного", "чуть", "чутьчуть"})

VOL_UP = frozenset({"громче", "погромче"})
VOL_DOWN = frozenset({"тише", "потише"})
MEDIA_ACTION = {
    **dict.fromkeys(VOL_UP, "volume_up"), **dict.fromkeys(VOL_DOWN, "volume_down"),
    **dict.fromkeys(("пауза", "паузу"), "play_pause"),
    **dict.fromkeys(("следующий", "следующую", "дальше"), "next"),
    **dict.fromkeys(("предыдущий", "предыдущую"), "prev"),
}
MEDIA_FILLER = frozenset({"сделай", "поставь", "немного", "чуть", "трек", "песню", "песня", "композицию",
                          "включи", "переключи"})

STATUS_STATE = frozenset({"включен", "включена", "включено", "выключен", "выключена", "выключено", "горит",
                          "работает", "открыт", "открыта", "закрыт", "закрыта"})
QUESTION_START = frozenset({"какая", "какой", "какое", "сколько", "скажи", "подскажи"})
WEATHER_WORDS = frozenset({"погода", "погоде", "погоду", "погоды", "погодой"})
WEATHER_FILLER = frozenset({"какая", "какой", "что", "скажи", "подскажи", "на", "улице", "за", "окном", "окно",
                            "снаружи", "сейчас", "там", "с", "как", "у", "нас", "в", "городе"})

_UNITS = {"ноль": 0, "один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
          "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
          "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
          "восемнадцать": 18, "девятнадцать": 19}
_TENS = {"двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
         "восемьдесят": 80, "девяносто": 90}
_HUNDRED = {"сто": 100}
_NUMBER_WORDS = {**_UNITS, **_TENS, **_HUNDRED}
MAX_WORDS = 14


def normalize(text: str) -> str:
    """Нижний регистр, ё→е, без пунктуации, одиночные пробелы."""
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def number_from(text: str, default: int | None = None) -> int | None:
    """«тридцать», «30%», «30 процентов» -> 30 (совместимость; match() использует parse_number)."""
    digits = re.search(r"(\d{1,3})", text)
    if digits:
        return int(digits.group(1))
    value, _ = parse_number(normalize(text).split(), 0)
    return default if value is None else value


# ---- слова и устройства ----------------------------------------------------------------

_ENDINGS = ("ами", "ями", "ого", "его", "ому", "ему", "ой", "ей", "ом", "ем", "ах", "ях", "ов", "ев",
            "ая", "яя", "ую", "юю", "ий", "ый", "ое", "ее", "ые", "ие", "а", "я", "у", "ю", "ы", "и", "е", "о", "ь", "й")


def stem(word: str) -> str:
    """Отрезает окончание: «спальня» и «спальне», «свет» и «света» — один корень."""
    for ending in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[: -len(ending)]
    return word


def same(a: str, b: str) -> bool:
    """Слова совпали целиком или по корню (без окончаний). Короткие слова — только целиком."""
    if a == b:
        return True
    if len(a) < 3 or len(b) < 3:
        return False
    return stem(a) == stem(b)


def _words(text: str) -> list[str]:
    return [w for w in normalize(text).split() if w]


def _name_tokens(entity: Entity) -> list[str]:
    tokens: list[str] = []
    if entity.name:
        tokens += [w for w in _words(entity.name) if w not in STOP_NAME and not w.isdigit() and len(w) > 1]
    slug = entity.entity_id.split(".", 1)[1]
    for part in re.split(r"[_0-9]+", slug):
        if part and part not in GENERIC_SLUG:
            tokens.append(TRANSLIT.get(part, part))
    return tokens


def _area_tokens(entity: Entity) -> list[str]:
    return [w for w in _words(entity.area or "") if w not in STOP_NAME]


def room_vocabulary(entities: Sequence[Entity]) -> list[str]:
    vocab = list(ROOMS)
    for entity in entities:
        vocab += _area_tokens(entity)
    return vocab


def entity_tokens(entity: Entity, rooms: Sequence[str]) -> list[tuple[str, bool]]:
    """(слово, это_комната) — всё, чем человек может назвать устройство."""
    result: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for token in _area_tokens(entity):
        if token not in seen:
            seen.add(token)
            result.append((token, True))
    for token in _name_tokens(entity):
        if token not in seen:
            seen.add(token)
            result.append((token, any(same(token, room) for room in rooms)))
    return result


def aliases(entity: Entity) -> list[str]:
    """Все слова, по которым человек может назвать это устройство (совместимость)."""
    out: list[str] = []
    for token, _ in entity_tokens(entity, ROOMS):
        if len(token) > 2 and token not in out:
            out.append(token)
    return out


def score(entity: Entity, phrase: str) -> int:
    """Сколько слов фразы совпало со словами устройства."""
    words = _words(phrase)
    tokens = [t for t, _ in entity_tokens(entity, ROOMS)]
    return sum(1 for w in words if any(same(w, t) for t in tokens))


def pick(phrase: str, entities: Sequence[Entity], domain: str | None = None) -> Entity | None:
    """Грубый поиск «упомянуто ли устройство»: лучшее совпадение, при равенстве — нужный домен.

    Исполнять по нему ничего нельзя (при равенстве берётся первое): для команд есть resolve().
    """
    rooms = room_vocabulary(entities)
    words = _words(phrase)
    scored: list[tuple[int, Entity]] = []
    for entity in entities:
        tokens = [t for t, _ in entity_tokens(entity, rooms)]
        value = sum(1 for w in words if any(same(w, t) for t in tokens))
        if value:
            scored.append((value, entity))
    if not scored:
        return None
    best = max(value for value, _ in scored)
    top = [entity for value, entity in scored if value == best]
    if domain:
        same_domain = [entity for entity in top if entity.domain == domain]
        if same_domain:
            return same_domain[0]
    return top[0]


def resolve(
    words: Sequence[str],
    free: set[int],
    entities: Sequence[Entity],
    domains: Sequence[str],
    *,
    room_only: bool = False,
) -> tuple[Entity, set[int]] | None:
    """Единственное устройство нужного типа, названное во фразе. Ничья или сомнение -> None.

    Совпасть должно хотя бы одно слово, не являющееся названием комнаты («свет», «ночник»…):
    «включи кухню» не выбирает устройство наугад. Слова других комнат остаются непонятыми.
    """
    rooms = room_vocabulary(entities)
    best_key: tuple[int, int] | None = None
    best: list[tuple[Entity, set[int]]] = []
    for entity in entities:
        if entity.domain not in domains:
            continue
        tokens = entity_tokens(entity, rooms)
        hits: set[int] = set()
        strong = weak = 0
        for index in free:
            word = words[index]
            for token, is_room in tokens:
                if same(word, token):
                    hits.add(index)
                    if is_room:
                        weak += 1
                    else:
                        strong += 1
                    break
        if not hits or (strong == 0 and not room_only):
            continue
        key = (strong, weak)
        if best_key is None or key > best_key:
            best_key, best = key, [(entity, hits)]
        elif key == best_key:
            best.append((entity, hits))
    if len(best) != 1:
        return None
    return best[0]


# ---- числа -------------------------------------------------------------------------------


def parse_number(words: Sequence[str], start: int) -> tuple[int | None, int]:
    """Число из цифр или слов («двадцать пять») с позиции start -> (значение, позиция после).

    Составное число проверяется на корректность: «пять пять» — не число (None).
    """
    if start >= len(words):
        return None, start
    first = words[start]
    digits = re.fullmatch(r"(\d{1,4})%?", first)
    if digits:
        return int(digits.group(1)), start + 1
    total = 0
    index = start
    previous = None
    while index < len(words) and words[index] in _NUMBER_WORDS:
        value = _NUMBER_WORDS[words[index]]
        if previous is None:
            pass
        elif previous == 100 and value < 100:
            pass
        elif previous in _TENS.values() and 0 < value < 10:
            pass
        else:
            return None, start
        total += value
        previous = value
        index += 1
    if index == start:
        return None, start
    return total, index


def _extract_delay(words: list[str]) -> tuple[int | None, list[str]] | None:
    """«через пять минут» -> (5, слова без этого оборота). None — оборот непонятен, фразу не трогаем."""
    if "через" not in words:
        return None, words
    if words.count("через") > 1:
        return None
    start = words.index("через")
    value, index = parse_number(words, start + 1)
    if index >= len(words):
        return None
    unit = words[index]
    if unit in ("минуту", "минуты", "минут"):
        minutes = value if value is not None else (1 if unit == "минуту" else None)
    elif unit in ("час", "часа", "часов"):
        hours = value if value is not None else (1 if unit == "час" else None)
        minutes = None if hours is None else hours * 60
    else:
        return None
    if minutes is None or not 0 < minutes <= 24 * 60:
        return None
    if value is None and index != start + 1:
        return None
    return minutes, words[:start] + words[index + 1:]


# ---- разбор фразы -----------------------------------------------------------------------


def _covered(words: Sequence[str], used: set[int], allowed: frozenset[str] | set[str]) -> bool:
    """Каждое слово фразы либо понято устройством/глаголом, либо безобидное служебное."""
    return all(i in used or word in allowed for i, word in enumerate(words))


def _all_lights(words: list[str], group: str, entities: Sequence[Entity]) -> list[Action] | None:
    """«выключи весь свет [в доме]» — единственная команда без названного устройства."""
    if group not in ("on", "off"):
        return None
    if not any(e.domain == "light" for e in entities):
        return None
    allowed = FILLER | ALL_WORDS | LIGHT_NOUNS | set(VERB_GROUP)
    if not all(word in allowed for word in words):
        return None
    if not any(word in LIGHT_NOUNS for word in words):
        return None
    if not any(word in ("весь", "все", "всё", "везде", "всем") for word in words):
        return None
    service = SERVICE_OF[group]
    return [Action("set_device_state", {"entity_id": "all", "area": "дом", "domain": "light", "service": service})]


def _brightness(words: list[str], entities: Sequence[Entity]) -> list[Action] | None:
    up = any(w in BR_UP for w in words)
    down = any(w in BR_DOWN for w in words)
    if up and down:
        return None
    used: set[int] = {i for i, w in enumerate(words) if w in BR_UP | BR_DOWN | BR_NOUN | PERCENT | BR_FILLER}
    # единственное число: цифрами или словами
    value = None
    for i in range(len(words)):
        if i in used:
            continue
        number, end = parse_number(words, i)
        if number is not None:
            if value is not None:
                return None
            value = number
            used |= set(range(i, end))
        elif words[i] in _NUMBER_WORDS or re.fullmatch(r"\d+%?", words[i]):
            return None  # битое число («пять пять»)
    if up or down:
        step = 20 if value is None else value
        if not 1 <= step <= 100:
            return None
        key, amount = "step", (step if up else -step)
    else:
        has_unit = any(w in BR_NOUN or w in PERCENT or w.endswith("%") for w in words)
        if value is None or not has_unit or not 1 <= value <= 100:
            return None
        key, amount = "value", value
    free = {i for i in range(len(words)) if i not in used and words[i] not in FILLER}
    found = resolve(words, free, entities, ("light",), room_only=True)
    if found is None:
        return None
    entity, hits = found
    if not _covered(words, used | hits, FILLER):
        return None
    return [Action("set_brightness", {"entity_id": entity.entity_id, key: amount})]


def _media(words: list[str], entities: Sequence[Entity]) -> list[Action] | None:
    actions = {MEDIA_ACTION[w] for w in words if w in MEDIA_ACTION}
    if len(actions) != 1:
        return None
    used = {i for i, w in enumerate(words) if w in MEDIA_ACTION or w in MEDIA_FILLER}
    free = {i for i in range(len(words)) if i not in used and words[i] not in FILLER}
    found = resolve(words, free, entities, ("media_player",), room_only=True)
    if found is None:
        return None
    entity, hits = found
    if not _covered(words, used | hits, FILLER):
        return None
    return [Action("media_control", {"entity_id": entity.entity_id, "action": actions.pop()})]


def _weather(words: list[str], entities: Sequence[Entity]) -> list[Action] | None:
    """Только «какая погода [на улице] [сейчас]»: прогноз и любые добавки — в облако."""
    allowed = WEATHER_FILLER | WEATHER_WORDS
    if not all(word in allowed for word in words):
        return None
    stations = [e for e in entities if e.domain == "weather"]
    if len(stations) != 1:
        return None
    return [Action("get_device_status", {"entity_id": stations[0].entity_id})]


def _status(words: list[str], entities: Sequence[Entity]) -> list[Action] | None:
    """«горит ли свет в зале», «какая температура в зале»: ровно одно названное устройство."""
    asks_state = "ли" in words and any(w in STATUS_STATE for w in words)
    asks_value = words[0] in QUESTION_START and "ли" not in words
    if asks_state == asks_value:
        return None
    used = {i for i, w in enumerate(words) if w in STATUS_STATE or w == "ли" or w in QUESTION_START}
    free = {i for i in range(len(words)) if i not in used and words[i] not in FILLER}
    domains = ("sensor",) if asks_value else ("light", "switch", "cover", "climate", "media_player")
    found = resolve(words, free, entities, domains)
    if found is None:
        return None
    entity, hits = found
    if not _covered(words, used | hits, FILLER):
        return None
    return [Action("get_device_status", {"entity_id": entity.entity_id})]


def match(phrase: str, entities: Sequence[Entity]) -> list[Action] | None:
    """Вернуть действия, если фраза целиком разобрана шаблоном. Любое сомнение -> None -> модель."""
    text = normalize(phrase).replace("сколько градусов", "какая температура")
    words = text.split()
    if not words or len(words) > MAX_WORDS:
        return None
    if any(word in NEGATION for word in words):
        return None

    parsed = _extract_delay(words)
    if parsed is None:
        return None
    delay, words = parsed
    if not words:
        return None

    verbs = [w for w in words if w in VERB_GROUP]
    groups = {VERB_GROUP[w] for w in verbs}
    if len(verbs) > 1 or len(groups) > 1:
        return None  # «включи … и выключи …» — пусть разбирает модель
    group = next(iter(groups), None)

    flags = {
        "weather": any(w in WEATHER_WORDS for w in words),
        "brightness": any(w in BR_UP | BR_DOWN | BR_NOUN for w in words) or any(w in PERCENT for w in words),
        "media": any(w in MEDIA_ACTION for w in words),
        "status": "ли" in words or words[0] in QUESTION_START,
        "command": group is not None,
    }
    if flags["weather"]:
        flags["status"] = False  # «какая погода» — вопрос, но про погоду
    active = [name for name, on in flags.items() if on]
    # «включи следующий трек»: глагол + медиа-слово — это медиа, а не включение устройства.
    if set(active) == {"command", "media"} and group in ("on", "toggle"):
        active = ["media"]
    if len(active) != 1:
        return None
    kind = active[0]
    if delay is not None and kind != "command":
        return None

    if kind == "weather":
        return _weather(words, entities)
    if kind == "brightness":
        return _brightness(words, entities)
    if kind == "media":
        return _media(words, entities)
    if kind == "status":
        return _status(words, entities)

    # --- команда: глагол + одно названное устройство ---
    assert group is not None
    if any(w in ALL_WORDS for w in words):
        actions = _all_lights(words, group, entities)
        if actions is not None and delay is not None:
            actions[0].arguments["delay_min"] = delay
        return actions
    domains = ("cover",) if group in ("open", "close") else COMMAND_DOMAINS
    used = {i for i, w in enumerate(words) if w in VERB_GROUP}
    free = {i for i in range(len(words)) if i not in used and words[i] not in FILLER}
    found = resolve(words, free, entities, domains)
    if found is None:
        return None
    entity, hits = found
    if not _covered(words, used | hits, FILLER):
        return None
    arguments: dict = {"entity_id": entity.entity_id, "service": SERVICE_OF[group]}
    if delay is not None:
        arguments["delay_min"] = delay
    return [Action("set_device_state", arguments)]
