"""Self-learning cache of phrases -> verified calls.

Pipeline position: quick parser -> *learned scenarios* -> local model -> cloud.
A phrase that the model (local or cloud) resolved to the same calls THRESHOLD times, and
whose calls ran without errors, becomes a ready scenario and is answered instantly next time.

The module does not import Home Assistant, so it can be tested on its own.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .commands import Action, Entity, validated
from .fast_path import normalize

LOGGER = logging.getLogger(__name__)

THRESHOLD = 3  # successful identical resolutions before a phrase becomes a scenario
MAX_ENTRIES = 500
MAX_PHRASE_CHARS = 80
CANDIDATE_TTL = 60 * 86400  # candidates that never reached the threshold are forgotten
REVIEW_EVERY = 7 * 86400
REVIEW_BATCH = 40


def learnable(phrase: str, actions: Sequence[Action]) -> bool:
    """Only context-free, immediate commands may be remembered."""
    key = normalize(phrase)
    if not key or len(key) > MAX_PHRASE_CHARS or not actions:
        return False
    for action in actions:
        args = action.arguments
        if args.get("delay_min") is not None:  # one-off timers
            return False
        if args.get("entity_id") == "last":  # «его», «её» depend on the previous phrase
            return False
    return True


def _dump(actions: Sequence[Action]) -> list[dict[str, Any]]:
    return [{"name": a.name, "arguments": dict(a.arguments)} for a in actions]


def _load(raw: Any) -> list[Action]:
    actions: list[Action] = []
    for item in raw or []:
        if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("arguments"), dict):
            actions.append(Action(item["name"], item["arguments"]))
    return actions


class LearnedStore:
    """Phrase cache persisted as one small JSON file."""

    def __init__(self, path: Path | None, clock: Callable[[], float] = time.time) -> None:
        self._path = path
        self._clock = clock
        self.entries: dict[str, dict[str, Any]] = {}
        self.last_review: float = 0.0
        self._dirty = False

    @property
    def persistent(self) -> bool:
        return self._path is not None and self._dirty

    # ---- persistence -------------------------------------------------------------

    def load(self) -> None:
        """Read the file (blocking). A damaged file is ignored, never fatal."""
        if self._path is None or not self._path.is_file():
            return
        try:
            data = json.loads(self._path.read_text("utf-8"))
            entries = data.get("entries", {})
            self.entries = {k: v for k, v in entries.items() if isinstance(v, dict) and _load(v.get("actions"))}
            self.last_review = float(data.get("last_review", 0.0))
        except (OSError, ValueError, AttributeError) as err:
            LOGGER.warning("learned scenarios could not be read, starting empty: %s", err)
            self.entries = {}

    def save(self) -> None:
        """Atomic write (blocking)."""
        if self._path is None or not self._dirty:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(self._path.name + ".part")
        payload = {"version": 1, "last_review": self.last_review, "entries": self.entries}
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), "utf-8")
        os.replace(tmp, self._path)
        self._dirty = False

    async def async_load(self, hass: Any) -> None:
        await hass.async_add_executor_job(self.load)

    async def async_save(self, hass: Any) -> None:
        if self._path is not None and self._dirty:
            await hass.async_add_executor_job(self.save)

    # ---- learning ----------------------------------------------------------------

    def is_scenario(self, entry: dict[str, Any]) -> bool:
        return int(entry.get("hits", 0)) >= THRESHOLD

    def record(self, phrase: str, actions: Sequence[Action], source: str) -> bool:
        """Count one successful resolution. Returns True when the phrase just became a scenario."""
        if not learnable(phrase, actions):
            return False
        key = normalize(phrase)
        now = self._clock()
        dumped = _dump(actions)
        entry = self.entries.get(key)
        self._dirty = True
        if entry is None or entry.get("actions") != dumped:
            if entry is not None and self.is_scenario(entry):
                return False  # a proven scenario is never silently replaced
            # New phrase, or the answer changed: start counting again from this answer.
            self.entries[key] = {
                "actions": dumped, "hits": 1, "local": int(source == "local"), "cloud": int(source == "cloud"),
                "first": now, "last": now, "reviewed": 0.0,
            }
            self._trim()
            return False
        was = self.is_scenario(entry)
        entry["hits"] = int(entry.get("hits", 0)) + 1
        entry[source if source in ("local", "cloud") else "local"] = int(entry.get(source, 0)) + 1
        entry["last"] = now
        return not was and self.is_scenario(entry)

    def lookup(self, phrase: str, entities: Sequence[Entity]) -> list[Action] | None:
        """Calls of a ready scenario, re-checked against the devices that exist right now."""
        entry = self.entries.get(normalize(phrase))
        if entry is None or not self.is_scenario(entry):
            return None
        actions = validated(_load(entry["actions"]), entities)
        if not actions:
            return None
        entry["last"] = self._clock()
        entry["uses"] = int(entry.get("uses", 0)) + 1
        self._dirty = True
        return actions

    def _trim(self) -> None:
        """Keep the newest MAX_ENTRIES, scenarios before candidates."""
        if len(self.entries) <= MAX_ENTRIES:
            return
        ranked = sorted(
            self.entries.items(), key=lambda kv: (self.is_scenario(kv[1]), float(kv[1].get("last", 0))), reverse=True
        )
        self.entries = dict(ranked[:MAX_ENTRIES])

    # ---- cleaning and review -------------------------------------------------------

    def clean(self, entities: Sequence[Entity]) -> int:
        """Drop duplicates, stale candidates and entries whose devices are gone."""
        now = self._clock()
        removed = 0
        kept: dict[str, dict[str, Any]] = {}
        for key, entry in self.entries.items():
            actions = _load(entry.get("actions"))
            stale = not self.is_scenario(entry) and now - float(entry.get("last", 0)) > CANDIDATE_TTL
            if not actions or stale or not validated(actions, entities):
                removed += 1
                continue
            canonical = normalize(key)  # keys edited by hand or written by an older version
            other = kept.get(canonical)
            if other is not None:
                removed += 1
                if other.get("actions") != entry.get("actions") or int(other.get("hits", 0)) >= int(entry.get("hits", 0)):
                    continue  # conflicting or weaker duplicate: keep the first/stronger one
            kept[canonical] = entry
        if removed or kept.keys() != self.entries.keys():
            self.entries = kept
            self._dirty = True
        return removed

    def review_due(self) -> bool:
        return self._clock() - self.last_review >= REVIEW_EVERY

    def review_batch(self, limit: int = REVIEW_BATCH) -> list[tuple[str, dict[str, Any]]]:
        """Entries not yet verified this cycle, never-reviewed first, then the oldest checks."""
        cutoff = self._clock() - REVIEW_EVERY
        pending = [(k, v) for k, v in self.entries.items() if float(v.get("reviewed", 0)) < cutoff]
        pending.sort(key=lambda kv: float(kv[1].get("reviewed", 0)))
        return pending[:limit]

    def apply_review(self, verdicts: dict[str, bool]) -> tuple[int, int]:
        """verdicts: key -> still correct. Wrong entries are deleted; nothing is ever rewritten."""
        now = self._clock()
        kept = dropped = 0
        for key, ok in verdicts.items():
            entry = self.entries.get(key)
            if entry is None:
                continue
            if ok:
                entry["reviewed"] = now
                kept += 1
            else:
                del self.entries[key]
                dropped += 1
        if kept or dropped:
            self._dirty = True
        return kept, dropped

    def finish_review(self) -> None:
        self.last_review = self._clock()
        self._dirty = True


def review_request(batch: Sequence[tuple[str, dict[str, Any]]]) -> str:
    """The user message for the cloud: numbered phrase/calls pairs."""
    items = [{"id": i, "phrase": key, "calls": entry["actions"]} for i, (key, entry) in enumerate(batch)]
    return json.dumps(items, ensure_ascii=False)


REVIEW_SYSTEM = (
    "Ты проверяешь выученные команды умного дома. Для каждой пары «фраза — вызовы» реши, "
    "точно ли вызовы выполняют сказанное (то устройство, то действие, те значения). "
    "При малейшем сомнении ставь false. Ответь только JSON без пояснений: "
    '{"results":[{"id":0,"ok":true}]}.'
)


def parse_review(content: str, batch: Sequence[tuple[str, dict[str, Any]]]) -> dict[str, bool]:
    """key -> verdict. Anything unclear yields no verdict, which changes nothing."""
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = json.loads(content[start : end + 1])
    except ValueError:
        return {}
    results = data.get("results") if isinstance(data, dict) else None
    verdicts: dict[str, bool] = {}
    for item in results if isinstance(results, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("ok"), bool):
            continue
        index = item.get("id")
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(batch):
            verdicts[batch[index][0]] = item["ok"]
    return verdicts
