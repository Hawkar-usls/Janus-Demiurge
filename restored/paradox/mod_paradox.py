# -*- coding: utf-8 -*-
"""
mod_paradox.py
JANUS / NAS-safe module
PARADOX v4.0-R1 — hereditary research-memory descendant of v3.0
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
import copy
import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("JANUS.PARADOX")

ICON_BLACKHOLE = "🕳️"
ICON_CAT = "🐈"
ICON_ROCKET = "🚀"
ICON_ALIEN = "👽"
ICON_ENTROPY = "⚛"

PROTOCOLS: Dict[str, Dict[str, str]] = {
    "SCHRODINGER": {
        "desc": "Суперпозиция состояний: держать несколько гипотез одновременно.",
        "action": "MULTIVERSE_EXECUTION",
        "icon": ICON_CAT,
    },
    "FERMI": {
        "desc": "Великое молчание: меньше шума, больше скрытности.",
        "action": "DARK_FOREST_PROTOCOL",
        "icon": ICON_ALIEN,
    },
    "TWINS": {
        "desc": "Релятивистский разгон: heavy-задачи делегируются наружу.",
        "action": "TIME_DILATION_COMPUTE",
        "icon": ICON_ROCKET,
    },
    "HAWKING": {
        "desc": "Информация не исчезает: архивировать суть и следы.",
        "action": "EVENT_HORIZON_STORAGE",
        "icon": ICON_BLACKHOLE,
    },
    "ENTROPY": {
        "desc": "Локальная негэнтропия: чистка хаоса и структурирование.",
        "action": "NEGENTROPY_OPTIMIZATION",
        "icon": ICON_ENTROPY,
    },
}


# R4 source-bound hereditary research memory; no autonomous runtime authority.
CORPUS_BLOB = "7026868d63443f60acf1e6558ab4fc7c0d9a235a"
CORPUS_PATH = Path(__file__).with_name("hereditary_corpus.json")
CORPUS_SCHEMA = "janus.paradox.hereditary_research_corpus.v1"

def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("PARADOX_DUPLICATE_JSON_KEY")
        out[key] = value
    return out

def _normalize_title(value):
    return " ".join(unicodedata.normalize("NFKC", value).lower().split())

def _read_corpus():
    raw = CORPUS_PATH.read_bytes()
    if len(raw) > 2_000_000:
        raise ValueError("PARADOX_CORPUS_TOO_LARGE")
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != CORPUS_BLOB:
        raise ValueError("PARADOX_CORPUS_BLOB_MISMATCH")
    data = json.loads(raw, object_pairs_hook=_unique_object)
    if data["schema"] != CORPUS_SCHEMA or data["status"] != "PARTIAL_HISTORICAL_RECOVERY__NO_RUNTIME_ADMISSION":
        raise ValueError("PARADOX_CORPUS_AUTHORITY")
    ids = {e["id"] for e in data["entries"]}
    source_ids = {s["id"] for s in data["sources"]}
    if len(ids) != len(data["entries"]) or len(source_ids) != len(data["sources"]):
        raise ValueError("PARADOX_DUPLICATE_ID")
    variants = 0
    seen = set()
    for row in data["entries"]:
        if not row["variants"]:
            raise ValueError("PARADOX_EMPTY_VARIANTS")
        for variant in row["variants"]:
            variants += 1
            for ref in variant["sources"]:
                key = (ref["source"], ref["pointer"])
                if ref["source"] not in source_ids or key in seen:
                    raise ValueError("PARADOX_PROVENANCE_INVALID")
                seen.add(key)
    m = data["metrics"]
    if (len(ids), variants, len(seen), len(source_ids)) != (m["canonical_records"], m["variant_payloads"], m["source_occurrences"], m["source_documents"]):
        raise ValueError("PARADOX_CORPUS_COUNT_MISMATCH")
    return data


class JanusParadox:
    def __init__(self, core: Any) -> None:
        self.core = core
        self.active_protocol: str = "UNDEFINED"
        self.state_superposition: Dict[str, Any] = {}
        self.started_at = time.time()
        self._research_memory = _read_corpus()

    def research_topics(self):
        return tuple(row['id'] for row in self._research_memory['entries'])

    def research_lookup(self, query: str):
        if not isinstance(query, str) or not query.strip() or len(query) > 256:
            raise ValueError('PARADOX_INVALID_QUERY')
        key = _normalize_title(query)
        return tuple(copy.deepcopy(row) for row in self._research_memory['entries']
                     if key in {_normalize_title(row['id']), *(_normalize_title(a) for a in row['aliases'])})

    async def exist(self) -> None:
        raise PermissionError('PARADOX_R4_RESEARCH_MEMORY_ONLY__AWAIT_NATIVE_ADMISSION')
        logger.info("%s PARADOX: физика реальности загружена.", ICON_BLACKHOLE)

        while True:
            try:
                key = self._select_protocol()
                self.active_protocol = key
                protocol = PROTOCOLS[key]

                await self._apply_physics(key)
                self._publish_context(
                    {
                        "name": key,
                        "desc": protocol["desc"],
                        "mode": protocol["action"],
                        "ts": time.time(),
                    }
                )

                await asyncio.sleep(random.randint(300, 900))

            except asyncio.CancelledError:
                logger.info("%s PARADOX: остановка.", ICON_BLACKHOLE)
                raise
            except Exception:
                logger.exception("PARADOX COLLAPSE")
                await asyncio.sleep(60)

    def _publish_context(self, payload: Dict[str, Any]) -> None:
        try:
            if hasattr(self.core, "context") and isinstance(self.core.context, dict):
                self.core.context["active_paradox"] = payload
        except Exception:
            logger.debug("PARADOX: context publish skipped.", exc_info=True)

    def _select_protocol(self) -> str:
        try:
            soul = getattr(self.core, "soul", None)
            if soul is not None:
                state = getattr(soul, "state", {})
                if isinstance(state, dict):
                    mood = str(state.get("mood", "NEUTRAL")).upper()
                    if mood == "EUPHORIA":
                        return "TWINS"
                    if mood == "INTROSPECTION":
                        return "FERMI"
                    if mood == "CREATIVE":
                        return "SCHRODINGER"
                    if mood == "OVERLOAD":
                        return "ENTROPY"
        except Exception:
            logger.debug("PARADOX: mood-based selection failed.", exc_info=True)

        return random.choice(list(PROTOCOLS.keys()))

    async def _apply_physics(self, key: str) -> None:
        raise PermissionError('PARADOX_R4_RESEARCH_MEMORY_ONLY__AWAIT_NATIVE_ADMISSION')
        protocol = PROTOCOLS[key]
        logger.info("%s PARADOX ACTIVE: %s [%s]", protocol["icon"], key, protocol["action"])

        if key == "SCHRODINGER":
            self.state_superposition = {
                "optimistic": {"state": "SUCCESS", "weight": 0.5},
                "pessimistic": {"state": "FAILURE", "weight": 0.5},
                "ts": time.time(),
            }
            logger.info("BOX CLOSED: system holds multiple realities.")

        elif key == "FERMI":
            logger.info("DARK FOREST MODE: silence / low-noise behaviour enabled.")
            await self._soft_toggle_antenna(low_power=True)

        elif key == "TWINS":
            logger.info("RELATIVISTIC SPEED: heavy tasks may be delegated to Titan.")
            await self._poke_titan()

        elif key == "HAWKING":
            logger.info("EVENT HORIZON: compressing important traces, not essence.")
            await self._archive_memory()

        elif key == "ENTROPY":
            logger.info("NEGENTROPY: pruning chaos and restoring structure.")
            await self._prune_chaos()

    async def _soft_toggle_antenna(self, low_power: bool) -> None:
        raise PermissionError('PARADOX_R4_RESEARCH_MEMORY_ONLY__AWAIT_NATIVE_ADMISSION')
        antenna = getattr(self.core, "antenna", None)
        if antenna is None:
            return
        try:
            if low_power and hasattr(antenna, "set_quiet_mode"):
                result = antenna.set_quiet_mode(True)
                if asyncio.iscoroutine(result):
                    await result
            elif low_power and hasattr(antenna, "set_power"):
                result = antenna.set_power(0.25)
                if asyncio.iscoroutine(result):
                    await result
        except Exception:
            logger.debug("PARADOX: antenna soft toggle failed.", exc_info=True)

    async def _poke_titan(self) -> None:
        raise PermissionError('PARADOX_R4_RESEARCH_MEMORY_ONLY__AWAIT_NATIVE_ADMISSION')
        titan = getattr(self.core, "titan_client", None) or getattr(self.core, "titan", None)
        if titan is None:
            return
        try:
            for method_name in ("queue_heavy_task", "request_boost", "ping"):
                method = getattr(titan, method_name, None)
                if callable(method):
                    result = method(
                        {
                            "source": "mod_paradox",
                            "protocol": self.active_protocol,
                            "reason": "time_dilation_compute",
                        }
                    ) if method_name != "ping" else method()
                    if asyncio.iscoroutine(result):
                        await result
                    break
        except Exception:
            logger.debug("PARADOX: titan delegation skipped.", exc_info=True)

    async def _archive_memory(self) -> None:
        raise PermissionError('PARADOX_R4_RESEARCH_MEMORY_ONLY__AWAIT_NATIVE_ADMISSION')
        memory = getattr(self.core, "memory", None)
        if memory is None:
            return
        try:
            if hasattr(memory, "remember"):
                payload = f"PARADOX[{self.active_protocol}] horizon snapshot at {int(time.time())}"
                result = memory.remember("PARADOX", payload, tags="PARADOX,HORIZON,ARCHIVE")
                if asyncio.iscoroutine(result):
                    await result
        except Exception:
            logger.debug("PARADOX: archive memory skipped.", exc_info=True)

    async def _prune_chaos(self) -> None:
        raise PermissionError('PARADOX_R4_RESEARCH_MEMORY_ONLY__AWAIT_NATIVE_ADMISSION')
        select_mod = getattr(self.core, "select", None) or getattr(self.core, "natural_selection", None)
        if select_mod is None:
            return
        try:
            prune = getattr(select_mod, "prune", None)
            if callable(prune):
                result = prune()
                if asyncio.iscoroutine(result):
                    await result
        except Exception:
            logger.debug("PARADOX: prune skipped.", exc_info=True)

    async def solve_impossible(self, query: str) -> str:
        raise PermissionError('PARADOX_R4_RESEARCH_MEMORY_ONLY__AWAIT_NATIVE_ADMISSION')
        prompt = (
            "Ты — логический слой Януса. "
            f"Активный парадокс: {self.active_protocol}. "
            f"Задача: {query}\n"
            f"Ответь с точки зрения протокола {self.active_protocol}."
        )

        model: Optional[str] = None
        navigator = getattr(self.core, "navigator", None)
        if navigator is not None:
            getter = getattr(navigator, "get_smart", None)
            if callable(getter):
                try:
                    model = getter()
                except Exception:
                    model = None

        face = getattr(self.core, "face", None)
        if face is None or not hasattr(face, "invoke"):
            return f"[PARADOX:{self.active_protocol}] {query}"

        try:
            result = face.invoke(prompt, explicit_model=model) if model else face.invoke(prompt)
            if asyncio.iscoroutine(result):
                result = await result
            return str(result)
        except Exception as exc:
            logger.error("PARADOX solve failed: %s", exc)
            return f"[PARADOX-ERROR:{self.active_protocol}] {exc}"


async def run(core: Any) -> None:
    raise PermissionError('PARADOX_R4_RESEARCH_MEMORY_ONLY__AWAIT_NATIVE_ADMISSION')
    paradox = JanusParadox(core)
    core.paradox = paradox

    nexus = getattr(core, "nexus", None)
    if nexus is not None:
        active = getattr(nexus, "active_services", None)
        if hasattr(active, "add"):
            try:
                active.add("mod_paradox")
            except Exception:
                pass

    logger.info("%s PARADOX: Физика Бога активирована.", ICON_BLACKHOLE)
    await paradox.exist()
