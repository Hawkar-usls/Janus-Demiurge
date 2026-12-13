"""Public GENESIS ABI with lazy organ imports.

Importing one organ does not initialize unrelated world/model dependencies.
The historical public class names resolve to the original classes on demand.
"""
from importlib import import_module

_EXPORTS = {
    "JanusWorld": "world",
    "JanusAgent": "agent",
    "Inventory": "inventory",
    "Item": "inventory",
    "FactionSystem": "factions",
    "Economy": "economy",
    "RaidSystem": "raids",
    "PhysarumOptimizer": "physarum_engine",
    "SocialLearningEngine": "social_learning",
    "EventSystem": "events",
    "Storyteller": "storyteller",
    "NeedsSystem": "needs",
    "DiseaseSystem": "disease",
    "BuffSystem": "buffs",
    "CraftingSystem": "crafting",
    "PartySystem": "party",
    "EventBus": "event_bus",
    "InstitutionSystem": "institutions",
    "MemeSystem": "memes",
    "MetaCivilizationEngine": "meta_civilization_engine",
    "ReligionEngine": "religion_engine",
    "TechEvolutionEngine": "tech_evolution",
    "WarEmpireEngine": "war_empire_engine",
    "VisionaryEngine": "visionary",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("." + module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
