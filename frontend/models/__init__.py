"""The models the server runs, one adapter each: everything the frontend does differently for a model. base.Model says
what an adapter answers (its start settings and defaults, its weights and drafter, its chat format, its images and
videos); a model overrides what differs, and nothing outside this package asks which model it is.

A model is two files here, named after its family (the model_type of its checkpoints): FAMILY.py, how it behaves, and
FAMILY.toml, its facts and its checkpoints (its format: catalog.py). One whose chat format is not Qwen's (chat.py) has two
more: FAMILY_chat.py, the parser of its output, and FAMILY_grammar.py, its output as grammars (structured.py). The engine's side of a model is its library
(engine/src/common/engine_api.h)."""

from models.base import Expansion  # noqa: F401
from models.muse_glimmer import MuseGlimmer
from models.nemochonk import NemoChonk
from models.qwen3_5 import Qwen38
from models.qwen4_moe import Qwen4

ALL = (Qwen38(), Qwen4(), MuseGlimmer(), NemoChonk())  # (in the order the screens list them)
BY_FAMILY = {m.family: m for m in ALL}
DEFAULT = ALL[0]  # weights that name no model, or are not downloaded: Qwen3.8-27B's


def of(family):
    """The adapter of a family; Qwen3.8-27B's for None or an unknown one."""
    return BY_FAMILY.get(family, DEFAULT)


def named(weights):
    """The adapter of the model whose name is in `weights` (for weights that are not downloaded)."""
    return next((m for m in ALL if m.is_named(weights)), DEFAULT)


def defaults(key):
    """{family: the built-in default of the setting `key`} of the models that have one (config.SCHEMA)."""
    return {m.family: m.defaults[key] for m in ALL if key in m.defaults}
