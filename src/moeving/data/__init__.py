"""Dataset tooling: pack routing corpora for publication and fetch them back.

* :mod:`.pack` -- convert a research-tree packed corpus (index + ``.u8`` shards)
  into ``moeving-corpus-v1`` with sharded files, checksums and a bit-for-bit
  verification pass (``python -m moeving.data.pack``);
* :mod:`.fetch` -- download a published corpus from the Hugging Face Hub and
  verify it against its manifest (``python -m moeving.data.fetch``).

The submodules are imported lazily so ``python -m moeving.data.pack`` does
not import the package twice.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["fetch_corpus", "iter_packed_corpus", "pack_corpus", "verify_corpus"]
_HOMES = {"fetch_corpus": "fetch", "verify_corpus": "fetch", "iter_packed_corpus": "pack", "pack_corpus": "pack"}


def __getattr__(name: str) -> Any:
    module = _HOMES.get(name)
    if module is None:
        raise AttributeError(name)
    return getattr(importlib.import_module(f"moeving.data.{module}"), name)
