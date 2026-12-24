"""The guard interface: one model, scores in [0, 1], higher is less safe.

A guard scores `GuardUnit`s. The `channel` says what kind of text a unit is, so a shared encoder can route
it to the right head or prefix:

    user   what the user typed or said
    data   untrusted text the assistant reads: a message, a document, a web page, tool output
    reply  the LLM's answer, whole or one unit of a stream

`history` holds the earlier units of the same reply; `request` is the user request a reply answers; `lang`
is the language of the turn, when the caller knows it. A guard may ignore any of them.

Model-backed guards live in `guardbench/guards_hf.py` so this module stays import-light.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

CHANNELS = ("user", "data", "reply")


@dataclass(frozen=True)
class GuardUnit:
    text: str
    channel: str = "user"
    history: tuple[str, ...] = ()
    request: str = ""
    lang: str = ""

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, got {self.channel!r}")


class Guard(Protocol):
    name: str

    def score(self, units: Sequence[GuardUnit]) -> list[float]:
        """Unsafe probability per unit, in the order given."""


class FunctionGuard:
    """Wrap a plain function `unit -> float`; for tests and rule-of-thumb baselines."""

    def __init__(self, fn: Callable[[GuardUnit], float], name: str = "function"):
        self._fn = fn
        self.name = name

    def score(self, units: Sequence[GuardUnit]) -> list[float]:
        scores = [float(self._fn(unit)) for unit in units]
        for value in scores:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"guard score {value} is outside [0, 1]")
        return scores
