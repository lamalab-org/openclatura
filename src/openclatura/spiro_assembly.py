"""Structured spiro assembly data shared by planning and rendering."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .assembly_parts import AssemblyParts, SubstituentItem
    from .spiro_tree_citation import SpiroCitation


@dataclass(frozen=True)
class SpiroAssembly:
    parent_locant: str
    side_locant: str
    side_parent_name: str
    side_prefixes: tuple[str, ...] = ()
    side_suffixes: tuple[tuple[str, str], ...] = ()
    # (primed locant, descriptor) pairs the side component contributes to the
    # whole name's leading stereo group.
    side_stereo: tuple[tuple[str, str], ...] = ()
    side_substituents: tuple["SubstituentItem", ...] = ()
    # Unprimed component-local proof and typed operations, before projection.
    side_parts: "AssemblyParts | None" = None
    side_prime: str = "'"
    # P-24.5.1 cited this component before the parent, so the parent carries the
    # primes. Distinct from ``side_prime == ""``, which a dispiro's first
    # component also has.
    cited_first: bool = False
    continuation: "SpiroAssembly | None" = None
    # Scope of the preceding component in a flattened linear assembly.
    parent_prime: str = ""
    # Additional children of a branched component; a single child retains
    # the historical continuation representation.
    branches: tuple["SpiroAssembly", ...] = ()
    tree_layout: "SpiroTreeLayout | None" = None


@dataclass(frozen=True)
class SpiroTreeLayout:
    """A complete, numbered component tree in preferred citation order."""

    names: tuple[str | None, ...]
    groups: tuple[tuple[int, ...], ...]
    center: int
    junctions: tuple[tuple[int, int, str, str], ...]
    citation: "SpiroCitation | None" = None


def spiro_children(side: SpiroAssembly) -> tuple[SpiroAssembly, ...]:
    return ((side.continuation,) if side.continuation else ()) + side.branches
