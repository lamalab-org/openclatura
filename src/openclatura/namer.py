# openclatura/api.py

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import partial

from .additive import add_indicated_hydrogens as _add_indicated_hydrogens
from .assembler import assemble_name_raw, post_process_rewrite_rules
from .assembly_parts import (
    AssemblyParts,
    RenderedSubstituentName,
    RenderedSubstituentText,
    SubstituentItem,
    rendered_substituent_text,
    split_rendered_substituent_name,
)
from .assembly_prefixes import substituent_sort_key
from .chains import find_ring_systems, get_cyclic_atoms
from .component_namer import name_component as _name_component_impl
from .engine import DEFAULT_NAMING_ENGINE
from .formatting import (
    format_center_ligands,
    format_multiplier,
    is_complex_prefix,
    is_composite_prefix,
    strip_outer_parentheses,
)
from .functional_prefixes import PREFIX_HANDLERS, PrefixContext
from .fusion.model import FusionMode
from .group_atom_roles import amide_nitrogen
from .heteroatom_subgraphs import name_heteroatom_subgraph
from .ionic_naming import apply_anionic_parent_names, apply_cationic_imino_names, apply_cationic_imino_parent_prefixes
from .locant_elision import apply_redundant_locant_elision
from .molecule import DecisionTrace, Molecule, NameAnalysis, TracePhase, charged_atoms
from .molecule import bond_ids_within as _bond_ids_within
from .name_assembly import NameAssemblyResult, rewrite_history_trace_data, token_span_trace_data
from .naming_context import NamingIntent
from .nomenclature import RULES
from .parent_pipeline import (
    build_parent_assembly_plan,
    resolve_retained_parent,
    resolve_systematic_fusion_parent,
)
from .parent_selection import select_principal_parent
from .perception import PerceivedGroup, perceive_groups
from .retained_fused_production import production_retained_fused_parent
from .rules import elision, multipliers, stems
from .spiro_assembly import SpiroAssembly
from .subgraph_tools import (
    add_parent_features as _add_subgraph_parent_features,
)
from .subgraph_tools import (
    emit_bond_stereo as _emit_bond_stereo,
)
from .subgraph_tools import (
    find_spiro_side_pair as _find_spiro_side_pair,
)
from .subgraph_tools import (
    spiro_side_component as _spiro_side_component,
)
from .subgraph_tools import (
    subgraph_component as _subgraph_component,
)
from .substituent_tokens import graph_bound_substituent_tokens
from .trace_helpers import (
    add_substituent_traces as _add_substituent_traces,
)
from .trace_helpers import assembly_substituent_tree as _assembly_substituent_tree
from .trace_helpers import (
    assembly_trace_segments as _assembly_trace_segments,
)
from .trace_helpers import (
    build_shortcut_tree_node,
    decision_trace_data,
    trace_decision,
)


@dataclass
class DirectSubgraphPrefix:
    """Structured result for a direct functional-prefix subgraph."""

    name: str
    group_key: str = ""
    attachment_atom: int | None = None
    group_atoms: set[int] = field(default_factory=set)
    core_atoms: set[int] = field(default_factory=set)
    group_bonds: set[int] = field(default_factory=set)
    ligand_trees: list[dict] = field(default_factory=list)
    ligand_trace_segments: list[dict] = field(default_factory=list)
    ligand_decisions: list[dict] = field(default_factory=list)
    source: str = "direct_subgraph_prefix"

    def __bool__(self) -> bool:
        return bool(self.name)

    def trace_data(self) -> dict:
        """Return JSON-safe metadata for decision traces and tree nodes."""

        return {
            "name": self.name,
            "group_key": self.group_key,
            "attachment_atom": self.attachment_atom,
            "group_atoms": sorted(self.group_atoms),
            "core_atoms": sorted(self.core_atoms),
            "group_bonds": sorted(self.group_bonds),
            "ligand_count": len(self.ligand_trees),
            "source": self.source,
        }


def _subgraph_namer_with_locant_policy(omit_redundant_locants: bool):
    """Bind request-scoped locant policy at the recursive naming entry point."""

    return partial(name_subgraph, omit_redundant_locants=omit_redundant_locants)


def _direct_subgraph_prefix(mol: Molecule, start_idx: int, component: set[int]) -> DirectSubgraphPrefix | None:
    """Return a direct functional-group prefix when the subgraph is one group.
    P-63 through P-67 for direct detachable prefixes such as nitro, cyano, carboxy, carbamoyl."""

    if mol.atoms[start_idx].is_carbon and start_idx in component:
        terminal_sulfurs = [
            neighbor
            for neighbor in mol.get_neighbors(start_idx)
            if neighbor in component
            and mol.atoms[neighbor].symbol == "S"
            and (bond := mol.get_bond(start_idx, neighbor)) is not None
            and bond.order == 2
            and all(other == start_idx for other in mol.get_neighbors(neighbor))
        ]
        if len(terminal_sulfurs) == 1 and component == {start_idx, terminal_sulfurs[0]}:
            return DirectSubgraphPrefix(name="thioformyl", core_atoms=set(component), source="structural_direct_prefix")

        triple_phosphorus = [
            neighbor
            for neighbor in mol.get_neighbors(start_idx)
            if mol.atoms[neighbor].symbol == "P"
            and neighbor in component
            and (bond := mol.get_bond(start_idx, neighbor)) is not None
            and bond.order == 3
        ]
        if len(triple_phosphorus) == 1:
            phosphorus = triple_phosphorus[0]
            terminal_oxo = [
                neighbor
                for neighbor in mol.get_neighbors(phosphorus)
                if neighbor in component
                and neighbor != start_idx
                and mol.atoms[neighbor].symbol == "O"
                and (bond := mol.get_bond(phosphorus, neighbor)) is not None
                and bond.order == 2
                and all(other == phosphorus for other in mol.get_neighbors(neighbor))
            ]
            if component == {start_idx, phosphorus}:
                return DirectSubgraphPrefix(
                    name="phosphanylidynemethyl",
                    core_atoms=set(component),
                    source="structural_direct_prefix",
                )
            if len(terminal_oxo) == 1 and component == {start_idx, phosphorus, terminal_oxo[0]}:
                return DirectSubgraphPrefix(
                    name="oxophosphanylidynemethyl",
                    core_atoms=set(component),
                    source="structural_direct_prefix",
                )

    for group in perceive_groups(mol):
        if start_idx in group.atoms_involved and group.atoms_involved.issubset(component):
            if group.key in {"hydrazide", "ring_hydrazide", "amidine", "ring_amidine"}:
                # Two nitrogens with distinct locants: the prefix handler renders these.
                continue
            if group.key in RULES.prefixes.amide_like_groups:
                substituted = _direct_amide_subgraph_prefix(mol, group, component)
                if substituted:
                    return substituted
            prefix = RULES.functional_groups.direct_subgraph_prefix_for(group.key)
            if prefix:
                return DirectSubgraphPrefix(
                    name=prefix,
                    group_key=group.key,
                    attachment_atom=group.attachment_carbon,
                    group_atoms=set(group.atom_ids),
                    core_atoms=set(group.atoms_involved),
                    group_bonds=set(group.bond_ids),
                )
    return None


def _direct_amide_subgraph_prefix(
    mol: Molecule, group: PerceivedGroup, component: set[int]
) -> DirectSubgraphPrefix | None:
    """Return substituted carbamoyl/carbamothioyl for direct amide subgraphs."""

    amide_n = amide_nitrogen(mol, group)
    if amide_n is None:
        return None
    n_substituents = [
        n
        for n in mol.get_neighbors(amide_n)
        if n in component and n not in group.atoms_involved and mol.atoms[n].symbol != "H"
    ]
    base = RULES.functional_groups.prefix_for(group.key) or ""
    if not base:
        return None
    if not n_substituents:
        return DirectSubgraphPrefix(
            name=base,
            group_key=group.key,
            attachment_atom=group.attachment_carbon,
            group_atoms=set(group.atom_ids),
            core_atoms=set(group.atoms_involved),
            group_bonds=set(group.bond_ids),
        )
    outside_component = set(mol.atoms.keys()) - component
    branch_names = []
    ligand_trees = []
    ligand_trace_segments = []
    ligand_decisions = []
    for n_sub in n_substituents:
        branch_decisions = DecisionTrace()
        branch, branch_trace, branch_tree = name_subgraph(
            mol,
            n_sub,
            outside_component | set(group.atoms_involved) | {amide_n},
            upstream_atom=amide_n,
            return_trace=True,
            return_tree=True,
            decision_trace=branch_decisions,
        )
        branch = strip_outer_parentheses(branch)
        if branch:
            branch_names.append(branch)
            ligand_trace_segments.extend(branch_trace)
            ligand_decisions.extend(decision_trace_data(branch_decisions))
            if branch_tree:
                ligand_trees.append(branch_tree)
    name = base if not branch_names else f"({format_center_ligands(branch_names, sort_key=substituent_sort_key)}{base})"
    return DirectSubgraphPrefix(
        name=name,
        group_key=group.key,
        attachment_atom=group.attachment_carbon,
        group_atoms=set(group.atom_ids),
        core_atoms=set(group.atoms_involved),
        group_bonds=set(group.bond_ids),
        ligand_trees=ligand_trees,
        ligand_trace_segments=ligand_trace_segments,
        ligand_decisions=ligand_decisions,
    )


def _find_acyclic_subgraph_paths(
    mol: Molecule, start_idx: int, component: set[int], cyclic_atoms: set[int], sub_exclude: set[int]
) -> list[list[int]]:
    """Find carbon paths available for recursive acyclic substituent naming.
    P-44 and P-45 for parent hydride selection in substituent names."""

    valid_nodes = {n for n in component if n not in cyclic_atoms and mol.atoms[n].is_carbon and n not in sub_exclude}
    paths = []

    def dfs_sub(curr, path, visited_nodes):
        neighbors = [n for n in mol.get_neighbors(curr) if n in valid_nodes and n not in visited_nodes]
        if not neighbors:
            if start_idx in path:
                paths.append(path)
            return
        for n in neighbors:
            dfs_sub(n, path + [n], visited_nodes | {n})

    endpoints = [n for n in valid_nodes if sum(1 for x in mol.get_neighbors(n) if x in valid_nodes) <= 1]
    start_nodes = endpoints if endpoints else valid_nodes
    for start in start_nodes:
        dfs_sub(start, [start], {start})
    return paths


def _select_subgraph_parent(mol: Molecule, start_idx: int, component: set[int], sub_exclude: set[int]):
    """Select parent candidates for a recursive substituent component.
    P-44, P-45, P-52 and P-53 for chains, rings, fused systems and retained parents."""

    cyclic_atoms = get_cyclic_atoms(mol, sub_exclude)
    if start_idx in cyclic_atoms:
        ring_systems = find_ring_systems(mol, sub_exclude)
        valid_rings = [rs for rs in ring_systems if start_idx in rs.atoms]
        if not valid_rings:
            return None
        selection = select_principal_parent(mol, [], valid_rings, [start_idx])
        if selection is None:
            return None
        return selection.with_fixed_start(selection.requires_fixed_substituent_start)

    paths = _find_acyclic_subgraph_paths(mol, start_idx, component, cyclic_atoms, sub_exclude)
    if not paths:
        return None
    selection = select_principal_parent(mol, paths, [], [start_idx])
    if selection is None:
        return None
    return selection.with_fixed_start(False)


def _spiro_subgraph_assembly(mol: Molecule, c_idx: int, sub_comp: set[int]) -> SpiroAssembly:
    """Name a side ring as structured spiro assembly data (P-24, P-52.3)."""

    retained_n_ring = _retained_n_ring_spiro_assembly(mol, c_idx, sub_comp)
    if retained_n_ring is not None:
        return retained_n_ring

    simple_side_ring = _simple_monocyclic_spiro_side_assembly(mol, c_idx, sub_comp)
    if simple_side_ring is not None:
        return simple_side_ring

    from .fusion.context import current_fusion_mode
    from .spiro_subgraph import plan_substituted_fusion_spiro_side

    fusion_side = plan_substituted_fusion_spiro_side(mol, sub_comp, c_idx, mode=current_fusion_mode())
    if fusion_side is not None:
        return fusion_side

    heteroaromatic_side = _heteroaromatic_spiro_side_assembly(mol, c_idx, sub_comp)
    if heteroaromatic_side is not None:
        return heteroaromatic_side

    # One shared pipeline pass supplies the numbered parent for both fusion
    # and nonfusion topology, without a marker or a second planning pass.
    from .spiro_subgraph import plan_graph_spiro_side

    graph_side = plan_graph_spiro_side(mol, sub_comp, c_idx)
    if graph_side is None:
        raise ValueError("spiro side component has no complete graph-numbered parent containing its junction")
    return graph_side


def _ring_is_isolated(mol: Molecule, ring: list[int], component_atoms: set[int]) -> bool:
    """Whether ``ring`` shares no atom with another ring of the component.  A fused ring passes the ring
    finder's per-atom check, so drop the ring's bonds and see whether two of its atoms stay joined."""

    ring_set = set(ring)
    ring_bonds = {frozenset((ring[i], ring[(i + 1) % len(ring)])) for i in range(len(ring))}

    for start in ring:
        seen, stack = {start}, [start]
        while stack:
            current = stack.pop()
            for neighbor in mol.get_neighbors(current):
                if neighbor not in component_atoms or neighbor in seen:
                    continue
                if frozenset((current, neighbor)) in ring_bonds:
                    continue
                seen.add(neighbor)
                stack.append(neighbor)
        if seen & (ring_set - {start}):
            return False
    return True


def _simple_monocyclic_spiro_side_assembly(mol: Molecule, c_idx: int, sub_comp: set[int]) -> SpiroAssembly | None:
    """Name a monocyclic spiro side ring before naming its external branches."""

    ring = _simple_heterocycle_containing_atom(mol, c_idx, sub_comp)
    if ring is None:
        return None
    if _ring_double_bond_count(mol, ring) != 0:
        return None
    if not all(mol.atoms[idx].symbol == "C" for idx in ring):
        return None
    if not _ring_is_isolated(mol, ring, sub_comp):
        return None
    if not _side_ring_has_heteroaromatic_branch(mol, ring, sub_comp):
        return None
    locant_map = _number_simple_spiro_side_ring(mol, ring, c_idx, sub_comp)
    parent_name = f"cyclo{stems.stem_for(len(ring))}ane"
    side_prefixes = _spiro_side_ring_branch_prefixes(mol, ring, sub_comp, locant_map)
    if not side_prefixes:
        return None
    return SpiroAssembly(
        parent_locant="",
        side_locant=locant_map[c_idx],
        side_parent_name=parent_name,
        side_prefixes=tuple(side_prefixes),
    )


def _side_ring_has_heteroaromatic_branch(mol: Molecule, ring: list[int], sub_comp: set[int]) -> bool:
    ring_atoms = set(ring)
    for atom_idx in ring:
        for neighbor in mol.get_neighbors(atom_idx):
            if neighbor in sub_comp and neighbor not in ring_atoms:
                branch_atoms = _subgraph_component(mol, neighbor, set(mol.atoms) - (set(sub_comp) - ring_atoms))
                if _component_has_unsaturated_heterocycle(mol, branch_atoms):
                    return True
    return False


def _component_has_unsaturated_heterocycle(mol: Molecule, component_atoms: set[int]) -> bool:
    for atom_idx in component_atoms:
        ring = _simple_heterocycle_containing_atom(mol, atom_idx, component_atoms)
        if (
            ring
            and _is_aromatic_ring(mol, ring)
            and any(mol.atoms[idx].symbol != "C" for idx in ring)
            and _ring_double_bond_count(mol, ring) > 0
        ):
            return True
    return False


def _heteroaromatic_spiro_side_assembly(mol: Molecule, c_idx: int, sub_comp: set[int]) -> SpiroAssembly | None:
    """Build a graph-numbered Hantzsch-Widman side component for spiro rings."""

    ring = _simple_heterocycle_containing_atom(mol, c_idx, sub_comp)
    if ring is None or not any(mol.atoms[idx].symbol != "C" for idx in ring):
        return None
    if not _is_aromatic_ring(mol, ring):
        return None
    if _ring_double_bond_count(mol, ring) == 0:
        return None
    resolved = _hantzsch_widman_side_parent(mol, ring)
    if resolved is None:
        return None
    parent_name, locant_map = resolved
    side_prefixes = _spiro_side_ring_branch_prefixes(mol, ring, sub_comp, locant_map)
    return SpiroAssembly(
        parent_locant="",
        side_locant=locant_map[c_idx],
        side_parent_name=parent_name,
        side_prefixes=tuple(side_prefixes),
    )


def _spiro_side_ring_branch_prefixes(
    mol: Molecule,
    ring: list[int],
    sub_comp: set[int],
    locant_map: dict[int, str],
) -> list[str]:
    ring_atoms = set(ring)
    allowed_branch_atoms = set(sub_comp) - ring_atoms
    branch_exclude = set(mol.atoms) - allowed_branch_atoms
    side_prefixes = []
    for atom_idx in sorted(ring_atoms, key=lambda idx: int(locant_map[idx])):
        for neighbor in sorted(mol.get_neighbors(atom_idx)):
            if neighbor not in allowed_branch_atoms:
                continue
            branch = _name_heteroaromatic_branch_substituent(mol, neighbor, atom_idx, allowed_branch_atoms)
            if not branch:
                branch = rendered_substituent_text(name_subgraph(mol, neighbor, branch_exclude, upstream_atom=atom_idx))
            if branch:
                side_prefixes.append(f"{locant_map[atom_idx]}'-{format_multiplier(branch, 1, safe_enclose=True)}")
    return side_prefixes


def _name_heteroaromatic_branch_substituent(
    mol: Molecule,
    start_idx: int,
    upstream_atom: int,
    allowed_atoms: set[int],
) -> str:
    """Name a heteroaromatic branch from its own graph-numbered ring."""

    branch_atoms = _subgraph_component(mol, start_idx, set(mol.atoms) - allowed_atoms)
    ring = _simple_heterocycle_containing_atom(mol, start_idx, branch_atoms)
    if ring is None:
        return ""
    if (
        not _is_aromatic_ring(mol, ring)
        or not any(mol.atoms[idx].symbol != "C" for idx in ring)
        or _ring_double_bond_count(mol, ring) == 0
    ):
        return ""
    resolved = _hantzsch_widman_side_parent(mol, ring)
    if resolved is None:
        return ""
    parent_name, locant_map = resolved
    if start_idx not in locant_map:
        return ""
    ring_atoms = set(ring)
    prefix_items = []
    branch_allowed = set(branch_atoms) - ring_atoms
    branch_exclude = set(mol.atoms) - branch_allowed
    for atom_idx in sorted(ring_atoms, key=lambda idx: int(locant_map[idx])):
        for neighbor in sorted(mol.get_neighbors(atom_idx)):
            if neighbor == upstream_atom or neighbor not in branch_allowed:
                continue
            substituent = rendered_substituent_text(
                name_subgraph(mol, neighbor, branch_exclude, upstream_atom=atom_idx)
            )
            if substituent:
                prefix_items.append(f"{locant_map[atom_idx]}-{substituent}")
    stem = parent_name[:-1] if parent_name.endswith("e") else parent_name
    substituent_name = f"{stem}-{locant_map[start_idx]}-yl"
    if prefix_items:
        return "-".join(prefix_items + [substituent_name])
    return substituent_name


def _simple_heterocycle_containing_atom(mol: Molecule, atom_idx: int, component_atoms: set[int]) -> list[int] | None:
    """Return a simple monocyclic side ring containing atom_idx."""

    candidates = []
    neighbors = [n for n in mol.get_neighbors(atom_idx) if n in component_atoms]
    for pos, first in enumerate(neighbors):
        for second in neighbors[pos + 1 :]:
            path = _shortest_path_without_atom(mol, first, second, component_atoms, atom_idx, 9)
            if not path:
                continue
            ring = [atom_idx] + path
            if len(ring) < 3 or len(ring) > 10:
                continue
            ring_set = set(ring)
            if any(sum(1 for n in mol.get_neighbors(idx) if n in ring_set) != 2 for idx in ring):
                continue
            if any(mol.atoms[idx].element.hw_priority is None and mol.atoms[idx].symbol != "C" for idx in ring):
                continue
            candidates.append(_ordered_ring_from_member(mol, ring, atom_idx))
    if not candidates:
        return None
    return min(candidates, key=lambda ring: (len(ring), _hantzsch_widman_ring_score(mol, ring), ring))


def _ordered_ring_from_member(mol: Molecule, ring: list[int], start: int) -> list[int]:
    ring_set = set(ring)
    first = min(n for n in mol.get_neighbors(start) if n in ring_set)
    ordered = [start, first]
    prev = start
    current = first
    while True:
        choices = [n for n in mol.get_neighbors(current) if n in ring_set and n != prev]
        if not choices:
            return ring
        nxt = min(choices)
        if nxt == start:
            return ordered
        if nxt in ordered:
            return ring
        ordered.append(nxt)
        prev, current = current, nxt


def _number_simple_spiro_side_ring(
    mol: Molecule,
    ring: list[int],
    spiro_atom: int,
    sub_comp: set[int],
) -> dict[int, str]:
    """Number a monocyclic side ring from the spiro atom with branch tie-breaks."""

    spiro_pos = ring.index(spiro_atom)
    forward = ring[spiro_pos:] + ring[:spiro_pos]
    reverse = [forward[0], *reversed(forward[1:])]

    def score(order: list[int]) -> tuple:
        locants = {atom_idx: pos + 1 for pos, atom_idx in enumerate(order)}
        branch_locants = []
        ring_atoms = set(ring)
        for atom_idx in ring:
            if any(n in sub_comp and n not in ring_atoms for n in mol.get_neighbors(atom_idx)):
                branch_locants.append(locants[atom_idx])
        return (tuple(sorted(branch_locants)), order)

    best = min((forward, reverse), key=score)
    return {atom_idx: str(pos + 1) for pos, atom_idx in enumerate(best)}


def _hantzsch_widman_side_parent(mol: Molecule, ring: list[int]) -> tuple[str, dict[int, str]] | None:
    """Return a generic Hantzsch-Widman parent name and atom locants."""

    variants = []
    for offset in range(len(ring)):
        rotated = ring[offset:] + ring[:offset]
        for oriented in (rotated, [rotated[0], *reversed(rotated[1:])]):
            first = mol.atoms[oriented[0]]
            if first.symbol == "C" or first.element.hw_priority is None:
                continue
            highest = min(
                mol.atoms[idx].element.hw_priority
                for idx in oriented
                if mol.atoms[idx].symbol != "C" and mol.atoms[idx].element.hw_priority is not None
            )
            if first.element.hw_priority != highest:
                continue
            name = _generic_hantzsch_widman_name(mol, oriented)
            if not name:
                continue
            locant_map = {atom_idx: str(pos + 1) for pos, atom_idx in enumerate(oriented)}
            variants.append((_hantzsch_widman_ring_score(mol, oriented), name, locant_map))
    if not variants:
        return None
    _, name, locant_map = min(variants, key=lambda item: (item[0], item[1]))
    return name, locant_map


def _generic_hantzsch_widman_name(mol: Molecule, oriented: list[int]) -> str:
    hetero = [
        (pos, mol.atoms[idx].element.hw_priority or 999, mol.atoms[idx].element.hw_stem or "")
        for pos, idx in enumerate(oriented, start=1)
        if mol.atoms[idx].symbol != "C"
    ]
    if not hetero:
        return ""
    groups: dict[int, list[tuple[int, str]]] = {}
    for pos, priority, prefix in hetero:
        if not prefix:
            return ""
        groups.setdefault(priority, []).append((pos, prefix))
    locants = []
    prefix_parts = []
    for priority in sorted(groups):
        group = sorted(groups[priority])
        locants.extend(str(pos) for pos, _ in group)
        prefix_parts.append(_multiply_hw_prefix(group[0][1], len(group)))
    suffix = _hantzsch_widman_stem(
        len(oriented),
        _ring_double_bond_count(mol, oriented),
        any(mol.atoms[idx].symbol == "N" for idx in oriented),
    )
    if not suffix:
        return ""
    parent = _join_hw_parts(prefix_parts + [suffix])
    return f"{','.join(locants)}-{parent}" if len(hetero) > 1 else parent


def _multiply_hw_prefix(prefix: str, count: int) -> str:
    if count == 1:
        return prefix
    return elision.elide_terminal_a(multipliers.basic(count), prefix)


def _join_hw_parts(parts: list[str]) -> str:
    if not parts:
        return ""
    result = parts[0]
    for part in parts[1:]:
        result = elision.elide_terminal_a(result, part)
    return result


def _hantzsch_widman_stem(size: int, double_bonds: int, has_nitrogen: bool) -> str:
    unsaturated = double_bonds > 0
    if size == 3:
        if not unsaturated:
            return "iridine" if has_nitrogen else "irane"
        return "irine" if has_nitrogen else "irene"
    if size == 4:
        return ("etidine" if has_nitrogen else "etane") if not unsaturated else "ete"
    if size == 5:
        return ("olidine" if has_nitrogen else "olane") if not unsaturated else "ole"
    if size == 6:
        return ("inane" if has_nitrogen else "ane") if not unsaturated else "ine"
    larger = {
        7: ("epine", "epane"),
        8: ("ocine", "ocane"),
        9: ("onine", "onane"),
        10: ("ecine", "ecane"),
    }
    if size not in larger:
        return ""
    unsat, sat = larger[size]
    return unsat if unsaturated else sat


def _hantzsch_widman_ring_score(mol: Molecule, oriented: list[int]) -> tuple:
    hetero_positions = [
        (pos, mol.atoms[idx].element.hw_priority or 999)
        for pos, idx in enumerate(oriented, start=1)
        if mol.atoms[idx].symbol != "C"
    ]
    grouped = []
    for priority in sorted({priority for _, priority in hetero_positions}):
        grouped.append(tuple(pos for pos, item_priority in hetero_positions if item_priority == priority))
    double_positions = tuple(
        pos
        for pos, (a, b) in enumerate(zip(oriented, oriented[1:] + oriented[:1]), start=1)
        if (bond := mol.get_bond(a, b)) is not None and bond.order == 2
    )
    return (
        tuple(pos for pos, _ in hetero_positions),
        tuple(grouped),
        double_positions,
    )


def _ring_double_bond_count(mol: Molecule, ring: list[int]) -> int:
    return sum(
        1 for a, b in zip(ring, ring[1:] + ring[:1]) if (bond := mol.get_bond(a, b)) is not None and bond.order == 2
    )


def _is_aromatic_ring(mol: Molecule, ring: list[int]) -> bool:
    """Return true when every ring atom came from an aromatic input atom."""

    return bool(ring) and all(mol.atoms[idx].is_aromatic for idx in ring)


def _retained_n_ring_spiro_assembly(mol: Molecule, c_idx: int, sub_comp: set[int]) -> SpiroAssembly | None:
    """Name spiro side components whose shared atom is in a retained N-ring."""

    ring = _small_n_ring_containing_atom(mol, c_idx, sub_comp)
    if not ring:
        return None
    ring_atoms = set(ring)
    n_atom = next(atom_idx for atom_idx in ring if mol.atoms[atom_idx].symbol == "N")
    if mol.atoms[n_atom].charge <= 0:
        return None
    locant_map = _number_saturated_n_ring_for_spiro(mol, ring, n_atom, c_idx, sub_comp)
    ring_size = len(ring)
    ionic_parent = RULES.charges.saturated_n_ring_ionic_parents.get(ring_size)
    if not ionic_parent:
        return None
    neutral_parent = next(
        (neutral for neutral, ionic in RULES.charges.retained_ionic_n_parents.items() if ionic == ionic_parent),
        "",
    )
    if not neutral_parent:
        return None
    stem = neutral_parent[:-1] if neutral_parent.endswith("e") else neutral_parent
    parent_name = f"{stem}-1-ium"

    side_prefixes = []
    allowed_branch_atoms = set(sub_comp) - ring_atoms
    branch_exclude = set(mol.atoms) - allowed_branch_atoms
    for atom_idx in sorted(ring_atoms, key=lambda idx: int(locant_map[idx])):
        for neighbor in sorted(mol.get_neighbors(atom_idx)):
            if neighbor not in allowed_branch_atoms:
                continue
            branch = rendered_substituent_text(name_subgraph(mol, neighbor, branch_exclude, upstream_atom=atom_idx))
            if branch:
                side_prefixes.append(f"{locant_map[atom_idx]}'-{branch}")

    return SpiroAssembly(
        parent_locant="",
        side_locant=locant_map[c_idx],
        side_parent_name=parent_name,
        side_prefixes=tuple(side_prefixes),
    )


def _small_n_ring_containing_atom(mol: Molecule, atom_idx: int, component_atoms: set[int]) -> list[int] | None:
    """Return a small saturated N-ring containing atom_idx, if present."""

    supported_sizes = set(RULES.charges.saturated_n_ring_ionic_parents)
    neighbors = [n for n in mol.get_neighbors(atom_idx) if n in component_atoms]
    candidates = []
    for pos, first in enumerate(neighbors):
        for second in neighbors[pos + 1 :]:
            path = _shortest_path_without_atom(mol, first, second, component_atoms, atom_idx, max(supported_sizes) - 1)
            if not path:
                continue
            ring = [atom_idx] + path
            if len(ring) not in supported_sizes:
                continue
            if sum(1 for idx in ring if mol.atoms[idx].symbol == "N") != 1:
                continue
            if any(mol.atoms[idx].symbol not in {"C", "N"} for idx in ring):
                continue
            if any((bond := mol.get_bond(a, b)) is None or bond.order != 1 for a, b in zip(ring, ring[1:] + ring[:1])):
                continue
            candidates.append(ring)
    if not candidates:
        return None
    return min(candidates, key=lambda ring: (len(ring), sorted(ring)))


def _shortest_path_without_atom(
    mol: Molecule,
    start: int,
    end: int,
    allowed_atoms: set[int],
    excluded_atom: int,
    max_edges: int,
) -> list[int] | None:
    queue: list[list[int]] = [[start]]
    seen = {start}
    while queue:
        path = queue.pop(0)
        if len(path) - 1 > max_edges:
            continue
        current = path[-1]
        if current == end:
            return path
        for neighbor in mol.get_neighbors(current):
            if neighbor == excluded_atom or neighbor not in allowed_atoms or neighbor in seen:
                continue
            seen.add(neighbor)
            queue.append(path + [neighbor])
    return None


def _number_saturated_n_ring_for_spiro(
    mol: Molecule,
    ring: list[int],
    n_atom: int,
    spiro_atom: int,
    sub_comp: set[int],
) -> dict[int, str]:
    """Number a saturated retained N-ring from N=1 with graph-feature tie-breaks."""

    n_pos = ring.index(n_atom)
    forward = ring[n_pos:] + ring[:n_pos]
    reverse = [forward[0], *reversed(forward[1:])]
    candidates = []
    ring_atoms = set(ring)
    for order in (forward, reverse):
        locants = {atom_idx: str(pos + 1) for pos, atom_idx in enumerate(order)}
        branch_locants = tuple(
            sorted(
                int(locants[atom_idx])
                for atom_idx in ring
                if atom_idx != spiro_atom
                and any(neighbor in sub_comp and neighbor not in ring_atoms for neighbor in mol.get_neighbors(atom_idx))
            )
        )
        candidates.append((branch_locants, -int(locants[spiro_atom]), tuple(order), locants))
    return min(candidates)[3]


def _substituted_prefix_name(mol: Molecule, group: PerceivedGroup, sub_exclude: set[int]) -> str:
    """Render a prefix group that carries its own substituent, or return ""."""

    # Every other prefix is already complete in the rule table; routing those
    # through a handler would change names this site gets right.
    if group.variant != "substituted_heteroatom_imino":
        return ""
    handler = PREFIX_HANDLERS.get(group.key)
    if handler is None:
        return ""
    context = PrefixContext(mol=mol, parent_path=[], sub_exclude=sub_exclude, branch_namer=name_subgraph)
    return handler(context, group)


def _collect_subgraph_substituents(
    mol: Molecule,
    candidate_path: list[int],
    sub_perceived: list[PerceivedGroup],
    sub_exclude: set[int],
    *,
    emit_metadata: bool = True,
    omit_redundant_locants: bool = True,
) -> dict[int, list[SubstituentItem]] | None:
    """Collect prefixes attached to a recursive subgraph parent, or None when a branch cannot be named.
    P-14.2, P-16.5, P-44, P-61 through P-67, and P-24 for the spiro side-ring substituents."""

    main_set = set(candidate_path)
    subst_mapping: dict[int, list[SubstituentItem]] = {}
    sub_handled_atoms = set()

    configured_name_subgraph = _subgraph_namer_with_locant_policy(omit_redundant_locants)

    for group in sub_perceived:
        # The attachment carbon being on this parent is not enough: the group's own
        # atoms may belong to the parent too, and citing it then spells it twice.
        if group.atoms_involved & sub_exclude:
            continue
        if group.attachment_carbon in main_set and not group.is_principal_candidate:
            rule = RULES.functional_groups.by_key.get(group.key)
            name = rule.prefix if rule and rule.role == "prefix" else ""
            # The rule table holds only the bare prefix, so a substituted group --
            # `(methylimino)` rather than `imino` -- needs its handler.
            if name:
                name = _substituted_prefix_name(mol, group, sub_exclude) or name
            if name:
                subst_mapping.setdefault(group.attachment_carbon, []).append(
                    SubstituentItem(
                        name=name,
                        locants=[],
                        atom_ids=set(group.atoms_involved),
                        bond_ids=_bond_ids_within(mol, set(group.atoms_involved) | {group.attachment_carbon}),
                        charge_atom_ids=charged_atoms(mol, set(group.atoms_involved)),
                    )
                )
                sub_handled_atoms.update(group.atoms_involved)

    for c_idx in candidate_path:
        n_subs = [
            n_idx
            for n_idx in mol.get_neighbors(c_idx)
            if n_idx not in main_set and n_idx not in sub_handled_atoms and n_idx not in sub_exclude
        ]

        spiro_pair = _find_spiro_side_pair(mol, c_idx, n_subs, main_set, sub_exclude)
        if spiro_pair:
            sub_comp = _spiro_side_component(mol, c_idx, spiro_pair[0], main_set, sub_exclude)
            subst_mapping.setdefault(c_idx, []).append(
                SubstituentItem(
                    name="",
                    locants=[],
                    atom_ids=sub_comp - {c_idx},
                    bond_ids=_bond_ids_within(mol, sub_comp),
                    charge_atom_ids=charged_atoms(mol, sub_comp - {c_idx}),
                    spiro=_spiro_subgraph_assembly(mol, c_idx, sub_comp),
                )
            )
            sub_handled_atoms.update(sub_comp - {c_idx})
            n_subs = [n for n in n_subs if n not in sub_comp]

        for n_idx in n_subs:
            if n_idx not in main_set and n_idx not in sub_handled_atoms and n_idx not in sub_exclude:
                branch_decisions = DecisionTrace() if emit_metadata else None
                branch_exclude = sub_exclude | main_set
                if emit_metadata:
                    branch_name, branch_trace, branch_tree = configured_name_subgraph(
                        mol,
                        n_idx,
                        branch_exclude,
                        upstream_atom=c_idx,
                        return_trace=True,
                        return_tree=True,
                        decision_trace=branch_decisions,
                    )
                else:
                    branch_name = configured_name_subgraph(
                        mol,
                        n_idx,
                        branch_exclude,
                        upstream_atom=c_idx,
                    )
                    branch_trace = []
                    branch_tree = None
                branch_name, outer_parentheses_optional = split_rendered_substituent_name(branch_name)
                # A branch that cannot be named fails the whole subgraph: the
                # caller binds all its atoms to the one name, so the component
                # audit would not see the branch missing.  An explicit hydrogen
                # (deuterium, say) has no prefix, and the audit skips it too.
                if not branch_name and mol.atoms[n_idx].symbol != "H":
                    return None
                if branch_name:
                    branch_atoms = _subgraph_component(mol, n_idx, branch_exclude)
                    branch_with_attachment = branch_atoms | {c_idx}
                    emitted_tokens = (
                        graph_bound_substituent_tokens(
                            mol,
                            n_idx,
                            branch_atoms,
                            branch_name,
                            c_idx,
                            branch_exclude,
                            configured_name_subgraph,
                        )
                        if emit_metadata
                        else ()
                    )
                    subst_mapping.setdefault(c_idx, []).append(
                        SubstituentItem(
                            name=branch_name,
                            locants=[],
                            outer_parentheses_optional=outer_parentheses_optional,
                            atom_ids=branch_atoms,
                            bond_ids=_bond_ids_within(mol, branch_with_attachment),
                            charge_atom_ids=charged_atoms(mol, branch_atoms),
                            emitted_tokens=emitted_tokens,
                            trace_segments=branch_trace,
                            nested_decisions=decision_trace_data(branch_decisions) if emit_metadata else [],
                            substituent_tree=branch_tree,
                        )
                    )

    return subst_mapping


def _add_subgraph_substituents(parts: AssemblyParts, subst_mapping: dict[int, list[SubstituentItem]], get_loc) -> None:
    """Add collected substituent prefixes to assembly parts.
    P-14.2 and P-16.5 for locants, multiplicative prefixes and complex substituent citation."""

    _add_substituent_traces(parts, subst_mapping, get_loc)


def _finalize_subgraph_name(name: str, parts: AssemblyParts) -> str:
    """Apply recursive-substituent wrapping rules to an assembled name.
    P-13.6 and P-16.5 for substituent suffix citation and parentheses around complex prefixes."""

    # "nitrilo" (heteroatom_subgraphs.py's word for a branch that starts by
    # walking into the terminal nitrogen of a triple-bonded C#N) is an
    # internal placeholder for "cyano" ONLY when this component's own
    # principal group is itself the nitrile (the whole-molecule
    # "-carbonitrile"/"-nitrile" suffix case, where the replacement is a
    # pure spelling fix with no atom-counting consequence). A blanket,
    # unconditional replacement is NOT safe: "cyano" and "nitrilo" are not
    # interchangeable spellings of the same count once a locant/chain is
    # involved -- "cyano" always implies its own separate carbon beyond the
    # chain it's cited on (2-cyanoethyl = 3 carbons total), whereas
    # "nitrilo" (as OPSIN parses it back) folds the nitrile's carbon INTO
    # the counted chain (2-nitriloethyl = 2 carbons total, matching e.g.
    # O=COCC#N's real 2-carbon alcohol fragment). Confirmed by round-tripping
    # both spellings through OPSIN: "2-nitriloethyl formate" matches,
    # "2-cyanoethyl formate" does not (gains a phantom carbon); the correct
    # PIN-style spelling for that exact shape is "cyanomethyl formate" (one
    # fewer counted chain carbon, not just a different word). The
    # isolated-nitrile-as-its-own-substituent gap this was trying to patch
    # (e.g. a ring-C#N wrongly rendering as "nitrilomethyl"/"cyanomethyl"
    # instead of plain "cyano") is fixed at its actual root instead: see
    # direct_group_prefixes' "ring_nitrile"/"ring_carboxylic_acid" entries.
    if parts.principal_group is not None and parts.principal_group.key in {"nitrile", "ring_nitrile"}:
        name = name.replace("nitrilo", "cyano")
    if name == "phenyl" and not parts.substituents:
        return name
    if (
        (name.endswith("yl") or name.endswith("ylidene") or name.endswith("ylidyne"))
        and not parts.substituents
        and str(parts.attachment_locant) == "1"
        # An unsaturation usually brings locants with it, and those need the enclosure; a simple
        # one-word prefix that spells its bond without them (``ethenyl``) does not.
        and (not parts.unsaturations or not (is_complex_prefix(name) or is_composite_prefix(name)))
        and not name.startswith("bicyclo")
        and not name.startswith("spiro")
        and not name.startswith("tricyclo")
    ):
        return name
    return f"({name})"


def _mark_optional_substituent_boundary(
    name: str, parts: AssemblyParts, finalize_subgraph: bool
) -> RenderedSubstituentText:
    """Preserve whether construction made a subgraph boundary optional.  Applied after the name rewrites,
    which return plain strings; a higher recursive layer drops the marker and keeps the parentheses."""

    if finalize_subgraph and parts.stereo_features:
        return RenderedSubstituentName(name, outer_parentheses_optional=True)
    return name


def _assemble_parent_name(
    mol: Molecule,
    parts: AssemblyParts,
    numbered_path: list[int],
    get_loc,
    *,
    finalize_subgraph: bool = False,
    emit_metadata: bool = True,
) -> RenderedSubstituentText:
    """Assemble a parent name and apply shared post-assembly charge rules."""

    from .isotope_naming import collect_component_isotopes

    parts.isotope_entries = collect_component_isotopes(mol, parts, numbered_path, get_loc)
    name = assemble_name_raw(parts)
    rewrites = []
    if finalize_subgraph:
        rewrites.append(
            (
                "simple_rooted_carbanion_substituent_name",
                lambda text: _simple_rooted_carbanion_substituent_name(mol, parts, numbered_path, get_loc) or text,
            )
        )
        rewrites.append(("finalize_subgraph_name", lambda text: _finalize_subgraph_name(text, parts)))
    rewrites.extend(
        (
            (
                "apply_anionic_parent_names",
                lambda text: apply_anionic_parent_names(text, mol, numbered_path, get_loc, parts.retained_name),
            ),
            (
                "apply_cationic_imino_parent_prefixes",
                lambda text: apply_cationic_imino_parent_prefixes(text, mol, numbered_path, get_loc),
            ),
            ("apply_cationic_imino_names", lambda text: apply_cationic_imino_names(text, mol)),
        )
    )
    rewrites.extend(post_process_rewrite_rules())
    if not emit_metadata:
        for rewrite in rewrites:
            if isinstance(rewrite, tuple):
                name = rewrite[1](name)
            else:
                name = rewrite.rewrite(name)
        return _mark_optional_substituent_boundary(name, parts, finalize_subgraph)
    result = NameAssemblyResult.from_rewrite_pipeline(name, parts.name_atom_bindings, rewrites=tuple(rewrites))
    parts.name_atom_bindings = list(result.bindings)
    parts.name_token_spans = token_span_trace_data(result)
    parts.name_rewrite_history = rewrite_history_trace_data(result)
    return _mark_optional_substituent_boundary(result.text, parts, finalize_subgraph)


def _simple_rooted_carbanion_substituent_name(
    mol: Molecule, parts: AssemblyParts, numbered_path: list[int], get_loc
) -> str:
    """Render simple C- roots with the observed attachment multiplicity. Deliberately narrow: only an
    acyclic all-carbon substituent whose charged carbon is locant 1; anything else needs a role template."""

    if parts.substituents or parts.principal_group is not None or parts.unsaturations:
        return ""
    charged = [
        atom_idx for atom_idx in numbered_path if mol.atoms[atom_idx].is_carbon and mol.atoms[atom_idx].charge == -1
    ]
    if len(charged) != 1 or str(get_loc(charged[0])) != "1":
        return ""
    if any(not mol.atoms[atom_idx].is_carbon for atom_idx in numbered_path):
        return ""
    if any(
        mol.get_bond(a, b).order != 1
        for a, b in zip(numbered_path, numbered_path[1:])
        if mol.get_bond(a, b) is not None
    ):
        return ""
    side_len = len(numbered_path) - 1
    bond_kind = "triple" if parts.is_triple_attach else "double" if parts.is_double_attach else "single"
    prefix = RULES.charges.heteroatom_charge_prefixes.get(f"C:-:{bond_kind}")
    if prefix is None:
        return ""
    if side_len == 0:
        return prefix
    side_stem = stems.stem_for(side_len)
    if not side_stem:
        return ""
    return f"{side_stem}yl{prefix}"


_MULTI_ACID_ENDINGS = tuple(
    f"{multiplier}{stem}" for multiplier in ("di", "tri", "tetra") for stem in ("oic acid", "carboxylic acid")
)


def _retained_sulfonyl_amino(acid_name: str) -> str | None:
    """``tosylamino`` for an acid with a retained sulfonyl shorthand.  The shorthand names the whole group,
    so the nitrogen keeps the plain ``amino`` ending rather than the ``sulfonamido`` contraction."""

    retained = RULES.heteroatoms.retained_sulfonyl_group_acids.get(acid_name)
    return None if retained is None else f"{retained}amino"


def _acid_name_to_amido(acid_name: str) -> str | None:
    """Convert an acid component name to its N-acyl (amido) substituent form."""

    # Only the acid this nitrogen replaced becomes the amide: rewriting a diacid
    # suffix amidates both, turning glutamate into `2-aminopentanediamido`.
    if acid_name.endswith(_MULTI_ACID_ENDINGS):
        return None
    for ending, replacement in (
        ("carboxylic acid", "carboxamido"),
        ("sulfonic acid", "sulfonamido"),
        ("sulfinic acid", "sulfinamido"),
        ("oic acid", "amido"),
        ("ic acid", "amido"),
    ):
        if acid_name.endswith(ending):
            return acid_name[: -len(ending)] + replacement
    return None


def _format_n_locant_prefix(names: list[str]) -> str:
    """Format amide N-substituents with N-locants, e.g. 'N-methyl', 'N,N-dimethyl'."""

    counts = Counter(strip_outer_parentheses(name) for name in names)
    parts = []
    for name in sorted(counts):
        k = counts[name]
        # An N-locant prefix runs straight into the name after it, so a composite one
        # must be enclosed or the boundary is lost.
        enclose = is_complex_prefix(name) or is_composite_prefix(name)
        display = f"({name})" if enclose else name
        locants = ",".join(["N"] * k)
        if k == 1:
            parts.append(f"{locants}-{display}")
        else:
            mult = multipliers.complex_(k) if is_complex_prefix(name) else multipliers.basic(k)
            parts.append(f"{locants}-{mult}{display}")
    return "-".join(parts)


def _is_carboxylic_acid_carbon(mol: Molecule, idx: int) -> bool:
    """Whether ``idx`` is a carbon bearing both an oxo and a hydroxy oxygen."""

    if not mol.atoms[idx].is_carbon:
        return False
    oxo = hydroxy = False
    for neighbor in mol.get_neighbors(idx):
        if mol.atoms[neighbor].symbol != "O":
            continue
        bond = mol.get_bond(idx, neighbor)
        if bond is None:
            continue
        if bond.order == 2:
            oxo = True
        elif bond.order == 1 and mol.degree(neighbor) == 1:
            hydroxy = True
    return oxo and hydroxy


def _competing_acid_reachable(mol: Molecule, acyl_c: int, acid_atoms: set[int]) -> bool:
    """Whether another acid group could outrank the one at ``acyl_c``.  Only an acid the parent chain can
    reach competes, and a chain does not cross an ether oxygen."""

    seen = {acyl_c}
    stack = [acyl_c]
    while stack:
        current = stack.pop()
        for neighbor in mol.get_neighbors(current):
            if neighbor in seen or neighbor not in acid_atoms:
                continue
            if mol.atoms[neighbor].symbol == "O" and mol.degree(neighbor) > 1:
                continue
            seen.add(neighbor)
            stack.append(neighbor)
    return any(_is_carboxylic_acid_carbon(mol, idx) for idx in seen if idx != acyl_c)


def _neutralize_charge_separated_oxo(acid_mol: Molecule, center: int) -> None:
    """Spell a charge-separated oxo group as a double bond on the capped acid: only ``S(=O)(=O)`` is
    perceived as the sulfonic acid the amido prefix is named from."""

    center_atom = acid_mol.atoms[center]
    if center_atom.charge <= 0:
        return
    for neighbor in acid_mol.get_neighbors(center):
        atom = acid_mol.atoms[neighbor]
        bond = acid_mol.get_bond(center, neighbor)
        if atom.symbol != "O" or atom.charge != -1 or bond is None or bond.order != 1:
            continue
        if acid_mol.degree(neighbor) != 1:
            continue
        acid_mol.set_atom_charge(neighbor, 0)
        acid_mol.set_bond_order(bond.idx, 2)
        acid_mol.set_atom_charge(center, center_atom.charge - 1)
        return


def _acylamino_amido_prefix(
    mol: Molecule, n_idx: int, exclude_atoms: set[int], upstream_atom: int | None
) -> str | None:
    """Name an acylamino substituent ``R-CO-N(R')-`` or ``R-SO2-N(R')-`` as an ``[N-R'-]<acid>amido`` prefix,
    routed through the acid component namer rather than the ambiguous ``<sub>carbonylamino`` spelling."""

    n_atom = mol.atoms[n_idx]
    if n_atom.symbol != "N" or n_atom.charge != 0 or n_atom.is_aromatic or upstream_atom is None:
        return None
    up_bond = mol.get_bond(n_idx, upstream_atom)
    if up_bond is None or up_bond.order != 1:
        return None
    neighbors = [nb for nb in mol.get_neighbors(n_idx) if nb not in exclude_atoms and nb != upstream_atom]
    if not neighbors:
        return None

    def _amide_acyl(center: int) -> bool:
        """True when ``center`` is a single-bonded amide or sulfonamide acyl here.
        A carboxamide carbon carries one oxo; a sulfonamide sulfur carries two."""
        if mol.get_bond(n_idx, center).order != 1:
            return False
        # ``[S+](=O)[O-]`` spells the same sulfonyl as ``S(=O)(=O)``.
        oxo = [
            nb
            for nb in mol.get_neighbors(center)
            if mol.atoms[nb].symbol == "O"
            and mol.degree(nb) == 1
            and (mol.get_bond(center, nb).order == 2 or (mol.atoms[nb].charge == -1 and mol.atoms[center].charge > 0))
        ]
        if mol.atoms[center].is_carbon:
            if len(oxo) != 1:
                return False
        elif mol.atoms[center].symbol == "S":
            if len(oxo) != 2:
                return False
        else:
            return False
        rest = [nb for nb in mol.get_neighbors(center) if nb not in {n_idx, *oxo}]
        # The acid's R group (if any) must be carbon; formyl (no R) contracts to formamido.
        return len(rest) <= 1 and all(mol.atoms[nb].is_carbon for nb in rest)

    acyl_cands = [c for c in neighbors if _amide_acyl(c)]
    if len(acyl_cands) != 1:
        return None
    acyl_c = acyl_cands[0]
    n_substituents = [nb for nb in neighbors if nb != acyl_c]

    blocked = set(exclude_atoms) | {n_idx}
    acid_atoms: set[int] = set()
    stack = [acyl_c]
    while stack:
        cur = stack.pop()
        if cur in acid_atoms or cur in blocked:
            continue
        acid_atoms.add(cur)
        stack.extend(nb for nb in mol.get_neighbors(cur) if nb not in acid_atoms and nb not in blocked)

    # The cap-and-rewrite only works when the added hydroxyl takes the suffix;
    # another acid in the fragment can outrank it and amidate the wrong carbon.
    if _competing_acid_reachable(mol, acyl_c, acid_atoms):
        return None

    acid_mol = mol.subgraph(acid_atoms)
    _neutralize_charge_separated_oxo(acid_mol, acyl_c)
    hydroxyl_idx = max(mol.atoms) + 1
    # This synthetic cap represents E-H, not a bare terminal chalcogen.  The
    # typed ligand classifier deliberately uses hydrogen metadata instead of
    # inferring it from degree, so preserve that chemical fact on the atom we
    # add just as the SMILES reader would.
    acid_mol.add_atom(symbol="O", idx=hydroxyl_idx, total_h_count=1)
    acid_mol.add_bond(u=acyl_c, v=hydroxyl_idx, order=1)

    try:
        acid_name = name_component(acid_mol, acid_atoms | {hydroxyl_idx}, is_substituent=False)
    except RecursionError:
        raise
    except Exception:
        return None
    amido = _retained_sulfonyl_amino(str(acid_name)) or _acid_name_to_amido(str(acid_name))
    if amido is None:
        return None
    if n_substituents:
        sub_exclude = set(exclude_atoms) | {n_idx} | acid_atoms
        sub_names = [str(name_subgraph(mol, s, sub_exclude, upstream_atom=n_idx)) for s in n_substituents]
        if not all(sub_names):
            return None
        n_prefix = _format_n_locant_prefix(sub_names)
        amido = f"{n_prefix}-{amido}" if amido[0].isdigit() else f"{n_prefix}{amido}"
    return f"({amido})" if is_complex_prefix(amido) else amido


def name_subgraph(
    mol: Molecule,
    start_idx: int,
    exclude_atoms: set[int],
    *,
    upstream_atom: int = None,
    return_trace: bool = False,
    return_tree: bool = False,
    decision_trace: DecisionTrace | None = None,
    omit_redundant_locants: bool = True,
):
    """Name a recursive substituent subgraph attached to the current parent (P-13.6, P-14.2, P-16.5, P-61
    through P-67).  Extendable prefix vocabularies come from ``data/namer_rules.json``."""

    emit_metadata = return_trace or return_tree or decision_trace is not None
    start_atom = mol.atoms[start_idx]
    cyclic_atoms_global = get_cyclic_atoms(mol, exclude_atoms)
    component = _subgraph_component(mol, start_idx, exclude_atoms)
    if decision_trace is not None:
        trace_decision(
            decision_trace,
            TracePhase.COMPONENT,
            "selected substituent subgraph",
            "Recursive branch naming starts from the atom attached to the parent and stops at the parent boundary.",
            atoms=component,
            bonds=_bond_ids_within(mol, component),
            data={
                "start_atom": start_idx,
                "upstream_atom": upstream_atom,
                "excluded_atom_count": len(exclude_atoms),
            },
        )

    if not start_atom.is_carbon and start_idx not in cyclic_atoms_global:
        name = _acylamino_amido_prefix(mol, start_idx, exclude_atoms, upstream_atom)
        if name is None:
            name = name_heteroatom_subgraph(mol, start_idx, exclude_atoms, upstream_atom, name_subgraph)
        if name == "":
            if decision_trace is not None:
                trace_decision(
                    decision_trace,
                    TracePhase.ASSEMBLY,
                    "failed heteroatom substituent shortcut",
                    "A ligand branch of the terminal non-carbon atom could not be named.",
                    atoms=component,
                    bonds=_bond_ids_within(mol, component),
                )
            return _unnamed_subgraph_result(return_trace, return_tree)
        if name is not None:
            if decision_trace is not None:
                trace_decision(
                    decision_trace,
                    TracePhase.ASSEMBLY,
                    "assembled heteroatom substituent shortcut",
                    "A terminal non-carbon branch was rendered by the heteroatom-subgraph renderer.",
                    atoms=component,
                    bonds=_bond_ids_within(mol, component),
                    data={"name": name},
                )
            tree = _shortcut_substituent_tree(name, component, mol, decision_trace) if return_tree else None
            if return_trace and return_tree:
                return name, [], tree
            if return_trace:
                return name, []
            if return_tree:
                return name, tree
            return name

    direct_prefix = _direct_subgraph_prefix(mol, start_idx, component)
    if direct_prefix:
        direct_prefix_name = direct_prefix.name
        if decision_trace is not None:
            trace_decision(
                decision_trace,
                TracePhase.ASSEMBLY,
                "assembled direct substituent prefix",
                "The complete recursive component matches a direct functional-prefix role.",
                atoms=component,
                bonds=_bond_ids_within(mol, component),
                data=direct_prefix.trace_data(),
            )
        tree = (
            _shortcut_substituent_tree(direct_prefix_name, component, mol, decision_trace, direct_prefix)
            if return_tree
            else None
        )
        if return_trace and return_tree:
            return direct_prefix_name, [], tree
        if return_trace:
            return direct_prefix_name, []
        if return_tree:
            return direct_prefix_name, tree
        return direct_prefix_name

    sub_exclude = set(mol.atoms.keys()) - component
    parent_selection = _select_subgraph_parent(mol, start_idx, component, sub_exclude)
    if parent_selection is None:
        if decision_trace is not None:
            trace_decision(
                decision_trace,
                TracePhase.PARENT_SELECTION,
                "failed substituent parent selection",
                "No chain or ring parent could be selected inside the recursive component.",
                atoms=component,
                bonds=_bond_ids_within(mol, component),
            )
        return _unnamed_subgraph_result(return_trace, return_tree)
    if decision_trace is not None:
        trace_decision(
            decision_trace,
            TracePhase.PARENT_SELECTION,
            "selected substituent parent skeleton",
            "The recursive branch uses the same parent-candidate ranking as ordinary components, scoped to the branch graph.",
            atoms=set(parent_selection.primary_path),
            bonds=_bond_ids_within(mol, set(parent_selection.primary_path)),
            data={
                "primary_path": list(parent_selection.primary_path),
                "is_ring": parent_selection.is_ring,
                "is_bicycle": parent_selection.is_bicycle,
                "is_spiro": parent_selection.is_spiro,
                "is_polycycle": parent_selection.is_polycycle,
                "fixed_start_required": parent_selection.fixed_start_required,
            },
        )

    retained_name_val, locant_maps = resolve_retained_parent(
        mol,
        parent_selection.primary_path,
        parent_selection.is_ring,
        parent_selection.is_bicycle,
        parent_selection.is_polycycle,
    )
    sub_perceived = perceive_groups(mol)
    subst_mapping = _collect_subgraph_substituents(
        mol,
        parent_selection.primary_path,
        sub_perceived,
        sub_exclude,
        emit_metadata=emit_metadata,
        omit_redundant_locants=omit_redundant_locants,
    )
    if subst_mapping is None:
        if decision_trace is not None:
            trace_decision(
                decision_trace,
                TracePhase.ASSEMBLY,
                "failed substituent branch naming",
                "A branch on the substituent parent could not be named, so neither can the substituent.",
                atoms=component,
                bonds=_bond_ids_within(mol, component),
            )
        return _unnamed_subgraph_result(return_trace, return_tree)
    # A retained ring is retained as a prefix too (``quinolin-7-yl``); a substituent
    # has no principal group, and its attachment is one more locant to cite.
    retained_parent_metadata = None
    retained_fused = production_retained_fused_parent(
        mol,
        parent_selection.primary_path,
        component,
        sub_perceived,
        None,
        subst_mapping,
        attachment_atom=start_idx,
    )
    if retained_fused is not None:
        retained_name_val = retained_fused.name
        locant_maps = retained_fused.locant_maps
        retained_parent_metadata = retained_fused.metadata
    parent_hydride = parent_selection.ring_parent
    if parent_selection.is_bicycle or parent_selection.is_polycycle:
        fusion_parent = resolve_systematic_fusion_parent(
            mol,
            parent_selection,
            retained_name=retained_name_val,
            decision_trace=decision_trace,
        )
        if fusion_parent is not None:
            parent_hydride = fusion_parent
    parent_plan = build_parent_assembly_plan(
        mol,
        parent_selection,
        NamingIntent.subgraph(
            start_idx,
            upstream_atom,
            fixed_start=parent_selection.fixed_start_required,
            omit_redundant_locants=omit_redundant_locants,
        ),
        subst_mapping,
        locant_maps,
        retained_name_val,
        retained_parent_metadata,
        parent_hydride=parent_hydride,
    )
    numbered_path = parent_plan.numbered_path
    get_loc = parent_plan.get_loc
    parts = parent_plan.parts
    if decision_trace is not None:
        trace_decision(
            decision_trace,
            TracePhase.NUMBERING,
            "selected substituent numbering",
            "The branch parent numbering was selected before replacement, unsaturation, suffix, and substituent locants were emitted.",
            atoms=set(numbered_path),
            bonds=_bond_ids_within(mol, set(numbered_path)),
            data={
                "numbered_path": list(numbered_path),
                "atom_to_locant": {atom_idx: get_loc(atom_idx) for atom_idx in numbered_path},
                "retained_name": retained_name_val,
                "locant_map_source": parent_plan.locant_map_source.value,
                "parent_nomenclature": (
                    parent_plan.parent_hydride.parent_nomenclature
                    if parent_plan.parent_hydride is not None
                    else "legacy"
                ),
            },
        )
    _emit_bond_stereo(mol, parts, numbered_path, get_loc, sub_exclude, upstream_atom)
    _add_indicated_hydrogens(mol, parts, numbered_path, get_loc)
    _add_subgraph_substituents(parts, subst_mapping, get_loc)
    _add_subgraph_parent_features(
        mol,
        parts,
        numbered_path,
        get_loc,
        parent_selection.is_bicycle,
        parent_selection.is_spiro,
        parent_selection.is_polycycle,
    )

    apply_redundant_locant_elision(parts)

    rendered_name = _assemble_parent_name(
        mol,
        parts,
        numbered_path,
        get_loc,
        finalize_subgraph=True,
        emit_metadata=emit_metadata,
    )
    name, _ = split_rendered_substituent_name(rendered_name)
    trace_segments = _assembly_trace_segments(parts) if return_trace or return_tree else []
    if decision_trace is not None:
        trace_decision(
            decision_trace,
            TracePhase.ASSEMBLY,
            "assembled substituent name",
            "The scoped branch assembly was rendered as a substituent name.",
            atoms=component,
            bonds=_bond_ids_within(mol, component),
            data={
                "name": name,
                "trace_segment_count": len(trace_segments),
                "locant_elisions": parts.locant_elision_decisions,
                "parent_nomenclature": (
                    parts.parent_hydride.parent_nomenclature if parts.parent_hydride is not None else "legacy"
                ),
                "parent_hydride_proof_source": (
                    parts.parent_hydride.proof_source if parts.parent_hydride is not None else ""
                ),
            },
        )
    if return_trace:
        if return_tree:
            return (
                rendered_name,
                trace_segments,
                _assembly_substituent_tree(
                    parts,
                    name=name,
                    mol=mol,
                    atom_ids=component,
                    bond_ids=_bond_ids_within(mol, component),
                    decisions=decision_trace_data(decision_trace),
                    trace_segments=trace_segments,
                ),
            )
        return rendered_name, trace_segments
    if return_tree:
        return (
            rendered_name,
            _assembly_substituent_tree(
                parts,
                name=name,
                mol=mol,
                atom_ids=component,
                bond_ids=_bond_ids_within(mol, component),
                decisions=decision_trace_data(decision_trace),
                trace_segments=trace_segments,
            ),
        )
    return rendered_name


def _unnamed_subgraph_result(return_trace: bool, return_tree: bool):
    """Return ``name_subgraph``'s empty name, the signal that the subgraph cannot be named."""

    if return_trace and return_tree:
        return "", [], None
    if return_trace:
        return "", []
    if return_tree:
        return "", None
    return ""


def _shortcut_substituent_tree(
    name: str,
    component: set[int],
    mol: Molecule,
    decision_trace: DecisionTrace | None,
    direct_prefix: DirectSubgraphPrefix | None = None,
) -> dict:
    """Return a minimal recursive tree node for shortcut substituent names."""

    node = build_shortcut_tree_node(
        kind="substituent",
        name=name,
        atom_ids=component,
        bond_ids=_bond_ids_within(mol, component),
        nested_decisions=decision_trace_data(decision_trace),
    )
    if direct_prefix is not None:
        node["functional_prefix"] = {
            "kind": "functional_prefix",
            "name": direct_prefix.name,
            "group_key": direct_prefix.group_key,
            "attachment_atom": direct_prefix.attachment_atom,
            "group_atoms": sorted(direct_prefix.group_atoms),
            "core_atoms": sorted(direct_prefix.core_atoms),
            "group_bonds": sorted(direct_prefix.group_bonds),
            "source": direct_prefix.source,
            "ligands": list(direct_prefix.ligand_trees),
            "ligand_trace_segments": list(direct_prefix.ligand_trace_segments),
            "ligand_decisions": list(direct_prefix.ligand_decisions),
        }
        if direct_prefix.ligand_trees:
            node["substituents"] = list(direct_prefix.ligand_trees)
        if direct_prefix.ligand_trace_segments:
            node["trace_segments"] = list(direct_prefix.ligand_trace_segments)
    else:
        shortcut_children = _oxygen_carbonyl_shortcut_children(name, component, mol)
        if not shortcut_children:
            shortcut_children = _heteroatom_shortcut_children(name, component, mol)
        if shortcut_children:
            node["substituents"] = shortcut_children
    return node


def _heteroatom_shortcut_children(name: str, component: set[int], mol: Molecule) -> list[dict]:
    """Return nested ligand nodes for heteroatom-starting shortcut substituents."""

    center = _shortcut_heteroatom_center(component, mol)
    if center is None:
        return []
    center_token = _heteroatom_center_token_in_name(mol.atoms[center].symbol, name)
    if not center_token:
        return []
    direct_ligands = {
        neighbor
        for neighbor in mol.get_neighbors(center)
        if neighbor in component
        and mol.atoms[neighbor].symbol in {"O", "S", "N"}
        and (bond := mol.get_bond(center, neighbor)) is not None
        and bond.order >= 2
    }
    organic_roots = [
        neighbor
        for neighbor in mol.get_neighbors(center)
        if neighbor in component and neighbor not in direct_ligands and mol.atoms[neighbor].symbol != "H"
    ]
    children = []
    for root in organic_roots:
        ligand_exclude = (set(mol.atoms) - component) | {center, *direct_ligands}
        ligand_atoms = _subgraph_component(mol, root, ligand_exclude)
        if not ligand_atoms:
            continue
        ligand_name = _organic_ligand_name_from_heteroatom_shortcut(name, center_token)
        if not ligand_name:
            ligand_name = _simple_ligand_node_name(mol, ligand_atoms)
        ligand_children = _carbonyl_ligand_substituent_nodes(mol, center, root, ligand_atoms)
        if not ligand_children:
            ligand_tree = _recursive_ligand_tree(mol, root, ligand_exclude, upstream_atom=center)
            if isinstance(ligand_tree, dict):
                ligand_node = dict(ligand_tree)
                if ligand_name:
                    ligand_node["name"] = ligand_name
                children.append(ligand_node)
                continue
            ligand_children = _terminal_ligand_substituent_nodes(mol, ligand_atoms, ligand_name)
        children.append(_shortcut_ligand_node(ligand_name, ligand_atoms, ligand_children, mol))
    return children


def _shortcut_heteroatom_center(component: set[int], mol: Molecule) -> int | None:
    candidates = [
        atom_idx
        for atom_idx in component
        if mol.atoms[atom_idx].symbol not in {"C", "H", "O", "N"}
        and any(neighbor not in component for neighbor in mol.get_neighbors(atom_idx))
    ]
    if candidates:
        return candidates[0]
    candidates = [
        atom_idx
        for atom_idx in component
        if mol.atoms[atom_idx].symbol not in {"C", "H"}
        and any(neighbor not in component for neighbor in mol.get_neighbors(atom_idx))
    ]
    return candidates[0] if candidates else None


def _heteroatom_center_token_in_name(symbol: str, name: str) -> str:
    tokens = {
        "S": ("sulfonimidoyl", "sulfanylidene", "sulfaniumyl", "sulfonyl", "sulfinyl", "sulfanyl", "sulfo", "thioxo"),
        "Se": ("selenanylidene", "selanylidene", "selenanyl", "selanyl", "selenido", "seleno"),
        "Te": ("telluranylidene", "tellanyl", "tellurido", "telluro"),
        "P": ("phosphoryl", "phosphono", "phosphanylidene", "phosphanylidynemethyl", "phosphanyl", "phosphino"),
        "B": ("borylidene", "boryl", "boranuide"),
        "Si": ("silylidene", "silyl"),
        "Ge": ("germylidene", "germyl"),
        "Sn": ("stannylidene", "stannyl"),
        "Pb": ("plumbylidene", "plumbyl"),
        "O": ("hydroperoxy", "peroxy", "hydroxy", "oxy", "oxido"),
        "N": ("ammonio", "azanidyl", "iminio", "amino", "imino", "nitrilo"),
    }.get(symbol, ())
    lower = strip_outer_parentheses(name).lower()
    return next((token for token in tokens if token in lower), "")


def _organic_ligand_name_from_heteroatom_shortcut(name: str, center_token: str) -> str:
    text = strip_outer_parentheses(name)
    lower = text.lower()
    index = lower.rfind(center_token)
    if index <= 0:
        return ""
    ligand = text[:index].strip("-")
    return ligand


def _simple_ligand_node_name(mol: Molecule, ligand_atoms: set[int]) -> str:
    symbols = {mol.atoms[atom_idx].symbol for atom_idx in ligand_atoms}
    if symbols <= {"C", "H"} and len(ligand_atoms) == 1:
        return "methyl"
    return "ligand"


def _recursive_ligand_tree(
    mol: Molecule,
    root: int,
    excluded_atoms: set[int],
    *,
    upstream_atom: int,
) -> dict | None:
    branch_result = name_subgraph(
        mol,
        root,
        excluded_atoms,
        upstream_atom=upstream_atom,
        return_trace=True,
        return_tree=True,
        decision_trace=DecisionTrace(),
    )
    if isinstance(branch_result, tuple) and len(branch_result) == 3 and isinstance(branch_result[2], dict):
        return branch_result[2]
    return None


def _shortcut_ligand_node(name: str, ligand_atoms: set[int], children: list[dict], mol: Molecule) -> dict:
    return {
        "kind": "fragment",
        "name": name,
        "atoms": sorted(ligand_atoms),
        "bonds": sorted(_bond_ids_within(mol, ligand_atoms)),
        "substituents": children,
    }


def _carbonyl_ligand_substituent_nodes(
    mol: Molecule,
    heteroatom_center: int,
    ligand_root: int,
    ligand_atoms: set[int],
) -> list[dict]:
    if not mol.atoms[ligand_root].is_carbon:
        return []
    terminal_chalcogens = [
        neighbor
        for neighbor in mol.get_neighbors(ligand_root)
        if neighbor in ligand_atoms
        and mol.atoms[neighbor].symbol in {"O", "S"}
        and (bond := mol.get_bond(ligand_root, neighbor)) is not None
        and bond.order == 2
    ]
    if len(terminal_chalcogens) != 1:
        return []
    branch_roots = [
        neighbor
        for neighbor in mol.get_neighbors(ligand_root)
        if neighbor in ligand_atoms and neighbor not in {heteroatom_center, *terminal_chalcogens}
    ]
    if not branch_roots:
        return []
    branch_root = branch_roots[0]
    excluded_atoms = (set(mol.atoms) - ligand_atoms) | {heteroatom_center, ligand_root, *terminal_chalcogens}
    branch_atoms = _subgraph_component(mol, branch_root, excluded_atoms)
    if not branch_atoms:
        return []
    branch_tree = _recursive_ligand_tree(mol, branch_root, excluded_atoms, upstream_atom=ligand_root)
    if isinstance(branch_tree, dict):
        side_node = dict(branch_tree)
    else:
        side_node = {
            "kind": "fragment",
            "name": "carbonyl side",
            "atoms": sorted(branch_atoms),
            "bonds": sorted(_bond_ids_within(mol, branch_atoms)),
            "substituents": _terminal_ligand_substituent_nodes(mol, branch_atoms),
        }
    return [
        side_node,
        {
            "kind": "functional_core",
            "name": "carbonyl" if mol.atoms[terminal_chalcogens[0]].symbol == "O" else "carbonothioyl",
            "atoms": sorted({ligand_root, terminal_chalcogens[0]}),
            "bonds": sorted(_bond_ids_within(mol, {ligand_root, terminal_chalcogens[0]})),
            "substituents": [],
        },
    ]


def _terminal_ligand_substituent_nodes(mol: Molecule, ligand_atoms: set[int], ligand_name: str = "") -> list[dict]:
    nodes = []
    names = {"N": "amino", "O": "hydroxy", "F": "fluoro", "Cl": "chloro", "Br": "bromo", "I": "iodo"}
    lower_name = ligand_name.lower()
    for atom_idx in sorted(ligand_atoms):
        name = names.get(mol.atoms[atom_idx].symbol)
        if not name:
            continue
        local_bonds = {
            bond.idx
            for neighbor in mol.get_neighbors(atom_idx)
            if neighbor in ligand_atoms and (bond := mol.get_bond(atom_idx, neighbor)) is not None
        }
        if len(local_bonds) != 1:
            continue
        local_bond = next(
            bond
            for neighbor in mol.get_neighbors(atom_idx)
            if neighbor in ligand_atoms and (bond := mol.get_bond(atom_idx, neighbor)) is not None
        )
        if local_bond.order != 1:
            continue
        nodes.append(
            {
                "kind": "substituent",
                "name": name,
                "atoms": [atom_idx],
                "bonds": sorted(local_bonds),
                "locants": _visible_ligand_substituent_locants(lower_name, name),
                "substituents": [],
            }
        )
    return nodes


def _visible_ligand_substituent_locants(lower_name: str, child_name: str) -> list[str]:
    pattern = re.compile(rf"(?<![0-9])([0-9]+(?:,[0-9]+)*)-{re.escape(child_name.lower())}")
    match = pattern.search(lower_name)
    if match is None:
        return []
    return match.group(1).split(",")


def _acyl_oxy_shortcut_children(name: str, component: set[int], mol: Molecule) -> list[dict]:
    """Return the acyl child of an ``<acyl name>oxy`` shortcut substituent."""

    if not name.lower().rstrip(")").endswith("oxy"):
        return []
    oxygen = next(
        (
            atom_idx
            for atom_idx in component
            if mol.atoms[atom_idx].symbol == "O"
            and any(neighbor not in component for neighbor in mol.get_neighbors(atom_idx))
        ),
        None,
    )
    if oxygen is None:
        return []
    carbonyl = next(
        (
            neighbor
            for neighbor in mol.get_neighbors(oxygen)
            if neighbor in component
            and mol.atoms[neighbor].is_carbon
            and any(
                other in component
                and mol.atoms[other].symbol in {"O", "S"}
                and (bond := mol.get_bond(neighbor, other)) is not None
                and bond.order == 2
                for other in mol.get_neighbors(neighbor)
            )
        ),
        None,
    )
    if carbonyl is None:
        return []
    acyl_tree = _recursive_ligand_tree(mol, carbonyl, (set(mol.atoms) - component) | {oxygen}, upstream_atom=oxygen)
    return [acyl_tree] if isinstance(acyl_tree, dict) else []


def _oxygen_carbonyl_shortcut_children(name: str, component: set[int], mol: Molecule) -> list[dict]:
    """Return nested tree nodes for O-C(=O)-R shortcut substituents."""

    if "carbonyloxy" not in name.lower() and "carbonothioyloxy" not in name.lower():
        return _acyl_oxy_shortcut_children(name, component, mol)
    oxygen = next(
        (
            atom_idx
            for atom_idx in component
            if mol.atoms[atom_idx].symbol == "O"
            and any(neighbor not in component for neighbor in mol.get_neighbors(atom_idx))
        ),
        None,
    )
    if oxygen is None:
        return []
    carbonyl = next(
        (neighbor for neighbor in mol.get_neighbors(oxygen) if neighbor in component and mol.atoms[neighbor].is_carbon),
        None,
    )
    if carbonyl is None:
        return []
    terminal = [
        neighbor
        for neighbor in mol.get_neighbors(carbonyl)
        if neighbor in component
        and neighbor != oxygen
        and mol.atoms[neighbor].symbol in {"O", "S"}
        and (bond := mol.get_bond(carbonyl, neighbor)) is not None
        and bond.order == 2
    ]
    ligand_roots = [
        neighbor
        for neighbor in mol.get_neighbors(carbonyl)
        if neighbor in component and neighbor not in {oxygen, *terminal}
    ]
    if not ligand_roots:
        return []
    ligand_root = ligand_roots[0]
    ligand_atoms = _subgraph_component(mol, ligand_root, set(mol.atoms) - component | {oxygen, carbonyl, *terminal})
    bridge_atoms = {ligand_root}
    branch_root = None
    for neighbor in mol.get_neighbors(ligand_root):
        if neighbor not in ligand_atoms:
            continue
        bond = mol.get_bond(ligand_root, neighbor)
        if bond is not None and bond.order == 2:
            bridge_atoms.add(neighbor)
            branch_candidates = [n for n in mol.get_neighbors(neighbor) if n in ligand_atoms and n != ligand_root]
            branch_root = branch_candidates[0] if branch_candidates else None
            break
    if branch_root is None:
        return []
    branch_atoms = _subgraph_component(
        mol, branch_root, set(mol.atoms) - component | bridge_atoms | {oxygen, carbonyl, *terminal}
    )
    hydroxy_children = [
        {
            "kind": "substituent",
            "name": "hydroxy",
            "atoms": [atom_idx],
            "bonds": sorted(_bond_ids_within(mol, {atom_idx, *mol.get_neighbors(atom_idx)} & branch_atoms)),
            "substituents": [],
        }
        for atom_idx in sorted(branch_atoms)
        if mol.atoms[atom_idx].symbol == "O"
    ]
    return [
        {
            "kind": "fragment",
            "name": "ethenyl",
            "atoms": sorted(bridge_atoms),
            "bonds": sorted(_bond_ids_within(mol, bridge_atoms)),
            "substituents": [
                {
                    "kind": "fragment",
                    "name": "dihydroxyphenyl",
                    "atoms": sorted(branch_atoms),
                    "bonds": sorted(_bond_ids_within(mol, branch_atoms)),
                    "substituents": hydroxy_children,
                }
            ],
        }
    ]


def name_component(
    mol: Molecule,
    component_atoms: set[int],
    is_substituent: bool = False,
    return_trace: bool = False,
    return_tree: bool = False,
    decision_trace: DecisionTrace | None = None,
    token_debug: bool = False,
    omit_redundant_locants: bool = True,
):
    """Name one connected component or recursive component of a molecule."""

    configured_name_subgraph = _subgraph_namer_with_locant_policy(omit_redundant_locants)

    return _name_component_impl(
        mol,
        component_atoms,
        is_substituent=is_substituent,
        return_trace=return_trace,
        return_tree=return_tree,
        decision_trace=decision_trace,
        name_subgraph=configured_name_subgraph,
        name_spiro_subgraph=_spiro_subgraph_assembly,
        assemble_parent_name=_assemble_parent_name,
        token_debug=token_debug,
        omit_redundant_locants=omit_redundant_locants,
    )


def name_smiles_with_trace(
    smiles: str, *, fusion_mode: FusionMode | str = FusionMode.AUDITED_PIN
) -> tuple[str, list[dict]]:
    """Return a generated name and AssemblyParts-derived trace annotations, exposing the atom and bond IDs
    selected during parent, prefix, unsaturation and suffix assembly."""

    return DEFAULT_NAMING_ENGINE.name_smiles_with_trace(smiles, fusion_mode=fusion_mode)


def analyze_smiles(
    smiles: str,
    *,
    token_debug: bool = False,
    fusion_mode: FusionMode | str = FusionMode.AUDITED_PIN,
) -> NameAnalysis:
    """Return a generated name with structure annotations and decision traces: parsing, component
    splitting, group perception, priority, parent selection, numbering and assembly."""

    return DEFAULT_NAMING_ENGINE.analyze_smiles(smiles, token_debug=token_debug, fusion_mode=fusion_mode)


def name_smiles(smiles: str, *, fusion_mode: FusionMode | str = FusionMode.AUDITED_PIN) -> str:
    """Return an IUPAC-style name for a SMILES string.  P-13 for name construction, P-44/P-45 for parent
    selection and numbering, P-72 for ordering disconnected ionic components."""

    return DEFAULT_NAMING_ENGINE.name_smiles(smiles, fusion_mode=fusion_mode)


def name_rdkit_mol(rdkit_mol, *, fusion_mode: FusionMode | str = FusionMode.AUDITED_PIN) -> str:
    """Return an IUPAC-style name for an existing ``rdkit.Chem.rdchem.Mol``, for callers that already hold
    one.  Equivalent to :func:`name_smiles` without the SMILES round-trip; the input is not modified."""

    return DEFAULT_NAMING_ENGINE.name_rdkit_mol(rdkit_mol, fusion_mode=fusion_mode)


def name_rdkit_mol_with_trace(
    rdkit_mol, *, fusion_mode: FusionMode | str = FusionMode.AUDITED_PIN
) -> tuple[str, list[dict]]:
    """RDKit-molecule counterpart of :func:`name_smiles_with_trace`."""

    return DEFAULT_NAMING_ENGINE.name_rdkit_mol_with_trace(rdkit_mol, fusion_mode=fusion_mode)


def analyze_rdkit_mol(
    rdkit_mol,
    *,
    token_debug: bool = False,
    fusion_mode: FusionMode | str = FusionMode.AUDITED_PIN,
) -> NameAnalysis:
    """RDKit-molecule counterpart of :func:`analyze_smiles`."""

    return DEFAULT_NAMING_ENGINE.analyze_rdkit_mol(rdkit_mol, token_debug=token_debug, fusion_mode=fusion_mode)
