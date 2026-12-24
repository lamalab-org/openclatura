"""Spiro-specific assembly formatting."""

import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace

from .assembly_parts import AssemblyParts, NameAtomBinding, NameTokenBinding, SubstituentItem, UnsaturationItem
from .assembly_utils import needs_hyphen
from .formatting import strip_outer_parentheses
from .locants import parse_locant
from .name_operations import HydroOperation
from .nomenclature import RULES
from .rules import elements, elision, multipliers, stems
from .spiro_assembly import SpiroAssembly, spiro_children
from .token_grammar import lexical_token_spans

SPIRO_SUBSTITUENT_RE = re.compile(r"^\[SPIRO\]-(\d+)-(.*)$")
AMBIGUOUS_CONNECTION_SUBSTITUENT_STEMS = RULES.assembly.ambiguous_connection_substituent_stems


_SIDE_STEREO_RE = re.compile(r"^\((?P<body>\d+[A-Za-z']*(?:[RS]|[EZ])(?:,\d+[A-Za-z']*(?:[RS]|[EZ]))*)\)-?")
_SIDE_STEREO_TERM_RE = re.compile(r"^(?P<locant>\d+[a-z']*)(?P<descriptor>[RSEZ])$")


def _refresh_component_bindings(parts: AssemblyParts, stages: set[str]) -> None:
    if not parts.name_atom_bindings:
        return
    from .name_bindings import refresh_name_atom_bindings

    # Spiro substituents have already left parts.substituents. Their original
    # bindings still own the side skeleton and must survive a local refresh.
    preserved = [binding for binding in parts.name_atom_bindings if binding.stage not in stages]
    refreshed = refresh_name_atom_bindings(parts)
    parts.name_atom_bindings = preserved + [binding for binding in refreshed if binding.stage in stages]


def _scope_spiro_oxo_hydrogens(parts: AssemblyParts, junction_locants: set[str]) -> None:
    """Cite unpaired carbonyl-induced saturation as suffix-level added H."""
    parent = parts.parent_hydride
    group = parts.principal_group
    if (
        parent is None
        or not parent.is_systematic_fusion
        or not parent.audit_ok
        or group is None
        or group.key != "ketone"
    ):
        return
    plan = parent.fusion_plan
    delta = plan.derivative_state.bond_delta
    if delta is None or not delta.compatible:
        return
    operations = [item for item in parts.hydro_operations if item.operation_kind == "additive_hydrogen"]
    if sum(len(item.locants) for item in operations) % 2 != 1:
        return
    mapping = parts.parent_atom_ids_by_locant
    if any(
        len(item.locants) != len(item.atom_ids)
        or any(mapping.get(locant) != atom for locant, atom in zip(item.locants, item.atom_ids))
        for item in operations
    ):
        return
    oxo_atoms = {item.parent_atom_id for item in plan.derivative_state.oxo_operations}
    suffix_atoms = {mapping.get(str(locant)) for locant in group.locants} & oxo_atoms
    assigned = {frozenset(edge): order for edge, order in delta.assignment.orders}
    eligible = set()
    for item in operations:
        for locant, atom in zip(item.locants, item.atom_ids):
            if (
                locant in junction_locants
                or parts.parent_atom_symbols_by_locant.get(locant) != "C"
                or parts.parent_atom_charges_by_locant.get(locant, 0)
            ):
                continue
            incident = [(edge, order) for edge, order in parts.parent_bond_orders_by_locants.items() if locant in edge]
            if len(incident) != 2 or any(order != 1 for _, order in incident):
                continue
            for edge, _ in incident:
                atoms = {mapping[site] for site in edge}
                if atoms & suffix_atoms and assigned.get(frozenset(atoms)) == 2:
                    eligible.add(atom)
    if len(eligible) % 2 != 1:
        return
    # A suffix oxo consumes one end of the parent pi bond. Its saturated
    # neighbour is added H, not half of an additive hydrogenation pair.
    projected = []
    for item in parts.hydro_operations:
        if item.operation_kind != "additive_hydrogen":
            projected.append(item)
            continue
        for added in (False, True):
            sites = [(locant, atom) for locant, atom in zip(item.locants, item.atom_ids) if (atom in eligible) == added]
            if sites:
                projected.append(
                    replace(
                        item,
                        key="added_hydrogen" if added else item.key,
                        operation_kind="indicated_hydrogen" if added else item.operation_kind,
                        locants=tuple(locant for locant, _ in sites),
                        atom_ids=tuple(atom for _, atom in sites),
                        reason="The suffix oxo replaces the adjacent parent pi bond; cite its neighbour as added H."
                        if added
                        else item.reason,
                    )
                )
    parts.hydro_operations = projected
    for item in projected:
        if item.key == "added_hydrogen":
            for locant in item.locants:
                if locant not in parts.indicated_hydrogens:
                    parts.indicated_hydrogens.append(locant)
    _refresh_component_bindings(parts, {"hydro"})


def _project_locanted_hw_component(parts: AssemblyParts) -> None:
    """Give explicit HW heteroatom locants replacement scope in a spiro parent."""
    from .hantzsch_widman import hw_name

    if (
        not parts.retained_name
        or not parts.is_ring
        or parts.is_bicycle
        or parts.is_polycycle
        or parts.is_spiro
        or parts.a_prefixes
        or parts.parent_charges
        or any(parts.parent_atom_charges_by_locant.values())
    ):
        return
    size = parts.parent_length
    locants = [str(index) for index in range(1, size + 1)]
    mapping = parts.parent_atom_ids_by_locant
    symbols = parts.parent_atom_symbols_by_locant
    if (
        set(mapping) != set(locants)
        or set(symbols) != set(locants)
        or len(set(mapping.values())) != size
        or set(mapping.values()) != parts.parent_atom_ids
    ):
        return
    hetero = [(int(locant), symbols[locant]) for locant in locants if symbols[locant] != "C"]
    if len(hetero) < 2:
        return
    if parts.retained_name not in (hw_name(size, False, hetero), hw_name(size, True, hetero)):
        return
    edges = {frozenset((left, right)) for left, right in zip(locants, locants[1:] + locants[:1])}
    orders = parts.parent_bond_orders_by_locants
    if (
        {frozenset(edge) for edge in orders} != edges
        or any(order not in (1, 2) for order in orders.values())
        or 2 not in orders.values()
    ):
        return
    # The observed cycle replaces the mancude hydride and its hydro delta;
    # suffixes and substituents keep their already selected component locants.
    parts.retained_name = None
    parts.retained_parent_metadata = None
    parts.parent_hydride = None
    parts.parent_bond_delta = None
    parts.hydro_operations = []
    parts.indicated_hydrogens = []
    parts.unsaturations = []
    for edge, order in orders.items():
        if order == 2:
            numbers = sorted(map(int, edge))
            locant = str(numbers[0]) if numbers != [1, size] else str(size)
            parts.unsaturations.append(
                UnsaturationItem(
                    "double",
                    [locant],
                    atom_ids={mapping[item] for item in edge},
                    bond_ids={parts.parent_bond_ids_by_locants[edge]}
                    if edge in parts.parent_bond_ids_by_locants
                    else set(),
                )
            )
    parts.a_prefixes = [
        SubstituentItem(elements.get(symbol).hw_stem, [str(locant)], atom_ids={mapping[str(locant)]})
        for locant, symbol in hetero
    ]
    parts.elided_unsaturation_locants.clear()
    _refresh_component_bindings(parts, {"parent", "replacement", "unsaturation", "hydro"})


def _deduplicate_shared_replacements(parts: AssemblyParts, side: SpiroAssembly) -> SpiroAssembly:
    other = side.side_parts
    if other is None:
        return side
    atom = parts.parent_atom_ids_by_locant.get(side.parent_locant)
    if atom is None or other.parent_atom_ids_by_locant.get(side.side_locant) != atom:
        return side
    if parts.parent_atom_ids & other.parent_atom_ids != {atom}:
        return side
    for component in (parts, other):
        mapping = component.parent_atom_ids_by_locant
        if set(mapping.values()) != component.parent_atom_ids or len(mapping) != len(component.parent_atom_ids):
            return side
        if any(not set(edge) <= mapping.keys() for edge in component.parent_bond_orders_by_locants):
            return side
    owned = [item for item in parts.a_prefixes if atom in item.atom_ids]
    repeated = [item for item in other.a_prefixes if atom in item.atom_ids]
    if not owned or not repeated:
        return side
    other = deepcopy(other)
    symbol = parts.parent_atom_symbols_by_locant.get(side.parent_locant)
    charge = parts.parent_atom_charges_by_locant.get(side.parent_locant, 0)
    if symbol is None or other.parent_atom_symbols_by_locant.get(side.side_locant) != symbol:
        return side
    element = elements.get(symbol)
    bonding = sum(
        order
        for component in (parts, other)
        for edge, order in component.parent_bond_orders_by_locants.items()
        if atom in {component.parent_atom_ids_by_locant[locant] for locant in edge}
    )
    hydride = RULES.components.mononuclear_parent_hydrides.get(symbol)
    if (
        charge == -1
        and other.parent_atom_charges_by_locant.get(side.side_locant) == charge
        and hydride
        and bonding == element.standard_valence + 1
        and (charge, bonding) in element.mancude_charged_bonding_limits
    ):
        # Hydride addition gives -uide; its replacement prefix ends in -uida.
        replacements = []
        for item in other.a_prefixes:
            shared_locants = [
                locant for locant in item.locants if other.parent_atom_ids_by_locant.get(str(locant)) == atom
            ]
            remaining = [locant for locant in item.locants if locant not in shared_locants]
            if remaining:
                replacements.append(
                    replace(
                        item,
                        locants=remaining,
                        atom_ids=item.atom_ids - {atom},
                        charge_atom_ids=item.charge_atom_ids - {atom},
                        emitted_tokens=(),
                    )
                )
            if shared_locants:
                replacements.append(
                    replace(
                        item,
                        name=hydride[:-1] + "uida",
                        locants=shared_locants,
                        atom_ids={atom},
                        charge_atom_ids={atom},
                        emitted_tokens=(),
                    )
                )
        other.a_prefixes = replacements
    kept = []
    for item in parts.a_prefixes:
        locants = [
            locant
            for locant in item.locants
            if parts.parent_atom_ids_by_locant.get(str(locant).partition("lambda^")[0]) != atom
        ]
        if locants:
            kept.append(
                replace(
                    item,
                    locants=locants,
                    atom_ids=item.atom_ids - {atom},
                    charge_atom_ids=item.charge_atom_ids - {atom},
                    emitted_tokens=(),
                )
            )
    parts.a_prefixes = kept
    _refresh_component_bindings(parts, {"replacement"})
    return replace(side, side_parts=other)


def _prime_side_locant(locant: str) -> str:
    # Replacement locants may carry a lambda annotation; the component prime
    # belongs to the locant, not to the following bonding number.
    base, annotation, bonding_number = str(locant).partition("lambda^")
    if base and not base.endswith("'"):
        base += "'"
    return base + annotation + bonding_number


def _side_replacement_prefixes(parts: AssemblyParts) -> tuple[str, ...]:
    from .assembly_prefixes import format_replacement_prefixes

    replacements = format_replacement_prefixes(
        AssemblyParts(
            parent_length=parts.parent_length,
            a_prefixes=[
                replace(item, locants=[_prime_side_locant(locant) for locant in item.locants])
                for item in parts.a_prefixes
            ],
        )
    )
    parent = parts.parent_hydride
    if parent is not None and parent.is_systematic_fusion and parent.fusion_plan.lambda_descriptors:
        descriptors = parent.fusion_plan.lambda_descriptors
        replacements = (
            ",".join(f"{_prime_side_locant(item.locant)}lambda^{item.bonding_number}" for item in descriptors)
            + "-"
            + replacements
        )
    return (replacements,) if replacements else ()


def _side_replacement_bindings(parts: AssemblyParts, prime: str = "'") -> tuple[NameAtomBinding, ...]:
    """Bind a side component's replacement prefixes to the atoms they name.

    The prefix reaches the name as a bare string, so the locant in "5-aza..."
    has no binding to resolve against and the token resolver falls back to a
    punctuation rule: a locant followed by a prime addresses the other
    component. That rule reports the whole molecule as soon as the components
    are cited in the other order and the prime moves, and it was only ever
    standing in for the provenance recorded here.
    """

    bindings = []
    for item in parts.a_prefixes:
        if not item.atom_ids:
            continue
        locants = tuple(str(locant).rstrip("'") + prime for locant in item.locants)
        bindings.append(
            NameAtomBinding(
                stage="replacement",
                role="replacement_prefix",
                term=item.name,
                atom_ids=set(item.atom_ids),
                bond_ids=set(item.bond_ids),
                locants=locants,
            )
        )
    return tuple(bindings)


def _side_lambda_bindings(parts: AssemblyParts, prime: str = "'") -> tuple[NameAtomBinding, ...]:
    parent = parts.parent_hydride
    if parent is None or not parent.is_systematic_fusion:
        return ()
    bindings = []
    for descriptor in parent.fusion_plan.lambda_descriptors:
        locant = str(descriptor.locant) + prime
        annotation = f"lambda^{descriptor.bonding_number}"
        token = NameTokenBinding(
            text=locant + annotation,
            token_kind="replacement",
            source="spiro_renderer",
            grammar_role="fusion_lambda_descriptor",
            binding_key=f"spiro:lambda:{descriptor.atom_id}",
            atom_ids={descriptor.atom_id},
            locants=(locant,),
            match_priority=100,
        )
        bindings.append(
            NameAtomBinding(
                stage="replacement",
                role="fusion_lambda_descriptor",
                term=locant + annotation,
                atom_ids={descriptor.atom_id},
                locants=(locant,),
                emitted_tokens=tuple(
                    replace(
                        token,
                        text=span.text,
                        token_kind="locant" if span.start < len(locant) else "replacement",
                        left_context=token.text[: span.start],
                        right_context=token.text[span.end :],
                    )
                    for span in lexical_token_spans(token.text)
                ),
            )
        )
    return tuple(bindings)


def spiro_assembly_from_parts(
    parts: AssemblyParts, junction_locant: str, *, render_parent: Callable[[AssemblyParts], str] | None = None
) -> SpiroAssembly | None:
    """Project a component-owned snapshot without parsing its prefix names.

    The returned side owns ``parts``; callers must not mutate it afterwards.
    A separate working copy isolates the shared renderer's mutations.
    """

    from .assembler import assemble_name_raw
    from .assembly_parent import format_principal_suffix, parent_stem_and_terminal

    parts = deepcopy(parts)
    _scope_spiro_oxo_hydrogens(parts, {junction_locant})
    _project_locanted_hw_component(parts)

    # Only the established ol/one suffix merger supports cross-component
    # hoisting. Added hydrogen without a principal suffix remains local and
    # is handled normally by the shared assembler.
    group = parts.principal_group
    if render_parent is None and (parts.parent_charges or any(parts.parent_atom_charges_by_locant.values())):
        # Raw assembly alone cannot apply graph-dependent ionic rewrites.
        return None
    nested = [item.spiro for item in parts.substituents if item.spiro is not None]
    continuation = None
    if nested:
        if not _valid_spiro_tree(parts, nested, incoming=junction_locant):
            return None
        continuation = nested[0] if len(nested) == 1 else None
    if group is not None and (
        group.key not in {"ketone", "alcohol"}
        or parts.principal_suffix_modifiers
        or any(operation.key == "added_hydrogen" for operation in parts.hydro_operations)
    ):
        return None
    local = deepcopy(parts)
    parent = local.parent_hydride
    if parent is not None and parent.is_systematic_fusion:
        plan = parent.fusion_plan
        omitted_roles = set()
        if plan.lambda_descriptors:
            omitted_roles.add("fusion_lambda_descriptor")
        if (
            local.principal_group is None
            and plan.indicated_hydrogens
            and any(item.operation_kind == "indicated_hydrogen" for item in local.hydro_operations)
        ):
            omitted_roles.update({"fusion_indicated_hydrogen", "fusion_indicated_hydrogen_separator"})
            locants = tuple(str(locant) for locant in plan.indicated_hydrogens)
            local.hydro_operations.append(
                HydroOperation(
                    key="indicated_hydrogen",
                    locants=locants,
                    atom_ids=tuple(local.parent_atom_ids_by_locant[locant] for locant in locants),
                    reason="Combine the audited component H with derivative H in one local citation.",
                )
            )
        # Lambda locants address the completed spiro system, unlike local
        # hydro locants. Hoist their typed tokens, preserving the audited plan.
        if omitted_roles:
            if not parent.audit_ok or parent.base_name != "".join(token.text for token in plan.rendered_parts):
                return None
            local.parent_hydride = replace(
                parent,
                parent_name="".join(
                    token.text for token in plan.rendered_parts if token.grammar_role not in omitted_roles
                ),
            )
    local.substituents = []
    local.a_prefixes = []
    local.stereo_features = []
    local.name_atom_bindings = []
    local.is_spiro_component = True
    local.omit_redundant_locants = False
    # Discard isolated-parent elision decisions, not the typed operations.
    local.elided_unsaturation_locants.clear()
    _, parent_terminal = parent_stem_and_terminal(local)
    name = render_parent(local) if render_parent is not None else assemble_name_raw(local)
    suffixes = ()
    if local.principal_group is not None and not local.retained_absorbs_principal_group:
        terminal, suffix = format_principal_suffix(local, parent_terminal, [])
        if not suffix or not name.endswith(suffix):
            raise ValueError("spiro side suffix must match shared parent assembly")
        name = name[: -len(suffix)] + (parent_terminal if not terminal else "")
        group = local.principal_group
        word = "one" if group.key == "ketone" else "ol"
        suffixes = tuple((str(locant), word) for locant in group.locants)
    substituents = tuple(
        replace(item, locants=[_prime_side_locant(locant) for locant in item.locants])
        for item in parts.substituents
        if item.spiro is None
    )
    return SpiroAssembly(
        parent_locant="",
        side_locant=junction_locant,
        side_parent_name=name,
        side_prefixes=tuple(f"{','.join(item.locants)}-{item.name}" for item in substituents)
        + _side_replacement_prefixes(parts),
        side_suffixes=suffixes,
        side_stereo=tuple(
            (_prime_side_locant(locant), descriptor)
            for locant, descriptor in parts.stereo_features
            if str(locant) != junction_locant
        ),
        side_substituents=substituents,
        side_parts=parts,
        continuation=continuation,
        branches=tuple(nested) if len(nested) > 1 else (),
    )


def split_spiro_substituents(parts: AssemblyParts) -> list[SpiroAssembly]:
    spiro_subs = []
    normal_subs = []
    for sub in parts.substituents:
        if sub.spiro is not None:
            spiro_subs.append(_normalize_spiro_assembly(sub.spiro))
            continue
        match = SPIRO_SUBSTITUENT_RE.match(sub.name)
        if match:
            side_prefixes, side_parent_name, side_suffixes, side_stereo = extract_spiro_side_prefixes(match.group(2))
            spiro_subs.append(
                _normalize_spiro_assembly(
                    SpiroAssembly(
                        parent_locant=str(sub.locants[0]),
                        side_locant=match.group(1),
                        side_parent_name=side_parent_name,
                        side_prefixes=tuple(side_prefixes),
                        side_suffixes=tuple(side_suffixes),
                        side_stereo=side_stereo,
                    )
                )
            )
        else:
            normal_subs.append(sub)
    branched = len(spiro_subs) > 2 or any(side.branches for side in _spiro_sides_in_order(spiro_subs))
    extended = any(side.continuation for side in spiro_subs)
    if (branched or extended) and not _valid_spiro_tree(parts, spiro_subs):
        raise ValueError("spiro assembly requires a graph-numbered, nonoverlapping component tree")
    parts.substituents = normal_subs
    if spiro_subs:
        _retire_parent_junction_indicated_hydrogen(parts, {side.parent_locant for side in spiro_subs})
        spiro_subs = [_retire_side_junction_indicated_hydrogen(parts, side) for side in spiro_subs]
        _scope_spiro_oxo_hydrogens(parts, {side.parent_locant for side in spiro_subs})
        _project_locanted_hw_component(parts)
        spiro_subs = [_deduplicate_shared_replacements(parts, side) for side in spiro_subs]
    if branched:
        from .branched_spiro import scope_branched_spiro

        spiro_subs = scope_branched_spiro(parts, spiro_subs)
    elif extended:
        spiro_subs = _scope_spiro_path(parts, spiro_subs)
    elif len(spiro_subs) == 2:
        # P-24.6 starts an unbranched polyspiro name at the alphabetically
        # earlier terminal component.  Terminal and central spiro locants only
        # break a tie between identical component names (P-24.4.2).
        spiro_subs.sort(
            key=lambda side: (
                spiro_component_sort_key(side.side_parent_name),
                parse_locant(side.side_locant),
                parse_locant(side.parent_locant),
            )
        )
        _prime_central_spiro_parts(parts)
        spiro_subs = [_rescope_spiro_side(spiro_subs[0], ""), _rescope_spiro_side(spiro_subs[1], "''")]
    elif len(spiro_subs) == 1 and _spiro_side_is_cited_first(parts, spiro_subs[0]):
        # P-24.5.1 cites the two components alphanumerically, and the order
        # decides which one is primed. Settled here, before the side's
        # operations are hoisted into the parent's record already primed and
        # before any tail is rendered.
        _prime_central_spiro_parts(parts, keep_name_internals=True)
        spiro_subs = [replace(_rescope_spiro_side(spiro_subs[0], ""), cited_first=True)]
    spiro_subs = [_hoist_side_substituent_prefixes(parts, spiro) for spiro in spiro_subs]
    # The side component's descriptors belong in the whole name's leading
    # stereo group; only the assembler can put them there.
    for spiro in _spiro_sides_in_order(spiro_subs):
        # The spiro atom itself is cited once, at its parent locant; the side
        # component's own descriptor for it would name the same centre twice.
        junction = f"{spiro.side_locant}{spiro.side_prime}"
        for feature in spiro.side_stereo:
            if feature[0] != junction and feature not in parts.stereo_features:
                parts.stereo_features.append(feature)
    return spiro_subs


_SPIRO_ORDER_LOCANTS = re.compile(r"^(?:\d+[a-z]?'*,)*\d+[a-z]?'*-")
_SPIRO_ORDER_HYDRO = re.compile(r"^(?:di|tri|tetra|penta|hexa|hepta|octa|nona|deca)?hydro-?")
_SPIRO_ORDER_INDICATED_H = re.compile(r"^(?:\d+[a-z]?'*H,)*\d+[a-z]?'*H-")


def spiro_component_sort_key(name: str) -> tuple[str, tuple[int, ...]]:
    """Alphanumerical key for one cited spiro component (P-24.5.1).

    The components are ordered before the spiro parent exists, so the key is the
    component parent hydride's own name. Indicated hydrogen and hydro prefixes
    describe the *completed* system and are cited outside the brackets once it
    is built -- P-24.5.1's own ``1'H-spiro[imidazolidine-4,2'-quinoxaline]`` and
    P-31.2.3.3.3's ``4'a,5',6',7',8',8'a-hexahydro-1'H-spiro[imidazolidine-4,2'-
    quinoxaline]`` -- so neither can decide which component is cited first.
    ``1H-pyrrolo[3,2-b]pyridine`` therefore sorts under "p", not under "1".

    P-14.5 compares nonitalic Roman letters first and admits numerical
    descriptors only when those fail to separate the candidates, so the key is
    a pair: the letters, then the numbers as a tie-break. The further P-24.5.3
    discriminators (italic fusion letters, heteroatom locants, von Baeyer
    descriptors) are not modelled; they only matter once the Roman letters and
    numbers both tie.
    """

    stripped = name.strip()
    while stripped[:1] in {"(", "["} and stripped[-1:] in {")", "]"}:
        stripped = stripped[1:-1].strip()
    locants: list[int] = []
    while True:
        leading = _SPIRO_ORDER_LOCANTS.match(stripped)
        if leading:
            locants.extend(int(digits) for digits in re.findall(r"\d+", leading.group(0)))
            stripped = stripped[leading.end() :]
            continue
        for pattern in (_SPIRO_ORDER_HYDRO, _SPIRO_ORDER_INDICATED_H):
            match = pattern.match(stripped)
            if match:
                stripped = stripped[match.end() :]
                break
        else:
            break
    normalized = stripped.lower()
    letters = "".join(char for char in normalized if char.isalpha())
    locants.extend(int(digits) for digits in re.findall(r"\d+", normalized))
    return letters, tuple(locants)


def _spiro_side_is_cited_first(parts: AssemblyParts, side: SpiroAssembly) -> bool:
    """Whether P-24.5.1 cites the side component before the parent.

    Decided from the parent's own component name, which ``parent_stem_and_terminal``
    renders before any operation is projected.
    """

    from .assembly_parent import parent_stem_and_terminal

    if side.continuation is not None:
        return False
    # A component of a larger assembly keeps parent-first: the enclosing spiro
    # numbers against the name produced for it.
    if parts.is_spiro_component or parts.is_spiro_side_projection:
        return False
    # A replacement or lambda prefix is projected into the name through its own
    # binding roles, built from the unprimed record before this point. Reordering
    # such an assembly renders a correct name but strands those bindings, and the
    # final metadata audit then reports the component's atoms as unnamed.
    # A replacement or lambda prefix is projected into the name through its own
    # binding roles, built from the unprimed record before this point. Reordering
    # such an assembly renders a correct name but strands those bindings, and the
    # final metadata audit then reports the component's atoms as unnamed.
    if parts.a_prefixes or any("lambda^" in prefix for prefix in side.side_prefixes):
        return False
    try:
        stem, terminal = parent_stem_and_terminal(parts)
    except Exception:  # pragma: no cover - the parent is rendered again later anyway
        return False
    parent_name = stem + (terminal if terminal and terminal != "e" else "e")
    if parent_name.startswith(("spiro[", "dispiro[")):
        return False
    return spiro_component_sort_key(side.side_parent_name) < spiro_component_sort_key(parent_name)


def _spiro_sides_in_order(sides: list[SpiroAssembly]) -> list[SpiroAssembly]:
    result = []
    pending = list(reversed(sides))
    while pending:
        side = pending.pop()
        result.append(side)
        pending.extend(reversed(spiro_children(side)))
    return result


def _valid_spiro_tree(parts: AssemblyParts, sides: list[SpiroAssembly], *, incoming: str | None = None) -> bool:
    """Prove single-atom joins, unique junctions and disjoint nonneighbors."""
    if set(parts.parent_atom_ids_by_locant.values()) != parts.parent_atom_ids or len(
        parts.parent_atom_ids_by_locant
    ) != len(parts.parent_atom_ids):
        return False
    seen = set(parts.parent_atom_ids)
    pending = [(parts, sides, incoming)]
    while pending:
        previous, children, entry = pending.pop()
        joins = [child.parent_locant for child in children]
        if len(set(joins)) != len(joins) or entry in joins:
            return False
        for side in children:
            child = side.side_parts
            shared = previous.parent_atom_ids_by_locant.get(side.parent_locant)
            if (
                child is None
                or shared is None
                or child.parent_atom_ids_by_locant.get(side.side_locant) != shared
                or child.parent_atom_ids & seen != {shared}
                or set(child.parent_atom_ids_by_locant.values()) != child.parent_atom_ids
                or len(child.parent_atom_ids_by_locant) != len(child.parent_atom_ids)
            ):
                return False
            seen.update(child.parent_atom_ids)
            pending.append((child, spiro_children(side), side.side_locant))
    return True


def _scope_spiro_path(parts: AssemblyParts, sides: list[SpiroAssembly]) -> list[SpiroAssembly]:
    """Order a linear component graph from its terminal names (P-24.6)."""
    from .assembly_parent import parent_stem_and_terminal

    arms = [_spiro_sides_in_order([side]) for side in sides]
    left = list(reversed(arms[0]))
    right = arms[1] if len(arms) == 2 else []
    ordered = left + [None] + right
    stem, terminal = parent_stem_and_terminal(parts)
    root_name = stem + (terminal or "e")

    edges = {}
    for arm in arms:
        previous = None
        for item in arm:
            edges[frozenset((id(previous), id(item)))] = (previous, item)
            previous = item

    def order_key(items):
        names = tuple(spiro_component_sort_key(item.side_parent_name if item else root_name) for item in items)
        locants = []
        for a, b in zip(items, items[1:]):
            _, child = edges[frozenset((id(a), id(b)))]
            # Compare junction locants in citation order only after all names.
            if child is a:
                locants.extend((parse_locant(child.side_locant), parse_locant(child.parent_locant)))
            else:
                locants.extend((parse_locant(child.parent_locant), parse_locant(child.side_locant)))
        return names, tuple(sorted(locants)), tuple(locants)

    # Component-local projections must retain their incoming end. Their final
    # direction is chosen once by the enclosing, complete assembly.
    if parts.is_spiro_side_projection:
        if len(arms) != 1:
            raise ValueError("spiro side must be a nonbranching component path")
        ordered = [None] + arms[0]
    elif order_key(list(reversed(ordered))) < order_key(ordered):
        ordered.reverse()
    root_index = ordered.index(None)
    scopes = {id(item): "'" * index for index, item in enumerate(ordered) if item is not None}
    if root_index:
        _prime_central_spiro_parts(parts, keep_name_internals=True, prime_scope="'" * root_index)

    def project(side, parent_prime):
        prime = scopes[id(side)]
        return replace(
            _rescope_spiro_side(side, prime),
            parent_prime=parent_prime,
            continuation=project(side.continuation, prime) if side.continuation else None,
        )

    return [project(side, "'" * root_index) for side in sides]


def _rescope_spiro_side(side: SpiroAssembly, prime: str) -> SpiroAssembly:
    return replace(
        side,
        side_prime=prime,
        side_prefixes=tuple(_reprime_side_prefixes(side.side_prefixes, prime)),
        side_stereo=tuple((locant.rstrip("'") + prime, stereo) for locant, stereo in side.side_stereo),
        side_substituents=tuple(
            replace(item, locants=[str(locant).rstrip("'") + prime for locant in item.locants])
            for item in side.side_substituents
        ),
    )


def _prime_central_spiro_parts(
    parts: AssemblyParts, *, keep_name_internals: bool = False, prime_scope: str = "'"
) -> None:
    """Project detachable operations into a component prime scope.

    ``keep_name_internals`` leaves alone the operations spelt inside the
    component's own name -- its unsaturation locants and the replacement prefixes
    of its skeleton. Those were built from the component's own numbering and are
    cited within the brackets, so a prime there detaches them from the name they
    belong to.
    """

    def prime(locant):
        text = str(locant)
        if keep_name_internals and text and not text[0].isdigit():
            return text
        base, annotation, bonding_number = text.partition("lambda^")
        return base.rstrip("'") + (prime_scope if base else "") + annotation + bonding_number

    attributes = (
        ("substituents", "principal_suffix_modifiers")
        if keep_name_internals
        else ("substituents", "a_prefixes", "principal_suffix_modifiers")
    )
    for attribute in attributes:
        setattr(
            parts,
            attribute,
            [replace(item, locants=[prime(locant) for locant in item.locants]) for item in getattr(parts, attribute)],
        )
    if parts.principal_group is not None:
        parts.principal_group = replace(
            parts.principal_group, locants=[prime(locant) for locant in parts.principal_group.locants]
        )
    parts.hydro_operations = [
        replace(item, locants=tuple(prime(locant) for locant in item.locants)) for item in parts.hydro_operations
    ]
    if not keep_name_internals:
        parts.unsaturations = [
            replace(item, locants=[prime(locant) for locant in item.locants]) for item in parts.unsaturations
        ]
    parts.indicated_hydrogens = [prime(locant) for locant in parts.indicated_hydrogens]
    parts.stereo_features = [(prime(locant), stereo) for locant, stereo in parts.stereo_features]
    parts.attachment_locant = prime(parts.attachment_locant)
    parts.parent_charges = [replace(item, locant=prime(item.locant)) for item in parts.parent_charges]
    parts.front_modifier_locants = [
        prime(locant) if locant is not None else None for locant in parts.front_modifier_locants
    ]
    for attribute in (
        "parent_atom_ids_by_locant",
        "parent_atom_symbols_by_locant",
        "parent_atom_charges_by_locant",
        "parent_atom_isotopes_by_locant",
    ):
        setattr(parts, attribute, {prime(locant): value for locant, value in getattr(parts, attribute).items()})
    for attribute in ("parent_bond_orders_by_locants", "parent_bond_ids_by_locants"):
        setattr(
            parts,
            attribute,
            {tuple(prime(locant) for locant in edge): value for edge, value in getattr(parts, attribute).items()},
        )
    parts.elided_substituent_locants = {prime(locant) for locant in parts.elided_substituent_locants}
    if parts.name_atom_bindings:
        if keep_name_internals:
            # Rebuilding here would read a record whose spiro substituent has
            # already been split out, leaving the side component's own atoms
            # unbound and the final metadata audit calling them unnamed. The
            # bindings are already correct; only their locants move.
            parts.name_atom_bindings = [
                replace(binding, locants=tuple(prime(locant) for locant in binding.locants))
                for binding in parts.name_atom_bindings
            ]
        else:
            from .name_bindings import refresh_name_atom_bindings

            # The side components have already been split out of
            # ``parts.substituents``, so the rebuild cannot see them. Carry
            # their bindings across, with the locants primed like the rest.
            side_bindings = [
                replace(binding, locants=tuple(prime(locant) for locant in binding.locants))
                for binding in parts.name_atom_bindings
                if binding.role == "spiro_substituent"
            ]
            refresh_name_atom_bindings(parts)
            parts.name_atom_bindings.extend(side_bindings)


_SIDE_LOCANTS_RE = re.compile(r"^[0-9]+[a-z]*'+(?:,[0-9]+[a-z]*'+)*$")
_MULTIPLIER_PREFIXES = ("di", "tri", "tetra", "penta", "hexa")


def _is_replacement_prefix(name: str) -> bool:
    """Whether a side prefix names a skeletal replacement rather than a group."""

    stem = name
    for multiplier in _MULTIPLIER_PREFIXES:
        if stem.startswith(multiplier):
            stem = stem[len(multiplier) :]
            break
    return stem in RULES.assembly.replacement_prefix_order


def _split_side_prefix_run(text: str) -> list[tuple[str, str]]:
    """Split a rendered run of primed prefixes into (locants, name) pairs.

    Only a top-level locant segment starts a prefix; the ones inside a nested
    substituent number that substituent's own skeleton.
    """

    segments = text.split("-")
    starts = []
    depth = 0
    for index, segment in enumerate(segments):
        was_nested = depth > 0
        depth += segment.count("(") - segment.count(")")
        if was_nested or depth > 0 or not _SIDE_LOCANTS_RE.fullmatch(segment):
            continue
        following = segments[index + 1] if index + 1 < len(segments) else ""
        if following.startswith(_WITHIN_NAME_AFTER_LOCANT):
            continue
        starts.append(index)
    if not starts or starts[0] != 0:
        return [("", text)]
    bounds = starts + [len(segments)]
    prefixes = []
    for start, end in zip(bounds, bounds[1:]):
        prefixes.append((segments[start], "-".join(segments[start + 1 : end])))
    return prefixes


def _unmultiplied_prefix_name(name: str, count: int) -> str:
    """Strip the multiplier a rendered prefix already carries for its locants.

    The prefix group multiplies the name again from the locant count, so
    leaving ``dimethyl`` in place renders ``bis(dimethyl)``.
    """

    if count > 1:
        basic = multipliers.basic(count)
        complex_ = multipliers.complex_(count)
        if name.startswith(basic):
            return strip_outer_parentheses(name[len(basic) :])
        if name.startswith(complex_):
            return strip_outer_parentheses(name[len(complex_) :])
    return strip_outer_parentheses(name)


def _hoist_side_substituent_prefixes(parts: AssemblyParts, spiro: SpiroAssembly) -> SpiroAssembly:
    """Move the side component's detachable prefixes into the prefix group.

    All detachable prefixes of a spiro name are cited together, so a side-ring
    methyl groups with the parent ring's -- ``1,1'-dimethyl``, not
    ``1-methyl-1'-methyl``.  Replacement prefixes name the ring and stay put.
    """

    kept = []
    hoisted = False
    if spiro.side_parts is not None:
        if parts.name_atom_bindings:
            parts.name_atom_bindings.extend(_side_lambda_bindings(spiro.side_parts, spiro.side_prime))
            parts.name_atom_bindings.extend(_side_replacement_bindings(spiro.side_parts, spiro.side_prime))
        for item in spiro.side_substituents:
            parts.substituents.append(deepcopy(item))
            if parts.name_atom_bindings:
                from .name_bindings import refresh_name_atom_bindings

                branch_parts = AssemblyParts(parent_length=0, substituents=[item])
                parts.name_atom_bindings.extend(refresh_name_atom_bindings(branch_parts))
        continuation = _hoist_side_substituent_prefixes(parts, spiro.continuation) if spiro.continuation else None
        return replace(
            spiro,
            side_prefixes=tuple(_reprime_side_prefixes(_side_replacement_prefixes(spiro.side_parts), spiro.side_prime)),
            continuation=continuation,
            branches=tuple(_hoist_side_substituent_prefixes(parts, branch) for branch in spiro.branches),
        )
    for prefix in spiro.side_prefixes:
        for locants, name in _split_side_prefix_run(prefix):
            if not locants or _is_replacement_prefix(name):
                kept.append(f"{locants}-{name}" if locants else name)
                continue
            locant_list = locants.split(",")
            source = next(
                (item for item in spiro.side_substituents if item.locants == locant_list and item.name == name), None
            )
            item = source if source is not None else SubstituentItem(name=name, locants=locant_list)
            item = replace(item, name=_unmultiplied_prefix_name(name, len(locant_list)))
            parts.substituents.append(item)
            if source is not None and parts.name_atom_bindings:
                from .name_bindings import refresh_name_atom_bindings

                branch_parts = AssemblyParts(parent_length=0, substituents=[item])
                parts.name_atom_bindings.extend(refresh_name_atom_bindings(branch_parts))
            hoisted = True
    if not hoisted:
        return spiro
    return replace(
        spiro,
        side_prefixes=tuple(kept),
    )


def _normalize_spiro_assembly(spiro: SpiroAssembly) -> SpiroAssembly:
    """Extract side-component prefixes/suffixes before spiro rendering."""

    if spiro.side_parts is not None:
        return spiro
    side_prefixes, side_parent_name, side_suffixes, side_stereo = extract_spiro_side_prefixes(spiro.side_parent_name)
    if not side_prefixes and side_parent_name == spiro.side_parent_name and not side_suffixes and not side_stereo:
        return spiro
    return replace(
        spiro,
        side_parent_name=side_parent_name,
        side_prefixes=tuple(spiro.side_prefixes) + tuple(side_prefixes),
        side_suffixes=tuple(spiro.side_suffixes) + tuple(side_suffixes),
        side_stereo=tuple(spiro.side_stereo) + tuple(side_stereo),
    )


_COMPONENT_INDICATED_H = re.compile(r"^((?:\d+[a-z]?H,)*\d+[a-z]?H)-")


def drop_junction_indicated_hydrogen(name: str, locant: str) -> str:
    """P-24.5: a component keeps no indicated hydrogen at the spiro atom.

    Indicated hydrogen belonging to an individual ring component is not carried
    into the completed spiro system unless the final structure actually needs
    it, and the spiro atom never does -- it is the junction, so it bears no
    hydrogen. ``9H-fluorene`` spiro-joined at C-9 is cited as ``fluorene``.
    """

    match = _COMPONENT_INDICATED_H.match(name)
    if match is None:
        return name
    cited = match.group(1).split(",")
    remaining = [token for token in cited if token[:-1] != locant]
    if len(remaining) == len(cited):
        return name
    rest = name[match.end() :]
    return f"{','.join(remaining)}-{rest}" if remaining else rest


def _retire_side_junction_indicated_hydrogen(parts: AssemblyParts, side: SpiroAssembly) -> SpiroAssembly:
    """Drop the side component's indicated hydrogen at the spiro atom.

    Its binding term is the side's own name, so the term has to be respelled
    with it or the final audit looks for text the name no longer carries.
    """

    respelled = drop_junction_indicated_hydrogen(side.side_parent_name, side.side_locant)
    if respelled == side.side_parent_name:
        return side
    parts.name_atom_bindings = [
        replace(binding, term=respelled)
        if binding.role == "spiro_substituent" and binding.term == side.side_parent_name
        else binding
        for binding in parts.name_atom_bindings
    ]
    return replace(side, side_parent_name=respelled)


def _retire_parent_junction_indicated_hydrogen(parts: AssemblyParts, junctions: set[str]) -> None:
    """Drop the parent component's indicated hydrogen at each spiro atom."""

    retired = [
        operation
        for operation in parts.hydro_operations
        if operation.operation_kind == "indicated_hydrogen"
        and operation.key != "added_hydrogen"
        and set(operation.locants) <= junctions
    ]
    for operation in retired:
        parts.hydro_operations.remove(operation)
    parts.indicated_hydrogens = [locant for locant in parts.indicated_hydrogens if locant not in junctions]

    def respell(name):
        for locant in junctions:
            name = drop_junction_indicated_hydrogen(name, locant) if name else name
        return name

    parts.retained_name = respell(parts.retained_name)
    parent = parts.parent_hydride
    if parent is not None and parent.base_name:
        metadata = parent.metadata
        if metadata is not None:
            kept = tuple(locant for locant in metadata.default_indicated_h if locant not in junctions)
            metadata = replace(
                metadata,
                default_indicated_h=kept,
                indicated_hydrogen_count=min(metadata.indicated_hydrogen_count, len(kept)),
            )
            parts.retained_parent_metadata = metadata
        parts.parent_hydride = replace(parent, parent_name=respell(parent.base_name), hydride_metadata=metadata)
    if parts.name_atom_bindings:
        from .name_bindings import refresh_parent_binding

        # Drop the retired citation's own binding, then rebuild just the parent
        # term. A full refresh here would rebuild from parts whose spiro sides
        # have already been split out, losing their atoms. The spiro atom itself
        # stays bound by the parent binding, which covers every parent atom.
        parts.name_atom_bindings = [
            binding
            for binding in parts.name_atom_bindings
            if not (
                binding.stage == "hydro"
                and binding.role == "indicated_hydrogen"
                and binding.locants
                and set(binding.locants) <= junctions
            )
        ]
        refresh_parent_binding(parts)


def format_spiro_core(
    stem_str: str,
    unsat_str: str,
    terminal_e: str,
    spiro_subs: list[SpiroAssembly],
    suffix_str: str = "",
    *,
    parent_terminal_e: str = "e",
    parent_is_polycyclic: bool = False,
) -> tuple[str, str, str]:
    if not spiro_subs:
        return stem_str + unsat_str + terminal_e, terminal_e, suffix_str
    core_name = stem_str + unsat_str + ("" if stem_str.endswith("ium") else parent_terminal_e)
    if spiro_subs[0].tree_layout is not None:
        from .branched_spiro import format_branched_spiro

        return format_branched_spiro(core_name, terminal_e, suffix_str, spiro_subs)
    if any(side.continuation for side in spiro_subs):
        return _format_spiro_path(core_name, terminal_e, suffix_str, spiro_subs)
    if len(spiro_subs) == 2 and not core_name.startswith("spiro["):
        return (
            _format_dispiro_core(
                core_name,
                terminal_e,
                spiro_subs,
                parent_is_polycyclic=parent_is_polycyclic,
            ),
            "",
            suffix_str,
        )
    side_prefixes = []
    side_suffixes = []
    for spiro in spiro_subs:
        s_name = spiro.side_parent_name
        side_prefixes.extend(spiro.side_prefixes)
        side_suffixes.extend(_prime_side_suffixes(spiro.side_suffixes, spiro.side_prime))
        extracted_prefixes, extracted_parent, extracted_suffixes, _extracted_stereo = (
            ([], s_name, (), ()) if spiro.side_parts is not None else extract_spiro_side_prefixes(s_name)
        )
        if extracted_prefixes or extracted_parent != s_name or extracted_suffixes:
            side_prefixes.extend(extracted_prefixes)
            side_suffixes.extend(_prime_side_suffixes(extracted_suffixes, "'"))
            s_name = extracted_parent
            spiro = replace(
                spiro,
                side_parent_name=s_name,
            )
        if core_name.startswith("spiro["):
            continue
        if _is_spirobi_assembly(core_name, spiro, parent_is_polycyclic=parent_is_polycyclic):
            core_name = f"{spiro.parent_locant},{_spiro_side_locant(spiro)}'-spirobi[{_spiro_side_name(core_name)}]"
            continue
        if _spiro_side_parent_needs_parentheses(s_name):
            s_name_str = f"({s_name})"
        else:
            s_name_str = s_name
        if spiro.cited_first:
            # The first component is cited bare: the enclosing marks a side
            # component needs in second position make the name unreadable here.
            core_name = f"spiro[{s_name}-{_spiro_side_locant(spiro)},{spiro.parent_locant}'-{core_name}]"
        else:
            core_name = f"spiro[{core_name}-{spiro.parent_locant},{_spiro_side_locant(spiro)}'-{s_name_str}]"

    if terminal_e and terminal_e != "e":
        if ("yl" in terminal_e or elision.is_vowel_start(terminal_e.lstrip("-0123456789,"))) and core_name.endswith(
            "e"
        ):
            core_name = core_name[:-1]
        core_name += _merge_terminal_and_side_suffixes(terminal_e, side_suffixes)
    elif side_suffixes:
        # One suffix set names the whole spiro system, so a side ``-2'-one``
        # beside the parent's ``-2-one`` is cited once as ``-2,2'-dione``.
        suffix_str, side_suffixes = _merge_principal_and_side_suffixes(suffix_str, side_suffixes)
        core_name += _format_side_suffixes(side_suffixes)
    # Both steps assume the side ring is the primed component. When P-24.5.1
    # cites the side first that is inverted: its prefixes are the unprimed ones,
    # and the parent's were primed before rendering.
    side_cited_first = any(spiro.cited_first for spiro in spiro_subs)
    if side_prefixes:
        # P-24.3.4 contracts the underlying identical hydrocarbon components.
        # The side remains the primed component even when its replacement
        # prefix made it alphabetically first before contraction.
        if "spirobi[" in core_name or not side_cited_first:
            side_prefixes = _prime_replacement_prefixes_for_primed_component(core_name, side_prefixes)
        core_name = _prepend_spiro_prefixes(core_name, side_prefixes)
    if not side_cited_first:
        core_name = _prime_inline_replacement_prefixes_for_primed_component(core_name)
    return core_name, "", suffix_str


def _format_spiro_path(
    core_name: str, terminal_e: str, suffix_str: str, sides: list[SpiroAssembly]
) -> tuple[str, str, str]:
    """Render any proven linear mixed mono/polycyclic component assembly."""
    all_sides = _spiro_sides_in_order(sides)
    names = {len(sides[0].parent_prime): core_name}
    joins = {}
    prefixes = []
    suffixes = []
    for side in all_sides:
        parent, child = len(side.parent_prime), len(side.side_prime)
        names[child] = side.side_parent_name
        a = side.parent_locant + side.parent_prime
        b = side.side_locant + side.side_prime
        joins[min(parent, child)] = (a, b) if parent < child else (b, a)
        prefixes.extend(side.side_prefixes)
        suffixes.extend(_prime_side_suffixes(side.side_suffixes, side.side_prime))
    text = names[0]
    for index in range(len(all_sides)):
        a, b = joins[index]
        text += f"-{a},{b}-{_spiro_side_name(names[index + 1])}"
    core = multipliers.basic(len(all_sides)) + "spiro[" + text + "]"
    if terminal_e and terminal_e != "e":
        core += _merge_terminal_and_side_suffixes(terminal_e, suffixes)
    elif suffixes:
        suffix_str, suffixes = _merge_principal_and_side_suffixes(suffix_str, suffixes)
        core += _format_side_suffixes(suffixes)
    if prefixes:
        core = _prepend_spiro_prefixes(core, prefixes)
    return core, "", suffix_str


_INLINE_REPLACEMENT_PREFIX = re.compile(
    r"^((?:\d+[a-z]?'*,)*\d+[a-z]?'*)-"
    r"((?:di|tri|tetra|penta|hexa)?"
    r"(?:oxa|aza|thia|selena|tellura|phospha|sila|bora|germa|stanna|magnesa|calca|litha|natra|potassa))"
)


def unprime_inline_replacement_prefix(name: str) -> str:
    """Strip primes from a replacement prefix carried inside a component name.

    A spiro assembly primes the locants of its non-first components, but a
    component cited inside the brackets keeps its own name, and that name was
    built from the component's own numbering: the middle component of
    ``dispiro[cyclopropane-1,2'-1-azabicyclo[2.1.0]pentane-3',1''-cyclopropane]``
    is ``1-azabicyclo[2.1.0]pentane``. Priming the prefix there detaches it from
    the name it belongs to and leaves the whole name unreadable. Only the spiro
    junction locants around it carry the primes.
    """

    match = _INLINE_REPLACEMENT_PREFIX.match(name)
    if match is None or "'" not in match.group(1):
        return name
    locants = ",".join(locant.replace("'", "") for locant in match.group(1).split(","))
    return f"{locants}-{match.group(2)}{name[match.end() :]}"


def _format_dispiro_core(
    core_name: str,
    terminal_e: str,
    spiro_subs: list[SpiroAssembly],
    *,
    parent_is_polycyclic: bool = False,
) -> str:
    # ``split_spiro_substituents`` has already applied P-24.6 terminal
    # component order and assigned the corresponding prime scopes.
    first, second = spiro_subs
    # The first cited component is bare.  Parentheses around a locanted first
    # component (for example ``(cyclopent-2-ene)``) are not part of P-24.6 and
    # make the completed component list unparsable.
    first_side = first.side_parent_name
    second_side = _spiro_side_name(second.side_parent_name)
    central = _spiro_side_name(unprime_inline_replacement_prefix(core_name))
    if _is_dispiroter_assembly(
        central,
        first,
        second,
        parent_is_polycyclic=parent_is_polycyclic,
    ):
        core = (
            f"{_spiro_side_locant(first)},{first.parent_locant}':"
            f"{second.parent_locant}',{_spiro_side_locant(second)}''-"
            f"dispiroter[{central}]"
        )
    else:
        core = (
            f"dispiro[{first_side}-{_spiro_side_locant(first)},{first.parent_locant}'-"
            f"{central}-{second.parent_locant}',{_spiro_side_locant(second)}''-{second_side}]"
        )
    side_prefixes = []
    side_suffixes = []
    side_prefixes.extend(first.side_prefixes)
    side_prefixes.extend(second.side_prefixes)
    side_suffixes.extend(_prime_side_suffixes(first.side_suffixes, first.side_prime))
    side_suffixes.extend(_prime_side_suffixes(second.side_suffixes, second.side_prime))
    if terminal_e and terminal_e != "e":
        if ("yl" in terminal_e or elision.is_vowel_start(terminal_e.lstrip("-0123456789,"))) and core.endswith("e"):
            core = core[:-1]
        core += _merge_terminal_and_side_suffixes(terminal_e, side_suffixes)
    elif side_suffixes:
        core += _format_side_suffixes(side_suffixes)
    if side_prefixes:
        side_prefixes = _prime_replacement_prefixes_for_primed_component(core, side_prefixes)
        core = _prepend_spiro_prefixes(core, side_prefixes)
    return core


def _prepend_spiro_prefixes(core_name: str, prefixes: list[str]) -> str:
    """Join hoisted prefixes to a spiro core without merging adjacent locants."""

    prefix = "-".join(prefixes)
    separator = "-" if needs_hyphen(prefix, core_name) else ""
    return f"{prefix}{separator}{core_name}"


def _is_polycyclic_spiro_side(spiro: SpiroAssembly) -> bool:
    parts = spiro.side_parts
    return parts is not None and (parts.is_bicycle or parts.is_polycycle)


def _is_spirobi_assembly(core_name: str, side: SpiroAssembly, *, parent_is_polycyclic: bool) -> bool:
    """Whether P-24.3 contracts two identical polycyclic components."""

    return (
        parent_is_polycyclic
        and _is_polycyclic_spiro_side(side)
        and side.continuation is None
        and side.side_parent_name == core_name
    )


def _is_dispiroter_assembly(
    central_name: str,
    first: SpiroAssembly,
    second: SpiroAssembly,
    *,
    parent_is_polycyclic: bool,
) -> bool:
    """Whether P-24.4 contracts three identical polycyclic components."""

    return (
        parent_is_polycyclic
        and _is_polycyclic_spiro_side(first)
        and _is_polycyclic_spiro_side(second)
        and first.side_parent_name == central_name == second.side_parent_name
    )


def _spiro_side_name(side_parent_name: str) -> str:
    if _spiro_side_parent_needs_parentheses(side_parent_name):
        return f"({side_parent_name})"
    return side_parent_name


def _spiro_side_locant(spiro: SpiroAssembly) -> str:
    """Return the displayed side-component spiro locant."""

    if spiro.side_parts is not None:
        return spiro.side_locant
    retained = _retained_saturated_n_ring_info(spiro.side_parent_name)
    if spiro.side_locant == retained.n_locant and retained.ring_size:
        return str(retained.opposite_carbon_locant)
    return spiro.side_locant


def _reprime_side_prefixes(prefixes: tuple[str, ...], prime: str) -> list[str]:
    if prime == "'":
        return list(prefixes)
    return [prefix.replace("'", prime) for prefix in prefixes]


def _prime_replacement_prefixes_for_primed_component(core_name: str, prefixes: list[str]) -> list[str]:
    """Prime replacement prefixes that describe the side ring.

    The side component is always the primed one, and these prefixes are always
    the side ring's, so the priming does not depend on which ring it happens to
    be.  Guarding on ``spiro[cyclopropane-`` meant every other side ring kept
    unprimed locants: spiro[indoline-3,4'-cyclopentane] carrying two ring
    nitrogens came out as ``1,3-diaza`` and read back with the nitrogens on the
    indoline instead.
    """

    if not _spiro_names_its_components(core_name):
        return prefixes
    return [
        re.sub(
            r"^([0-9,]+)-((?:di|tri|tetra|penta)?(?:oxa|aza|thia|selena|tellura|phospha|sila|bora|germa|stanna|magnesa|calca|litha|natra|potassa))$",
            lambda match: f"{','.join(f'{locant}' + chr(39) for locant in match.group(1).split(','))}-{match.group(2)}",
            prefix,
        )
        for prefix in prefixes
    ]


def _prime_inline_replacement_prefixes_for_primed_component(core_name: str) -> str:
    """
    Prime a replacement prefix that ended up in front of the spiro core.
    """

    def prime(match: re.Match) -> str:
        if "'" not in match.group(4):
            return match.group(0)
        locants = ",".join(f"{locant}'" for locant in match.group(2).split(","))
        return f"{match.group(1)}{locants}-{match.group(3)}spiro[{match.group(4)}"

    return re.sub(
        r"(^|-)([0-9,]+)-((?:di|tri|tetra|penta)?(?:oxa|aza|thia|selena|tellura|phospha|sila|bora|germa|stanna|magnesa|calca|litha|natra|potassa))"
        r"spiro\[([^\]]*)",
        prime,
        core_name,
    )


def _spiro_names_its_components(core_name: str) -> bool:
    """Whether hoisted side-component prefixes require primed locants."""

    return "spirobi[" in core_name or bool(re.search(r"spiro\[[^\]]*'", core_name))


def _prime_side_suffixes(suffixes: tuple[tuple[str, str], ...], prime: str) -> list[tuple[str, str]]:
    return [(f"{locant.rstrip(chr(39))}{prime}", suffix) for locant, suffix in suffixes]


def _merge_terminal_and_side_suffixes(terminal_e: str, side_suffixes: list[tuple[str, str]]) -> str:
    if not side_suffixes:
        return terminal_e
    if terminal_e.endswith("yl"):
        return elision.elide_terminal_e(_format_side_suffixes(side_suffixes), terminal_e)
    match = re.fullmatch(r"-([0-9,']+)-(ol|one)", terminal_e)
    if not match:
        return terminal_e + _format_side_suffixes(side_suffixes)
    main_locants = match.group(1).split(",")
    main_suffix = match.group(2)
    same_suffix = [(locant, suffix) for locant, suffix in side_suffixes if suffix == main_suffix]
    other_suffix = [(locant, suffix) for locant, suffix in side_suffixes if suffix != main_suffix]
    if not same_suffix:
        return terminal_e + _format_side_suffixes(side_suffixes)
    locants = main_locants + [locant for locant, _ in same_suffix]
    multiplier = multipliers.basic(len(locants)) if len(locants) > 1 else ""
    merged_suffix = f"{multiplier}{main_suffix}" if multiplier else main_suffix
    return f"-{','.join(locants)}-{merged_suffix}" + _format_side_suffixes(other_suffix)


def _merge_principal_and_side_suffixes(
    suffix_str: str, side_suffixes: list[tuple[str, str]]
) -> tuple[str, list[tuple[str, str]]]:
    """
    Fold side-component suffixes into the parent's suffix of the same kind.
    """

    match = re.fullmatch(r"-([0-9,']+)-(?:di|tri|tetra)?(ol|one)", suffix_str)
    if not match:
        return suffix_str, side_suffixes
    word = match.group(2)
    same = [(locant, suffix) for locant, suffix in side_suffixes if suffix == word]
    if not same:
        return suffix_str, side_suffixes
    other = [(locant, suffix) for locant, suffix in side_suffixes if suffix != word]
    locants = match.group(1).split(",") + [locant for locant, _ in same]
    multiplier = multipliers.basic(len(locants)) if len(locants) > 1 else ""
    return f"-{','.join(locants)}-{multiplier}{word}", other


def _format_side_suffixes(side_suffixes: list[tuple[str, str]]) -> str:
    grouped: dict[str, list[str]] = {}
    for locant, suffix in side_suffixes:
        grouped.setdefault(suffix, []).append(locant)
    return "".join(
        f"-{','.join(sorted(locants, key=parse_locant))}-{multipliers.basic(len(locants)) if len(locants) > 1 else ''}{suffix}"
        for suffix, locants in grouped.items()
    )


def extract_spiro_side_prefixes(
    side_name: str,
) -> tuple[list[str], str, tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """Move simple side-ring substituents to primed spiro prefixes.

    Returns the primed prefixes, the side parent name, its suffixes, and the
    stereo features the side component contributes to the whole name.
    """

    side_name = side_name.strip()
    if side_name.startswith("(") and side_name.endswith(")"):
        side_name = side_name[1:-1]
    parent_aliases = (
        *_retained_n_ring_replacement_aliases(),
        ("1-azacyclopropane", "aziridine"),
        ("1-oxacyclopropane", "oxirane"),
        ("1-thiacyclopropane", "thiirane"),
    )
    parent_names = (
        *_retained_n_ring_parent_names(),
        "indoline",
        "indane",
        "1,3-benzoxazole",
        "1,3-benzothiazole",
        "benzimidazole",
        "benzene",
        "tetracyclo",
        "tricyclo",
        "bicyclo",
        *_replacement_heterocycle_parent_names(),
        "aziridine",
        "oxirane",
        "thiirane",
        *_cycloalkane_parent_names(),
        "cyclobutane",
        "cyclopropane",
    )
    normalized = side_name.replace("-aziridine", "aziridine")
    normalized, side_suffixes = _extract_side_suffixes(normalized)
    parent = None
    prefix_text = ""
    for alias, retained_parent in parent_aliases:
        if normalized.endswith(alias):
            parent = retained_parent
            prefix_text = normalized[: -len(alias)].rstrip("-")
            break
    if parent is None:
        parent = _extract_polycyclic_parent(normalized)
        if parent is not None and normalized.endswith(parent):
            prefix_text = normalized[: -len(parent)].rstrip("-")
    if parent is None:
        parent = next((candidate for candidate in parent_names if normalized.endswith(candidate)), None)
        if parent is None:
            return [], normalized, tuple(side_suffixes), ()
        prefix_text = normalized[: -len(parent)].rstrip("-")
    elif normalized != parent and normalized.endswith(parent):
        prefix_text = normalized[: -len(parent)].rstrip("-")

    prefix_text, side_stereo = _extract_side_stereo(prefix_text)
    if not prefix_text:
        return [], _spiro_side_parent_name(parent), tuple(side_suffixes), side_stereo
    return (
        [_prime_side_prefix_locants(prefix_text)],
        _spiro_side_parent_name(parent),
        tuple(side_suffixes),
        side_stereo,
    )


def _extract_side_stereo(prefix_text: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Split a leading side-component stereo descriptor off its prefixes."""

    match = _SIDE_STEREO_RE.match(prefix_text)
    if match is None:
        return prefix_text, ()
    features = []
    for term in match.group("body").split(","):
        term_match = _SIDE_STEREO_TERM_RE.match(term)
        if term_match is None:
            # An unrecognised term would be dropped silently otherwise; keeping
            # the descriptor out of the name is better than misplacing it.
            return prefix_text[match.end() :], ()
        locant = term_match.group("locant")
        features.append((f"{locant}'" if not locant.endswith("'") else locant, term_match.group("descriptor")))
    return prefix_text[match.end() :], tuple(features)


_WITHIN_NAME_AFTER_LOCANT = ("en", "yn", "yl", "ylidene", "ylidyne", "ol", "one", "al", "amine", "oic", "carbo")


def _prime_side_prefix_locants(prefix_text: str) -> str:
    """Prime every locant that introduces a side-ring prefix, and only those.

    The side ring is the primed component, so each of its substituent locants
    carries a prime.  Priming only the first left the rest reading as the other
    ring's positions.
    """

    segments = prefix_text.split("-")
    depth = 0
    for index, segment in enumerate(segments):
        # Only locants at the top level position a prefix on the side ring.
        # Inside a nested substituent -- `(2,6-difluoro-3-methylphenyl)` -- they
        # number that substituent's own skeleton and must be left alone.
        opening, closing = segment.count("("), segment.count(")")
        was_nested = depth > 0
        depth += opening - closing
        if was_nested or depth > 0 or not re.fullmatch(r"[0-9,]+", segment):
            continue
        following = segments[index + 1] if index + 1 < len(segments) else ""
        if following.startswith(_WITHIN_NAME_AFTER_LOCANT):
            continue
        segments[index] = ",".join(f"{locant}'" for locant in segment.split(","))
    return "-".join(segments)


def _extract_side_suffixes(side_name: str) -> tuple[str, list[tuple[str, str]]]:
    match = re.fullmatch(r"(.+?)an-([0-9,]+)-(ol|one)", side_name)
    if not match:
        match = re.fullmatch(r"(.+?)(?:en|yn)-([0-9,]+)-(ol|one)", side_name)
    if not match:
        return side_name, []
    stem, locants, suffix = match.groups()
    if side_name.startswith(stem + "an-"):
        parent = stem + "ane"
    elif side_name.startswith(stem + "en-"):
        parent = stem + "ene"
    elif side_name.startswith(stem + "yn-"):
        parent = stem + "yne"
    else:
        parent = stem
    return parent, [(locant, suffix) for locant in locants.split(",")]


def _spiro_side_parent_name(parent: str) -> str:
    """Render retained ionic side parents in an explicit locanted form."""

    return _retained_saturated_n_ring_info(parent).explicit_parent or parent


def _retained_n_ring_parent_names() -> tuple[str, ...]:
    """Return retained saturated N-ring parent names known to the charge registry."""

    names = set(RULES.charges.retained_ionic_n_parents)
    names.update(RULES.charges.retained_ionic_n_parents.values())
    return tuple(sorted(names, key=len, reverse=True))


def _retained_n_ring_replacement_aliases() -> tuple[tuple[str, str], ...]:
    """Return replacement-parent aliases for retained saturated N-rings."""

    aliases = []
    neutral_by_ionic = {ionic: neutral for neutral, ionic in RULES.charges.retained_ionic_n_parents.items()}
    for ring_size, ionic_name in RULES.charges.saturated_n_ring_ionic_parents.items():
        neutral = neutral_by_ionic.get(ionic_name)
        if not neutral:
            continue
        aliases.append((f"1-azacyclo{stems.stem_for(ring_size)}ane", neutral))
    return tuple(sorted(aliases, key=lambda item: len(item[0]), reverse=True))


def _replacement_heterocycle_parent_names() -> tuple[str, ...]:
    """Return simple replacement heterocycle parent names supported here."""

    names = []
    for ring_size in RULES.charges.saturated_n_ring_ionic_parents:
        stem = stems.stem_for(ring_size)
        names.extend((f"1-azacyclo{stem}ane", f"1-oxacyclo{stem}ane", f"1-thiacyclo{stem}ane"))
    return tuple(sorted(names, key=len, reverse=True))


def _cycloalkane_parent_names() -> tuple[str, ...]:
    """Return simple cycloalkane side parents supported by stem data."""

    return tuple(f"cyclo{stems.stem_for(size)}ane" for size in range(3, 9))


def _retained_saturated_n_ring_info(parent: str) -> "_RetainedSaturatedNRingInfo":
    ionic_by_neutral = RULES.charges.retained_ionic_n_parents
    neutral_by_ionic = {ionic: neutral for neutral, ionic in ionic_by_neutral.items()}
    neutral = neutral_by_ionic.get(parent, parent if parent in ionic_by_neutral else "")
    if not neutral:
        neutral = next(
            (
                retained_parent
                for retained_parent in ionic_by_neutral
                if parent == f"{retained_parent[:-1] if retained_parent.endswith('e') else retained_parent}-1-ium"
            ),
            "",
        )
    ionic = ionic_by_neutral.get(neutral)
    if not neutral or not ionic:
        return _RetainedSaturatedNRingInfo()
    ring_size = next(
        (size for size, name in RULES.charges.saturated_n_ring_ionic_parents.items() if name == ionic),
        0,
    )
    stem = neutral[:-1] if neutral.endswith("e") else neutral
    return _RetainedSaturatedNRingInfo(
        ring_size=ring_size,
        n_locant="1",
        explicit_parent=f"{stem}-1-ium" if parent == ionic else parent,
    )


@dataclass(frozen=True)
class _RetainedSaturatedNRingInfo:
    """Derived display metadata for retained saturated N-ring cations."""

    ring_size: int = 0
    n_locant: str = ""
    explicit_parent: str = ""

    @property
    def opposite_carbon_locant(self) -> int:
        return self.ring_size // 2 + 1 if self.ring_size else 0


def _extract_polycyclic_parent(name: str) -> str | None:
    for marker in ("tetracyclo[", "tricyclo[", "bicyclo["):
        idx = name.rfind(marker)
        if idx > 0 and name[idx - 1] == "-":
            return name[idx:]
        if idx > 0 and re.fullmatch(
            r"(?:[0-9,]+-)?(?:oxa|aza|thia|selena|tellura|phospha|sila|bora|germa|stanna|magnesa|calca|litha|natra|potassa)",
            name[:idx],
        ):
            return name[idx:]
    return None


def _spiro_side_parent_needs_parentheses(side_parent_name: str) -> bool:
    if re.search(r"(?:^|\d+-[a-z]+)(?:bi|tri|tetra)cyclo\[", side_parent_name):
        return False
    return "-" in side_parent_name or bool(re.search(r"\d", side_parent_name))
