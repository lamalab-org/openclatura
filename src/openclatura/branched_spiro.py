"""Preferred citation of mixed branched spiro assemblies (P-24.7)."""

import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace

from .locants import parse_locant
from .rules import elements, multipliers
from .spiro_assembly import SpiroTreeLayout, spiro_children


def collapse_monocyclic_spiro_units(mol, blocks, *, discover):
    """P-24.7.4(a): keep maximal monocyclic spiro units as components.

    Unit boundaries persist in projected subgraphs: naming a side must not
    split a unit merely because the rest of the branched assembly was capped.
    """
    units = list(mol.spiro_component_units)
    if not units and (len(blocks) < 4 or all(block["is_monocycle"] for block in blocks)):
        return blocks
    if discover:
        adjacency = {
            i: {j for j in range(len(blocks)) if i != j and blocks[i]["nodes"] & blocks[j]["nodes"]}
            for i in range(len(blocks))
        }
        unseen = set(adjacency)
        while unseen:
            seed = next(iter(unseen))
            component, pending = set(), [seed]
            while pending:
                current = pending.pop()
                if current in component:
                    continue
                component.add(current)
                pending.extend(adjacency[current] - component)
            unseen -= component
            degree = max(len(adjacency[i]) for i in component)
            if degree < 3 or degree == len(component) - 1 or all(blocks[i]["is_monocycle"] for i in component):
                continue
            mono = {i for i in component if blocks[i]["is_monocycle"]}
            while mono:
                seed = next(iter(mono))
                group, pending = set(), [seed]
                while pending:
                    current = pending.pop()
                    if current in group:
                        continue
                    group.add(current)
                    pending.extend((adjacency[current] & mono) - group)
                mono -= group
                if len(group) > 1:
                    unit = frozenset().union(*(blocks[i]["nodes"] for i in group))
                    if unit not in units:
                        units.append(unit)
        mol.spiro_component_units = tuple(units)
    for unit in units:
        selected = [block for block in blocks if block["nodes"] <= unit]
        if (
            len(selected) < 2
            or any(not b["is_monocycle"] for b in selected)
            or set().union(*(b["nodes"] for b in selected)) != unit
        ):
            continue
        blocks = [b for b in blocks if not b["nodes"] <= unit] + [
            {
                "nodes": set(unit),
                "edges": set().union(*(b["edges"] for b in selected)),
                "is_monocycle": False,
            }
        ]
    return blocks


def _numbering_permutations(parts):
    """All symmetries of the numbered parent graph, with a completeness bound."""
    from rdkit import Chem

    parent = parts.parent_hydride
    if parent is not None and parent.kind in {"spiro", "dispiro", "polyspiro"} and parent.proof_locant_maps:
        return [
            {locant: candidate[atom] for locant, atom in parts.parent_atom_ids_by_locant.items()}
            for candidate in parent.proof_locant_maps
        ]
    locants = sorted(parts.parent_atom_ids_by_locant, key=parse_locant)
    graph = Chem.RWMol()
    replacement = bool(parts.a_prefixes)
    for locant in locants:
        symbol = "C" if replacement else parts.parent_atom_symbols_by_locant.get(locant, "C")
        graph.AddAtom(Chem.Atom(symbol))
    indices = {locant: i for i, locant in enumerate(locants)}
    for left, right in parts.parent_bond_orders_by_locants:
        graph.AddBond(indices[left], indices[right], Chem.BondType.SINGLE)
    graph = graph.GetMol()
    graph.UpdatePropertyCache(strict=False)
    matches = graph.GetSubstructMatches(graph, uniquify=False, maxMatches=65537)
    if len(matches) > 65536:
        raise ValueError("branched spiro numbering exceeds the complete symmetry search limit")
    return [dict(zip(locants, (locants[i] for i in match))) for match in matches]


def _derivative_key(parts, mapping):
    def locants(values):
        return tuple(sorted(parse_locant(mapping.get(str(v), str(v))) for v in values))

    by_element = defaultdict(list)
    for locant, symbol in parts.parent_atom_symbols_by_locant.items():
        if symbol != "C":
            by_element[elements.get(symbol).hw_priority or 99].append(locant)
    return (
        locants(k for k, symbol in parts.parent_atom_symbols_by_locant.items() if symbol != "C"),
        tuple(locants(by_element[priority]) for priority in sorted(by_element)),
        locants(parts.indicated_hydrogens),
        locants(parts.principal_group.locants if parts.principal_group else ()),
        locants(v for item in parts.unsaturations for v in item.locants),
        tuple(
            (item.name, locants(item.locants))
            for item in sorted(parts.substituents, key=lambda x: x.name)
            if item.spiro is None
        ),
        tuple(sorted((parse_locant(mapping.get(str(v), str(v))), stereo) for v, stereo in parts.stereo_features)),
    )


def _star_derivative_key(nodes, center, groups, sorted_names, central_map, leaf_maps):
    """Break a skeleton tie using operations in the completed prime scopes."""
    ordered = [sorted(groups[name], key=lambda item: parse_locant(central_map[item[1]])) for name in sorted_names]
    order = [item[0] for group in ordered for item in group]
    order.insert(0 if len(ordered) == 1 else 1, center)
    primes = {node: "'" * index for index, node in enumerate(order)}
    mappings = [central_map if i == center else leaf_maps[i] for i in range(len(nodes))]
    return _scoped_derivative_key(nodes, mappings, primes)


def _scoped_derivative_key(nodes, mappings, primes):
    hetero, hydrogen, suffix, unsaturation, stereo = [], [], [], [], []
    prefixes, hetero_by_element = defaultdict(list), defaultdict(list)
    for i, (parts, _) in enumerate(nodes):
        mapping = mappings[i]

        def locant(value, mapping=mapping, prime=primes[i]):
            value = str(value)
            return parse_locant(mapping.get(value, value) + prime)

        if parts.a_prefixes:
            for v, symbol in parts.parent_atom_symbols_by_locant.items():
                if symbol != "C":
                    hetero.append(locant(v))
                    hetero_by_element[elements.get(symbol).hw_priority or 99].append(locant(v))
        hydrogen.extend(locant(v) for v in parts.indicated_hydrogens)
        if parts.principal_group:
            suffix.extend(locant(v) for v in parts.principal_group.locants)
        unsaturation.extend(locant(v) for item in parts.unsaturations for v in item.locants)
        for item in parts.substituents:
            if item.spiro is None:
                prefixes[item.name].extend(locant(v) for v in item.locants)
        stereo.extend((locant(v), descriptor) for v, descriptor in parts.stereo_features)
    return (
        tuple(sorted(hetero)),
        tuple(tuple(sorted(hetero_by_element[p])) for p in sorted(hetero_by_element)),
        tuple(sorted(hydrogen)),
        tuple(sorted(suffix)),
        tuple(sorted(unsaturation)),
        tuple((name, tuple(sorted(values))) for name, values in sorted(prefixes.items())),
        tuple(sorted(stereo)),
    )


def _number_tree_units(nodes, names, edges, candidate_maps):
    from .spiro_tree_citation import (
        citation_order,
        connecting_edge,
        render_citation,
        reorder_star_groups,
        tree_citation_candidates,
    )

    choices = []
    for plan in tree_citation_candidates(names, edges):
        priority = [[] for _ in nodes]
        levels = []

        def visit(unit, levels=levels, priority=priority):
            if unit.node is not None:
                return
            for group in unit.groups:
                for child in group:
                    visit(child)
            if unit.center is None:
                pairs = [(a[0], b[0]) for a, b in zip(unit.groups, unit.groups[1:])]
            else:
                middle = unit.groups[unit.center][0]
                pairs = [(middle, child) for j, group in enumerate(unit.groups) if j != unit.center for child in group]
            level = [connecting_edge(a, b, edges) for a, b in pairs]
            levels.append(level)
            for i in range(len(nodes)):
                local = tuple(x if a == i else y for a, b, x, y in level if a == i or b == i)
                if local:
                    priority[i].append(local)

        visit(plan)
        mappings = []
        for i, (parts, _) in enumerate(nodes):

            def key(mapping, parts=parts, tiers=priority[i]):
                values = [tuple(parse_locant(mapping[x]) for x in tier) for tier in tiers]
                return tuple((tuple(sorted(v)), v) for v in values), _derivative_key(parts, mapping)

            mappings.append(min(candidate_maps[i], key=key))
        mapped_edges = [(a, b, mappings[a][x], mappings[b][y]) for a, b, x, y in edges]
        plan = reorder_star_groups(plan, mapped_edges)
        order = citation_order(plan)
        primes = {node: "'" * index for index, node in enumerate(order)}
        locant_score = []
        for level in levels:
            values = tuple(
                value
                for a, b, x, y in level
                for value in (parse_locant(mappings[a][x] + primes[a]), parse_locant(mappings[b][y] + primes[b]))
            )
            locant_score.append((tuple(sorted(values)), values))
        scoped_edges = [(a, b, x + primes[a], y + primes[b]) for a, b, x, y in mapped_edges]
        key = (
            tuple(locant_score),
            _scoped_derivative_key(nodes, mappings, primes),
            render_citation(plan, names, scoped_edges),
        )
        choices.append((key, plan, mappings))
    if not choices:
        raise ValueError("branched spiro graph has no complete citation plan")
    _, plan, mappings = min(choices, key=lambda item: item[0])
    return plan, mappings


def _relabel_parts(parts, mapping):
    """Move atom-owned operations together; component name internals stay local."""

    def locant(value):
        base, sep, annotation = str(value).partition("lambda^")
        return mapping.get(base, base) + sep + annotation

    for attribute in (
        "substituents",
        "a_prefixes",
        "principal_suffix_modifiers",
        "front_modifier_items",
        "unsaturations",
    ):
        setattr(
            parts,
            attribute,
            [replace(item, locants=[locant(v) for v in item.locants]) for item in getattr(parts, attribute)],
        )
    if parts.principal_group:
        parts.principal_group = replace(
            parts.principal_group, locants=[locant(v) for v in parts.principal_group.locants]
        )
    parts.hydro_operations = [
        replace(item, locants=tuple(locant(v) for v in item.locants)) for item in parts.hydro_operations
    ]
    parts.indicated_hydrogens = [locant(v) for v in parts.indicated_hydrogens]
    parts.stereo_features = [(locant(v), stereo) for v, stereo in parts.stereo_features]
    parts.attachment_locant = locant(parts.attachment_locant)
    parts.parent_charges = [replace(item, locant=locant(item.locant)) for item in parts.parent_charges]
    parts.front_modifier_locants = [locant(v) if v is not None else None for v in parts.front_modifier_locants]
    for attribute in (
        "parent_atom_ids_by_locant",
        "parent_atom_symbols_by_locant",
        "parent_atom_charges_by_locant",
        "parent_atom_isotopes_by_locant",
    ):
        setattr(parts, attribute, {locant(k): v for k, v in getattr(parts, attribute).items()})
    for attribute in ("parent_bond_orders_by_locants", "parent_bond_ids_by_locants"):
        setattr(
            parts,
            attribute,
            {tuple(locant(v) for v in edge): value for edge, value in getattr(parts, attribute).items()},
        )
    parts.elided_substituent_locants = {locant(v) for v in parts.elided_substituent_locants}
    parts.name_atom_bindings = [
        replace(binding, locants=tuple(locant(v) for v in binding.locants)) for binding in parts.name_atom_bindings
    ]
    # A double bond crossing the numbering origin is cited at n, not at 1.
    inverse_bonds = {bond: edge for edge, bond in parts.parent_bond_ids_by_locants.items()}
    for item in parts.unsaturations:
        if item.bond_ids and all(str(v).isdigit() for v in parts.parent_atom_ids_by_locant):
            item.locants = []
            for bond in item.bond_ids:
                if bond in inverse_bonds:
                    a, b = sorted(map(int, inverse_bonds[bond]))
                    item.locants.append(str(b if a == 1 and b == parts.parent_length else a))


def _restore_hw_parent(parts):
    from .hantzsch_widman import hw_name

    if not parts.a_prefixes or not parts.is_ring or parts.is_bicycle or parts.is_polycycle or parts.is_spiro:
        return
    if any(order != 1 for order in parts.parent_bond_orders_by_locants.values()):
        return
    hetero = [(int(locant), symbol) for locant, symbol in parts.parent_atom_symbols_by_locant.items() if symbol != "C"]
    name = hw_name(parts.parent_length, True, hetero)
    if name is None:
        return
    parts.retained_name = name
    if parts.parent_hydride:
        parts.parent_hydride = replace(parts.parent_hydride, parent_name=name)
    parts.a_prefixes = []


def _unit_replacement_name(parts, name):
    if (
        not parts.a_prefixes
        or not parts.parent_hydride
        or parts.parent_hydride.kind not in {"spiro", "dispiro", "polyspiro"}
    ):
        return name
    from .assembly_spiro import _prepend_spiro_prefixes, _side_replacement_prefixes

    prefixes = [prefix.replace("'", "") for prefix in _side_replacement_prefixes(parts)]
    return _prepend_spiro_prefixes(name, prefixes)


def _component_citation(name, *, first=False):
    match = re.match(r"^(\d+(?:,\d+)*)-(.+)$", name)
    if match is None or re.match(r"(?:di|tri|tetra|penta|hexa|hepta|octa)?hydro", match[2]):
        return name
    if first and "," not in match[1]:
        return name
    return "[" + match[1] + "]" + match[2]


def _spiro_indicated_hydrogen(parts, junctions):
    """A spiro union blocks a parent pi bond; its other end can require H."""
    from .name_operations import HydroOperation

    operations = []
    for item in parts.hydro_operations:
        locants = set(item.locants)
        blocked = locants & junctions
        if item.operation_kind == "additive_hydrogen" and locants and locants <= junctions:
            continue
        if item.operation_kind == "additive_hydrogen" and len(locants) == 2 and len(blocked) == 1:
            if any(set(edge) == locants and order == 1 for edge, order in parts.parent_bond_orders_by_locants.items()):
                remaining = next(iter(locants - blocked))
                operations.append(
                    HydroOperation(
                        "indicated_hydrogen",
                        locants=(remaining,),
                        atom_ids=(parts.parent_atom_ids_by_locant[remaining],),
                        reason="The completed spiro skeleton blocks the adjacent parent pi bond (P-24.3.2).",
                    )
                )
                continue
        operations.append(item)
    parts.hydro_operations = operations
    from .assembly_spiro import _refresh_component_bindings

    _refresh_component_bindings(parts, {"hydro"})


def scope_branched_spiro(parts, sides):
    from .assembly_spiro import _prime_central_spiro_parts, _rescope_spiro_side, spiro_component_sort_key

    nodes = [(parts, None)]
    edges = []

    def collect(parent, children):
        for side in children:
            index = len(nodes)
            nodes.append((side.side_parts, side))
            edges.append((parent, index, side.parent_locant, side.side_locant))
            collect(index, spiro_children(side))

    collect(0, sides)
    nodes = [(p if i == 0 else deepcopy(p), side) for i, (p, side) in enumerate(nodes)]
    for p, _ in nodes:
        _restore_hw_parent(p)
    neighbors = defaultdict(list)
    for a, b, x, y in edges:
        neighbors[a].append((b, x, y))
        neighbors[b].append((a, y, x))
    centers = [i for i in neighbors if len(neighbors[i]) > 2]
    center = centers[0] if len(centers) == 1 and len(neighbors[centers[0]]) == len(nodes) - 1 else None
    from .assembly_spiro import _retire_parent_junction_indicated_hydrogen, spiro_assembly_from_parts

    names = []
    for i, (p, side) in enumerate(nodes):
        if side is None:
            local = deepcopy(p)
            local.substituents = []
            local.principal_group = None
            projected = spiro_assembly_from_parts(local, neighbors[i][0][1])
            if projected is None:
                raise ValueError("branched spiro root cannot project its parent hydride")
            names.append(p.retained_name if p.retained_name and not p.hydro_operations else projected.side_parent_name)
        else:
            names.append(
                p.retained_name
                if p.a_prefixes == [] and p.retained_name and not p.hydro_operations
                else side.side_parent_name
            )
    names = [_unit_replacement_name(p, name) for (p, _), name in zip(nodes, names)]
    groups = defaultdict(list)
    for leaf, central_locant, leaf_locant in neighbors.get(center, []):
        groups[names[leaf]].append((leaf, central_locant, leaf_locant))
    sorted_names = sorted(groups, key=spiro_component_sort_key)
    candidate_maps = [_numbering_permutations(p) for p, _ in nodes]
    leaf_maps = {}
    if center is not None:
        for i, (p, _) in enumerate(nodes):
            if i != center:
                junction = neighbors[i][0][1]
                leaf_maps[i] = min(
                    candidate_maps[i],
                    key=lambda mapping, p=p, junction=junction: (
                        parse_locant(mapping[junction]),
                        _derivative_key(p, mapping),
                    ),
                )
    if center is None:
        preliminary, tree_maps = _number_tree_units(nodes, names, edges, candidate_maps)
    maps = []
    for i, (p, side) in enumerate(nodes):
        candidates = candidate_maps[i]
        if not candidates:
            raise ValueError("spiro component has no complete numbered graph")
        if center is None:
            maps.append(tree_maps[i])
            continue
        elif i == center:

            def key(mapping, p=p):
                ordered = tuple(tuple(sorted(parse_locant(mapping[x]) for _, x, _ in groups[n])) for n in sorted_names)
                return ordered, _star_derivative_key(nodes, center, groups, sorted_names, mapping, leaf_maps)
        else:
            junction = neighbors[i][0][1]

            def key(mapping, p=p, junction=junction):
                return parse_locant(mapping[junction]), _derivative_key(p, mapping)

        selected = min(candidates, key=key)
        maps.append(selected)
    for (p, _), selected in zip(nodes, maps):
        _relabel_parts(p, selected)
    edges = [(a, b, maps[a][x], maps[b][y]) for a, b, x, y in edges]
    neighbors.clear()
    for a, b, x, y in edges:
        neighbors[a].append((b, x, y))
        neighbors[b].append((a, y, x))
    for i, (p, side) in enumerate(nodes):
        if side is None:
            _spiro_indicated_hydrogen(p, {x for _, x, _ in neighbors[i]})
            continue
        local = deepcopy(p)
        _spiro_indicated_hydrogen(local, {x for _, x, _ in neighbors[i]})
        _retire_parent_junction_indicated_hydrogen(local, {x for _, x, _ in neighbors[i]})
        local.substituents = [item for item in local.substituents if item.spiro is None]
        projected = spiro_assembly_from_parts(local, maps[i][side.side_locant])
        if projected is None:
            raise ValueError("branched spiro component cannot project its numbered operations")
        if local.a_prefixes and local.parent_hydride and local.parent_hydride.kind in {"spiro", "dispiro", "polyspiro"}:
            # P-24.7.4(a): replacement belongs to the monocyclic unit.
            unit_name = _unit_replacement_name(local, projected.side_parent_name)
            local.a_prefixes = []
            projected = replace(projected, side_parent_name=unit_name, side_parts=local, side_prefixes=())
        for binding_index, binding in enumerate(parts.name_atom_bindings):
            if binding.role == "spiro_substituent" and binding.term == side.side_parent_name:
                parts.name_atom_bindings[binding_index] = replace(binding, term=projected.side_parent_name)
        nodes[i] = (
            p,
            replace(
                projected, parent_locant=side.parent_locant, continuation=side.continuation, branches=side.branches
            ),
        )
        names[i] = projected.side_parent_name
    groups = defaultdict(list)
    for leaf, central_locant, leaf_locant in neighbors.get(center, []):
        groups[names[leaf]].append((leaf, central_locant, leaf_locant))
    citation = None
    if center is None:
        from .spiro_tree_citation import citation_order, relabel_citation, reorder_star_groups

        citation = reorder_star_groups(preliminary, edges)
        order = citation_order(citation)
        grouped_ids = []
    else:
        ordered_groups = sorted(groups, key=spiro_component_sort_key)
        groups = [
            sorted(groups[key], key=lambda item: (parse_locant(item[1]), parse_locant(item[2])))
            for key in ordered_groups
        ]
        grouped_ids = [tuple(item[0] for item in group) for group in groups]
        if len(groups) == 1:
            grouped_ids.insert(0, (center,))
        else:
            grouped_ids.insert(1, (center,))
        order = [i for group in grouped_ids for i in group]
        if len(groups) > 1:
            order.remove(center)
            order.insert(1, center)
    indices = {node: index for index, node in enumerate(order)}
    primes = {node: "'" * index for node, index in indices.items()}
    for i, (p, side) in enumerate(nodes):
        if side is None:
            continue
        name = names[i]
        match = re.match(r"^((?:\d+[a-z]?H,)*\d+[a-z]?H)-", name)
        if match:
            for hydrogen in match[1].split(","):
                parts.spiro_indicated_hydrogens.append(hydrogen[:-1] + primes[i])
            name = name[match.end() :]
        name = _component_citation(name, first=indices[i] == 0)
        for binding_index, binding in enumerate(parts.name_atom_bindings):
            if binding.role == "spiro_substituent" and binding.term == names[i]:
                parts.name_atom_bindings[binding_index] = replace(binding, term=name)
        names[i] = name
        nodes[i] = (p, replace(side, side_parent_name=name))
    parts.name_atom_bindings = [
        replace(binding, term=_component_citation(binding.term, first=indices[0] == 0))
        if binding.role == "parent"
        else binding
        for binding in parts.name_atom_bindings
    ]
    layout = SpiroTreeLayout(
        names=tuple(None if i == 0 else names[i] for i in order),
        groups=tuple(tuple(indices[i] for i in group) for group in grouped_ids),
        center=indices[center] if center is not None else -1,
        citation=relabel_citation(citation, indices) if citation is not None else None,
        junctions=tuple((indices[a], indices[b], x + primes[a], y + primes[b]) for a, b, x, y in edges),
    )
    if primes[0]:
        _prime_central_spiro_parts(parts, keep_name_internals=True, prime_scope=primes[0])
    node_ids = {}

    def identify(children):
        for side in children:
            node_ids[id(side)] = next(
                i for i, (p, _) in enumerate(nodes) if p.parent_atom_ids == side.side_parts.parent_atom_ids
            )
            identify(spiro_children(side))

    identify(sides)

    def scope(side, parent):
        i = node_ids[id(side)]
        old_side = side
        side = nodes[i][1]
        parent_locant = maps[parent][old_side.parent_locant]
        return replace(
            _rescope_spiro_side(side, primes[i]),
            parent_prime=primes[parent],
            parent_locant=parent_locant,
            continuation=scope(side.continuation, i) if side.continuation else None,
            branches=tuple(scope(child, i) for child in side.branches),
        )

    result = [scope(side, 0) for side in sides]
    result[0] = replace(result[0], tree_layout=layout)
    return result


def format_branched_spiro(core_name, terminal_e, suffix_str, sides):
    from .assembly_spiro import (
        _format_side_suffixes,
        _merge_principal_and_side_suffixes,
        _merge_terminal_and_side_suffixes,
        _prepend_spiro_prefixes,
        _prime_side_suffixes,
        _spiro_sides_in_order,
    )

    layout = sides[0].tree_layout
    names = [core_name if name is None else name for name in layout.names]
    names = [_component_citation(name, first=i == 0) for i, name in enumerate(names)]

    def group_name(group):
        name = names[group[0]]
        if len(group) > 1:
            return multipliers.complex_(len(group)) + "(" + name + ")"
        return name

    def link(a, b):
        for left, right, x, y in layout.junctions:
            if (left, right) == (a, b):
                return x + "," + y
            if (left, right) == (b, a):
                return y + "," + x
        raise ValueError("missing spiro junction")

    if layout.citation is not None:
        from .spiro_tree_citation import render_citation

        core = render_citation(layout.citation, names, layout.junctions)
    else:
        groups = list(layout.groups)
        first = groups.pop(0)
        text = group_name(first)
        if first != (layout.center,):
            text += (
                "-"
                + ":".join((link(i, layout.center) if i < layout.center else link(layout.center, i)) for i in first)
                + "-"
                + names[layout.center]
            )
            groups.pop(0)
        for group in groups:
            text += "-" + ":".join(link(layout.center, i) for i in group) + "-" + group_name(group)
        opening, closing = ("{", "}") if any("spiro[" in name or "spiro{" in name for name in names) else ("[", "]")
        core = multipliers.basic(len(layout.junctions)) + "spiro" + opening + text + closing
    prefixes, suffixes = [], []
    for side in _spiro_sides_in_order(sides):
        prefixes.extend(side.side_prefixes)
        suffixes.extend(_prime_side_suffixes(side.side_suffixes, side.side_prime))
    if terminal_e and terminal_e != "e":
        core += _merge_terminal_and_side_suffixes(terminal_e, suffixes)
    elif suffixes:
        suffix_str, suffixes = _merge_principal_and_side_suffixes(suffix_str, suffixes)
        core += _format_side_suffixes(suffixes)
    if prefixes:
        core = _prepend_spiro_prefixes(core, prefixes)
    return core, "", suffix_str
