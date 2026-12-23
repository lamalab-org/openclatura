"""Audited P-24.2 descriptors for two or more free spiro unions.

Each biconnected block must be a simple cycle. A depth-first tour of this
cycle tree numbers each atom once and records revisited spiro atoms as
superscripts. Fused/bridged blocks are deliberately left to other engines.
"""

import re
from dataclasses import replace
from itertools import product

from .graph_kernel import adjacency_from_edges, biconnected_edge_components, normalize_edge
from .molecule import Molecule
from .polycycle_topology import RingNumbering, build_ring_numbering
from .rules import multipliers


def descriptor_edges(descriptor: str) -> frozenset[tuple[int, int]]:
    """Reconstruct numbered edges from a fully superscripted spiro descriptor.

    This reads only the descriptor, independently of the traversal that wrote
    it, so a wrong ring closure cannot pass by covering the right atoms alone.
    """
    match = re.fullmatch(r"[a-z]+spiro\[(.+)\]", descriptor)
    if match is None:
        raise ValueError("invalid polyspiro descriptor")
    body = match[1]
    tokens = [re.fullmatch(r"(\d+)(?:\^\{(\d+)\})?", part) for part in body.split(".")]
    if not tokens or any(token is None for token in tokens):
        raise ValueError("invalid polyspiro descriptor")
    first = int(tokens[0][1])
    if first < 2 or tokens[0][2] is not None:
        raise ValueError("invalid terminal spiro ring")
    current = first + 1
    edges = {normalize_edge(i, i + 1) for i in range(1, current)}
    edges.add(normalize_edge(1, current))
    next_locant = current + 1
    spiro = {current}
    for token in tokens[1:]:
        length = int(token[1])
        for _ in range(length):
            edges.add(normalize_edge(current, next_locant))
            current = next_locant
            next_locant += 1
        if token[2] is None:
            target = next_locant
            next_locant += 1
            spiro.add(target)
        else:
            target = int(token[2])
            if target not in spiro:
                raise ValueError("closure does not reference an earlier spiro atom")
        edges.add(normalize_edge(current, target))
        current = target
    if current != first + 1:
        raise ValueError("polyspiro tour does not close")
    return frozenset(edges)


def polyspiro_descriptor_and_numberings(
    mol: Molecule, atoms: set[int], edges: set[tuple[int, int]]
) -> tuple[str, tuple[RingNumbering, ...]] | None:
    """Return the preferred descriptor and all equivalent audited numberings.

    P-24.2.2/3: smallest terminal ring first, then lowest spiro locants,
    then descriptor lengths in citation order, then combined heteroatom
    locants (P-24.2.4.1.2). Functional groups choose among the remaining
    paths in the normal numbering stage.
    """
    if len(edges) - len(atoms) + 1 < 3:
        return None
    blocks = biconnected_edge_components(atoms, edges)
    if len(blocks) < 3:
        return None
    cycles = []
    memberships = {atom: [] for atom in atoms}
    for index, block in enumerate(blocks):
        nodes = {a for edge in block for a in edge}
        adj = adjacency_from_edges(nodes, block)
        if len(block) != len(nodes) or any(len(ns) != 2 for ns in adj.values()):
            return None
        start = min(nodes)
        cycle = [start]
        previous, current = start, min(adj[start])
        while current != start:
            cycle.append(current)
            previous, current = current, next(n for n in adj[current] if n != previous)
        cycles.append(cycle)
        for atom in nodes:
            memberships[atom].append(index)
    if any(len(indices) > 2 for indices in memberships.values()):
        return None  # nonstandard spiro valences need P-24.8
    spiro = {a for a, indices in memberships.items() if len(indices) == 2}
    if len(spiro) != len(blocks) - 1:
        return None
    terminals = [i for i, cycle in enumerate(cycles) if len(set(cycle) & spiro) == 1]
    if not terminals:
        return None
    smallest = min(len(cycles[i]) for i in terminals)
    roots = [i for i in terminals if len(cycles[i]) == smallest]
    # Never choose from a truncated enumeration: it could miss the preferred
    # numbering. The limit bounds highly symmetric, artificial cycle trees.
    if len(roots) * 2 ** len(cycles) > 65536:
        return None
    best_key = None
    best_descriptor = None
    numberings = {}

    def tour(index, start, directions):
        cycle = cycles[index]
        offset = cycle.index(start)
        for step in range(1, len(cycle)):
            atom = cycle[(offset + directions[index] * step) % len(cycle)]
            yield atom
            if atom in spiro:
                other = next(i for i in memberships[atom] if i != index)
                yield from tour(other, atom, directions)
        yield start

    for root in roots:
        entry = next(a for a in cycles[root] if a in spiro)
        for directions in product((1, -1), repeat=len(cycles)):
            root_cycle = cycles[root]
            offset = root_cycle.index(entry)
            visits = [
                root_cycle[(offset + directions[root] * step) % len(root_cycle)] for step in range(1, len(root_cycle))
            ]
            visits.append(entry)
            other = next(i for i in memberships[entry] if i != root)
            visits.extend(tour(other, entry, directions))
            path, locants, lengths, tokens, closures = [], {}, [], [], []
            linking = 0
            for atom in visits:
                repeated = atom in locants
                if not repeated:
                    path.append(atom)
                    locants[atom] = len(path)
                if atom in spiro:
                    lengths.append(linking)
                    closures.append(locants[atom] if repeated else 0)
                    tokens.append(str(linking) + (f"^{{{locants[atom]}}}" if repeated else ""))
                    linking = 0
                else:
                    linking += 1
            spiro_locants = tuple(sorted(locants[a] for a in spiro))
            key = (spiro_locants, tuple(lengths), tuple(closures))
            if best_key is not None and key > best_key:
                continue
            descriptor = multipliers.basic(len(spiro)) + "spiro[" + ".".join(tokens) + "]"
            reconstructed = {normalize_edge(path[a - 1], path[b - 1]) for a, b in descriptor_edges(descriptor)}
            if reconstructed != set(edges):
                continue
            numbering = build_ring_numbering(
                "dispiro" if len(spiro) == 2 else "polyspiro", tuple(lengths), path, edges, mol
            )
            if not numbering.audit_ok:
                continue
            numbering = replace(numbering, spiro_locants=spiro_locants)
            if best_key is None or key < best_key:
                best_key, best_descriptor, numberings = key, descriptor, {}
            numberings[tuple(path)] = numbering
    if not numberings:
        return None
    return best_descriptor, tuple(preferred_spiro_heteroatom_numberings(mol, list(numberings.values())))


def preferred_spiro_heteroatom_numberings(mol: Molecule, numberings: list[RingNumbering]) -> list[RingNumbering]:
    """Apply P-24.2.4.1.2 after the hydrocarbon skeleton has been numbered.

    Compare all heteroatom locants together before considering element
    seniority. Applying only the latter gives 7-oxa-10-aza where the PIN is
    9-oxa-6-aza: (6, 9) precedes (7, 10), regardless of oxygen seniority.
    """
    if not numberings:
        return []
    heteroatoms = {
        atom: mol.atoms[atom].element.hw_priority or 99 for atom in numberings[0].path if not mol.atoms[atom].is_carbon
    }
    if not heteroatoms:
        return numberings

    def key(numbering):
        by_element = {}
        for atom, priority in heteroatoms.items():
            by_element.setdefault(priority, []).append(numbering.atom_to_locant[atom])
        return (
            tuple(sorted(numbering.atom_to_locant[atom] for atom in heteroatoms)),
            tuple(tuple(sorted(by_element[priority])) for priority in sorted(by_element)),
        )

    preferred = min(key(numbering) for numbering in numberings)
    return [numbering for numbering in numberings if key(numbering) == preferred]
