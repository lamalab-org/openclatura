"""Recursive component citation for P-24.7.4(b).

A unit is a connected subtree, never a set of independently rendered names.
Its atom locants keep their scope when the unit is joined to further rings.
"""

from dataclasses import dataclass, replace

from .locants import parse_locant
from .rules import multipliers


@dataclass(frozen=True)
class SpiroCitation:
    node: int | None = None
    groups: tuple[tuple["SpiroCitation", ...], ...] = ()
    # None denotes a path; otherwise the central group's index in a star.
    center: int | None = None

    @property
    def members(self):
        if self.node is not None:
            return frozenset({self.node})
        return frozenset().union(*(item.members for group in self.groups for item in group))


def citation_order(plan):
    if plan.node is not None:
        return [plan.node]
    groups = list(plan.groups)
    if plan.center == 1:
        # The central component is primed immediately after the first member
        # of an initial multiplicative group (P-24.7.2).
        first, central, *rest = groups
        groups = [first[:1], central, first[1:], *rest]
    return [node for group in groups for item in group for node in citation_order(item)]


def relabel_citation(plan, mapping):
    if plan.node is not None:
        return replace(plan, node=mapping[plan.node])
    return replace(
        plan, groups=tuple(tuple(relabel_citation(item, mapping) for item in group) for group in plan.groups)
    )


def connecting_edge(left, right, edges):
    for a, b, x, y in edges:
        if a in left.members and b in right.members:
            return a, b, x, y
        if b in left.members and a in right.members:
            return b, a, y, x
    raise ValueError("spiro citation units have no connecting junction")


def render_citation(plan, names, edges):
    if plan.node is not None:
        return names[plan.node]

    def group_name(group):
        text = render_citation(group[0], names, edges)
        return multipliers.complex_(len(group)) + "(" + text + ")" if len(group) > 1 else text

    def link(left, right, *, prime_order=False):
        a, b, x, y = connecting_edge(left, right, edges)
        if prime_order and x.count("'") > y.count("'"):
            x, y = y, x
        return x + "," + y

    groups = plan.groups
    text = group_name(groups[0])
    if plan.center is None:
        for left, right in zip(groups, groups[1:]):
            text += "-" + link(left[0], right[0]) + "-" + group_name(right)
    else:
        central = groups[plan.center][0]
        if plan.center == 1:
            text += "-" + ":".join(link(item, central, prime_order=True) for item in groups[0])
            text += "-" + group_name(groups[1])
        for group in groups[plan.center + 1 :]:
            text += "-" + ":".join(link(central, item) for item in group) + "-" + group_name(group)
    nested = any(
        item.node is None or "spiro[" in names[item.node] or "spiro{" in names[item.node]
        for group in groups
        for item in group
    )
    opening, closing = ("{", "}") if nested else ("[", "]")
    count = sum(len(group) for group in groups) - 1
    return (multipliers.basic(count) if count > 1 else "") + "spiro" + opening + text + closing


def tree_citation_candidates(names, edges):
    """Reduce a tree through its largest directly nameable spiro units.

    Paths (P-24.6) and central-component stars (P-24.7.1–3) are the
    irreducible citation forms. A reduction keeps every boundary edge, so
    repeated reductions support multiple branching centres and long arms.
    """
    from .assembly_spiro import spiro_component_sort_key

    def name_key(unit):
        order = citation_order(unit)
        indices = {node: i for i, node in enumerate(order)}
        local_edges = [
            (a, b, x + "'" * indices[a], y + "'" * indices[b]) for a, b, x, y in edges if a in indices and b in indices
        ]
        return spiro_component_sort_key(render_citation(unit, names, local_edges))

    def junction_key(left, right):
        a, b, x, y = connecting_edge(left, right, edges)
        x += "'" * citation_order(left).index(a)
        y += "'" * citation_order(right).index(b)
        return parse_locant(x), parse_locant(y), name_key(right)

    def adjacency(units):
        return {
            i: {
                j
                for j in range(len(units))
                if i != j
                and any(
                    (a in units[i].members and b in units[j].members)
                    or (b in units[i].members and a in units[j].members)
                    for a, b, _, _ in edges
                )
            }
            for i in range(len(units))
        }

    def normal(units, adjacent):
        centers = [i for i in adjacent if len(adjacent[i]) == len(units) - 1 and len(units) > 3]
        if centers:
            center = centers[0]
            grouped = {}
            for i, unit in enumerate(units):
                if i != center:
                    # Composite units have their own internal prime scopes;
                    # retain those scopes explicitly instead of multiplying
                    # a textual spelling with embedded absolute primes.
                    key = (name_key(unit), () if unit.node is not None else tuple(sorted(unit.members)))
                    grouped.setdefault(key, []).append(unit)
            groups = [
                tuple(sorted(grouped[key], key=lambda item: junction_key(units[center], item)))
                for key in sorted(grouped)
            ]
            central_index = 0 if len(groups) == 1 else 1
            groups.insert(central_index, (units[center],))
            return [SpiroCitation(groups=tuple(groups), center=central_index)]
        if max(map(len, adjacent.values())) <= 2:
            ends = [i for i in adjacent if len(adjacent[i]) <= 1]
            paths = []
            for start in ends:
                path, previous, current = [], None, start
                while current is not None:
                    path.append(units[current])
                    following = adjacent[current] - ({previous} if previous is not None else set())
                    previous, current = current, next(iter(following), None)
                paths.append(path)
            preferred_names = min(tuple(name_key(x) for x in seq) for seq in paths)
            return [
                SpiroCitation(groups=tuple((item,) for item in path))
                for path in paths
                if tuple(name_key(x) for x in path) == preferred_names
            ]
        return []

    units = [SpiroCitation(node=i) for i in range(len(names))]
    pending_units = [units]
    seen, results = set(), set()
    while pending_units:
        units = pending_units.pop()
        state = frozenset(units)
        if state in seen:
            continue
        seen.add(state)
        if len(seen) > 65536:
            raise ValueError("spiro unit selection exceeds the complete citation search limit")
        adjacent = adjacency(units)
        whole = normal(units, adjacent)
        if whole:
            results.update(whole)
            continue
        candidates = set()
        for i in adjacent:
            if len(adjacent[i]) >= 3:
                candidates.add(frozenset({i} | adjacent[i]))
            # Every maximal path starts at a leaf of the current tree.
            if len(adjacent[i]) == 1:
                pending = [(i, (i,))]
                while pending:
                    current, path = pending.pop()
                    following = adjacent[current] - set(path)
                    if not following:
                        candidates.add(frozenset(path))
                    pending.extend((j, (*path, j)) for j in following)
        ranked = []
        for selected in candidates:
            subunits = [units[i] for i in sorted(selected)]
            for plan in normal(subunits, adjacency(subunits)):
                # Largest spiro system first; at equal size retain the
                # branched preferred system before extending a path.
                rank = (-len(plan.members), plan.center is None)
                ranked.append((rank, selected, plan))
        if not ranked:
            raise ValueError("spiro component graph cannot be reduced to nameable units")
        preferred_size = min(entry[0] for entry in ranked)
        for rank, selected, plan in ranked:
            if rank == preferred_size:
                pending_units.append([unit for i, unit in enumerate(units) if i not in selected] + [plan])
    return results


def reorder_star_groups(plan, edges):
    """Assign primes after numbering without replacing the selected unit.

    Re-electing a longest path after numbering it can reverse that path and
    invalidate the junction-priority decisions made for the unit.
    """
    if plan.node is not None:
        return plan
    groups = tuple(tuple(reorder_star_groups(item, edges) for item in group) for group in plan.groups)
    if plan.center is None:
        return replace(plan, groups=groups)
    central = groups[plan.center][0]
    central_order = citation_order(central)

    def key(item):
        a, b, x, y = connecting_edge(central, item, edges)
        return parse_locant(x + "'" * central_order.index(a)), parse_locant(y + "'" * citation_order(item).index(b))

    return replace(
        plan,
        groups=tuple(group if i == plan.center else tuple(sorted(group, key=key)) for i, group in enumerate(groups)),
    )
