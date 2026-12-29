"""Single-choice control-flow questions with an explicit, complete edge list.

Node identifiers are case sensitive. Postdominance uses paths reaching the
unique exit. Never infer edges from a diagram or infer a graph from options.
"""

import re

from .protocol import TAGS


_NODE = r"[A-Za-z0-9_]{1,24}"
_HEADER = re.compile(
    rf"(?:(?:CFG|control[- ]flow graph|控制流图)\s*[:：]?\s*)?"
    rf"(?:entry\b(?: node\b)?|入口(?:节点)?)\s*(?:is |为|[=:：])?\s*({_NODE})"
    rf"\s*(?:[,，;；.。]|and )\s*(?:only |single |唯一)?"
    rf"(?:exit\b(?: node\b)?|出口(?:节点)?)\s*(?:is |为|[=:：])?\s*({_NODE})"
    rf"\s*[,，.。;；]\s*(?:edges|edge list|边(?:列表|集)?)\s*(?:are |为|[=:：])?\s*",
    re.I,
)
_EDGE = re.compile(rf"({_NODE})\s*(?:->|→)\s*({_NODE})")
_SEPARATOR = re.compile(r"\s*[,，、;；]\s*")
_QUESTION = re.compile(
    r"\s*[.。;；]\s*(?:For postdominance consider paths reaching the exit\. )?"
    r"(?:what is (?:the )?(?:value for )?|find (?:the )?|"
    r"report the following metric: |select the correct result for: |求|请问)?"
    r'\s*(?:"([^"]+)"|([^"]+?))\s*[.。?？]?',
    re.I,
)


def _parse(stem):
    header = _HEADER.match(stem)
    if not header:
        return None
    edges = set()
    position = header.end()
    while edge := _EDGE.match(stem, position):
        if edge.groups() in edges or len(edges) >= 192:
            return None
        edges.add(edge.groups())
        position = edge.end()
        sep = _SEPARATOR.match(stem, position)
        if not sep or not _EDGE.match(stem, sep.end()):
            break
        position = sep.end()
    query = _QUESTION.fullmatch(stem, position)
    if edges and query:
        return (*header.groups(), edges, query[1] or query[2])


def _reaches_all(root, graph):
    seen = set()
    stack = [root]
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(graph[current] - seen)
    return len(seen) == len(graph)


def _dom(root, predecessors):
    """Fixed point of D(v) = {v} union the intersection of D(pred(v))."""
    dom = {v: set(predecessors) for v in predecessors}
    dom[root] = {root}
    changed = True
    while changed:
        changed = False
        for v, parents in predecessors.items():
            if v == root:
                continue
            updated = {v} | set.intersection(*(dom[u] for u in parents))
            if updated != dom[v]:
                dom[v] = updated
                changed = True
    return dom


def _dominance_query(query):
    english = re.fullmatch(
        rf"(strict )?(post[- ]?)?dominator(?:s| set) of (?:node )?({_NODE})",
        query,
        re.I,
    )
    if english:
        qualifier, post, node = english.groups()
        return node, bool(post), "strict" if qualifier else "set"
    immediate = re.fullmatch(
        rf"(?:which node is the )?immediate (post[- ]?)?dominator of (?:node )?({_NODE})",
        query,
        re.I,
    )
    if immediate:
        return immediate[2], bool(immediate[1]), "immediate"
    chinese = re.fullmatch(
        rf"(?:节点)?\s*({_NODE})\s*的(直接|严格)?(后)?支配(?:节点|结点)?(集(?:合)?)?"
        r"(?:是什么|是哪个(?:节点)?|是谁|有哪些)?",
        query,
    )
    if chinese:
        node, qualifier, post, collection = chinese.groups()
        if qualifier == "直接" and not collection:
            return node, bool(post), "immediate"
        if qualifier != "直接" and collection:
            return node, bool(post), "strict" if qualifier else "set"


def _node_set(option):
    if option.startswith("{") and option.endswith("}"):
        option = option[1:-1].strip()
        if not option:
            return frozenset()
    items = re.split(r"\s*[,，、]\s*", option)
    if len(items) == len(set(items)) and all(re.fullmatch(_NODE, v) for v in items):
        return frozenset(items)


def _answer(values, goal, fields, reason):
    if None in values or len(set(values)) != len(values) or goal not in values:
        return None
    return dict(
        answer="ABCDE"[values.index(goal)], topic="cfg", fields=fields, reason=reason
    )


def solve(text: str) -> dict | None:
    if not isinstance(text, str) or len(text) > 8192:
        return None
    parts = re.split(r"(?m)^([A-E])\.[ \t]*", text.strip())
    if parts[1::2] not in (list("ABC"), list("ABCD"), list("ABCDE")):
        return None
    stem = " ".join(parts[0].removeprefix(TAGS["single"]).split())
    parsed = _parse(stem)
    if not parsed:
        return None
    entry, exit_node, edges, query = parsed
    nodes = {v for edge in edges for v in edge}
    if (
        not {entry, exit_node} <= nodes
        or entry == exit_node
        or len(nodes) > 64
        or len({v.lower() for v in nodes}) != len(nodes)
    ):
        return None
    pred = {v: set() for v in nodes}
    succ = {v: set() for v in nodes}
    for u, v in edges:
        succ[u].add(v)
        pred[v].add(u)
    if (
        pred[entry]
        or succ[exit_node]
        or not _reaches_all(entry, succ)
        or not _reaches_all(exit_node, pred)
    ):
        return None

    fields = dict(entry=entry, exit=exit_node, nodes=len(nodes), edges=len(edges))
    options = [re.sub(r"[.。]$", "", value.strip()).strip() for value in parts[2::2]]
    request = _dominance_query(query)
    if request:
        node, post, metric = request
        if node not in nodes:
            return None
        dom = _dom(exit_node, succ) if post else _dom(entry, pred)
        strict = dom[node] - {node}
        label = "postdom" if post else "dom"
        fields.update(node=node, metric=metric, post=post, dominators=sorted(dom[node]))
        if metric == "immediate":
            closest = [v for v in strict if dom[v] == strict]
            if len(closest) != 1 or not set(options) <= nodes:
                return None
            return _answer(
                options,
                closest[0],
                fields,
                f"Strict {label}({node}) = {sorted(strict)}. Closest is {closest[0]}.",
            )
        groups = [_node_set(value) for value in options]
        if any(group is None or not group <= nodes for group in groups):
            return None
        result = strict if metric == "strict" else dom[node]
        return _answer(
            groups,
            frozenset(result),
            fields,
            f"{metric} {label}({node}) = {sorted(result)}",
        )

    if re.fullmatch(
        r"(?:(?:how many|number of) )?nodes (?:with|have) (?:two|2) outgoing edges"
        r"|(?:有)?(?:两|2)条出边的节点(?:数|有多少个)|出度为2的节点(?:数|有多少个)",
        query,
        re.I,
    ):
        matching = sorted(v for v, targets in succ.items() if len(targets) == 2)
        fields.update(metric="outdegree_two", matching=matching)
        reason = f"Nodes with outdegree 2 = {matching}"
    elif re.fullmatch(
        r"(?:(?:how many|number of) )?back edges(?: are there)? \(target dominates source\)"
        r"|回边[（(]目标(?:节点)?支配源(?:节点)?[）)](?:数|有多少条)",
        query,
        re.I,
    ):
        dom = _dom(entry, pred)
        matching = sorted(f"{u}->{v}" for u, v in edges if v in dom[u])
        fields.update(metric="back_edges", matching=matching)
        reason = f"Target dominates source on {matching}"
    else:
        return None
    if all(re.fullmatch(r"[0-9]{1,4}", v) for v in options):
        return _answer(list(map(int, options)), len(matching), fields, reason)
