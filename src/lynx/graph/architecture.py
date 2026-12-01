"""The architecture map: the code graph rolled up to folders and laid out
by the direction of its dependencies.

A node of the map is a folder, a group of folders or a file; an edge from A
to B says that code under A calls, names, inherits from or imports code
under B, with the count of each kind. A view shows the children of one
folder: what lies outside it and talks to it appears at the edges as
context, so a package is never seen cut off from the code around it.

What keeps a view readable:

- Levels. Each child gets a column by its longest chain of dependencies:
  what nothing in the view depends on is at the left, the foundations at the
  right. Most edges then point rightwards, and the few that point back are
  the ones that close a cycle.
- Cycles. Inside a set of children that reach each other, an order that
  leaves the least weight pointing back is picked (Eades, Lin and Smyth's
  greedy order); the edges against it are marked, with their weight, as
  where the cycle could be cut.
- A skeleton. An edge that a longer path already implies is drawn only on
  demand, so the default picture holds the structure and not every link.
- Groups by name. A folder with too many children (202 projects in one
  `src`) groups those that share a dotted name, `X.Net`, `X.Net.Core`,
  `X.Net.Relay` under `Net`, when the names allow it.

Everything here is deterministic: the same graph gives the same view, which
keeps a map stable from one visit to the next.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict

# The relations that make a dependency, and the slot each one counts in.
RELATIONS = ("calls", "uses_type", "inherits", "imports")
_REL_KEY = {"calls": 0, "uses_type": 1, "inherits": 2, "imports": 3, "imports_from": 3}

# Two parts changed by at least this many commits of a normal size are drawn
# as changing together; a commit touching more files than LARGE_COMMIT ties
# nothing (the same rule as the history's co-change).
TOGETHER_MIN = 3
LARGE_COMMIT = 40

# More children than this and a folder groups them by name, if it can.
MAX_CHILDREN = 24
# A dotted prefix shared by this share of a folder's children is left out of
# their labels (`X.Net.Core` shows as `Net.Core`) and is where groups start.
_PREFIX_SHARE = 0.6


def _rel(path: str, root: str):
    """`path` relative to `root` with forward slashes, or None outside it."""
    try:
        rel = os.path.relpath(path, root)
    except ValueError:  # another drive
        return None
    if rel == "." or rel.startswith(".."):
        return None
    return rel.replace("\\", "/")


def _segments(name: str, is_file: bool) -> list:
    stem = os.path.splitext(name)[0] if is_file else name
    return stem.split(".")


def _majority_prefix(seg_lists: list) -> list:
    """The longest dotted prefix shared by most of the names, and by at
    least two, that still leaves something of the names that carry it."""
    prefix: list = []
    need = max(2, math.ceil(_PREFIX_SHARE * len(seg_lists)))
    while True:
        d = len(prefix) + 1
        counts: dict = defaultdict(int)
        for segs in seg_lists:
            if len(segs) > d and segs[:d - 1] == prefix:
                counts[tuple(segs[:d])] += 1
        if not counts:
            return prefix
        best = min(counts, key=lambda t: (-counts[t], t))
        if counts[best] < need:
            return prefix
        prefix = list(best)


def _guessed(d) -> bool:
    """An edge the builder could only guess by name: the map leaves it out
    of its lines and of the code it lists behind a line."""
    return d.get("confidence") == "ambiguous"


class Rollup:
    """The graph of one source, rolled up to files and folders. Built once
    per state of the graph and shared by every view of it."""

    def __init__(self, G, root: str, reached: set | None = None):
        self.root = os.path.normpath(os.path.abspath(str(root)))
        if reached is None:
            # No measured coverage given: what the call graph says the tests reach.
            from ..test_reach import reached_by_tests
            reached = reached_by_tests(G, self.root)
        self.node_file: dict = {}
        self.nodes_by_file: dict = defaultdict(list)
        self.files: dict = {}
        for n, d in G.nodes(data=True):
            f = d.get("file")
            if not f or d.get("kind") == "external":
                continue
            rel = _rel(f, self.root)
            if rel is None:
                continue
            self.node_file[n] = rel
            self.nodes_by_file[rel].append(n)
            info = self.files.setdefault(rel, {"lines": 0, "types": 0, "branches": 0, "functions": 0, "tested": 0})
            if d.get("kind") == "file":
                info["lines"] = int(d.get("end_line") or 0)
            elif d.get("kind") == "class":
                info["types"] += 1
            elif d.get("kind") == "function":
                info["branches"] += int(d.get("branches") or 0)
                info["functions"] += 1
                info["tested"] += n in reached
        # (file, file) -> [calls, uses_type, inherits, imports]. An edge the
        # builder could only guess by name is left out: the map shows what
        # the code says, and counts what it left out.
        self.pairs: dict = {}
        self.guessed = 0
        for u, v, d in G.edges(data=True):
            k = _REL_KEY.get(d.get("relation"))
            if k is None:
                continue
            if _guessed(d):
                self.guessed += 1
                continue
            fu, fv = self.node_file.get(u), self.node_file.get(v)
            if fu is None or fv is None or fu == fv:
                continue
            w = self.pairs.get((fu, fv))
            if w is None:
                w = self.pairs[(fu, fv)] = [0, 0, 0, 0]
            w[k] += 1
        self._build_tree()

    # ------------------------------------------------------------------
    # The tree: folders, groups by name, files
    # ------------------------------------------------------------------

    def _build_tree(self) -> None:
        name = os.path.basename(self.root) or self.root
        self.tree: dict = {"": {"id": "", "name": name, "label": name, "kind": "root",
                                "parent": None, "children": []}}
        for rel in sorted(self.files):
            parts = rel.split("/")
            parent = ""
            for i, part in enumerate(parts[:-1]):
                fid = "/".join(parts[:i + 1])
                if fid not in self.tree:
                    self.tree[fid] = {"id": fid, "name": part, "label": part, "kind": "folder",
                                      "parent": parent, "children": []}
                    self.tree[parent]["children"].append(fid)
                parent = fid
            self.tree[rel] = {"id": rel, "name": parts[-1], "label": parts[-1], "kind": "file",
                              "parent": parent, "children": []}
            self.tree[parent]["children"].append(rel)
        for fid in [k for k, t in self.tree.items() if t["kind"] in ("root", "folder")]:
            self._label_and_group(fid)
        self._sizes("")
        self.chain: dict = {}
        for tid in self.tree:
            c, t = [], tid
            while t is not None:
                c.append(t)
                t = self.tree[t]["parent"]
            self.chain[tid] = tuple(reversed(c))

    def _label_and_group(self, fid: str) -> None:
        node = self.tree[fid]
        kids = list(node["children"])
        segs = {k: _segments(self.tree[k]["name"], self.tree[k]["kind"] == "file") for k in kids}
        folders = [k for k in kids if self.tree[k]["kind"] != "file"]
        prefix = _majority_prefix([segs[k] for k in folders]) if len(folders) >= 2 else []
        for k in folders:
            if prefix and segs[k][:len(prefix)] == prefix and len(segs[k]) > len(prefix):
                self.tree[k]["label"] = ".".join(segs[k][len(prefix):])
        if len(kids) > MAX_CHILDREN:
            self._group(fid, fid, kids, segs, prefix, len(prefix))

    def _group(self, folder: str, parent: str, kids: list, segs: dict, prefix: list, strip: int) -> None:
        """Gather the `kids` of `parent` that share the next dotted segment
        after `prefix` under one group node, when two or more do. A group's
        label leaves out the first `strip` segments, as its members' do."""
        buckets: dict = defaultdict(list)
        for k in kids:
            s = segs[k]
            if len(s) > len(prefix) and s[:len(prefix)] == prefix:
                buckets[s[len(prefix)]].append(k)
        node = self.tree[parent]
        for key in sorted(buckets):
            members = buckets[key]
            if len(members) < 2 or len(members) == len(kids):
                continue
            name = ".".join(prefix + [key])
            gid = f"{folder}/{name}.*" if folder else f"{name}.*"
            label = ".".join((prefix + [key])[strip:])
            self.tree[gid] = {"id": gid, "name": name, "label": label, "kind": "group",
                              "parent": parent, "children": members}
            for m in members:
                self.tree[m]["parent"] = gid
            node["children"] = [c for c in node["children"] if c not in members]
            node["children"].append(gid)
            if len(members) > MAX_CHILDREN:
                self._group(folder, gid, members, segs, prefix + [key], strip)
        node["children"].sort(key=lambda c: (self.tree[c]["kind"] == "file", self.tree[c]["label"].lower(), c))

    def _sizes(self, tid: str) -> tuple:
        t = self.tree[tid]
        keys = ("files", "lines", "types", "branches", "functions", "tested")
        if t["kind"] == "file":
            info = self.files[tid]
            t.update({"files": 1, "lines": info["lines"], "types": info["types"], "branches": info["branches"],
                      "functions": info["functions"], "tested": info["tested"]})
        else:
            sums = [0] * len(keys)
            for c in t["children"]:
                for i, v in enumerate(self._sizes(c)):
                    sums[i] += v
            t.update(dict(zip(keys, sums)))
        return tuple(t[k] for k in keys)

    def files_under(self, tid: str) -> list:
        out, stack = [], [tid]
        while stack:
            t = self.tree[stack.pop()]
            if t["kind"] == "file":
                out.append(t["id"])
            else:
                stack.extend(t["children"])
        return out

    # ------------------------------------------------------------------
    # A view: the children of one container, laid out
    # ------------------------------------------------------------------

    def start(self, tid: str = "") -> str:
        """Where a view of `tid` really starts: a container with a single
        child container shows that child instead, down to the first level
        that divides the code."""
        while True:
            kids = self.tree[tid]["children"]
            if len(kids) == 1 and self.tree[kids[0]]["kind"] != "file":
                tid = kids[0]
            else:
                return tid

    def view(self, tid: str = "") -> dict:
        if tid not in self.tree or self.tree[tid]["kind"] == "file":
            raise KeyError(tid)
        tid = self.start(tid)
        here = self.chain[tid]
        members = set(self.tree[tid]["children"])
        rep: dict = {}

        def rep_of(f: str):
            r = rep.get(f)
            if r is None:
                c = self.chain[f]
                n = 0
                while n < len(here) and n < len(c) and c[n] == here[n]:
                    n += 1
                r = rep[f] = c[n] if n < len(c) else None
            return r

        weights: dict = {}
        for (fa, fb), w in self.pairs.items():
            ra, rb = rep_of(fa), rep_of(fb)
            if ra is None or rb is None or ra == rb:
                continue
            if ra not in members and rb not in members:
                continue
            acc = weights.get((ra, rb))
            if acc is None:
                acc = weights[(ra, rb)] = [0, 0, 0, 0]
            for i in range(4):
                acc[i] += w[i]
        layout = _layout(sorted(members), {k: sum(v) for k, v in weights.items() if k[0] in members and k[1] in members},
                         {m: self.tree[m]["label"] for m in members})
        context = sorted({x for e in weights for x in e} - members)
        out_w, in_w = defaultdict(int), defaultdict(int)
        for (a, b), w in weights.items():
            if a in members and b not in members:
                out_w[b] += sum(w)
            elif b in members and a not in members:
                in_w[a] += sum(w)
        # A hub: a part that many others here lean on.
        users = defaultdict(set)
        for (a, b) in weights:
            users[b].add(a)
        hub_at = max(3, math.ceil(0.25 * len(members)))
        clusters = _clusters(sorted(members), {k: sum(v) for k, v in weights.items()
                                              if k[0] in members and k[1] in members})
        nodes = []
        for m in sorted(members):
            t = self.tree[m]
            nodes.append(self._node(t, col=layout["col"][m], row=layout["row"][m], cycle=layout["cycle"].get(m),
                                    used_by=len(users[m]), hub=len(users[m]) >= hub_at or None,
                                    cluster=clusters.get(m)))
        last = max(layout["col"].values(), default=0)
        sides = {"in": [c for c in context if not out_w[c]], "out": [c for c in context if out_w[c]]}
        for side, items in sides.items():
            col = -1 if side == "in" else last + 1
            weight = in_w if side == "in" else out_w
            for row, c in enumerate(sorted(items, key=lambda c: (-weight[c] - in_w[c] - out_w[c], c))):
                nodes.append(self._node(self.tree[c], col=col, row=row, side=side))
        edges = []
        for (a, b), w in sorted(weights.items()):
            inside = a in members and b in members
            edges.append({"a": a, "b": b, "w": w, "n": sum(w),
                          "back": inside and (a, b) in layout["back"],
                          "skel": (not inside) or (a, b) in layout["skel"] or (a, b) in layout["back"],
                          "ctx": not inside})
        # A container that only leads to its single child is no step of its own.
        crumbs = [{"id": c, "label": self.tree[c]["label"]} for c in here if self.start(c) == c]
        return {"id": tid, "label": self.tree[tid]["label"], "name": self.tree[tid]["name"],
                "crumbs": crumbs, "nodes": nodes, "edges": edges, "cycles": layout["cycles"],
                "relations": list(RELATIONS), "guessed": self.guessed}

    def overlay(self, view_id: str, index: dict) -> dict:
        """The git history of each part of a view (members and context),
        from GitHistory.commit_index: commits ever and in the window, fix
        commits, authors, the bus factor (fewest authors behind 80% of the
        commits), the last change and the lines changed in the window. A
        commit that touched two files of a part counts once for it.

        `together` lists the pairs of parts that the same commits changed,
        whether or not their code is linked: where history ties what the
        code does not."""
        view = self.view(view_id)
        files_of = index["files"]
        commits = index["commits"]
        since = index["since"]
        out = {}
        parts_of: dict = defaultdict(set)
        for n in view["nodes"]:
            ids: set = set()
            lines = 0
            for f in self.files_under(n["id"]):
                ids |= files_of.get(f, set())
                lines += index["lines"].get(f, 0)
            for cid in ids:
                parts_of[cid].add(n["id"])
            if not ids:
                out[n["id"]] = {"commits": 0, "recent": 0, "fixes": 0, "authors": 0, "bus": 0, "last": None,
                                "lines": 0}
                continue
            by_author = defaultdict(int)
            recent = fixes = 0
            last = 0
            for cid in ids:
                ts, author, fix = commits[cid][:3]
                by_author[author] += 1
                recent += ts >= since
                fixes += bool(fix)
                last = max(last, ts)
            covered = bus = 0
            for k in sorted(by_author.values(), reverse=True):
                if covered >= 0.8 * len(ids):
                    break
                covered += k
                bus += 1
            out[n["id"]] = {"commits": len(ids), "recent": recent, "fixes": fixes, "authors": len(by_author),
                            "bus": bus, "last": last, "lines": lines}
        pairs: dict = defaultdict(int)
        small: dict = defaultdict(int)  # part -> its commits that can pair
        for cid, parts in parts_of.items():
            if len(commits[cid]) > 3 and commits[cid][3] > LARGE_COMMIT:
                continue
            for part in parts:
                small[part] += 1
            if len(parts) < 2:
                continue
            ps = sorted(parts)
            for i, a in enumerate(ps):
                for b in ps[i + 1:]:
                    pairs[(a, b)] += 1
        # `share`: of the commits of the less changed of the two, how many
        # changed the other too. Two big parts share commits by chance. A
        # sweep is left out of both counts, as in GitHistory's co-changes.
        together = [{"a": a, "b": b, "n": n,
                     "share": round(n / max(1, min(small[a], small[b])), 2)}
                    for (a, b), n in sorted(pairs.items()) if n >= TOGETHER_MIN]
        return {"id": view["id"], "days": index["days"], "nodes": out, "together": together}

    def _node(self, t: dict, **extra) -> dict:
        d = {"id": t["id"], "label": t["label"], "name": t["name"], "kind": t["kind"],
             "files": t["files"], "lines": t["lines"], "types": t["types"], "branches": t["branches"],
             "functions": t["functions"], "tested": t["tested"],
             "open": t["kind"] != "file"}
        d.update({k: v for k, v in extra.items() if v is not None})
        return d

    # ------------------------------------------------------------------
    # Evidence and details
    # ------------------------------------------------------------------

    def evidence(self, G, a: str, b: str, limit: int = 200) -> dict:
        """Why `a` depends on `b`: the references from code under `a` to code
        under `b`, counted by relation, the first `limit` of them listed."""
        if a not in self.tree or b not in self.tree:
            raise KeyError(a if a not in self.tree else b)
        into = set(self.files_under(b))
        counts = [0, 0, 0, 0]
        rows = []
        for f in sorted(self.files_under(a)):
            for n in self.nodes_by_file[f]:
                for _, m, d in G.out_edges(n, data=True):
                    k = _REL_KEY.get(d.get("relation"))
                    if k is None or _guessed(d) or self.node_file.get(m) not in into:
                        continue
                    counts[k] += 1
                    src, tgt = G.nodes[n], G.nodes[m]
                    rows.append({"rel": RELATIONS[k], "from": src.get("label") or n,
                                 "to": tgt.get("label") or m,
                                 "file": self.node_file[n],
                                 "line": d.get("from_line") or src.get("start_line"),
                                 "to_file": self.node_file[m], "to_line": tgt.get("start_line")})
        rows.sort(key=lambda r: (r["file"], r["line"] or 0, r["rel"], r["to"]))
        return {"a": a, "b": b, "counts": dict(zip(RELATIONS, counts)), "total": sum(counts),
                "refs": rows[:limit], "truncated": len(rows) > limit}

    def details(self, G, tid: str) -> dict:
        """What a node holds: for a file its types, for a folder its largest
        files."""
        t = self.tree[tid]
        out = self._node(t)
        if t["kind"] == "file":
            out["defines"] = sorted(
                ({"label": G.nodes[n].get("label"), "kind": G.nodes[n].get("subkind") or G.nodes[n].get("kind"),
                  "line": G.nodes[n].get("start_line")}
                 for n in self.nodes_by_file[tid] if n in G and G.nodes[n].get("kind") == "class"),
                key=lambda x: (x["line"] or 0, x["label"] or ""))
        else:
            files = sorted(self.files_under(tid), key=lambda f: (-self.files[f]["lines"], f))
            out["largest"] = [{"id": f, "lines": self.files[f]["lines"]} for f in files[:8]]
        return out

    def search(self, q: str, limit: int = 30) -> list:
        q = (q or "").strip().lower()
        if not q:
            return []
        hits = []
        for tid, t in self.tree.items():
            if not tid:
                continue
            name = t["name"].lower()
            if q not in name and q not in tid.lower():
                continue
            rank = 0 if name == q or t["label"].lower() == q else 1 if name.startswith(q) else 2 if q in name else 3
            hits.append((rank, t["kind"] == "file", len(tid), tid))
        hits.sort()
        out = []
        for _, _, _, tid in hits[:limit]:
            t = self.tree[tid]
            out.append({"id": tid, "label": t["label"], "name": t["name"], "kind": t["kind"],
                        **self.place(tid)})
        return out

    def place(self, tid: str) -> dict:
        """Where to show `tid`: the view that holds it as a node, and the
        node to focus there. A container that is its parent's only child
        container is never a node, since the parent opens on it: then the
        view is the container itself."""
        p = self.tree[tid]["parent"]
        if self.start(p) == p:
            return {"view": p, "focus": tid}
        return {"view": self.start(tid), "focus": None}


# ----------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------


def _layout(nodes: list, w: dict, labels: dict) -> dict:
    """Columns, rows, cycles, the edges against the flow and the skeleton
    for a weighted digraph given as {(a, b): weight}."""
    import networkx as nx

    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for (a, b), n in w.items():
        G.add_edge(a, b, w=n)
    cycles, cycle_of, back = [], {}, set()
    for comp in sorted((sorted(c) for c in nx.strongly_connected_components(G) if len(c) > 1),
                       key=lambda c: (-len(c), c)):
        idx = len(cycles)
        order = _cut_order(comp, w)
        pos = {n: i for i, n in enumerate(order)}
        cut = sorted(((a, b) for a in comp for b in comp if (a, b) in w and pos[a] > pos[b]),
                     key=lambda e: (w[e], e))
        back.update(cut)
        cycles.append({"members": comp, "cut": [{"a": a, "b": b, "n": w[(a, b)]} for a, b in cut]})
        for n in comp:
            cycle_of[n] = idx
    dag = nx.DiGraph()
    dag.add_nodes_from(nodes)
    dag.add_edges_from(e for e in w if e not in back)
    depth: dict = {}
    for n in reversed(list(nx.lexicographical_topological_sort(dag))):
        depth[n] = max((depth[m] + 1 for m in dag.successors(n)), default=0)
    top = max(depth.values(), default=0)
    col = {n: top - depth[n] for n in nodes}
    skel = set(nx.transitive_reduction(dag).edges()) if dag.number_of_edges() else set()
    row = _order_rows(nodes, col, w, labels)
    return {"col": col, "row": row, "cycle": cycle_of, "cycles": cycles, "back": back, "skel": skel}


def _clusters(nodes: list, w: dict) -> dict:
    """Groups of parts that are more linked to each other than to the rest
    (Louvain modularity on the undirected weights, seeded so the same graph
    gives the same groups). Numbered by size, largest first; a part alone is
    no group. Where folders do not divide the code, these do."""
    if len(nodes) < 6 or not w:
        return {}
    import networkx as nx
    U = nx.Graph()
    U.add_nodes_from(nodes)
    for (a, b), n in sorted(w.items()):
        prev = U.get_edge_data(a, b, {}).get("weight", 0)
        U.add_edge(a, b, weight=prev + math.log1p(n))
    groups = nx.community.louvain_communities(U, weight="weight", seed=0)
    groups = sorted((sorted(g) for g in groups if len(g) > 1), key=lambda g: (-len(g), g))
    return {n: i for i, g in enumerate(groups) for n in g}


def _cut_order(comp: list, w: dict) -> list:
    """Eades, Lin and Smyth's greedy order of a strongly connected set: the
    weight of the edges pointing back in it is small."""
    left, right = [], []
    rest = set(comp)
    while rest:
        moved = True
        while moved:
            moved = False
            for n in sorted(rest):
                if not any((n, m) in w for m in rest if m != n):
                    right.insert(0, n)
                    rest.discard(n)
                    moved = True
            for n in sorted(rest):
                if not any((m, n) in w for m in rest if m != n):
                    left.append(n)
                    rest.discard(n)
                    moved = True
        if rest:
            best = min(rest, key=lambda n: (-(sum(w.get((n, m), 0) for m in rest)
                                              - sum(w.get((m, n), 0) for m in rest)), n))
            left.append(best)
            rest.discard(best)
    return left + right


def _order_rows(nodes: list, col: dict, w: dict, labels: dict) -> dict:
    """Order each column by the mean height of each node's neighbours in
    the other columns (barycenter sweeps), names breaking ties."""
    cols: dict = defaultdict(list)
    for n in nodes:
        cols[col[n]].append(n)
    for c in cols:
        cols[c].sort(key=lambda n: (labels.get(n, n).lower(), n))
    nbrs: dict = defaultdict(list)
    for (a, b), n in w.items():
        if col[a] != col[b]:
            k = math.log1p(n) / abs(col[a] - col[b])
            nbrs[a].append((b, k))
            nbrs[b].append((a, k))
    order = sorted(cols)
    for sweep in range(8):
        y = {n: i - (len(cols[col[n]]) - 1) / 2 for c in cols for i, n in enumerate(cols[c])}
        for c in (order if sweep % 2 == 0 else list(reversed(order))):
            def bary(n):
                ws = nbrs.get(n)
                if not ws:
                    return y[n]
                return sum(y[m] * k for m, k in ws) / sum(k for _, k in ws)
            cols[c].sort(key=lambda n: (bary(n), labels.get(n, n).lower(), n))
            for i, n in enumerate(cols[c]):
                y[n] = i - (len(cols[c]) - 1) / 2
    return {n: i for c in cols for i, n in enumerate(cols[c])}
