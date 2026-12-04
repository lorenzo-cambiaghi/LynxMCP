"""Why the code is shaped this way: the decisions a repository records, tied
to the code they govern.

Two kinds of record, both kept in the repository itself, so they are
versioned, reviewed and cloned with the code, and git is their audit trail:

- decision files: Markdown records in a decisions folder (docs/decisions,
  docs/adr, doc/adr and the like), one per decision, named `NNNN-title.md`.
  The usual layouts are read: a `Status:` line or a `## Status` section, YAML
  front matter (`status:`, `date:`, `scope:`), `## Context`, `## Decision`,
  `## Consequences`. `lynx decisions add` writes one, so an agent records a
  choice it made where the team will review it: in the next commit.
- inline markers: a comment that starts with `WHY:` or `DECISION:`, in any
  language, with the comment lines that follow it. It governs the function
  or type it sits in, or its file.

What a decision governs: the paths its `Scope:` line (or front matter) names,
and the source files and folders it writes in backticks or links to. A
decision is in force when it is accepted (an inline marker always is) and the
repository's HEAD has it; a proposed one, or one not committed yet, is
background. It needs review when the code it governs has changed in many
commits since its date, and it is stale when a path it governs is gone.

No model reads or writes anything here: files, git and the graph.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional

DECISION_DIRS = ("docs/decisions", "docs/adr", "docs/adrs", "doc/adr", "doc/adrs", "doc/decisions",
                 "docs/architecture/decisions", "doc/architecture/decisions", "architecture/decisions",
                 "adr", "adrs", "decisions")
_RECORD = re.compile(r"^(\d{1,5})[-_ .]+(.+)\.(md|markdown)$", re.I)
_MARKER = re.compile(r"(?:^|\s)(?:#|//+|/\*+|\*|--|;+|<!--)\s*(WHY|DECISION)\s*:\s*(.*?)\s*(?:\*/|-->)?\s*$")
_COMMENT = re.compile(r"^\s*(?:#|//+|/\*+|\*|--|;+|<!--)\s?(.*?)\s*(?:\*/|-->)?\s*$")
_FIELD = re.compile(r"^\s*(?:[-*]\s*)?\**(status|date|scope|files|affects|governs|pinned|superseded[ -]by)\**\s*:\s*(.*)$",
                    re.I)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_SPAN = re.compile(r"`([^`\n]+)`")
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_PATHISH = re.compile(r"^\.{0,2}/?[\w.@-]+(?:/[\w.@-]*)*$")
_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")
_STATUSES = ("accepted", "proposed", "superseded", "deprecated", "rejected", "draft")
# Commits to the governed code after a decision's date that make it worth a
# second look.
REVIEW_COMMITS = 10
MAX_TEXT = 300


@dataclass
class Decision:
    id: str                 # "0003" for a decision file, "path:line" for a marker
    title: str
    status: str             # accepted, proposed, superseded, deprecated, rejected, draft, unknown
    path: str               # the record: a decisions file or a code file, source-relative
    line: int = 1
    kind: str = "file"      # file | inline
    date: Optional[str] = None
    text: str = ""
    scope: list = field(default_factory=list)
    superseded_by: Optional[str] = None
    pinned: bool = False
    committed: bool = True
    # Set by `assess`:
    state: str = ""         # in force | background | needs review | stale | retired
    missing: list = field(default_factory=list)
    commits_since: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------
# reading the records
# ----------------------------------------------------------------------

def _front_matter(lines: list) -> tuple:
    """(fields, the line index after the front matter)."""
    if not lines or lines[0].strip() != "---":
        return {}, 0
    out: dict = {}
    key = None
    for i, raw in enumerate(lines[1:], start=1):
        if raw.strip() == "---":
            return out, i + 1
        m = re.match(r"^([A-Za-z_-]+)\s*:\s*(.*)$", raw)
        if m:
            key = m.group(1).lower()
            value = m.group(2).strip().strip("'\"")
            if value.startswith("[") and value.endswith("]"):
                out[key] = [v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()]
            else:
                out[key] = value
        elif key and raw.strip().startswith("- "):
            prev = out.get(key)
            items = prev if isinstance(prev, list) else ([prev] if prev else [])
            out[key] = items + [raw.strip()[2:].strip().strip("'\"")]
    return {}, 0


def _paths_in(text: str) -> list:
    """Source paths a text names in backticks or links."""
    out = []
    for m in list(_SPAN.finditer(text)) + list(_LINK.finditer(text)):
        v = m.group(1).strip().split("#")[0].split("?")[0]
        if "://" in v or " " in v or not _PATHISH.match(v):
            continue
        if "/" not in v.strip("/") and "." not in v:
            continue  # a bare word in backticks is a name, not a path
        out.append(v)
    return out


def _split(value) -> list:
    if isinstance(value, list):
        return [v for v in value if v]
    return [v.strip().strip("`") for v in re.split(r"[,;]", value or "") if v.strip()]


def _status(value: str) -> tuple:
    """(status, superseded by) from a status text like 'Superseded by 0007'."""
    v = (value or "").strip().strip("*").lower()
    by = None
    m = re.search(r"superseded\s+by\s+\[?(?:adr[- ]?)?(\d{1,5})", v)
    if m:
        by = m.group(1).zfill(4)
    for s in _STATUSES:
        if v.startswith(s) or (s in v.split()[:2] if v else False):
            return s, by
    return ("unknown" if not v else v.split()[0]), by


def parse_record(text: str, rel: str) -> Optional[Decision]:
    """A decision file, or None when the name is not `NNNN-title.md`."""
    name = os.path.basename(rel)
    m = _RECORD.match(name)
    if not m:
        return None
    number = m.group(1).zfill(4)
    lines = text.splitlines()
    front, start = _front_matter(lines)
    title = (front.get("title") or "").strip()
    fields: dict = {k: v for k, v in front.items()}
    sections: dict = {}
    current = None
    for raw in lines[start:]:
        h = _HEADING.match(raw)
        if h:
            heading = h.group(2).strip()
            if len(h.group(1)) == 1 and not title:
                title = heading
                current = None
                continue
            current = heading.lower()
            sections.setdefault(current, [])
            continue
        f = _FIELD.match(raw)
        if f and current in (None, "status", "metadata"):
            key = f.group(1).lower().replace(" ", "-")
            fields.setdefault(key, f.group(2).strip())
            continue
        if current is not None:
            sections[current].append(raw)
    title = re.sub(r"^(?:adr[- ]?)?\d{1,5}[.:)\s-]+\s*", "", title, flags=re.I).strip() or \
        m.group(2).replace("-", " ").replace("_", " ").strip()
    status_text = fields.get("status") or next((ln.strip() for ln in sections.get("status", []) if ln.strip()), "")
    status, by = _status(status_text)
    by = by or (_status("superseded by " + fields["superseded-by"])[1] if fields.get("superseded-by") else None)
    if by and status != "superseded":
        status = "superseded"
    date = None
    for v in (fields.get("date"), status_text):
        d = _DATE.search(str(v or ""))
        if d:
            date = d.group(1)
            break
    body = next((sections[k] for k in ("decision", "decision outcome", "the decision") if k in sections), None)
    if body is None:
        body = next((v for k, v in sections.items() if k not in ("status", "context", "metadata")), [])
    paragraph = []
    for raw in body:
        if not raw.strip():
            if paragraph:
                break
            continue
        paragraph.append(raw.strip())
    decision_text = " ".join(paragraph)
    if len(decision_text) > MAX_TEXT:
        decision_text = decision_text[:MAX_TEXT - 3].rsplit(" ", 1)[0] + "..."
    scope = []
    for key in ("scope", "files", "affects", "governs"):
        scope += _split(fields.get(key))
    scope += [p for p in _paths_in(text) if p not in scope]
    pinned = str(fields.get("pinned", "")).strip().lower() in ("yes", "true", "1")
    return Decision(id=number, title=title, status=status, path=rel, kind="file", date=date,
                    text=decision_text, scope=scope, superseded_by=by, pinned=pinned)


def markers_in(text: str, rel: str) -> list:
    """The `WHY:` / `DECISION:` comments of a code file, each with the
    comment lines that follow it."""
    out = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = _MARKER.search(lines[i])
        if not m:
            i += 1
            continue
        words = [m.group(2)] if m.group(2) else []
        j = i + 1
        while j < len(lines):
            c = _COMMENT.match(lines[j])
            if not c or not c.group(1).strip() or _MARKER.search(lines[j]):
                break
            words.append(c.group(1).strip())
            j += 1
        sentence = " ".join(words).strip()
        if sentence:
            if len(sentence) > MAX_TEXT:
                sentence = sentence[:MAX_TEXT - 3].rsplit(" ", 1)[0] + "..."
            title = re.split(r"(?<=[.!?])\s", sentence, maxsplit=1)[0]
            out.append(Decision(id=f"{rel}:{i + 1}", title=title, status="accepted", path=rel, line=i + 1,
                                kind="inline", text=sentence, scope=[rel]))
        i = j
    return out


def _git(root: str, *args) -> Optional[str]:
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except FileNotFoundError:
        return None
    return r.stdout if r.returncode == 0 else None


def decision_dirs(root: str) -> list:
    return [d for d in DECISION_DIRS if os.path.isdir(os.path.join(root, d))]


def read_decisions(root: str, *, code_files: Optional[Iterable[str]] = None) -> list:
    """Every decision of the source at `root`: the decision files of its
    decisions folders, and the markers of its code. `code_files` (source-
    relative) limits the scan for markers; by default git finds them in the
    tracked files, and nothing is scanned outside git."""
    root = os.path.normpath(os.path.abspath(root))
    out: list = []
    tracked = _git(root, "ls-files", "-z")
    tracked_set = set(tracked.split("\0")) if tracked is not None else None
    for d in decision_dirs(root):
        for dirpath, dirs, files in os.walk(os.path.join(root, d)):
            dirs.sort()  # name order on every file system, as Windows lists them
            for name in sorted(files):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, root).replace("\\", "/")
                try:
                    with open(full, encoding="utf-8", errors="replace") as fh:
                        rec = parse_record(fh.read(), rel)
                except OSError:
                    continue
                if rec is None:
                    continue
                if tracked_set is not None:
                    rec.committed = rel in tracked_set and not _dirty(root, rel)
                out.append(rec)
    if code_files is None:
        found = _git(root, "grep", "-I", "-n", "-E", r"(WHY|DECISION)[[:space:]]*:", "--", ".")
        code_files = sorted({ln.split(":", 1)[0] for ln in (found or "").splitlines() if ":" in ln})
        code_files = [f for f in code_files if not f.lower().endswith((".md", ".markdown", ".rst", ".txt"))]
    for rel in code_files:
        try:
            with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        for rec in markers_in(text, rel):
            if tracked_set is not None:
                rec.committed = rel in tracked_set
            out.append(rec)
    return out


def _dirty(root: str, rel: str) -> bool:
    status = _git(root, "status", "--porcelain", "--", rel)
    return bool(status and status.strip())


# ----------------------------------------------------------------------
# what they govern, and their state
# ----------------------------------------------------------------------

def _norm_scope(entry: str) -> str:
    return entry.replace("\\", "/").strip().lstrip("./").rstrip("/") if entry not in ("/", ".") else ""


def governs(decision: Decision, rel: str, symbols: Iterable[str] = ()) -> bool:
    """Whether `decision` governs the source file `rel` (or one of its
    `symbols`)."""
    rel = rel.replace("\\", "/")
    if decision.kind == "inline":
        return decision.path == rel
    names = {s.lower() for s in symbols}
    for entry in decision.scope:
        s = _norm_scope(entry)
        if not s:
            continue
        if rel == s or rel.startswith(s + "/"):
            return True
        if names and s.lower().rstrip("()") in names:
            return True
    return False


def assess(decisions: list, root: str, *, history=None, now: Optional[float] = None) -> list:
    """Each decision's state: retired (superseded, deprecated, rejected),
    background (proposed or not committed), stale (a path it governs is
    gone), needs review (the code it governs changed in REVIEW_COMMITS
    commits or more since its date), in force."""
    now = now or time.time()
    index = None  # the history's commits per file, read once for all of them
    for d in decisions:
        d.missing = []
        if d.kind == "file":
            for entry in d.scope:
                s = _norm_scope(entry)
                if s and ("/" in s or "." in s) and not os.path.exists(os.path.join(root, s)):
                    d.missing.append(entry)
        if d.status in ("superseded", "deprecated", "rejected"):
            d.state = "retired"
        elif d.status not in ("accepted",) or not d.committed:
            d.state = "background"
        elif d.missing:
            d.state = "stale"
        else:
            d.state = "in force"
            if history is not None and d.kind == "file" and d.date:
                if index is None:
                    index = history.commit_index(days=1)
                d.commits_since = _commits_since(index, d)
                if d.commits_since >= REVIEW_COMMITS:
                    d.state = "needs review"
    return decisions


def _commits_since(index: dict, d: Decision) -> int:
    try:
        since = time.mktime(time.strptime(d.date, "%Y-%m-%d"))
    except (TypeError, ValueError):
        return 0
    commits = index["commits"]
    ids = set()
    for path, cids in index["files"].items():
        if any(path == _norm_scope(e) or path.startswith(_norm_scope(e) + "/") for e in d.scope if _norm_scope(e)):
            ids |= {c for c in cids if commits[c][0] > since + 86400}
    return len(ids)


def for_file(decisions: list, rel: str, symbols: Iterable[str] = ()) -> list:
    """The decisions in force (or needing review) that govern a file,
    pinned first, then the newest."""
    live = [d for d in decisions if d.state in ("in force", "needs review") and governs(d, rel, symbols)]
    return sorted(live, key=lambda d: (not d.pinned, d.kind != "file", -(int(d.id) if d.id.isdigit() else 0)))


def search(decisions: list, words: str) -> list:
    """Decisions whose title, text or scope share words with `words`, the
    most shared first."""
    want = {w for w in re.findall(r"[a-z0-9_]{3,}", words.lower())}
    scored = []
    for d in decisions:
        have = set(re.findall(r"[a-z0-9_]{3,}", f"{d.title} {d.text} {' '.join(d.scope)}".lower()))
        n = len(want & have)
        if n:
            scored.append((n, d))
    scored.sort(key=lambda x: (-x[0], x[1].id))
    return [d for _n, d in scored]


# ----------------------------------------------------------------------
# recording one
# ----------------------------------------------------------------------

def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s[:60].rstrip("-") or "decision"


def add(root: str, *, title: str, decision: str, context: str = "", consequences: Iterable[str] = (),
        alternatives: Iterable[str] = (), scope: Iterable[str] = (), status: str = "accepted",
        folder: Optional[str] = None, date: Optional[str] = None) -> str:
    """Write a new decision file and return its source-relative path. It is
    background until it is committed: the commit is where it is reviewed."""
    if status not in _STATUSES:
        raise ValueError(f"status must be one of {', '.join(_STATUSES)}")
    if not title.strip() or not decision.strip():
        raise ValueError("a decision needs a title and the decision itself")
    folder = folder or (decision_dirs(root) or ["docs/decisions"])[0]
    full_dir = os.path.join(root, folder)
    os.makedirs(full_dir, exist_ok=True)
    numbers = [int(m.group(1)) for m in (_RECORD.match(n) for n in os.listdir(full_dir)) if m]
    number = (max(numbers) + 1) if numbers else 1
    name = f"{number:04d}-{_slug(title)}.md"
    lines = [f"# {title.strip()}", "", f"Status: {status}", f"Date: {date or time.strftime('%Y-%m-%d')}"]
    scope = [s for s in scope if s]
    if scope:
        lines.append("Scope: " + ", ".join(scope))
    if context.strip():
        lines += ["", "## Context", "", context.strip()]
    lines += ["", "## Decision", "", decision.strip()]
    alternatives = [a for a in alternatives if a]
    if alternatives:
        lines += ["", "## Alternatives", ""] + [f"- {a}" for a in alternatives]
    consequences = [c for c in consequences if c]
    if consequences:
        lines += ["", "## Consequences", ""] + [f"- {c}" for c in consequences]
    path = os.path.join(full_dir, name)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return os.path.relpath(path, root).replace("\\", "/")


def line_for(d: Decision) -> str:
    """One line naming a decision, for the hook and the tool."""
    where = f"{d.id}" if d.kind == "file" else f"{d.path}:{d.line}"
    when = f", {d.date}" if d.date else ""
    pin = ", pinned" if d.pinned else ""
    review = f", needs review ({d.commits_since} commits since)" if d.state == "needs review" else ""
    return f"{where} {d.title!r} ({d.status}{when}{pin}{review})"


# ----------------------------------------------------------------------
# the answer of `why` and `lynx decisions`
# ----------------------------------------------------------------------

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def _order(d: Decision):
    return (not d.pinned, d.kind != "file", d.id)


def _under(d: Decision, folder: str) -> bool:
    """Whether a decision governs anything in `folder`, or all of it."""
    if d.kind == "inline":
        return d.path.startswith(folder + "/")
    for entry in d.scope:
        s = _norm_scope(entry)
        if s and (s == folder or s.startswith(folder + "/") or folder.startswith(s + "/")):
            return True
    return False


def why(root: str, target: str = "", *, history=None, G=None, decisions: Optional[list] = None) -> dict:
    """The decisions about `target`: a file or folder of the source (those
    that govern it), a symbol (the comments inside it and the decisions of
    its file or naming it), or words (the decisions that share them). With
    no target, the state of them all."""
    root = os.path.normpath(os.path.abspath(root))
    recs = decisions if decisions is not None else assess(read_decisions(root), root, history=history)
    t = (target or "").replace("\\", "/").strip().strip("/")
    counts: dict = {}
    for d in recs:
        counts[d.state] = counts.get(d.state, 0) + 1
    out: dict = {"target": t or ".", "counts": counts, "total": len(recs),
                 "folders": decision_dirs(root)}
    if not t or t == ".":
        out["mode"] = "overview"
        for state, key in (("in force", "in_force"), ("needs review", "needs_review"), ("stale", "stale")):
            out[key] = [d.as_dict() for d in sorted((d for d in recs if d.state == state), key=_order)][:30]
        return out
    full = os.path.join(root, t)
    if os.path.exists(full):
        out["mode"] = "path"
        if os.path.isdir(full):
            hits = [d for d in recs if _under(d, t) or governs(d, t + "/")]
        else:
            hits = [d for d in recs if governs(d, t)]
    elif G is not None and _IDENT.match(t):
        out["mode"] = "symbol"
        short = t.rsplit(".", 1)[-1]
        places = []
        for _n, data in G.nodes(data=True):
            if data.get("kind") in ("function", "class") and data.get("file") and (
                    data.get("label") == short or data.get("label") == t):
                try:
                    rel = os.path.relpath(data["file"], root).replace("\\", "/")
                except ValueError:
                    continue
                if not rel.startswith(".."):
                    places.append((rel, data.get("start_line") or 0, data.get("end_line") or 0))
        out["places"] = [f"{r}:{a}" for r, a, _b in places[:10]]
        hits = []
        for d in recs:
            if d.kind == "inline":
                if any(d.path == r and a <= d.line <= b for r, a, b in places):
                    hits.append(d)
            elif governs(d, "", symbols=[short, t]) or any(governs(d, r) for r, _a, _b in places):
                hits.append(d)
        if not places and not hits:
            out["mode"] = "words"
            hits = search(recs, t)
    else:
        out["mode"] = "words"
        hits = search(recs, t)
    live = [d for d in hits if d.state != "retired"]
    if out["mode"] != "words":
        live.sort(key=_order)
    out["decisions"] = [d.as_dict() for d in live][:20]
    out["retired"] = [d.as_dict() for d in hits if d.state == "retired"][:10]
    return out
