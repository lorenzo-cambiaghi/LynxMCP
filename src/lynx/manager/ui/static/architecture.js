// The architecture map of LynxManager: draws what /api/architecture/view
// returns (laid out by the server) and lets a person walk it. Plain SVG and
// no library, like the rest of the UI.
(function () {
  "use strict";
  var svg = document.getElementById("arch-svg");
  if (!svg) return;
  var cfg = window.LYNX_ARCH || {};
  var NS = "http://www.w3.org/2000/svg";
  var REL = ["calls", "uses_type", "inherits", "imports"];
  var REL_NAME = {calls: "calls", uses_type: "types", inherits: "inheritance", imports: "imports"};
  var W = 196, H = 56, GX = 118, GY = 16;
  var MIN_K = 0.7;  // below this the labels stop being readable
  var BIG = 24;      // a view with more parts draws only the red lines until asked

  var st = {
    source: cfg.source || "", data: null, sel: null, hover: null,
    rels: {calls: true, uses_type: true, inherits: true, imports: true},
    ego: null, lines: null, linesChosen: false, color: "none", ov: {}, t: {x: 0, y: 0, k: 1}, pos: {}, byId: {}, details: {}, box: null
  };
  var world, edgeEls = [], nodeEls = {};

  // -------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------

  function el(tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c];
    });
  }
  function fmt(n) {
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
    if (n >= 1e4) return Math.round(n / 1e3) + "k";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
    return String(n);
  }
  function trunc(s, n) { return s.length > n ? s.slice(0, n - 1) + "…" : s; }
  function sizeLine(n) {
    if (n.kind === "file") return fmt(n.lines) + " lines" + (n.types ? " · " + n.types + (n.types === 1 ? " type" : " types") : "");
    return n.files + (n.files === 1 ? " file" : " files") + " · " + fmt(n.lines) + " lines";
  }
  function weight(e) {
    var n = 0;
    for (var i = 0; i < REL.length; i++) if (st.rels[REL[i]]) n += e.w[i];
    return n;
  }
  function breakdown(w) {
    var parts = [];
    for (var i = 0; i < REL.length; i++) if (w[i]) parts.push(w[i] + " " + REL_NAME[REL[i]]);
    return parts.join(", ");
  }
  function api(path, params) {
    var u = new URL(path, location.origin);
    if (st.source) u.searchParams.set("source", st.source);
    for (var k in params || {}) u.searchParams.set(k, params[k]);
    return fetch(u).then(function (r) {
      if (r.ok) return r.json();
      return r.json().then(function (e) { throw new Error(e.detail || r.statusText); },
                           function () { throw new Error(r.statusText); });
    });
  }
  function status(text) {
    var s = document.getElementById("arch-status");
    s.textContent = text || "";
    s.style.display = text ? "flex" : "none";
  }
  function pageUrl(path, focus) {
    var u = new URL("/architecture", location.origin);
    if (st.source) u.searchParams.set("source", st.source);
    if (path) u.searchParams.set("path", path);
    if (focus) u.searchParams.set("focus", focus);
    return u.pathname + u.search;
  }

  // -------------------------------------------------------------------
  // Loading a view
  // -------------------------------------------------------------------

  function load(path, focus, how, ego) {
    status("Loading the map…");
    return api("/api/architecture/view", {path: path || ""}).then(function (d) {
      // The history of one source is no answer for another.
      if (d.source !== st.ovSource) { st.ov = {}; st.ovp = {}; st.ovSource = d.source; }
      st.data = d; st.source = d.source; st.sel = null; st.hover = null; st.details = {};
      st.byId = {};
      d.nodes.forEach(function (n) { st.byId[n.id] = n; });
      st.ego = ego && st.byId[ego] ? ego : null;
      remember(how, focus);
      if (!st.linesChosen) setLines(d.nodes.filter(function (n) { return !n.side; }).length > BIG ? "red" : "main");
      crumbs();
      draw();
      fit();
      status(d.nodes.length ? null : "Nothing to show here.");
      if (st.ego) { st.sel = {node: st.ego}; restyle(); panel(); }
      else if (focus && st.byId[focus]) select({node: focus}); else panel();
    }).catch(function (e) { status(e.message); });
  }

  // The view, the part in focus and the focus mode go in the address, so the
  // browser's Back walks the same steps.
  function remember(how, focus) {
    if (!how) return;
    var state = {source: st.source || "", path: st.data.id, focus: focus || "", ego: st.ego || ""};
    var u = pageUrl(st.data.id, focus);
    if (st.ego) u += (u.indexOf("?") < 0 ? "?" : "&") + "ego=" + encodeURIComponent(st.ego);
    if (how === "push") history.pushState(state, "", u); else history.replaceState(state, "", u);
  }

  // One part in the middle, what uses it at its left, what it uses at its right.
  function setEgo(id, how) {
    st.ego = id;
    st.sel = id ? {node: id} : null;
    remember(how || "push", id || "");
    crumbs();
    draw();
    fit();
    panel();
  }

  function egoGraph() {
    var ins = [], outs = [];
    st.data.edges.forEach(function (e) {
      var n = weight(e);
      if (!n) return;
      if (e.b === st.ego && e.a !== st.ego) ins.push({id: e.a, n: n});
      if (e.a === st.ego && e.b !== st.ego) outs.push({id: e.b, n: n});
    });
    // A part linked both ways stands on the side of its heavier link; the
    // lighter one is then the line drawn back.
    var inW = {}, outW = {};
    ins.forEach(function (x) { inW[x.id] = x.n; });
    outs.forEach(function (x) { outW[x.id] = x.n; });
    ins = ins.filter(function (x) { return !(outW[x.id] > x.n); });
    outs = outs.filter(function (x) { return !(inW[x.id] >= x.n); });
    var by = function (a, b) { return b.n - a.n || (a.id < b.id ? -1 : 1); };
    ins.sort(by); outs.sort(by);
    var cap = 40, nodes = [], keep = {};
    var put = function (list, col) {
      var row = 0;
      list.slice(0, cap).forEach(function (x) {
        if (keep[x.id]) return;
        keep[x.id] = true;
        nodes.push(Object.assign({}, st.byId[x.id], {col: col, row: row++}));
      });
    };
    nodes.push(Object.assign({}, st.byId[st.ego], {col: 1, row: 0}));
    keep[st.ego] = true;
    put(outs, 2);
    put(ins, 0);
    var edges = st.data.edges.filter(function (e) {
      return (e.a === st.ego || e.b === st.ego) && keep[e.a] && keep[e.b] && weight(e) > 0;
    });
    return {nodes: nodes, edges: edges, more: {in: Math.max(0, ins.length - cap), out: Math.max(0, outs.length - cap)}};
  }

  function crumbs() {
    var nav = document.getElementById("arch-crumbs");
    var c = st.data.crumbs, html = [];
    for (var i = 0; i < c.length; i++) {
      var last = i === c.length - 1;
      if (i) html.push('<span class="text-slate-300">/</span>');
      html.push(last
        ? '<span class="font-semibold text-slate-900 px-1">' + esc(c[i].label) + "</span>"
        : '<a href="#" data-path="' + esc(c[i].id) + '" class="px-1 rounded text-slate-600 hover:text-orange-700 hover:bg-orange-50">' + esc(c[i].label) + "</a>");
    }
    if (st.ego) {
      html.push('<span class="text-slate-300">/</span><span class="px-1.5 py-0.5 rounded bg-orange-50 text-orange-700 font-medium">' +
                "links of " + esc(st.byId[st.ego].label) + '</span><a href="#" data-unego="1" title="Back to the whole folder" ' +
                'class="ml-1 text-slate-400 hover:text-slate-700">\u2715</a>');
    }
    nav.innerHTML = html.join("");
  }

  // -------------------------------------------------------------------
  // Drawing
  // -------------------------------------------------------------------

  function draw() {
    var d = st.data;
    svg.innerHTML = "";
    var defs = el("defs");
    [["n", "#94a3b8"], ["lit", "#334155"], ["back", "#ef4444"], ["ctx", "#cbd5e1"], ["sel", "#f97316"], ["rule", "#9333ea"]].forEach(function (m) {
      var mk = el("marker", {id: "arr-" + m[0], viewBox: "0 0 10 10", refX: "9", refY: "5",
                             markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse", markerUnits: "userSpaceOnUse"});
      mk.appendChild(el("path", {d: "M0,1 L10,5 L0,9 z", fill: m[1]}));
      defs.appendChild(mk);
    });
    svg.appendChild(defs);
    world = el("g", {id: "world"});
    svg.appendChild(world);

    var cols = [], byCol = {};
    var g = st.ego ? egoGraph() : {nodes: d.nodes, edges: d.edges};
    st.pos = {}; nodeEls = {}; edgeEls = [];
    g.nodes.forEach(function (n) {
      if (!byCol[n.col]) { byCol[n.col] = []; cols.push(n.col); }
      byCol[n.col].push(n);
    });
    cols.sort(function (a, b) { return a - b; });
    GX = st.ego ? 190 : cols.length > 8 ? 64 : 118;
    cols.forEach(function (c, i) {
      var list = byCol[c].sort(function (a, b) { return a.row - b.row; });
      list.forEach(function (n) {
        st.pos[n.id] = {x: i * (W + GX), y: (n.row - (list.length - 1) / 2) * (H + GY)};
      });
      var side = st.ego ? null : list[0].side;
      if (st.ego && c !== 1) {
        var more = c === 0 ? g.more.in : g.more.out;
        world.appendChild(el("text", {x: i * (W + GX), y: st.pos[list[0].id].y - 12, class: "colcap"},
                             (c === 0 ? "Uses it" : "It uses") + (more ? " (the first 40; " + more + " more in the panel)" : "")));
      } else if (side) {
        var top = st.pos[list[0].id].y;
        world.appendChild(el("text", {x: i * (W + GX), y: top - 12, class: "colcap"},
                             side === "in" ? "Outside, using it" : "Outside, used by it"));
      }
    });

    var edges = el("g"), hits = el("g"), nodes = el("g");
    var tog = el("g", {id: "arch-tog"});
    world.appendChild(tog); world.appendChild(edges); world.appendChild(hits); world.appendChild(nodes);
    g.edges.forEach(function (e) {
      var dpath = edgePath(e);
      // In the focus view a line running right to left goes against its sides: a cycle with the part in focus.
      var back = st.ego ? st.pos[e.a].x > st.pos[e.b].x : e.back;
      var p = el("path", {d: dpath, class: "edge" + (back ? " back" : "") + (e.ctx ? " ctx" : "") + (e.rule ? " rule" : "")});
      var h = el("path", {d: dpath, class: "edge hit", "stroke-width": "10"});
      h.appendChild(el("title", {}, ""));
      h.addEventListener("click", function (ev) { ev.stopPropagation(); select({edge: [e.a, e.b]}); });
      h.addEventListener("mouseenter", function () { hoverEdge(e, true); });
      h.addEventListener("mouseleave", function () { hoverEdge(e, false); });
      edges.appendChild(p); hits.appendChild(h);
      var lab = null;
      if (st.ego) {  // the count beside the other part, where labels do not pile up
        var other = e.a === st.ego ? e.b : e.a, o = st.pos[other], left = o.x < st.pos[st.ego].x;
        var down = e.a === st.ego ? (o.x < st.pos[st.ego].x) : (o.x > st.pos[st.ego].x);  // the line drawn back
        lab = el("text", {x: left ? o.x + W + 8 : o.x - 8, y: o.y + H / 2 + (down ? 14 : -5), class: "elab" + (down ? " back" : ""),
                          "text-anchor": left ? "start" : "end"});
        hits.appendChild(lab);
      }
      edgeEls.push({e: e, p: p, h: h, lab: lab, back: back});
    });
    g.nodes.forEach(function (n) { nodes.appendChild(card(n)); });
    restyle();
    paint();
    drawTogether();
  }

  // -------------------------------------------------------------------
  // Colour by: the bar on top of each card, with its value written beside
  // it (a colour never carries the meaning alone) and a legend
  // -------------------------------------------------------------------

  var BLUES = ["#cce3fd", "#9dc8f7", "#519ced", "#2370cd", "#0f4a96"];
  var GROUPS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"];  // red is the cycles'
  var WARN = "#fbb315";

  function paint() {
    var legend = document.getElementById("arch-ovlegend");
    var mode = st.color;
    var hist = mode === "changes" || mode === "fixes" || mode === "bus" || mode === "hotspot";
    var data = hist ? st.ov[st.data.id] : null;
    if (hist && !data) {
      clearPaint();
      legend.classList.remove("hidden");
      legend.textContent = "Reading the history…";
      overlayFor(st.data.id).then(function () {
        if (st.color === mode) paint();
      }).catch(function (e) { legend.textContent = e.message; });
      return;
    }
    if (hist && !data.available) {
      clearPaint();
      legend.classList.remove("hidden");
      legend.textContent = "No git history for this source: " + data.reason;
      return;
    }
    if (mode === "none") { clearPaint(); legend.classList.add("hidden"); return; }
    var val = function (id) {
      var n = data ? data.nodes[id] : null;
      if (mode === "changes") return n ? n.recent : 0;
      if (mode === "fixes") return n ? n.fixes : 0;
      if (mode === "bus") return n ? n.bus : 0;
      var part = nodeEls[id] && nodeEls[id]._node;
      if (mode === "branches") return part ? part.branches || 0 : 0;
      // the health tool's score: commits in the window x sqrt(1 + branches)
      if (mode === "hotspot") return n && part ? Math.round(n.recent * Math.sqrt(1 + (part.branches || 0))) : 0;
      if (mode === "untested") return part && part.functions ? Math.round(100 * (1 - part.tested / part.functions)) : 0;
      return null;
    };
    var cuts = [];
    if (mode === "untested") cuts = [20, 40, 60, 80];
    else if (mode === "changes" || mode === "fixes" || mode === "branches" || mode === "hotspot") {
      var vs = [];
      for (var id in nodeEls) { var v = val(id); if (v > 0) vs.push(v); }
      vs.sort(function (a, b) { return a - b; });
      cuts = [0.2, 0.4, 0.6, 0.8].map(function (q) { return vs.length ? vs[Math.floor(q * (vs.length - 1))] : 0; });
    }
    var unit = {changes: "changes", fixes: "fixes", branches: "branches", hotspot: "hotspot", untested: "% untested"}[mode];
    for (var key in nodeEls) {
      var g = nodeEls[key], n = g._node, color = null, text = "";
      if (mode === "changes" || mode === "fixes" || mode === "branches" || mode === "hotspot" || mode === "untested") {
        var x = val(key);
        if (x > 0) {
          var step = 0;
          while (step < 4 && x > cuts[step]) step++;
          color = BLUES[step];
          text = mode === "untested" ? x + unit : x + " " + unit;
        }
      } else if (mode === "bus") {
        var o = data.nodes[key];
        if (o && o.commits) {
          text = "bus " + o.bus;
          if (o.bus === 1 && o.commits >= 5) color = WARN;
        }
      } else if (mode === "cluster") {
        if (n.cluster != null) {
          color = n.cluster < GROUPS.length ? GROUPS[n.cluster] : "#94a3b8";
          text = "group " + (n.cluster + 1);
        }
      }
      g._bar.style.display = color ? "block" : "none";
      if (color) g._bar.setAttribute("fill", color);
      g._ov.textContent = text;
    }
    legend.classList.remove("hidden");
    legend.innerHTML = legendHtml(mode, cuts, data);
  }

  function clearPaint() {
    for (var key in nodeEls) { nodeEls[key]._bar.style.display = "none"; nodeEls[key]._ov.textContent = ""; }
  }

  function legendHtml(mode, cuts, data) {
    if (mode === "untested") {
      return '<div class="font-semibold text-slate-700 mb-1">Functions no test reaches</div>' +
             '<div class="mb-1">Share of a part\'s functions that no test function reaches within 4 calls. From the call graph: an inference, no test was run.</div>' +
             ["1-20%", "21-40%", "41-60%", "61-80%", "81-100%"].map(function (r, i) {
               return '<span class="mr-2 whitespace-nowrap"><i class="sw" style="background:' + BLUES[i] + '"></i>' + r + "</span>";
             }).join("");
    }
    if (mode === "changes" || mode === "fixes" || mode === "branches" || mode === "hotspot") {
      var title = {changes: "Commits in the last " + (data ? data.days : 180) + " days",
                   fixes: "Fix commits, by message, all time",
                   branches: "Branches: where the code forks (if, loops, cases, catches, && and ||)",
                   hotspot: "Hotspots: commits in " + (data ? data.days : 180) + " days x \u221a(1 + branches)"}[mode];
      var lo = 1, parts = [];
      for (var i = 0; i < 5; i++) {
        var hi = i < 4 ? cuts[i] : null;
        var range = hi == null ? (lo + " and more") : (hi <= lo ? String(lo) : lo + "-" + hi);
        if (i < 4 && i > 0 && cuts[i] === cuts[i - 1]) continue;
        parts.push('<span class="mr-2 whitespace-nowrap"><i class="sw" style="background:' + BLUES[i] + '"></i>' + esc(range) + "</span>");
        if (hi != null) lo = hi + 1;
      }
      return '<div class="font-semibold text-slate-700 mb-1">' + title + "</div>" + parts.join("") +
             '<div class="text-slate-400 mt-1">No bar: none. A commit touching several files of a part counts once.</div>';
    }
    if (mode === "bus") {
      return '<div class="font-semibold text-slate-700 mb-1">Bus factor</div>' +
             '<div>The fewest authors behind 80% of a part\'s commits.</div>' +
             '<div class="mt-1"><i class="sw" style="background:' + WARN + '"></i>one author, on a part with 5 commits or more</div>';
    }
    if (mode === "cluster") {
      var seen = {};
      st.data.nodes.forEach(function (n) { if (n.cluster != null) seen[n.cluster] = (seen[n.cluster] || 0) + 1; });
      var ks = Object.keys(seen).map(Number).sort(function (a, b) { return a - b; });
      if (!ks.length) return '<div>No clusters: too few parts or links here.</div>';
      return '<div class="font-semibold text-slate-700 mb-1">Clusters of links</div>' +
             '<div class="mb-1">Parts more linked to each other than to the rest, whatever their folders.</div>' +
             ks.map(function (k) {
               var c = k < GROUPS.length ? GROUPS[k] : "#94a3b8";
               return '<span class="mr-2 whitespace-nowrap"><i class="sw" style="background:' + c + '"></i>group ' + (k + 1) + " (" + seen[k] + ")</span>";
             }).join("");
    }
    return "";
  }

  // The view as a file: the drawing at its own size, with its styles inside.
  function exportSvg() {
    if (!st.box) return;
    var b = st.box, pad = 24;
    var clone = svg.cloneNode(true);
    clone.querySelectorAll(".hit").forEach(function (h) { h.remove(); });
    var w = clone.querySelector("#world");
    w.removeAttribute("transform");
    var x = b.x0 - pad, y = b.y0 - pad, width = b.x1 - b.x0 + 2 * pad, height = b.y1 - b.y0 + 2 * pad;
    clone.setAttribute("viewBox", x + " " + y + " " + width + " " + height);
    clone.setAttribute("width", Math.round(width));
    clone.setAttribute("height", Math.round(height));
    clone.setAttribute("xmlns", NS);
    clone.removeAttribute("class");
    var style = document.createElementNS(NS, "style");
    style.textContent = (document.getElementById("arch-style") || {}).textContent || "";
    clone.insertBefore(style, clone.firstChild);
    var bg = el("rect", {x: x, y: y, width: width, height: height, fill: "#ffffff"});
    clone.insertBefore(bg, style.nextSibling);
    var blob = new Blob([new XMLSerializer().serializeToString(clone)], {type: "image/svg+xml"});
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = (st.source + "-" + (st.data.label || "map")).replace(/[^A-Za-z0-9_.-]+/g, "_") + ".svg";
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 0);
  }

  function edgePath(e) {
    var a = st.pos[e.a], b = st.pos[e.b];
    var y1 = a.y + H / 2, y2 = b.y + H / 2, x1, x2, dx;
    if (a.x < b.x) {
      x1 = a.x + W; x2 = b.x - 2;
      dx = Math.max(36, (x2 - x1) / 2);
      return "M" + x1 + "," + y1 + " C" + (x1 + dx) + "," + y1 + " " + (x2 - dx) + "," + y2 + " " + x2 + "," + y2;
    }
    if (a.x === b.x) {  // same column: a loop out on the right
      x1 = a.x + W; x2 = b.x + W + 2;
      dx = 46 + Math.min(80, Math.abs(y2 - y1) / 4);
      return "M" + x1 + "," + y1 + " C" + (x1 + dx) + "," + y1 + " " + (x2 + dx) + "," + y2 + " " + x2 + "," + y2;
    }
    // against the flow: leaves from the left side, comes in on the right, bowed below
    x1 = a.x; x2 = b.x + W + 2;
    dx = Math.max(36, (x1 - x2) / 2);
    var bow = 26;
    return "M" + x1 + "," + y1 + " C" + (x1 - dx) + "," + (y1 + bow) + " " + (x2 + dx) + "," + (y2 + bow) + " " + x2 + "," + y2;
  }

  function card(n) {
    var p = st.pos[n.id];
    var cls = "node k-" + n.kind + (n.side ? " ctx" : "") + (n.cycle != null ? " cyc" : "");
    var g = el("g", {class: cls, transform: "translate(" + p.x + "," + p.y + ")"});
    var tip = (n.side ? "Outside this folder: " : "") + n.name + "\n" + sizeLine(n) +
              (n.used_by ? "\nUsed by " + n.used_by + " other parts here" + (n.hub ? " (a hub)" : "") : "") +
              (n.cycle != null ? "\nIn a cycle" : "") + (n.open ? "\nDouble-click to open" : "");
    g.appendChild(el("title", {}, tip));
    if (n.kind === "group") g.appendChild(el("rect", {x: 4, y: 4, width: W, height: H, rx: 8, class: "stack"}));
    g.appendChild(el("rect", {width: W, height: H, rx: 8, class: "box"}));
    var bar = el("rect", {x: 1, y: 1, width: W - 2, height: 5, rx: 2.5, class: "bar"});
    g.appendChild(bar);
    var room = n.open ? 21 : 24;
    g.appendChild(el("text", {x: 12, y: 20, class: "t"}, trunc(n.label, room)));
    g.appendChild(el("text", {x: 12, y: 37, class: "s"}, sizeLine(n)));
    if (n.cycle != null) g.appendChild(el("circle", {cx: W - 10, cy: H - 10, r: 3.5, class: "cycdot"}));
    var ov = el("text", {x: 12, y: 49, class: "ov"});
    g.appendChild(ov);
    g._bar = bar; g._ov = ov; g._node = n;
    if (n.open) {
      var o = el("g", {class: "open", transform: "translate(" + (W - 28) + ",6)"});
      o.appendChild(el("title", {}, "Open " + n.label));
      o.appendChild(el("rect", {width: 22, height: 20, rx: 5}));
      o.appendChild(el("path", {d: "M10 4.5h4.5a1.5 1.5 0 0 1 1.5 1.5v8a1.5 1.5 0 0 1-1.5 1.5H10M4.5 10h7M9 7l3 3-3 3", fill: "none",
                                "stroke-width": "1.6", "stroke-linecap": "round", "stroke-linejoin": "round"}));
      o.addEventListener("click", function (ev) { ev.stopPropagation(); load(n.id, "", "push"); });
      g.appendChild(o);
    }
    g.addEventListener("mouseenter", function () { st.hover = n.id; restyle(); });
    g.addEventListener("mouseleave", function () { st.hover = null; restyle(); });
    g.addEventListener("click", function (ev) {
      ev.stopPropagation();
      if (st.ego && n.id !== st.ego) setEgo(n.id, "push"); else select({node: n.id});
    });
    g.addEventListener("dblclick", function (ev) { ev.stopPropagation(); if (n.open) load(n.id, "", "push"); });
    nodeEls[n.id] = g;
    return g;
  }

  // What is drawn and how strongly, from the switches, the selection and
  // the pointer. Never rebuilds the drawing.
  function restyle() {
    var focus = st.hover || (st.ego ? null : (st.sel && st.sel.node)) || null;
    var selEdge = st.sel && st.sel.edge;
    var lit = {};
    if (focus) lit[focus] = true;
    if (selEdge) { lit[selEdge[0]] = true; lit[selEdge[1]] = true; }
    edgeEls.forEach(function (x) {
      var e = x.e, n = weight(e);
      var touches = focus && (e.a === focus || e.b === focus);
      var isSel = selEdge && e.a === selEdge[0] && e.b === selEdge[1];
      var together = st.lines === "together" && !st.ego;
      var show = n > 0 && (st.ego || st.lines === "all" || (st.lines === "main" && e.skel) || (!together && x.back) || !!e.rule || touches || isSel);
      x.p.style.display = show ? "" : "none";
      x.h.style.display = show ? "" : "none";
      if (x.lab) { x.lab.style.display = show ? "" : "none"; x.lab.textContent = fmt(n); }
      if (!show) return;
      if (touches) { lit[e.a] = true; lit[e.b] = true; }
      x.p.setAttribute("stroke-width", (1 + Math.min(5, Math.log2(n + 1)) * 0.75).toFixed(2));
      x.p.classList.toggle("lit", !!touches);
      x.p.classList.toggle("sel", !!isSel);
      var kind = isSel ? "sel" : e.rule ? "rule" : x.back ? "back" : touches ? "lit" : e.ctx ? "ctx" : "n";
      x.p.setAttribute("marker-end", "url(#arr-" + kind + ")");
      x.h.firstChild.textContent = st.byId[e.a].label + " → " + st.byId[e.b].label + ": " + breakdown(e.w) +
        (x.back ? "\nAgainst the flow: part of a cycle" : "") +
        (e.rule ? "\nBreaks the rule: " + e.rule.join(", ") : "");
    });
    svg.classList.toggle("focus", !!(focus || selEdge));
    document.querySelectorAll("#arch-tog .tog").forEach(function (p) {
      p.classList.toggle("lit", !!focus && (p._a === focus || p._b === focus));
    });
    for (var id in nodeEls) {
      nodeEls[id].classList.toggle("dim", !!(focus || selEdge) && !lit[id]);
      nodeEls[id].classList.toggle("sel", !!(st.sel && (st.sel.node === id)));
    }
  }

  function hoverEdge(e, on) {
    edgeEls.forEach(function (x) { if (x.e === e) x.p.classList.toggle("lit", on); });
  }

  // -------------------------------------------------------------------
  // Pan and zoom
  // -------------------------------------------------------------------

  function apply() {
    world.setAttribute("transform", "translate(" + st.t.x + "," + st.t.y + ") scale(" + st.t.k + ")");
    var vp = document.getElementById("arch-vp");
    if (!vp || !st.mini) return;
    var r = svg.getBoundingClientRect(), m = st.mini;
    var x = (-st.t.x / st.t.k - m.x0) * m.s, y = (-st.t.y / st.t.k - m.y0) * m.s;
    vp.setAttribute("x", x); vp.setAttribute("y", y);
    vp.setAttribute("width", r.width / st.t.k * m.s); vp.setAttribute("height", r.height / st.t.k * m.s);
  }

  // The whole map in a corner, shown only when the map does not fit.
  function mini() {
    var box = document.getElementById("arch-mini"), b = st.box;
    var r = svg.getBoundingClientRect();
    var fits = (b.x1 - b.x0) * st.t.k <= r.width && (b.y1 - b.y0) * st.t.k <= r.height;
    box.classList.toggle("hidden", fits);
    st.mini = null;
    if (fits) return;
    var mw = 180, mh = 120, pad = 6;
    var s = Math.min((mw - 2 * pad) / (b.x1 - b.x0), (mh - 2 * pad) / (b.y1 - b.y0));
    st.mini = {s: s, x0: b.x0 - pad / s, y0: b.y0 - pad / s};
    while (box.childNodes.length > 1) box.removeChild(box.lastChild);
    st.data.nodes.forEach(function (n) {
      var p = st.pos[n.id];
      if (!p) return;  // the focus view draws only the part and its neighbours
      box.appendChild(el("rect", {x: (p.x - st.mini.x0) * s, y: (p.y - st.mini.y0) * s, width: Math.max(2, W * s),
                                  height: Math.max(1.5, H * s), class: "mn" + (n.cycle != null ? " cyc" : "")}));
    });
    box.appendChild(el("rect", {id: "arch-vp", class: "vp", rx: 2}));
  }
  document.getElementById("arch-mini").addEventListener("click", function (ev) {
    if (!st.mini) return;
    var b = this.getBoundingClientRect(), r = svg.getBoundingClientRect();
    var mx = (ev.clientX - b.left) / st.mini.s + st.mini.x0, my = (ev.clientY - b.top) / st.mini.s + st.mini.y0;
    st.t.x = r.width / 2 - mx * st.t.k; st.t.y = r.height / 2 - my * st.t.k;
    apply();
  });

  function fit() {
    var ids = Object.keys(st.pos);
    if (!ids.length) return;
    var x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    ids.forEach(function (id) {
      var p = st.pos[id];
      x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y - 20);
      x1 = Math.max(x1, p.x + W + 6); y1 = Math.max(y1, p.y + H + 6);
    });
    st.box = {x0: x0, y0: y0, x1: x1, y1: y1};
    var r = svg.getBoundingClientRect(), pad = 36;
    var k = Math.min(1.15, (r.width - 2 * pad) / (x1 - x0), (r.height - 2 * pad) / (y1 - y0));
    k = Math.max(MIN_K, k);  // too big to fit readably: show the middle, the minimap shows the rest
    st.t = {k: k, x: r.width / 2 - (x0 + x1) / 2 * k, y: r.height / 2 - (y0 + y1) / 2 * k};
    mini();
    apply();
  }

  svg.addEventListener("wheel", function (ev) {
    ev.preventDefault();
    var r = svg.getBoundingClientRect();
    var px = ev.clientX - r.left, py = ev.clientY - r.top;
    var k = Math.max(0.08, Math.min(3, st.t.k * Math.exp(-ev.deltaY * 0.0015)));
    st.t.x = px - (px - st.t.x) * (k / st.t.k);
    st.t.y = py - (py - st.t.y) * (k / st.t.k);
    st.t.k = k;
    apply();
  }, {passive: false});

  var drag = null;
  svg.addEventListener("pointerdown", function (ev) {
    if (ev.button !== 0) return;
    drag = {x: ev.clientX, y: ev.clientY, tx: st.t.x, ty: st.t.y, moved: false, onNode: !!ev.target.closest(".node, .hit")};
    if (!drag.onNode) { svg.setPointerCapture(ev.pointerId); svg.classList.add("panning"); }
  });
  svg.addEventListener("pointermove", function (ev) {
    if (!drag || drag.onNode) return;
    var dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    st.t.x = drag.tx + dx; st.t.y = drag.ty + dy;
    apply();
  });
  svg.addEventListener("pointerup", function () {
    if (drag && !drag.onNode && !drag.moved && st.sel) { st.sel = null; restyle(); panel(); }
    drag = null;
    svg.classList.remove("panning");
  });

  // -------------------------------------------------------------------
  // Selection and the side panel (rebuilt only when the selection changes)
  // -------------------------------------------------------------------

  function select(sel) {
    st.sel = sel;
    restyle();
    panel();
    if (sel && sel.node && st.pos[sel.node]) show(sel.node);
  }

  // Pan, without zooming, to bring a part fully into the window.
  function show(id) {
    var p = st.pos[id], r = svg.getBoundingClientRect(), k = st.t.k, m = 40;
    var x0 = p.x * k + st.t.x, y0 = p.y * k + st.t.y, x1 = x0 + W * k, y1 = y0 + H * k;
    if (x0 >= m && y0 >= m && x1 <= r.width - m && y1 <= r.height - m) return;
    st.t.x = r.width / 2 - (p.x + W / 2) * k;
    st.t.y = r.height / 2 - (p.y + H / 2) * k;
    apply();
  }

  function panel() {
    var box = document.getElementById("arch-panel");
    var s = st.sel;
    if (s && s.node) box.innerHTML = nodePanel(st.byId[s.node]);
    else if (s && s.edge) box.innerHTML = edgePanel(s.edge[0], s.edge[1]);
    else box.innerHTML = viewPanel();
    if (s && s.node) nodeDetails(s.node);
    if (s && s.edge) edgeDetails(s.edge[0], s.edge[1]);
  }

  function viewPanel() {
    var d = st.data, members = d.nodes.filter(function (n) { return !n.side; });
    var files = 0, lines = 0;
    members.forEach(function (n) { files += n.files; lines += n.lines; });
    var h = ['<div class="text-xs text-slate-400">' + esc(d.source) + "</div>",
             '<div class="text-lg font-semibold text-slate-900 break-words">' + esc(d.label) + "</div>",
             '<div class="text-slate-500">' + members.length + " parts · " + files + " files · " + fmt(lines) + " lines</div>"];
    h.push("<h3>Cycles</h3>");
    if (!d.cycles.length) h.push('<div class="text-slate-500">None: every link here runs one way.</div>');
    d.cycles.forEach(function (c) {
      var names = c.members.map(function (m) { return st.byId[m].label; });
      h.push('<div class="mb-2"><div class="text-slate-700">' + c.members.length + " parts reach each other: " +
             esc(trunc(names.join(", "), 160)) + "</div>");
      if (c.cut.length) {
        h.push('<div class="text-xs text-slate-500 mt-1">Links against the flow, the lightest first:</div>');
        c.cut.slice(0, 8).forEach(function (x) {
          h.push(row(st.byId[x.a].label + " → " + st.byId[x.b].label, x.n + (x.n === 1 ? " ref" : " refs"), x.a, x.b));
        });
        if (c.cut.length > 8) h.push('<div class="text-xs text-slate-400 px-1.5">and ' + (c.cut.length - 8) + " more</div>");
      }
      h.push("</div>");
    });
    if (st.lines === "together") {
      var tg = togetherShown();
      h.push("<h3>Changed together, no code link</h3>");
      if (!tg.length) h.push('<div class="text-slate-500">' + (st.ov[d.id] ? "No pair here: what changes together is linked in the code." : "Reading the history…") + "</div>");
      tg.forEach(function (t) {
        h.push('<div class="flex justify-between gap-2 px-1.5"><span class="truncate">' + esc(st.byId[t.a].label) + " ~ " +
               esc(st.byId[t.b].label) + '</span><span class="text-slate-400 shrink-0">' + t.n + " commits, " +
               Math.round(t.share * 100) + "%</span></div>");
      });
    }
    h.push("<h3>Reading the map</h3>",
           '<ul class="list-disc pl-4 space-y-1 text-slate-600">',
           "<li>Each part depends on what stands to its right; the foundations are at the right edge.</li>",
           "<li>Lines: Cycles draws only the red ones, Main adds the links no longer path implies, All draws every one. A big view starts on Cycles.</li>",
           "<li>Hover or click a part to see all its links. Click a line for the code behind it.</li>",
           "<li>Double-click a folder, or its corner button, to open it.</li></ul>");
    if (d.guessed) h.push('<div class="text-xs text-slate-400 mt-3">' + d.guessed +
                          " links the graph could only guess by name are left out.</div>");
    return h.join("");
  }

  function row(left, right, a, b) {
    return '<div class="row" data-a="' + esc(a) + '" data-b="' + esc(b) + '"><span class="truncate">' + esc(left) +
           '</span><span class="text-slate-400 shrink-0">' + esc(right) + "</span></div>";
  }

  function nodePanel(n) {
    var outs = [], ins = [];
    st.data.edges.forEach(function (e) {
      var w = weight(e);
      if (!w) return;
      if (e.a === n.id) outs.push({e: e, n: w});
      if (e.b === n.id) ins.push({e: e, n: w});
    });
    var by = function (a, b) { return b.n - a.n || (a.e.a + a.e.b < b.e.a + b.e.b ? -1 : 1); };
    outs.sort(by); ins.sort(by);
    var h = ['<div class="text-xs text-slate-400">' + esc(n.side ? "outside this folder" : n.kind) + "</div>",
             '<div class="text-lg font-semibold text-slate-900 break-words">' + esc(n.label) + "</div>",
             '<div class="text-xs text-slate-500 break-all">' + esc(n.name) + "</div>",
             '<div class="text-slate-500 mt-1">' + esc(sizeLine(n)) + "</div>"];
    if (n.cycle != null) h.push('<div class="mt-1 text-red-600 text-xs">In a cycle with ' +
                                (st.data.cycles[n.cycle].members.length - 1) + " other parts</div>");
    h.push('<div class="mt-3 flex gap-2">');
    if (st.ego !== n.id) h.push('<button type="button" data-ego="' + esc(n.id) + '" title="Only this part, what uses it and what it uses" ' +
                                'class="text-xs font-medium px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-slate-700 hover:bg-slate-50">Its links</button>');
    if (n.open) h.push('<button type="button" data-open="' + esc(n.id) + '" title="The parts inside it" class="text-xs font-medium px-3 py-1.5 rounded-lg border border-orange-200 bg-orange-50 text-orange-700 hover:bg-orange-100">Open</button>');
    h.push("</div>");
    h.push("<h3>Depends on (" + outs.length + ")</h3>");
    if (!outs.length) h.push('<div class="text-slate-400">Nothing here</div>');
    outs.forEach(function (x) { h.push(row(st.byId[x.e.b].label + (x.e.back ? " ↺" : ""), String(x.n), x.e.a, x.e.b)); });
    h.push("<h3>Used by (" + ins.length + ")</h3>");
    if (!ins.length) h.push('<div class="text-slate-400">Nothing here</div>');
    ins.forEach(function (x) { h.push(row(st.byId[x.e.a].label + (x.e.back ? " ↺" : ""), String(x.n), x.e.a, x.e.b)); });
    h.push('<div id="arch-more"></div>');
    return h.join("");
  }

  function nodeDetails(id) {
    var put = function (dt) {
      var box = document.getElementById("arch-more");
      if (!box || !st.sel || st.sel.node !== id) return;
      var h = [];
      if (dt.defines && dt.defines.length) {
        h.push("<h3>Defines</h3>");
        dt.defines.slice(0, 40).forEach(function (t) {
          h.push('<div class="flex justify-between gap-2 px-1.5"><span class="truncate font-mono text-xs">' + esc(t.label) +
                 '</span><span class="text-xs text-slate-400">' + esc((t.kind || "").replace(/_(declaration|definition)$/, "")) + " :" + esc(t.line) + "</span></div>");
        });
      }
      if (dt.largest && dt.largest.length) {
        h.push("<h3>Largest files</h3>");
        dt.largest.forEach(function (f) {
          h.push('<div class="flex justify-between gap-2 px-1.5"><span class="truncate text-xs" title="' + esc(f.id) + '">' +
                 esc(f.id.split("/").pop()) + '</span><span class="text-xs text-slate-400">' + fmt(f.lines) + "</span></div>");
        });
      }
      box.innerHTML = h.join("");
    };
    if (st.details[id]) return put(st.details[id]);
    api("/api/architecture/node", {id: id}).then(function (dt) { st.details[id] = dt; put(dt); }).catch(function () {});
  }

  function edgePanel(a, b) {
    var e = st.data.edges.filter(function (x) { return x.a === a && x.b === b; })[0];
    var h = ['<div class="text-xs text-slate-400">' + (e && e.back ? "against the flow" : "depends on") + "</div>",
             '<div class="text-base font-semibold text-slate-900 break-words">' + esc(st.byId[a].label) +
             ' <span class="text-slate-400">→</span> ' + esc(st.byId[b].label) + "</div>"];
    if (e) h.push('<div class="text-slate-500 mt-1">' + esc(breakdown(e.w)) + "</div>");
    if (e && e.back) h.push('<div class="mt-1 text-xs text-red-600">This link closes a cycle: cutting it would leave the flow one-way here.</div>');
    h.push('<div id="arch-refs" class="mt-2 text-slate-400">Reading the code behind it…</div>');
    return h.join("");
  }

  function edgeDetails(a, b) {
    api("/api/architecture/edge", {a: a, b: b}).then(function (ev) {
      var box = document.getElementById("arch-refs");
      if (!box || !st.sel || !st.sel.edge || st.sel.edge[0] !== a || st.sel.edge[1] !== b) return;
      var h = ["<h3>The code behind it (" + ev.total + ")</h3>"];
      ev.refs.forEach(function (r) {
        h.push('<div class="ref"><div class="font-mono text-xs text-slate-800 break-all">' + esc(r.from) +
               ' <span class="text-slate-400">' + esc(REL_NAME[r.rel]) + "</span> " + esc(r.to) + "</div>" +
               '<div class="text-[11px] text-slate-400 break-all">' + esc(r.file) + (r.line ? ":" + esc(r.line) : "") + "</div></div>");
      });
      if (ev.truncated) h.push('<div class="text-xs text-slate-400 mt-2">The first ' + ev.refs.length + " of " + ev.total + ".</div>");
      box.className = "mt-1";
      box.innerHTML = h.join("");
    }).catch(function (e) {
      var box = document.getElementById("arch-refs");
      if (box) box.textContent = e.message;
    });
  }

  document.getElementById("arch-panel").addEventListener("click", function (ev) {
    var r = ev.target.closest("[data-a]");
    if (r) return select({edge: [r.getAttribute("data-a"), r.getAttribute("data-b")]});
    var o = ev.target.closest("[data-open]");
    if (o) return load(o.getAttribute("data-open"), "", "push");
    var f = ev.target.closest("[data-ego]");
    if (f) setEgo(f.getAttribute("data-ego"), "push");
  });

  // -------------------------------------------------------------------
  // Toolbar, search, history
  // -------------------------------------------------------------------

  document.querySelectorAll(".chip[data-rel]").forEach(function (b) {
    b.addEventListener("click", function () {
      var rel = b.getAttribute("data-rel");
      st.rels[rel] = !st.rels[rel];
      b.setAttribute("aria-pressed", st.rels[rel] ? "true" : "false");
      if (st.ego) { draw(); fit(); } else restyle();
      if (st.sel && st.sel.node) panel();  // its lists count by the switches
    });
  });
  function setLines(v) {
    st.lines = v;
    document.querySelectorAll("#arch-lines [data-lines]").forEach(function (b) {
      b.setAttribute("aria-pressed", b.getAttribute("data-lines") === v ? "true" : "false");
    });
    drawTogether();
  }

  // Parts the same commits changed: dashed violet lines, thicker for more
  // commits, and stronger where their code has no link at all.
  // The pairs worth a line: parts of this folder (not the code around it),
  // with no link in the code, changed together in at least a quarter of the
  // less changed one's commits; the 12 strongest. Tests change with their
  // code and big parts share commits by chance: neither says anything.
  function togetherShown() {
    var data = st.ov[st.data.id];
    if (!data || !data.available) return [];
    var linked = {};
    st.data.edges.forEach(function (e) { linked[e.a + "|" + e.b] = linked[e.b + "|" + e.a] = true; });
    return data.together.filter(function (t) {
      return st.byId[t.a] && st.byId[t.b] && !st.byId[t.a].side && !st.byId[t.b].side &&
             !linked[t.a + "|" + t.b] && t.share >= 0.25;
    }).sort(function (x, y) { return y.n - x.n || y.share - x.share; }).slice(0, 12);
  }

  // One request per view for the history, however many parts of the page ask.
  function overlayFor(id) {
    st.ovp = st.ovp || {};
    // An answer that arrives after a change of source goes to the cache it
    // was asked for, not to the new one.
    var ov = st.ov, ovp = st.ovp;
    if (!ovp[id]) {
      ovp[id] = api("/api/architecture/overlay", {path: id}).then(function (o) { ov[id] = o; return o; },
                                                                  function (e) { delete ovp[id]; throw e; });
    }
    return ovp[id];
  }

  function drawTogether() {
    var layer = document.getElementById("arch-tog");
    if (!layer) return;
    layer.innerHTML = "";
    if (st.lines !== "together" || st.ego || !st.data) return;
    var data = st.ov[st.data.id];
    if (!data) {
      status("Reading the history…");
      overlayFor(st.data.id).then(function (o) {
        status(null);
        if (!o.available) status("No git history for this source: " + o.reason);
        else { drawTogether(); if (!st.sel) panel(); }
      }).catch(function (e) { status(e.message); });
      return;
    }
    if (!data.available) return;
    togetherShown().forEach(function (t) {
      var a = st.pos[t.a], b = st.pos[t.b];
      if (!a || !b) return;
      var x1 = a.x + W / 2, y1 = a.y + H / 2, x2 = b.x + W / 2, y2 = b.y + H / 2;
      var mx = (x1 + x2) / 2, my = (y1 + y2) / 2 - Math.min(80, Math.abs(x2 - x1) / 6 + 20);
      var p = el("path", {d: "M" + x1 + "," + y1 + " Q" + mx + "," + my + " " + x2 + "," + y2,
                          class: "tog nocode",
                          "stroke-width": (1 + Math.min(5, Math.log2(t.n))).toFixed(2)});
      p._a = t.a; p._b = t.b;
      p.appendChild(el("title", {}, st.byId[t.a].label + " and " + st.byId[t.b].label + ": changed by the same " + t.n +
                                  " commits (" + Math.round(t.share * 100) + "% of the less changed one's); their code has no link"));
      layer.appendChild(p);
    });
  }
  document.getElementById("arch-lines").addEventListener("click", function (ev) {
    var b = ev.target.closest("[data-lines]");
    if (!b) return;
    st.linesChosen = true;
    setLines(b.getAttribute("data-lines"));
    restyle();
    if (!st.sel) panel();
  });
  document.getElementById("arch-fit").addEventListener("click", fit);
  document.getElementById("arch-export").addEventListener("click", exportSvg);
  document.getElementById("arch-color").addEventListener("change", function () {
    st.color = this.value;
    paint();
  });
  document.getElementById("arch-crumbs").addEventListener("click", function (ev) {
    if (ev.target.closest("[data-unego]")) { ev.preventDefault(); return setEgo(null, "push"); }
    var a = ev.target.closest("[data-path]");
    if (!a) return;
    ev.preventDefault();
    load(a.getAttribute("data-path"), "", "push");
  });
  var srcSel = document.getElementById("arch-source");
  if (srcSel) srcSel.addEventListener("change", function () {
    st.source = srcSel.value;
    load("", "", "push");
  });

  var input = document.getElementById("arch-search"), hitsBox = document.getElementById("arch-hits"), timer = null;
  input.addEventListener("input", function () {
    clearTimeout(timer);
    timer = setTimeout(function () {
      var q = input.value.trim();
      if (!q) { hitsBox.classList.add("hidden"); return; }
      api("/api/architecture/search", {q: q}).then(function (r) {
        if (input.value.trim() !== q) return;
        if (!r.hits.length) { hitsBox.innerHTML = '<div class="px-3 py-2 text-slate-400">No folder or file by that name</div>'; }
        else hitsBox.innerHTML = r.hits.map(function (x, i) {
          return '<div class="px-3 py-1.5 cursor-pointer hover:bg-orange-50" data-i="' + i + '"><div class="text-slate-800">' + esc(x.label) +
                 ' <span class="text-xs text-slate-400">' + esc(x.kind) + '</span></div><div class="text-[11px] text-slate-400 truncate">' + esc(x.id) + "</div></div>";
        }).join("");
        hitsBox._hits = r.hits;
        hitsBox.classList.remove("hidden");
      });
    }, 180);
  });
  hitsBox.addEventListener("click", function (ev) {
    var it = ev.target.closest("[data-i]");
    if (!it) return;
    var hit = hitsBox._hits[+it.getAttribute("data-i")];
    hitsBox.classList.add("hidden");
    if (st.data && hit.view === st.data.id && hit.focus && st.byId[hit.focus]) select({node: hit.focus});
    else load(hit.view, hit.focus || "", "push");
  });
  document.addEventListener("click", function (ev) {
    if (!ev.target.closest("#arch-hits, #arch-search")) hitsBox.classList.add("hidden");
  });
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") {
      hitsBox.classList.add("hidden");
      if (st.ego) setEgo(null, "push");
      else if (st.sel) { st.sel = null; restyle(); panel(); }
    }
  });
  window.addEventListener("popstate", function (ev) {
    var s = ev.state || {};
    if (s.source) {
      st.source = s.source;
      if (srcSel) srcSel.value = s.source;
    }
    load(s.path || "", s.focus || "", null, s.ego || "");
  });
  window.addEventListener("resize", function () { if (st.data) fit(); });

  load(cfg.path || "", cfg.focus || "", "replace", new URLSearchParams(location.search).get("ego") || "");
})();
