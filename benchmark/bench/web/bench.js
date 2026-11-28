"use strict";

const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "html") node.innerHTML = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== undefined && value !== null) node.setAttribute(key, value);
  }
  for (const child of children.flat()) if (child !== null && child !== undefined) node.append(child);
  return node;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const series = (i) => css(`--series-${i}`);
const fix = (v, d = 1) => Number(v).toFixed(d);
const KIND = { model: "model", measured: "measured", paper: "paper value", external: "external measurement" };

function legend(items) {
  return el("div", { class: "legend" }, items.map(([color, text]) => el("span", {}, el("i", { style: `background:${color}` }), text)));
}

/* Which series of a task's graph are hidden: one set per task, shared by the graph's legend and the table's first column, kept in this
   browser. Ticking a box in either place changes both and redraws the graph on the series left. */
function seriesState(key) {
  const store = `bench.hidden.${key}`;
  let saved = [];
  try { saved = JSON.parse(localStorage.getItem(store) || "[]"); } catch (e) { saved = []; }
  const state = { hidden: new Set(saved), listeners: [] };
  state.visible = (name) => !state.hidden.has(name);
  state.setMany = (names, shown) => {      // one redraw for a whole group (groupBar)
    for (const name of names) { if (shown) state.hidden.delete(name); else state.hidden.add(name); }
    try { localStorage.setItem(store, JSON.stringify([...state.hidden])); } catch (e) { /* storage off: the choice lasts for the page */ }
    state.listeners.forEach((listener) => listener());
  };
  state.set = (name, shown) => state.setMany([name], shown);
  return state;
}

/* Named groups of a task table's graph items (its models' and baselines' series), kept in this browser beside the ticks. "Add as a group"
   saves the items ticked now under the name typed; a group's box ticks or unticks all its items at once (mixed while only some are
   ticked), and "only" ticks its items and unticks every other. A group drives the same boxes as the legends and the table's first
   column, nothing more: no row or item leaves a table or graph, and deleting a group leaves its items as they are. Adding under a
   name in use replaces that group's items on this page (its items the Teacher and Resolution choices leave out stay in it). A group
   shows while the page has at least one of its items. */
function groupBar(key, names, state) {
  const store = `bench.groups.${key}`;
  let groups = [];
  try { groups = JSON.parse(localStorage.getItem(store) || "[]"); } catch (e) { groups = []; }
  if (!Array.isArray(groups)) groups = [];
  const save = () => { try { localStorage.setItem(store, JSON.stringify(groups)); } catch (e) { /* storage off: the groups last for the page */ } };
  const here = new Set(names);
  const ticked = () => names.filter((name) => state.visible(name));
  const list = el("div", { class: "group-list" });
  const input = el("input", { type: "text", class: "group-name", placeholder: "group name", maxlength: "80", "aria-label": "Name of the new group" });
  const add = el("button", { type: "button", class: "group-add" }, "Add as a group");
  const note = el("span", { class: "group-note" });
  const boxes = [];
  const refresh = () => {
    for (const [box, members] of boxes) {
      const shown = members.filter((name) => state.visible(name)).length;
      box.checked = shown === members.length;
      box.indeterminate = shown > 0 && shown < members.length;
    }
    const name = input.value.trim(), count = ticked().length;
    add.disabled = !name || !count;
    add.textContent = groups.some((g) => g.name === name) ? "Replace the group" : "Add as a group";
    note.textContent = `${count} of ${names.length} items ticked`;
  };
  const draw = () => {
    boxes.length = 0;
    list.replaceChildren(...groups.map((group) => {
      const members = group.members.filter((name) => here.has(name));
      if (!members.length) return null;
      const box = el("input", { type: "checkbox", "aria-label": `Every item of ${group.name} in the graph`, onchange: () => state.setMany(members, box.checked) });
      boxes.push([box, members]);
      return el("span", { class: "group", title: members.join("\n") },
        el("label", {}, box, el("span", { class: "group-title" }, group.name), el("span", { class: "group-count" }, String(members.length))),
        el("button", { type: "button", class: "group-only", title: "Tick this group's items and untick every other", onclick: () => { state.setMany(names, false); state.setMany(members, true); } }, "only"),
        el("button", { type: "button", class: "group-delete", "aria-label": `Delete the group ${group.name}`, title: "Delete the group (its items stay as they are)",
          onclick: () => { groups = groups.filter((g) => g !== group); save(); draw(); } }, "×"));
    }).filter(Boolean));
    refresh();
  };
  add.addEventListener("click", () => {
    const name = input.value.trim(), members = ticked();
    if (!name || !members.length) return;
    const old = groups.find((g) => g.name === name);
    if (old) old.members = [...old.members.filter((m) => !here.has(m)), ...members];
    else groups.push({ name, members });
    save();
    input.value = "";
    draw();
  });
  input.addEventListener("input", refresh);
  input.addEventListener("keydown", (event) => { if (event.key === "Enter") add.click(); });
  state.listeners.push(refresh);
  draw();
  return el("div", { class: "groups" }, el("span", { class: "groups-label" }, "Groups"), list, el("span", { class: "group-new" }, input, add, note));
}

function seriesBox(state, name, text) {
  const box = el("input", { type: "checkbox", class: "series-check", "data-series": name, "aria-label": `${text} in the graph`, title: "Show in the graph", onchange: () => state.set(name, box.checked) });
  box.checked = state.visible(name);
  return box;
}

/* One box for every item of a task's graphs: ticked when all are shown, mixed when only some are; ticking or unticking it shows or leaves
   out them all at once, and the legends, the table's first column and the groups follow. */
function allBox(names, state, text) {
  const box = el("input", { type: "checkbox", class: "all-check", "aria-label": "Every item in the graphs", title: "Tick or untick every item of the graphs", onchange: () => state.setMany(names, box.checked) });
  const refresh = () => {
    const shown = names.filter((name) => state.visible(name)).length;
    box.checked = shown === names.length;
    box.indeterminate = shown > 0 && shown < names.length;
  };
  state.listeners.push(refresh);
  refresh();
  return el("label", { class: "all-items" }, box, text);
}

/* The graphs' legends share one height limit (--legend-height, LEGEND_DEFAULT px unless changed): dragging the bar under any legend, or the
   arrow keys on it, changes it for every graph at once, kept in this browser; a double click gives back the default. */
const LEGEND_STORE = "bench.legendHeight";
const LEGEND_DEFAULT = 150;

function setLegendHeight(px, keep = true) {
  if (px === null) {
    document.documentElement.style.removeProperty("--legend-height");
    try { localStorage.removeItem(LEGEND_STORE); } catch (e) { /* storage off: the default for the page */ }
    return;
  }
  const height = Math.round(Math.min(4000, Math.max(48, px)));
  document.documentElement.style.setProperty("--legend-height", `${height}px`);
  if (keep) { try { localStorage.setItem(LEGEND_STORE, String(height)); } catch (e) { /* storage off: the height lasts for the page */ } }
}

const legendHeight = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--legend-height")) || LEGEND_DEFAULT;

function legendGrip(legend) {
  const grip = el("div", { class: "legend-grip", role: "separator", tabindex: "0", "aria-orientation": "horizontal", "aria-label": "Height of the graphs' legends",
    title: "Drag to make every graph's legend taller or shorter (arrow keys too); double-click for the default" });
  grip.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    grip.setPointerCapture(event.pointerId);
    const start = event.clientY, from = legend.getBoundingClientRect().height;      // from the height the legend has now, which may be under the limit
    const move = (e) => setLegendHeight(from + e.clientY - start, false);
    const up = () => { grip.removeEventListener("pointermove", move); grip.removeEventListener("pointerup", up); setLegendHeight(legendHeight()); };
    grip.addEventListener("pointermove", move);
    grip.addEventListener("pointerup", up);
  });
  grip.addEventListener("dblclick", () => setLegendHeight(null));
  grip.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    setLegendHeight(Math.min(legendHeight(), legend.getBoundingClientRect().height + 1) + (event.key === "ArrowDown" ? 40 : -40));
  });
  return grip;
}

function checkLegend(items, state) {
  return el("div", { class: "legend checks" }, items.map(([name, color, text]) => el("label", {}, seriesBox(state, name, text), el("i", { style: `background:${color}` }), text)));
}

/* A single-axis line chart: hairline grid, direct end labels up to four series, hover crosshair, table view. */
function lineChart({ title, lines, xLabel, yLabel, digits = 1, width = 600, height = 260, refs = [] }) {
  const root = el("div", { class: "chart" }, el("h3", {}, title));
  const textWidth = (text) => [...text].reduce((w, c) => w + (c.charCodeAt(0) > 255 ? 11 : 6.2), 0);
  const direct = lines.length <= 4 && lines.every((s) => textWidth(s.name) <= width * 0.36);
  const m = { l: 44, r: direct ? Math.max(...lines.map((s) => textWidth(s.name))) + 14 : 14, t: 22, b: 36 };
  const xs = [...new Set(lines.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => a - b);
  const ys = [...lines.flatMap((s) => s.points.map((p) => p[1])), ...refs.map((r) => r.y)];
  const pad = (Math.max(...ys) - Math.min(...ys) || 1) * 0.08;
  const yMin = Math.min(...ys) - pad, yMax = Math.max(...ys) + pad;
  const X = (x) => m.l + (x - xs[0]) / (xs[xs.length - 1] - xs[0] || 1) * (width - m.l - m.r);
  const Y = (y) => height - m.b - (y - yMin) / (yMax - yMin || 1) * (height - m.t - m.b);
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", title);
  const add = (name, attrs, text) => { const n = document.createElementNS(NS, name); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; svg.append(n); return n; };
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (yMax - yMin) * i / 4;
    add("line", { x1: m.l, x2: width - m.r, y1: Y(v), y2: Y(v), stroke: "var(--grid)", "stroke-width": 1 });
    add("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end", "font-size": 11, fill: "var(--muted)" }, fix(v, digits));
  }
  add("line", { x1: m.l, x2: width - m.r, y1: height - m.b, y2: height - m.b, stroke: "var(--axis)", "stroke-width": 1 });
  const every = Math.ceil(xs.length / 10);
  xs.forEach((t, i) => { if (i % every === 0) add("text", { x: X(t), y: height - m.b + 15, "text-anchor": "middle", "font-size": 11, fill: "var(--muted)" }, t); });
  add("text", { x: (m.l + width - m.r) / 2, y: height - 4, "text-anchor": "middle", "font-size": 11, fill: "var(--ink-2)" }, xLabel);
  add("text", { x: 2, y: 12, "font-size": 11, fill: "var(--ink-2)" }, yLabel);
  for (const r of refs) {
    add("line", { x1: m.l, x2: width - m.r, y1: Y(r.y), y2: Y(r.y), stroke: "var(--ink-2)", "stroke-width": 1.5, "stroke-dasharray": "4 3" });
    add("text", { x: width - m.r - 2, y: Y(r.y) - 4, "text-anchor": "end", "font-size": 11, fill: "var(--ink-2)" }, r.label);
  }
  const marker = add("line", { y1: m.t, y2: height - m.b, stroke: "var(--ink-2)", "stroke-width": 1, opacity: 0 });
  const dots = [];
  lines.forEach((s) => {
    add("path", { d: s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join(""), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
    dots.push(add("circle", { r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2, opacity: 0 }));
    if (s.points.length === 1) add("circle", { cx: X(s.points[0][0]), cy: Y(s.points[0][1]), r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 });
  });
  if (direct) {
    // End labels sit at their line's last value and are pushed apart only as far as needed to stay readable.
    const placed = lines.map((s) => { const last = s.points[s.points.length - 1]; return { name: s.name, x: X(last[0]) + 7, y: Y(last[1]) + 4 }; }).sort((a, b) => a.y - b.y);
    placed.forEach((p, i) => { if (i && p.y < placed[i - 1].y + 13) p.y = placed[i - 1].y + 13; });
    placed.forEach((p) => add("text", { x: p.x, y: p.y, "font-size": 11, fill: "var(--ink-2)" }, p.name));
  }
  root.append(svg);
  const tip = el("div", { class: "tip" });
  root.append(tip);
  svg.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const px = (event.clientX - box.left) * width / box.width;
    const x = xs.reduce((a, b) => (Math.abs(X(b) - px) < Math.abs(X(a) - px) ? b : a));
    marker.setAttribute("x1", X(x)); marker.setAttribute("x2", X(x)); marker.setAttribute("opacity", 0.6);
    lines.forEach((s, i) => { const hit = s.points.find((p) => p[0] === x); if (hit) { dots[i].setAttribute("cx", X(hit[0])); dots[i].setAttribute("cy", Y(hit[1])); dots[i].setAttribute("opacity", 1); } else dots[i].setAttribute("opacity", 0); });
    tip.style.display = "block";
    tip.innerHTML = `<b>${xLabel} ${x}</b><br>` + lines.map((s) => { const hit = s.points.find((p) => p[0] === x); return hit ? `${s.name}: ${fix(hit[1], digits)}` : ""; }).filter(Boolean).join("<br>");
    const left = (X(x) / width) * box.width;
    tip.style.left = `${left > box.width * 0.6 ? left - tip.offsetWidth - 10 : left + 10}px`;
    tip.style.top = "6px";
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; marker.setAttribute("opacity", 0); dots.forEach((d) => d.setAttribute("opacity", 0)); });
  if (lines.length >= 2) root.append(legend(lines.map((s) => [s.color, s.name])));
  root.append(el("details", { class: "table" }, el("summary", {}, "Show as table"),
    el("table", {}, el("tr", {}, el("th", {}, xLabel), lines.map((s) => el("th", {}, s.name))),
      xs.map((x) => el("tr", {}, el("td", {}, x), lines.map((s) => { const hit = s.points.find((p) => p[0] === x); return el("td", {}, hit ? fix(hit[1], digits) : "–"); }))))));
  return root;
}

const recordLink = (id) => (id ? el("a", { class: "record-link", href: `#record/${encodeURIComponent(id)}`, title: "Training information and registration record" }, "record") : null);

function referenceOf(task) {
  return task.rows.find((r) => r.is_reference);
}

/* Better is positive on every task, so the sign reads the same for error metrics. */
function difference(row, reference, task) {
  if (!reference || row === reference) return "";
  const delta = task.higher_better ? row.value - reference.value : reference.value - row.value;
  return `${delta >= 0 ? "+" : "−"}${fix(Math.abs(delta), task.digits)}`;
}

const ROLE = { best: "best score", trained: "trained policy", held_back: "not a protocol result (reference)" };
const OPTION_FIELDS = ["policy", "budget", "state", "head"];
const OPTION_NAMES = { policy: "policy", budget: "glimpse", state: "state", head: "head" };
const naturally = (a, b) => String(a).localeCompare(String(b), "ko", { numeric: true });

/* The row among a model's options with `value` in `field` that keeps as many of the other choices as it can, the left columns first. */
function nearestOption(options, current, field, value) {
  const weight = (o) => OPTION_FIELDS.reduce((sum, f, i) => sum + (f !== field && (o[f] ?? "") === (current[f] ?? "") ? 2 ** (OPTION_FIELDS.length - i) : 0), 0);
  return options.filter((o) => (o[field] ?? "") === value).sort((a, b) => weight(b) - weight(a))[0];
}

/* A model shows two rows, its best score and the policy it was trained with; its other rows are the options of their dropdowns. */
function taskTable(task, state) {
  const reference = referenceOf(task);
  const inGraph = new Set([...(task.flops_series || []), ...(task.cosine_series || []), ...(task.latency_series || []), ...(task.mse_series || []), ...(task.information_series || [])].map((s) => s.name));
  const better = (a, b) => (task.higher_better ? b.value - a.value : a.value - b.value);
  const optionsOf = (r) => task.rows.filter((o) => o.kind === "model" && o.model_id === r.model_id);
  const shown = task.rows.filter((r) => r.kind !== "model" || (r.roles || []).length).sort(better);
  const line = (r, picked = false) => {
    const options = r.kind === "model" ? optionsOf(r) : [];
    const choice = (field) => {
      const values = [...new Set(options.map((o) => o[field] ?? ""))].sort(naturally);
      if (values.length < 2) return el("td", {}, r[field] || "–");
      const box = el("select", { class: "option", "aria-label": `${r.label} ${OPTION_NAMES[field]}`, onchange: () => tr.replaceWith(line(nearestOption(options, r, field, box.value), true)) },
        values.map((v) => new Option(v || "–", v, false, v === (r[field] ?? ""))));
      return el("td", {}, box);
    };
    const tag = picked ? "chosen by hand" : (r.roles || []).map((k) => ROLE[k]).join(" · ")
      + ((r.roles || []).includes("held_back") ? `: ${[r.off_protocol ? "method from before the current protocol" : null, r.partial ? "partial samples" : null, r.short_head ? "short head training" : null].filter(Boolean).join(", ")}` : "");
    const tr = el("tr", { class: r.kind === "model" ? "model" : "" },
      el("td", { class: "check" }, r.series && inGraph.has(r.series) ? seriesBox(state, r.series, r.label) : null),
      el("td", {}, r.viewer_url ? el("a", { href: r.viewer_url, title: "View this row in the viewer" }, r.label) : r.label, recordLink(r.model_id)),
      el("td", {}, el("span", { class: "kind" }, r.kind === "model" && tag ? `${KIND[r.kind]} · ${tag}` : [KIND[r.kind], r.squashed ? "squash (CanViT's way)" : null, r.crop_subset ? "sees part of the image" : null].filter(Boolean).join(" · "))),
      OPTION_FIELDS.map((field) => (r.kind === "model" ? choice(field) : el("td", {}, r[field] || "–"))),
      el("td", { class: "num" }, fix(r.value, task.digits)),
      reference ? el("td", { class: "num" }, difference(r, reference, task)) : null,
      el("td", { class: "conditions" }, r.conditions || "–"),
      el("td", { class: "source" }, r.source || "–"));
    return tr;
  };
  const hasModel = shown.some((r) => r.kind === "model");
  return el("div", {}, el("div", { class: "scroll" }, el("table", { class: "bench-table" },
    el("tr", {}, el("th", { class: "check", title: "Show the row in the graph above" }, inGraph.size ? allBox([...inGraph], state, "graph") : ""),
      ["name", "kind", "policy", "glimpse", "state", "head", task.metric, reference ? "vs reference" : "", "condition differences", "source"].filter(Boolean).map((h) => el("th", { class: h === task.metric || h === "vs reference" ? "num" : "" }, h))),
    shown.map((r) => line(r)))),
    hasModel ? el("p", { class: "table-hint" }, "For a model, among the rows measured to the end under the current protocol (all samples, the current scene and training crop, a head trained for the protocol length), only the best-score row of the rows with the task protocol's head (the head trained on the model's output) and the row of the trained policy are shown. If there is no such row yet, the best other row is shown as \"not a protocol result (reference)\" and is not put in the overview. Teacher head rows are reference values, so they can only be chosen from the dropdowns, and are shown instead only when there is no protocol head result yet. Choosing another combination with the dropdowns in the policy, glimpse, state and head cells changes that row. The value of the cell you chose stays as it is, and the other cells stay as they are as far as possible.") : null);
}

/* The task's graphs, two to a row: the metric against GFLOPs, the output's cosine with the chosen teacher against GFLOPs (each model's
   output against its own teacher's features; the Teacher dropdown shows one teacher's models), the metric against latency on the device
   the Latency toggle picks (latencyOf), and the output's standardised MSE against the teacher against GFLOPs (the same models; bench/job/mse.py). x is on a log scale in each; one point per row, the glimpse counts or K of one method
   joined by a line. Submitted models and CanViT-B take the categorical colours in a fixed order; every
   other baseline is gray. One set of ticked items (seriesState) serves every graph, its legend and the table's first column. */
function taskCharts(task, state, index, key) {
  const label = teacherLabel(index);
  const device = latencyOf(index);
  const specs = [
    { all: task.flops_series || [], title: `${task.metric} and compute`, xLabel: `GFLOPs, ${task.flops_basis || ""} (log axis)`, yLabel: `${task.metric}${task.higher_better ? "" : " (lower is better)"}`,
      digits: task.digits, xName: "GFLOPs", source: "compute source", empty: "No method of this table has a compute value." },
    { all: task.cosine_series || [], title: `Cosine with ${label} and compute`, xLabel: `GFLOPs, ${task.flops_basis || ""} (log axis)`, yLabel: `cosine with ${label}'s features`, digits: 3, xName: "GFLOPs",
      source: "measured by this system", empty: "No cosine values yet: the models' runs of this task record them (job results \"cosine\")." },
    { all: task.latency_series || [], title: `${task.metric} and latency${device ? `, ${device.label}` : ""}`, xLabel: `${device ? device.method : "GPU ms, batch 1, CUDA graph"} (log axis)`,
      yLabel: `${task.metric}${task.higher_better ? "" : " (lower is better)"}`, digits: task.digits, xName: "ms", source: device ? `timed on the ${device.label} by this system` : "measured by bench latency",
      empty: `No method of this table is timed on the ${device ? device.label : "GPU"} yet.` },
    { all: task.mse_series || [], title: `MSE against ${label} and compute`, xLabel: `GFLOPs, ${task.flops_basis || ""} (log axis)`, yLabel: "MSE, standardised (1 = each position's mean; lower is better)", digits: 3, xName: "GFLOPs",
      source: "measured by this system", empty: "No MSE values yet: the models' runs of this task record them (job results \"mse\")." },
    { all: task.information_series || [], title: `${task.metric} and information`, xLabel: `information gathered, % of the scene's pixels (${task.flops_basis === "one frame" ? "a frame's own K looks" : "after the glimpses"})`,
      yLabel: `${task.metric}${task.higher_better ? "" : " (lower is better)"}`, digits: task.digits, xName: "% of the scene's pixels", xDigits: 1, linear: { min: 0, max: 100, step: 20 },
      source: "computed from the looks (bench/information.py)", empty: "No method of this table has a look geometry the benchmark knows." },
  ];
  if (!specs.some((spec) => spec.all.length)) return null;
  // one colour per method across the page's graphs, the compute graph's order first, so a method keeps its colour in every graph
  const colored = [...new Set(specs.flatMap((spec) => spec.all.filter((s) => s.group !== "baseline").map((s) => s.name)))].slice(0, 8);
  specs.forEach((spec) => { spec.colored = colored; });
  const boxes = specs.map((spec) => {
    const box = el("div", { class: "chart-cell" });
    const draw = () => {      // the graph is drawn anew on every tick: its legend keeps the place it was scrolled to
      const top = box.querySelector(".legend.checks")?.scrollTop || 0;
      box.replaceChildren(seriesChart(spec, state));
      const legend = box.querySelector(".legend.checks");
      if (legend) legend.scrollTop = top;
    };
    state.listeners.push(draw);
    draw();
    return box;
  });
  const names = [...new Set(specs.flatMap((spec) => spec.all.map((s) => s.name)))];      // every box of the legends and the table
  const bar = groupBar(key, names, state);
  bar.prepend(allBox(names, state, "All items"));
  return el("section", {}, bar, el("div", { class: "chart-grid" }, boxes),
    el("p", { class: "table-hint" }, "Compute is the FLOPs of the model body needed to get one output (one image, one frame for video, one video for SSv2) (1 multiply-add = 2 FLOPs). The head and the horizontal-flip averaging are the same for every row, so they are left out. Values measured by this system were counted with torch FlopCounterMode, and paper values use that paper's table, but those given as multiply-adds (MACs) were doubled. Methods that did not report compute are not in the graph. The cosine graph is the model output's cosine similarity with its teacher's features of the same input (the teacher chosen above), averaged over the 32 x 32 cells and the scored samples. The MSE graph is, for the same models, the loss the avit package computes for validation: the output and the teacher's features both standardised per position and channel, then the squared difference averaged over every cell and channel and the scored samples (1.0 is what predicting each position's mean scores; lower is better). The statistics are each position's and channel's mean and standard deviation over 2,048 of the task's scenes (seed 777, all of them when fewer), fitted once per task and teacher, so every model is measured with the same ones. A model's row is charged at its own look policy's average look, as a look's cost depends on where it falls when only the tokens inside the scene are computed. Latency is timed at batch 1 on the device chosen with \"Latency\" above, with the same calls and look policies as FLOPs (a model's look per policy and its read, on still images at the model's still_passes; DINOv3-B's one forward). On the Jetson Nano, the default, each model is exported to TensorRT FP32 engines and timed with trtexec as GPU compute time, with CUDA graphs and the clocks locked with jetson_clocks; a look of a model that computes only the tokens inside the scene is timed at each token count its looks take. On the RTX 5090 it is GPU time measured with bench latency: each call is captured as a CUDA graph and replayed, so Python's launching of kernels is not counted. Methods not timed on the chosen device are not in that graph, such as the DINOv3-B sizes that do not fit in the Nano's memory. The information graph puts each row at the share of the scene's pixels its looks have gathered at full resolution: a token is 16 x 16 samples whatever its side, so a token of side s px gives (16 / s)² samples per pixel, at most 1 (a token finer than the scene's pixels gains nothing more); each pixel counts the finest token that has covered it so far (looking again, or at a coarser scale, adds nothing), and the sum over the scene is divided by its pixel count, so 100% is every pixel seen once at full resolution, as DINOv3-B sees the 512 px scene. A still image is counted after the glimpses so far, a video frame from its own K looks, as a frame's compute is. It depends on where the looks fall and on the tokens' sides only, never on the image, and is computed from the looks the task used (the fixed sequences, the box policies around the stored tracker boxes, EG-C2F's tiles, whose choice among equal tiles leaves it unchanged): the feature canvas glimpse is squares of 64, 128, 384, 768 and 1280 px about the fixation at 1, 1/4, 1/16, 1/36 and 1/64 samples per pixel, CanViT-B's look a window sampled at 128 x 128. A baseline that sees an N x N input once sits at (N / 512)², at most 100%; a method whose look geometry the benchmark does not know is not in that graph. A long legend scrolls within its own box; drag the bar under a legend (or use the arrow keys on it) to make every graph's legend taller or shorter, kept in this browser, and double-click the bar for the default. Untick an item in a legend, or in the table's first column, to leave it out of every graph; the axes follow the items left. \"All items\" above the graphs, or the box at the head of the table's first column, ticks or unticks every item at once. To keep a set of items together, tick them, type a name and press \"Add as a group\" above the graphs: the group's box then ticks or unticks them all, \"only\" shows them alone, and × deletes the group. A group only ticks and unticks, so every row and item stays where it is; the groups are kept in this browser, one set per table. The rows of another teacher's models and of its baselines are not in this page at all: choose that teacher with \"Teacher\" above."));
}

function seriesChart(spec, state) {
  const all = spec.all;
  const width = 560, height = 320, m = { l: 48, r: 14, t: 24, b: 42 };
  const root = el("div", { class: "chart" }, el("h3", {}, spec.title));
  if (!all.length) return el("div", { class: "chart" }, el("h3", {}, spec.title), el("p", { class: "empty" }, spec.empty));
  const names = spec.colored || all.filter((s) => s.group !== "baseline").slice(0, 8).map((s) => s.name);      // colours follow every series, so hiding one keeps the others'
  const colored = all.filter((s) => names.includes(s.name));
  const colorOf = (s) => { const i = names.indexOf(s.name); return i >= 0 ? series(i + 1) : css("--muted"); };
  const items = [...colored, ...all.filter((s) => !colored.includes(s))].map((s) => [s.name, colorOf(s), s.name]);
  const visible = all.filter((s) => state.visible(s.name));
  if (!visible.length) {
    const legend = checkLegend(items, state);
    root.append(el("p", { class: "empty" }, "Every item is left out of the graph. Tick one in the legend or in the table."), legend, legendGrip(legend));
    return root;
  }
  const pts = visible.flatMap((s) => s.points.map((p) => ({ s, x: p[0], y: p[1], note: p[2] })));
  const ys = pts.map((p) => p.y);
  const pad = (Math.max(...ys) - Math.min(...ys) || 1) * 0.08, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const lin = spec.linear;
  const lx = lin ? [] : pts.map((p) => Math.log10(p.x));
  const x0 = lin ? lin.min : Math.floor(Math.min(...lx)), x1 = lin ? Math.max(lin.max, ...pts.map((p) => p.x)) : Math.ceil(Math.max(...lx));
  const X = lin ? (x) => m.l + (x - x0) / (x1 - x0 || 1) * (width - m.l - m.r) : (x) => m.l + (Math.log10(x) - x0) / (x1 - x0 || 1) * (width - m.l - m.r);
  const ticks = lin ? Array.from({ length: Math.floor((x1 - x0) / lin.step) + 1 }, (_, i) => x0 + i * lin.step) : Array.from({ length: x1 - x0 + 1 }, (_, i) => 10 ** (x0 + i));
  const xText = (x) => fix(x, spec.xDigits ?? (x < 10 ? 2 : 0));
  const Y = (y) => height - m.b - (y - y0) / (y1 - y0 || 1) * (height - m.t - m.b);
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", spec.title);
  const add = (name, attrs, text) => { const n = document.createElementNS(NS, name); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; svg.append(n); return n; };
  for (let i = 0; i <= 4; i++) {
    const v = y0 + (y1 - y0) * i / 4;
    add("line", { x1: m.l, x2: width - m.r, y1: Y(v), y2: Y(v), stroke: "var(--grid)", "stroke-width": 1 });
    add("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end", "font-size": 11, fill: "var(--muted)" }, fix(v, spec.digits));
  }
  for (const t of ticks) {
    add("line", { x1: X(t), x2: X(t), y1: m.t, y2: height - m.b, stroke: "var(--grid)", "stroke-width": 1 });
    add("text", { x: X(t), y: height - m.b + 15, "text-anchor": "middle", "font-size": 11, fill: "var(--muted)" }, t.toLocaleString("en-US"));
  }
  add("line", { x1: m.l, x2: width - m.r, y1: height - m.b, y2: height - m.b, stroke: "var(--axis)", "stroke-width": 1 });
  add("text", { x: (m.l + width - m.r) / 2, y: height - 6, "text-anchor": "middle", "font-size": 11, fill: "var(--ink-2)" }, spec.xLabel);
  add("text", { x: 2, y: 11, "font-size": 11, fill: "var(--ink-2)" }, spec.yLabel);
  const order = [...visible.filter((s) => !colored.includes(s)), ...visible.filter((s) => colored.includes(s))];       // gray first, so coloured marks sit on top
  for (const s of order) {
    const color = colorOf(s);
    if (s.points.length > 1) add("path", { d: s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join(""), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
    for (const p of s.points) add("circle", { cx: X(p[0]), cy: Y(p[1]), r: s.points.length > 1 ? 2.5 : 4, fill: color, stroke: "var(--surface)", "stroke-width": s.points.length > 1 ? 1 : 2 });
  }
  root.append(svg);
  const tip = el("div", { class: "tip" });
  root.append(tip);
  const ring = add("circle", { r: 6, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5, opacity: 0 });
  svg.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const px = (event.clientX - box.left) * width / box.width, py = (event.clientY - box.top) * height / box.height;
    const near = pts.reduce((a, b) => (Math.hypot(X(b.x) - px, Y(b.y) - py) < Math.hypot(X(a.x) - px, Y(a.y) - py) ? b : a));
    if (Math.hypot(X(near.x) - px, Y(near.y) - py) > 14) { tip.style.display = "none"; ring.setAttribute("opacity", 0); return; }
    ring.setAttribute("cx", X(near.x)); ring.setAttribute("cy", Y(near.y)); ring.setAttribute("opacity", 1);
    tip.style.display = "block";
    tip.innerHTML = `<b>${near.s.name}</b>${near.note && near.note !== near.s.name ? `, ${near.note}` : ""}<br>${spec.yLabel} ${fix(near.y, spec.digits)}, ${xText(near.x)} ${spec.xName}${near.s.note ? `<br>${near.s.note}` : ""}`;
    const left = (X(near.x) / width) * box.width;
    tip.style.left = `${left > box.width * 0.6 ? left - tip.offsetWidth - 12 : left + 12}px`;
    tip.style.top = `${(Y(near.y) / height) * box.height + 8}px`;
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; ring.setAttribute("opacity", 0); });
  const legend = checkLegend(items, state);
  root.append(legend, legendGrip(legend));
  root.append(el("details", { class: "table" }, el("summary", {}, "Show as table"),
    el("table", {}, el("tr", {}, el("th", {}, "method"), el("th", {}, "point"), el("th", {}, spec.xName), el("th", {}, spec.yLabel), el("th", {}, "source")),
      visible.flatMap((s) => s.points.map((p) => el("tr", {}, el("td", {}, s.name), el("td", {}, p[2] && p[2] !== s.name ? p[2] : "–"), el("td", {}, xText(p[0])), el("td", {}, fix(p[1], spec.digits)), el("td", {}, s.note || spec.source)))))));
  return root;
}

/* The CanViT paper's curves are CanViT-B's, DINOv3-B's student, so they join only that teacher's group (index.curves_teacher); another
   teacher's group shows its own models' curves alone, and no section when none of them has one. */
function curveSection(key, task, index) {
  const curves = index.curves[key];
  if (!curves) return null;
  // A task may list policies with no CanViT curve (ade_square: they duplicated the released CanViT-B's model row), to draw the rows' own.
  const canvit = (!index.teachers || teacher === index.curves_teacher) && Object.values(curves).some((lines) => Object.keys(lines).length);
  const linesOf = (policy) => {
    const lines = canvit ? Object.entries(curves[policy]).map(([name, points], i) => ({ name, points, color: series(i + 1) })) : [];
    const own = task.rows.filter((r) => r.kind === "model" && r.curve && r.policy === policy);
    own.forEach((r) => lines.push({ name: `${r.label}, ${r.head}`, points: r.curve, color: series(lines.length + 1) }));
    return lines;
  };
  const policies = Object.keys(curves).filter((policy) => linesOf(policy).length);
  if (!policies.length) return null;
  const reference = task.rows.find((r) => r.kind !== "model" && r.label.startsWith(`${teacherLabel(index)}, 512`));      // the chosen teacher's row
  const box = el("div", {});
  const draw = (policy) => {
    box.replaceChildren(el("div", { class: "charts" }, lineChart({ title: `${task.metric}, ${policy}`, lines: linesOf(policy), xLabel: "glimpses completed", yLabel: task.metric, refs: reference ? [{ y: reference.value, label: `teacher ${fix(reference.value, 1)}` }] : [] })));
  };
  const pick = el("div", { class: "pick" }, "Policy ", policies.map((policy, i) => el("button", { type: "button", "aria-pressed": i === 0 ? "true" : "false", onclick: (event) => {
    pick.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    event.target.setAttribute("aria-pressed", "true");
    draw(policy);
  } }, policy)));
  draw(policies[0]);
  return el("section", {}, el("h2", {}, canvit ? "Overlaid view with the CanViT curves" : "Along the glimpses"), canvit && task.curve_note ? el("p", {}, task.curve_note) : null, pick, box);
}

/* Only pairs measured on the same looks and videos carry an interval; bold marks an interval that excludes zero. */
function pairSection(task) {
  if (!task.pairs || !task.pairs.length) return null;
  const signed = (v) => `${v >= 0 ? "+" : "−"}${fix(Math.abs(v), task.digits)}`;
  return el("section", {}, el("h2", {}, "Same-condition pairs"),
    el("p", {}, "These are pairs measured on the same videos with the same looks. The difference is computed in the same way as the table's scores (an average with every object given the same weight). The interval is the 95% interval from resampling whole videos and recomputing the same statistic, and it is shown in bold when it excludes 0. Videos with no scored objects are left out, and no interval is given when there are fewer than 10 videos."),
    el("div", { class: "scroll" }, el("table", { class: "bench-table" },
      el("tr", {}, el("th", {}, "pair"), el("th", {}, "row"), el("th", { class: "num" }, "difference"), el("th", { class: "num" }, "95% interval"), el("th", { class: "num" }, "videos"), el("th", { class: "num" }, "objects")),
      task.pairs.map((p) => {
        const clear = p.low !== undefined && (p.low > 0 || p.high < 0);
        return el("tr", { class: clear ? "clear" : "" }, el("td", {}, p.name), el("td", {}, p.row), el("td", { class: "num" }, signed(p.delta)),
          el("td", { class: "num" }, p.low === undefined ? "too few samples" : `[${signed(p.low)}, ${signed(p.high)}]`), el("td", { class: "num" }, p.n), el("td", { class: "num" }, p.objects ?? "–"));
      }))));
}

function taskPage(key, index) {
  if (!key) return el("p", { class: "empty" }, "This task has no table for this view. Choose another table with \"View\" above.");
  const task = scopedTask(index.tasks[key], index);
  const hasModel = task.rows.some((r) => r.kind === "model");
  const state = seriesState(key);
  const page = el("div", {}, el("h2", {}, `${task.title}: ${task.dataset}${task.variant ? `, ${task.variant}` : ""}${resolutionWords(index)}${teacherWords(index)}`),
    task.baseline_only ? el("p", { class: "table-hint" }, task.note || "") : hasModel ? null : el("p", { class: "empty" }, teacherIds(index).length < 2 ? "There are no scores for registered models yet. Model rows come into this table after the cluster runs." : `There are no scores for registered models of the ${index.teachers[teacher].name} teacher${resolutionWords(index) ? " at this resolution" : ""} yet. Model rows come into this table after the cluster runs.`),
    index.not_yet[key] ? el("p", { class: "empty" }, "This task has no job yet, so it is not in the viewer.") : null,
    taskCharts(task, state, index, key), taskTable(task, state), pairSection(task), curveSection(key, task, index));
  // The table's boxes follow the set too (the legend is drawn anew with the graph).
  state.listeners.push(() => page.querySelectorAll("table input.series-check").forEach((box) => { box.checked = state.visible(box.dataset.series); }));
  return page;
}

/* The two views of every task: "our" sees each image's centre square, "their" the whole image, submitted models getting it
   squashed. One toggle picks the view for every tab; a task tab names the family and shows the view's table. */
const VIEW_STORE = "bench.view";
let view = "our";
const familyOf = (index, key) => index.tasks[key].family || key;
const viewOf = (index, key) => index.tasks[key].view || "our";
const families = (index) => [...new Set(index.order.map((key) => familyOf(index, key)))];
const keyOf = (index, family, which = view) => index.order.find((key) => familyOf(index, key) === family && viewOf(index, key) === which);

function viewToggle(index, onchange) {
  const names = Object.keys(index.views || {});
  if (names.length < 2) return null;
  const box = el("div", { class: "pick view-pick", role: "group", "aria-label": "View" }, "View ",
    names.map((name) => el("button", { type: "button", "data-view": name, "aria-pressed": name === view ? "true" : "false", onclick: () => onchange(name) }, index.views[name])));
  return box;
}

/* The Teacher dropdown: the models trained with one teacher (bench/teachers.py) and that teacher's baselines, in every tab but the
   records. Another teacher's rows are no valid comparison, so they are left out of the tables, graphs and legends altogether: there is
   nothing of them to tick (site.CURVES_TEACHER). A model's row, series or pair goes by its model's teacher, the released CanViT-B
   (DINOv3-B's student) included; a baseline row or series by its own "teacher", and one without (SAM 2.1, AdaGlimpse, ...) belongs to no
   teacher and shows in every group. DINOv3-B, the default teacher, comes first. */
const TEACHER_STORE = "bench.teacher";
let teacher = "";
const teacherIds = (index) => Object.keys(index.teachers || {});
const teacherLabel = (index) => (index.teachers || {})[teacher]?.label || "DINOv3-B";
const ofTeacher = (item) => !teacher || !item.teacher || item.teacher === teacher;      // no teacher chosen: an index from before the dropdown
const teacherWords = (index) => (teacherIds(index).length < 2 ? "" : `, ${index.teachers[teacher].name} teacher`);

function teacherPicker(index, onchange) {
  const ids = teacherIds(index);
  if (ids.length < 2) return null;
  const box = el("select", { "aria-label": "Teacher", title: "The models of this teacher and its baselines; the other teachers' rows are not shown", onchange: () => onchange(box.value) },
    ids.map((id) => new Option(index.teachers[id].name, id, false, id === teacher)));
  return el("div", { class: "pick view-pick", role: "group", "aria-label": "Teacher" }, el("label", {}, "Teacher ", box));
}

/* The Resolution toggle: the models run on 512 px scenes, or those run on 720 px scenes (site.resolution_of), shown and compared among
   themselves in every tab but the records. Baselines, teacher rows and reference models (the released CanViT-B) show at every resolution.
   Its choices are the resolutions the chosen teacher's models were run at; with one, every model of the teacher shows. */
const RES_STORE = "bench.resolution";
let resolution = "512";
const resolutionNames = (index) => {
  const run = new Set(index.models.filter((m) => m.role !== "reference" && (!index.teachers || m.teacher === teacher)).map((m) => String(m.resolution)));
  return Object.keys(index.resolutions || {}).filter((name) => run.has(name));
};

function inScope(index) {
  const of = new Map(index.models.map((m) => [m.model_id, m]));
  const byResolution = resolutionNames(index).length >= 2, byTeacher = Boolean(index.teachers);
  return (id) => {
    const m = of.get(id);
    return !m || ((!byTeacher || m.teacher === teacher) && (!byResolution || m.role === "reference" || String(m.resolution) === resolution));
  };
}

function scopedTask(task, index) {
  const keep = inScope(index);
  const series = (list) => (list || []).filter((s) => (s.model_id ? keep(s.model_id) : ofTeacher(s)));
  return { ...task, rows: task.rows.filter((r) => (r.kind === "model" ? keep(r.model_id) : ofTeacher(r))), flops_series: series(task.flops_series), cosine_series: series(task.cosine_series),
    latency_series: series(latencySeries(task, index)), mse_series: series(task.mse_series), information_series: series(task.information_series), pairs: (task.pairs || []).filter((p) => (p.models || []).every(keep)) };
}

function resolutionToggle(index, onchange) {
  const names = resolutionNames(index);
  if (names.length < 2) return null;
  return el("div", { class: "pick view-pick", role: "group", "aria-label": "Resolution" }, "Resolution ",
    names.map((name) => el("button", { type: "button", "data-resolution": name, "aria-pressed": name === resolution ? "true" : "false", onclick: () => onchange(name) }, index.resolutions[name])));
}

const resolutionWords = (index) => (resolutionNames(index).length < 2 ? "" : `, ${index.resolutions[resolution]} models`);

/* The Latency toggle: the device the task graphs' latency is timed on (site.LATENCY_DEVICES), the Jetson Nano first and by default, in
   every tab but the records. Each device has its own series (task.latency_series[device]); a method or baseline size not timed on the
   chosen device is not in its graph, and a device with nothing timed yet shows the graph's empty message. */
const LATENCY_STORE = "bench.latency";
let latency = "";
const latencyDevices = (index) => index.latency_devices || [];
const latencyOf = (index) => latencyDevices(index).find((d) => d.id === latency) || latencyDevices(index)[0] || null;
const latencySeries = (task, index) => (Array.isArray(task.latency_series) ? task.latency_series : (task.latency_series || {})[latencyOf(index)?.id] || []);

function latencyToggle(index, onchange) {
  const devices = latencyDevices(index);
  if (!devices.length) return null;
  return el("div", { class: "pick view-pick", role: "group", "aria-label": "Latency" }, "Latency ",
    devices.map((d) => el("button", { type: "button", "data-latency": d.id, "aria-pressed": d.id === latency ? "true" : "false", title: `The latency graphs: ${d.method}`, onclick: () => onchange(d.id) }, d.label)));
}

const modelName = (m) => (m.step === null || m.step === undefined ? m.name : `${m.name} @${m.step}`);

/* The overview's sort and compute budget, kept while the page is open. Sorting by a task's column puts the better values first (higher or
   lower, as the task's metric is better); a cell without a value goes last. The budget is GFLOPs per scored output (an image after its
   glimpses, a video frame after its K looks), on a log slider from the cheapest reading of the models shown to their most expensive, then
   "unlimited". Under a budget a cell is the best value among the rows the model's best score is picked from (site.mark_roles, "headline"),
   each read at the most compute that fits (site.budget_points): a video row when its K looks fit, a still row after the most glimpses that
   fit. "Unlimited" is the protocol's best score, the cell as it is without a budget. */
let overviewSort = null;          // the task key the rows are sorted by; null: the models' own order
let overviewBudget = Infinity;    // GFLOPs per scored output; Infinity: unlimited
const BUDGET_STEPS = 200;         // slider positions below "unlimited"
const gflopsText = (v) => (v < 10 ? fix(v, 1) : Math.round(v).toLocaleString("en-US"));

function withinBudget(task, id, budget) {
  let found = null;
  for (const r of task.rows) {
    if (r.model_id !== id || !r.headline || !r.budget_points) continue;
    const fit = r.budget_points.filter((p) => p[0] <= budget * (1 + 1e-9));      // cheapest first: the last that fits reads the most
    if (!fit.length) continue;
    const [gflops, value, reading] = fit[fit.length - 1];
    if (!found || (task.higher_better ? value > found.value : value < found.value)) found = { row: r, value, gflops, reading };
  }
  return found;
}

function overviewPage(index) {
  const columns = families(index).map((family) => keyOf(index, family)).filter((key) => key && !index.tasks[key].baseline_only).map((key) => [key, index.tasks[key]]);
  const partial = (row) => row.n_items && row.n_expected && row.n_items < row.n_expected;
  const best = (task, id) => task.rows.find((r) => r.model_id === id && (r.roles || []).includes("best"));     // site.mark_roles: among the protocol head's rows
  const keep = inScope(index);
  const models = index.models.filter((m) => keep(m.model_id));
  const ids = new Set(models.map((m) => m.model_id));
  const costs = columns.flatMap(([, task]) => task.rows.filter((r) => r.headline && r.budget_points && ids.has(r.model_id)).flatMap((r) => r.budget_points.map((p) => p[0])));
  const lo = costs.length ? Math.min(...costs) : 0, hi = costs.length ? Math.max(...costs) : 0;
  const span = hi > lo ? Math.log(hi / lo) : 0;
  const atStep = (step) => (step >= BUDGET_STEPS ? Infinity : lo * Math.exp(span * step / (BUDGET_STEPS - 1)));
  const stepOf = (budget) => (budget === Infinity ? BUDGET_STEPS : span ? Math.max(0, Math.min(BUDGET_STEPS - 1, Math.round(Math.log(budget / lo) / span * (BUDGET_STEPS - 1)))) : 0);
  if (overviewBudget !== Infinity) overviewBudget = costs.length ? atStep(stepOf(overviewBudget)) : Infinity;      // another choice's models: the nearest position

  const entry = (task, m) => {
    if (task.family === "imagenet" && m.has_cls === false) return { text: "no CLS", value: null };
    const empty = task.rows.some((r) => r.model_id === m.model_id) ? "no protocol result yet" : "not run yet";
    if (overviewBudget === Infinity) {
      const row = best(task, m.model_id);
      return row ? { row, value: row.value } : { text: empty, value: null };
    }
    const mine = task.rows.filter((r) => r.model_id === m.model_id && r.headline);
    if (!mine.length) return { text: empty, value: null };
    if (!mine.some((r) => r.budget_points)) return { text: "no FLOPs measured", value: null };
    const pick = withinBudget(task, m.model_id, overviewBudget);
    if (!pick) return { text: "over budget", value: null };
    return { ...pick, note: `${[pick.row.policy, pick.row.state].filter(Boolean).join(" ")}, ${pick.reading}, ${gflopsText(pick.gflops)} GFLOPs` };
  };
  const cell = (task, e) => {
    if (e.value === null) return e.text;
    const text = `${fix(e.value, task.digits)}${partial(e.row) ? "*" : ""}${e.row.off_protocol ? "†" : ""}`;
    const value = e.row.viewer_url ? el("a", { href: e.row.viewer_url, title: e.note ? `${e.note}; view this row in the viewer` : "View this row in the viewer" }, text) : el("span", { title: e.note || "" }, text);
    return e.note ? [value, el("span", { class: "cell-note" }, e.note)] : value;
  };

  const holder = el("div", {});
  const drawTable = () => {
    const lines = models.map((m) => ({ m, cells: columns.map(([, task]) => entry(task, m)) }));
    const by = columns.findIndex(([key]) => key === overviewSort);
    if (by >= 0) {
      const sign = columns[by][1].higher_better ? -1 : 1;
      lines.sort((a, b) => {
        const x = a.cells[by].value, y = b.cells[by].value;
        return x === null || y === null ? (x === null) - (y === null) : sign * (x - y);
      });
    }
    const head = el("tr", {}, el("th", {}, "model"), el("th", {}, "trained on"), columns.map(([key, task]) => {
      const sorted = key === overviewSort;
      return el("th", { class: "num sortable", "aria-sort": sorted ? (task.higher_better ? "descending" : "ascending") : "none" },
        el("button", { type: "button", title: sorted ? "Sorted by this column, the better values first. Click for the models' own order" : `Sort by this column, the better values first (${task.higher_better ? "higher" : "lower"} is better)`,
          onclick: () => { overviewSort = sorted ? null : key; drawTable(); } }, `${task.dataset} ${task.metric}`, el("span", { class: "sort-mark", "aria-hidden": "true" }, sorted ? "▼" : "")));
    }));
    holder.replaceChildren(el("div", { class: "scroll" }, el("table", { class: "bench-table overview" }, head, lines.map(({ m, cells }) => el("tr", { class: "model" },
      el("td", {}, m.viewer_url ? el("a", { href: m.viewer_url, title: "View this model in the viewer" }, modelName(m)) : modelName(m), recordLink(m.model_id)),
      el("td", {}, (m.trained_at ? m.trained_at.slice(0, 10) : "not reported")),
      cells.map((e, i) => el("td", { class: "num" }, cell(columns[i][1], e))))))));
  };

  let slider = null;
  if (costs.length) {
    const input = el("input", { type: "range", min: "0", max: String(BUDGET_STEPS), step: "1", value: String(stepOf(overviewBudget)), "aria-label": "Compute budget in GFLOPs per scored output" });
    const shown = el("output", { class: "budget-value" });
    const label = () => { shown.textContent = overviewBudget === Infinity ? "unlimited" : `≤ ${gflopsText(overviewBudget)} GFLOPs`; input.setAttribute("aria-valuetext", shown.textContent); };
    input.addEventListener("input", () => { overviewBudget = atStep(Number(input.value)); label(); drawTable(); });
    label();
    slider = el("div", { class: "budget" }, el("span", { class: "budget-label" }, "Compute budget"), shown, el("span", { class: "budget-unit" }, "per scored output (an image, or a video frame)"),
      el("span", { class: "budget-track" }, el("span", { class: "budget-end" }, `${gflopsText(lo)} GFLOPs`), input, el("span", { class: "budget-end" }, "unlimited")));
  }
  drawTable();
  return el("div", {}, el("h2", {}, `Overview: ${(index.views || {})[view] || ""}${resolutionWords(index)}${teacherWords(index)}`),
    slider, holder,
    models.length ? null : el("p", { class: "empty" }, "No registered model in this choice yet."),
    el("p", {}, "Click a task's column header to sort the models by it, the better values first (higher or lower, as that metric is better); click it again for the models' own order. A cell without a value goes last. The compute budget limits every cell to what the model scores within that many GFLOPs per scored output: one image after its glimpses, or one video frame after its K looks, each its looks and one read, counted as in the task tabs' compute graphs at the row's own look policy. Among the rows the model's best score is picked from, a video row counts when its K looks fit, and a still image is read after the most glimpses that fit (at most the protocol's 21); the best of them is shown, with the row, the reading and its cost in the small line under the value. \"unlimited\", at the right end, is the protocol's best score, the table as it is without a budget. Under a budget, \"no FLOPs measured\" marks a model whose compute is not measured yet, and \"over budget\" one whose cheapest reading costs more."),
    el("p", {}, "Clicking a model name or a score opens the viewer with that model and that row selected. Every value shown is read through a head trained on the model's own output, over the model's own training episodes (its glimpse count and its look policy); a teacher's head on a model's output is never shown. A model cell is the best value among the results measured to the end under the current protocol (all samples, this view's scene and training crop, the head trained for the protocol length). If there is no such result yet, the cell reads \"no protocol result yet\", and values from partial samples or a short head are only in the task tabs, for reference. Use \"View\" above to switch between the centre square (our preferable) and whole image (their preferable) tables, and \"Resolution\" to switch between the models run on 512 px scenes and those run on 720 px scenes (a 720 px model's 45 x 45 maps are averaged to the 32 x 32 grid; the full-frame model keeps its own cells); baselines, teacher rows and the released CanViT-B are shown at both. \"Teacher\" shows the models trained with that teacher and its baselines only; another teacher's models and baselines are not a valid comparison, so they are not on the page (the released CanViT-B, DINOv3-B's student, is with DINOv3-B, and baselines of no teacher, such as SAM 2.1, are with every teacher). \"Latency\" picks the device the task tabs' latency graphs are timed on, the Jetson Nano or the RTX 5090. In the task tabs you can see all rows, baselines and condition differences."));
}

function recordPage(index, id) {
  const models = id ? index.models.filter((m) => m.model_id === id) : index.models;
  if (!models.length) return el("p", { class: "empty" }, "There are no registered models.");
  const skip = new Set(["train_args", "model_key", "ms_per_look", "viewer_url"]);
  const viewerLinks = (m) => Object.entries(index.viewer).filter(([, entry]) => entry.models[m.model_key]).map(([key, entry]) => el("a", { class: "viewer-link", style: "margin-right:14px", href: `viewer.html?task=${key}&model=${m.model_key}` }, entry.title));
  return el("div", {}, models.map((m) => el("section", {}, el("h2", {}, `${m.name} @${m.step}`), el("div", {}, viewerLinks(m)),
    el("dl", { class: "record" }, Object.entries(m).filter(([k]) => !skip.has(k)).flatMap(([k, v]) => [el("dt", {}, k), el("dd", { class: v === null ? "missing" : "" }, v === null ? "not reported" : Array.isArray(v) ? v.join(", ") || "none" : String(v))])),
    el("details", {}, el("summary", {}, "All training arguments"), el("pre", {}, JSON.stringify(m.train_args, null, 1))))));
}

async function main() {
  try { const kept = parseFloat(localStorage.getItem(LEGEND_STORE)); if (kept > 0) setLegendHeight(kept, false); } catch (e) { /* storage off: the default */ }
  const index = await (await fetch("index.json")).json();
  const asked = new URLSearchParams(location.search).get("view");
  view = [asked, localStorage.getItem(VIEW_STORE)].find((v) => v && (index.views || {})[v]) || "our";
  teacher = [new URLSearchParams(location.search).get("teacher"), localStorage.getItem(TEACHER_STORE)].find((v) => v && (index.teachers || {})[v]) || teacherIds(index)[0] || "";
  resolution = [new URLSearchParams(location.search).get("res"), localStorage.getItem(RES_STORE)].find((v) => v && (index.resolutions || {})[v]) || resolutionNames(index)[0] || "512";
  latency = [new URLSearchParams(location.search).get("latency"), localStorage.getItem(LATENCY_STORE)].find((v) => v && latencyDevices(index).some((d) => d.id === v)) || latencyDevices(index)[0]?.id || "";
  const tabs = [["overview", "Overview"], ...families(index).map((family) => {
    const task = index.tasks[keyOf(index, family, "our") || keyOf(index, family, "their")];
    return [family, `${task.title}: ${task.dataset.split(" ")[0]}`];
  }), ["record", "Model records"]];
  const nav = document.getElementById("tabs");
  const main = document.getElementById("main");
  const toggle = document.getElementById("view-toggle");
  const resToggle = document.getElementById("res-toggle");
  const teacherToggle = document.getElementById("teacher-toggle");
  const latencyBox = document.getElementById("latency-toggle");
  const render = () => {
    let [route, argument] = location.hash.slice(1).split("/");
    if (route && index.tasks[route] && !families(index).includes(route)) {        // an old link to one view's table, e.g. #davis_whole: that view and the task's tab
      view = viewOf(index, route);
      localStorage.setItem(VIEW_STORE, view);
      history.replaceState(null, "", `#${familyOf(index, route)}`);
      route = familyOf(index, route);
    }
    const current = route || "overview";
    nav.querySelectorAll("a").forEach((a) => a.setAttribute("aria-current", a.dataset.key === current ? "page" : "false"));
    toggle.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.view === view ? "true" : "false"));
    toggle.hidden = current === "record";
    if (teacherToggle) {
      teacherToggle.querySelectorAll("select").forEach((box) => { box.value = teacher; });
      teacherToggle.hidden = current === "record" || teacherIds(index).length < 2;
    }
    if (resToggle) {      // its choices are the chosen teacher's resolutions, so it is drawn anew
      const resPicker = resolutionToggle(index, (name) => { resolution = name; localStorage.setItem(RES_STORE, name); render(); });
      resToggle.replaceChildren(...(resPicker ? resPicker.childNodes : []));
      resToggle.hidden = current === "record" || !resPicker;
    }
    if (latencyBox) {
      latencyBox.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.latency === latency ? "true" : "false"));
      latencyBox.hidden = current === "record" || !latencyDevices(index).length;
    }
    if (current === "overview") main.replaceChildren(overviewPage(index));
    else if (current === "record") main.replaceChildren(recordPage(index, argument ? decodeURIComponent(argument) : null));
    else main.replaceChildren(taskPage(keyOf(index, current), index));
    window.benchReady = true;
  };
  const picker = viewToggle(index, (name) => { view = name; localStorage.setItem(VIEW_STORE, name); render(); });
  if (picker) toggle.replaceChildren(...picker.childNodes);
  const teacherBox = teacherPicker(index, (id) => { teacher = id; localStorage.setItem(TEACHER_STORE, id); render(); });
  if (teacherBox && teacherToggle) teacherToggle.replaceChildren(...teacherBox.childNodes);
  const latencyPicker = latencyToggle(index, (id) => { latency = id; localStorage.setItem(LATENCY_STORE, id); render(); });
  if (latencyPicker && latencyBox) latencyBox.replaceChildren(...latencyPicker.childNodes);
  for (const [key, label] of tabs) nav.append(el("a", { href: `#${key}`, class: "tab", "data-key": key }, label));
  nav.append(el("a", { href: "viewer.html", class: "tab", onclick: (event) => {      // the viewer opens at the same view
    const family = location.hash.slice(1).split("/")[0];
    const target = Object.keys(index.viewer).find((key) => index.viewer[key].family === family && index.viewer[key].view === view && Object.keys(index.viewer[key].models).length)
      || Object.keys(index.viewer).find((key) => index.viewer[key].view === view && Object.keys(index.viewer[key].models).length);
    if (target) { event.preventDefault(); location.href = `viewer.html?task=${target}`; }
  } }, "Viewer"));
  window.addEventListener("hashchange", render);
  render();
}
main();
