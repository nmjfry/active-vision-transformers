"use strict";
/* The viewer: task, model, setting and sample are chosen here; Rerun draws the panels, and the side panel holds what the explanation
   pages said about each step, with the numbers and the evidence behind a clicked cell. */

const $ = (id) => document.getElementById(id);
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
const fix = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const series = (i) => css(`--series-${i}`);
const decode = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
const GRID = 32;
const OBJECT_COLORS = ["#eb6834", "#2a78d6", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"];
const objectColor = (id) => (id ? OBJECT_COLORS[(id - 1) % OBJECT_COLORS.length] : "#898781");

const POLICY_TEXT = {
  "R-IID": "Picks the position at random each time. As this is CanViT's method, the window is drawn so that it lies inside the scene, so the positions cluster towards the centre.",
  "U-IID": "Picks the position at random each time, uniformly over the whole scene. The edges have the same probability as the centre.",
  "F-IID": "Looks at the whole scene first, and from then on picks the position at random.",
  C2F: "Sets the positions in the order: whole, 4 equal parts, 16 equal parts. The order within the same stage is random.",
  "EG-C2F": "The stages of C2F in the same order, but within a stage the next part is the one not yet seen where the model's own segmentation probe is least certain (the highest mean entropy of its class distribution over the part's canvas cells), read from the canvas after every look. CanViT's entropy-guided coarse-to-fine, with its released ADE20K probe.",
  "Obj": "A light detector-tracker (YOLO11n with ByteTrack, run on the same frames) gives each object's box. The first look of a frame is at the centre of one object's box, the objects taken in turn frame by frame; each later look is, half the time, drawn from a Gaussian around a random object's box centre with a quarter of the box's width and height as its spread, and otherwise at a uniformly random place (U-IID). The detector's cost is counted in every frame.",
  "Obj-MF-Overlap": "Several fixations in one look: a fixation on the centre of every object's box from the same detector-tracker (YOLO11n with ByteTrack), and the rest of the frame's K at uniformly random places (U-IID); up to 4 fixations make one look, in which every fixation's own pattern is taken (avit token sets, case separate), so K = 8 is two such looks. The model was trained with one fixation a look; nothing is trained for this. The detector's cost is counted in every frame.",
  "Obj-MFS-Overlap": "As Obj-MF-Overlap, a fixation on the centre of every tracked object's box first; each further fixation of the frame's K is, half the time, at a uniformly random place (U-IID), and otherwise drawn as Obj's looks are (a Gaussian around a box centre with a quarter of the box's width and height as its spread) for an object chosen at random among those with the fewest fixations so far. Up to 4 fixations make one look (case separate).",
  "Obj-Overlap": "As Obj-MFS-Overlap, but every further fixation is drawn around the object with the fewest fixations so far; none is uniformly random.",
  "Obj-MF-Tile": "Obj-MF-Overlap's fixations, but each look of up to 4 is a tiling (tile64) instead of separate patterns: squares that do not overlap, on a grid from the scene's corner, each as small as the finest box any of the look's fixations gives that place, with the pattern's 96 px ring taken as 64 px boxes.",
  "Obj-MFS-Tile": "Obj-MFS-Overlap's fixations, but each look of up to 4 is a tiling (tile64) instead of separate patterns: squares that do not overlap, on a grid from the scene's corner, each as small as the finest box any of the look's fixations gives that place, with the pattern's 96 px ring taken as 64 px boxes.",
  "Obj-Tile": "Obj-Overlap's fixations, but each look of up to 4 is a tiling (tile64) instead of separate patterns: squares that do not overlap, on a grid from the scene's corner, each as small as the finest box any of the look's fixations gives that place, with the pattern's 96 px ring taken as 64 px boxes.",
  "Obj-MF-Tile128": "Obj-MF-Overlap's fixations, but each look of up to 4 is a tiling (tile128) instead of separate patterns: squares that do not overlap, on a grid from the scene's corner, each as small as the finest box any of the look's fixations gives that place, with the pattern's 96 px ring taken as 128 px boxes.",
  "Obj-MFS-Tile128": "Obj-MFS-Overlap's fixations, but each look of up to 4 is a tiling (tile128) instead of separate patterns: squares that do not overlap, on a grid from the scene's corner, each as small as the finest box any of the look's fixations gives that place, with the pattern's 96 px ring taken as 128 px boxes.",
  "Obj-Tile128": "Obj-Overlap's fixations, but each look of up to 4 is a tiling (tile128) instead of separate patterns: squares that do not overlap, on a grid from the scene's corner, each as small as the finest box any of the look's fixations gives that place, with the pattern's 96 px ring taken as 128 px boxes.",
  "Obj-MOV": "As Obj, but every box look is on the object that moves most in the video, known beforehand (an oracle from the ground truth); the boxes themselves still come from the tracker.",
  F2C: "The reverse order of C2F. Looks at the small pieces first and at the whole last.",
  RFS: "Looks at the whole scene every time.",
};
const STATE_TEXT = {
  keep: "<b>keep:</b> carries on looking on top of the memory built up to the previous frame.",
  reset: "<b>reset:</b> empties the memory every frame. This is the control group that measures the effect of memory.",
};

/* ---------- Choosing what to show ---------- */
const params = new URLSearchParams(location.search);
const state = { t: params.has("t") ? +params.get("t") : null, cell: null, evidence: "model", movedByUser: false };
let index, task, taskKey, modelKey, setting, compare, compareModel = "", sample, handle = null;     // compareModel: B's model key, read by the side panel (teacherNote)
let panelA = null, panelB = null;
let refreshers = [];

function go(changes) {
  for (const [key, value] of Object.entries(changes)) {
    if (value === null || value === "") params.delete(key);
    else params.set(key, value);
  }
  if (state.t !== null && !("t" in changes)) params.set("t", state.t);
  location.search = params.toString();
}

function fill(box, options, selected, onchange) {
  box.replaceChildren(...options.map(([value, label, disabled]) => new Option(label, value, false, value === selected)));
  [...box.options].forEach((option, i) => { option.disabled = !!options[i][2]; });
  box.onchange = () => onchange(box.value);
}

/* Settings of one model for a menu; rows of the policy the model was trained with say so. */
const settingOptions = (model, disabled = () => false) => Object.entries(model.settings).map(([key, entry]) => [key, entry.trained ? `${entry.label} · trained policy` : entry.label, disabled(key)]);

/* B's setting when B's model is chosen: A's setting on another model, so the two differ in the model only; on A's own model, A's row
   with one thing changed (keep against reset, or the other head); otherwise B's default row, never A's own. "" when there is none. */
function settingFor(model, aSetting) {
  const settings = task.models[model].settings;
  if (model !== modelKey && aSetting in settings) return aSetting;
  const a = task.models[modelKey].settings[aSetting];
  const sibling = model === modelKey && Object.keys(settings).find((key) => key !== aSetting && ["policy", "budget", "view"].every((field) => settings[key][field] === a[field]));
  if (sibling) return sibling;
  const preferred = task.models[model].default_setting;
  if (!(model === modelKey && preferred === aSetting) && preferred in settings) return preferred;
  return Object.keys(settings).find((key) => !(model === modelKey && key === aSetting)) || "";
}

function choose() {
  const tasks = Object.keys(index.viewer).filter((key) => Object.keys(index.viewer[key].models).length);
  if (!tasks.length) return false;
  taskKey = tasks.includes(params.get("task")) ? params.get("task") : tasks[0];
  task = index.viewer[taskKey];
  const models = Object.keys(task.models);
  modelKey = models.includes(params.get("model")) ? params.get("model") : models[0];
  const settings = task.models[modelKey].settings;
  setting = params.get("row") in settings ? params.get("row") : (task.models[modelKey].default_setting || Object.keys(settings)[0]);
  const pick = `${modelKey}__${setting}`;

  // B, picked like A: a model, then one of its settings. The URL keeps it as compare=<model>__<setting>.
  const raw = params.get("compare") || "";
  const cut = raw.lastIndexOf("__");
  compareModel = cut > 0 ? raw.slice(0, cut) : "";
  let compareSetting = cut > 0 ? raw.slice(cut + 2) : "";
  if (!(compareModel in task.models)) compareModel = "";
  if (compareModel && (!(compareSetting in task.models[compareModel].settings) || (compareModel === modelKey && compareSetting === setting))) compareSetting = settingFor(compareModel, setting);
  if (!compareSetting) compareModel = "";
  compare = compareModel ? `${compareModel}__${compareSetting}` : "";

  const samples = [...task.samples].filter((s) => pick in s.scores).sort((a, b) => a.scores[pick] - b.scores[pick]);
  sample = samples.find((s) => s.id === params.get("sample")) || samples[0];
  // The view toggle: the task list holds the tasks of one view, centre square or whole image. Switching keeps the task,
  // model, row and sample where the other view has them.
  const viewName = task.view || "our";
  const inView = Object.keys(index.viewer).filter((key) => (index.viewer[key].view || "our") === viewName);
  fill($("task"), [...inView.map((key) => [key, index.viewer[key].title, !tasks.includes(key)]), ...Object.entries(index.not_yet).map(([key, title]) => [key, `${title} (no job yet)`, true])], taskKey, (value) => { location.search = new URLSearchParams({ task: value }).toString(); });
  $("view-toggle").replaceChildren(...Object.entries(index.views || {}).map(([name, label]) => {
    const target = tasks.find((key) => index.viewer[key].family === task.family && index.viewer[key].view === name) || tasks.find((key) => index.viewer[key].view === name);
    return el("button", { type: "button", "aria-pressed": name === viewName ? "true" : "false", disabled: target ? null : "disabled", title: target ? "" : "This view has no results yet",
      onclick: () => { if (name !== viewName && target) { params.set("task", target); params.delete("compare"); location.search = params.toString(); } } }, label.split(": ")[1] || label);
  }));
  $("home").href = `./?view=${viewName}#${task.family || taskKey}`;
  fill($("model"), models.map((key) => [key, task.models[key].label]), modelKey, (value) => go({ model: value, row: null }));
  fill($("setting"), settingOptions(task.models[modelKey]), setting, (value) => go({ row: value }));
  fill($("compare-model"), [["", "None"], ...models.map((key) => [key, task.models[key].label])], compareModel, (value) => {
    const chosen = value ? settingFor(value, setting) : "";
    go({ compare: chosen ? `${value}__${chosen}` : null });
  });
  fill($("compare-setting"), compareModel ? settingOptions(task.models[compareModel], (key) => compareModel === modelKey && key === setting) : [["", "–"]], compareSetting, (value) => go({ compare: `${compareModel}__${value}` }));
  $("compare-setting").disabled = !compareModel;
  // The list names its measure: J&F, mIoU or RMSE of this sample; for ImageNet and SSv2 the top-1 (right or wrong) and the right class's probability.
  const sampleLabel = (s) => {
    const value = fix(s.scores[pick], task.kind === "depth" ? 3 : 1);
    if (!s.right) return `${s.id} (${task.measure} ${value})`;
    const right = s.right[pick] === true ? "right" : s.right[pick] === false ? "wrong" : "?";
    return `${s.id} (top-1 ${right}, probability of the true class ${value}%)`;
  };
  fill($("sample"), samples.map((s) => [s.id, sampleLabel(s)]), sample.id, (value) => go({ sample: value }));
  const at = samples.indexOf(sample);
  $("prev").disabled = at <= 0;
  $("next").disabled = at >= samples.length - 1;
  $("prev").onclick = () => go({ sample: samples[Math.max(at - 1, 0)].id });
  $("next").onclick = () => go({ sample: samples[Math.min(at + 1, samples.length - 1)].id });
  return true;
}

/* ---------- Time, shared with Rerun ---------- */
// ViewerControlRequest.set_time_cursor (6) { timeline (2) { name (1) }, time (3) { time (1) }, play_state (5) }, encoded by hand.
// The field numbers are those of Rerun 0.42.0, which the system pins.
const varint = (n) => { const out = []; let v = BigInt(n); while (v > 127n) { out.push(Number(v & 127n) | 128); v >>= 7n; } out.push(Number(v)); return out; };
const lengthField = (no, bytes) => [(no << 3) | 2, ...varint(bytes.length), ...bytes];
const numberField = (no, n) => [(no << 3) | 0, ...varint(n)];
const setTime = (timeline, t) => new Uint8Array(lengthField(6, [
  ...lengthField(2, lengthField(1, [...new TextEncoder().encode(timeline)])),
  ...lengthField(3, numberField(1, t)),
  ...numberField(5, 1),
]));

/* The viewer refuses control while it is painting a frame, so a refused move is tried again shortly. */
function pushTime(value, tries = 20) {
  if (!handle) return;
  const again = () => { if (tries > 0) setTimeout(() => pushTime(value, tries - 1), 100); };
  setTimeout(() => {
    try {
      Promise.resolve(handle.viewer_control(setTime(task.timeline, value))).catch(again);
    } catch {
      again();
    }
  }, 0);
}
function moveTo(value) {
  state.t = value;
  showTime();
  pushTime(value);
}
function showTime() {
  const values = panelA.values;
  const i = values.indexOf(state.t);
  if (i >= 0) $("time").value = i;
  $("time-value").textContent = state.t;
  refreshers.forEach((refresh) => refresh());
}
function onEvent(raw) {
  const event = typeof raw === "string" ? JSON.parse(raw) : raw;
  window.lastViewerEvent = event;
  if (event.type === "time_update") {
    const value = Math.round(event.time);
    if (panelA.values.includes(value) && value !== state.t && state.settled) { state.t = value; showTime(); }
  } else if (event.type === "pause" && !state.settled) {
    settle();
  } else if (event.type === "selection_change") {
    const item = (event.items || []).find((entry) => entry.type === "entity" && entry.position);
    if (item) pickCell(item.entity_path, item.position);
  }
}
function settle() {
  if (state.settled) return;
  state.settled = true;
  moveTo(state.t);
}
/* A click's position is in the coordinates of what the panel draws: map it to a cell of the output grid. */
function pickCell(path, position) {
  const [x, y] = position;
  let size = panelA.frame_size || [256, 256];      // tracking: the page's frames (the centre square)
  if (task.kind === "classification" || task.kind === "action") return;
  if (/feature|cosine$/.test(path)) size = [GRID, GRID];
  else if (task.kind === "depth") size = /depth$|error$|truth$/.test(path) ? panelA.page_size || [160, 120] : /scene|looks|fovea/.test(path) ? [512, 512] : null;     // whole frames of an earlier protocol
  else if (task.kind === "segmentation") size = /segmentation|truth$|right$/.test(path) ? [128, 128] : /scene|looks|fovea/.test(path) ? [512, 512] : null;
  if (!size) return;
  const row = Math.floor(y / size[1] * GRID), col = Math.floor(x / size[0] * GRID);
  if (row < 0 || col < 0 || row >= GRID || col >= GRID) return;
  state.cell = [row, col];
  refreshers.forEach((refresh) => refresh());
}

/* ---------- Small parts of the side panel ---------- */
/* Rerun panel titles: a step, a source (teacher, then the model, or A and B) and what it shows. */
const panels = (no, what, teacher = true) => [...(teacher ? ["teacher"] : []), ...(compare ? ["A", "B"] : ["model"])].map((who) => `${no} ${who} ${what}`).join(", ");
const step = (title, where, text, ...body) => el("details", { open: "open" }, el("summary", {}, title), where ? el("p", { class: "where" }, `Panels: ${where}`) : null, text ? el("p", { html: text }) : null, ...body);
const key = (items) => el("div", { class: "key" }, items.map(([color, text]) => el("span", {}, el("i", { style: `background:${color}` }), text)));
function bars(rows, max = 1) {
  return el("div", {}, rows.map((row) => el("div", { class: "bar-row" }, el("span", { class: "name", title: row.name }, row.name), el("span", { class: "track" }, el("span", { class: "fill", style: `display:block;width:${100 * row.value / max}%;background:${row.color || "var(--series-1)"}` })), el("span", { class: "value" }, row.text))));
}
function switcher(options, current, onpick) {
  return el("div", { class: "switch" }, options.map(([value, label]) => el("button", { type: "button", "aria-pressed": value === current ? "true" : "false", onclick: () => onpick(value) }, label)));
}
const table = (head, rows) => el("table", {}, el("tr", {}, head.map((h, i) => el("th", { class: i ? "num" : "" }, h))), rows.map((row) => el("tr", {}, row.map((cell, i) => el("td", { class: i ? "num" : "" }, cell)))));
const pickName = (spec) => { const [k, s] = spec.split(/__(?!.*__)/); return `${task.models[k].label}: ${task.models[k].settings[s].label}`; };
const lookText = () => {
  const model = task.models[modelKey];
  return model.look_kind === "fixation" ? `One look of this model is ${model.tokens_per_look} tokens around a fixation point. They are dense in the centre and grow sparser further out, and the whole scene is seen a little. The box is the densest region. As there is no window size, only the policy's positions are used.` : "This model receives the window's position and size together for each look. The box is the window.";
};
// The model's teacher (bench/teachers.py): its name in the texts, and its base recording (base/<sample>.rrd for the default teacher,
// base/<teacher>/<sample>.rrd for another). A comparison with a model of another teacher shows A's teacher; B's cosine is to its own.
const teacherName = (key = modelKey) => task.models[key]?.teacher_name || "DINOv3 ViT-B/16";
const teacherLabel = (key = modelKey) => task.models[key]?.teacher_label || "DINOv3-B";
const teacherPath = (key = modelKey) => (task.models[key] && task.models[key].teacher_default === false ? `${task.models[key].teacher}/` : "");
const teacherRow = () => `Teacher, ${teacherLabel()} (same input)`;
const teacherNote = () => (compareModel && task.models[compareModel] && task.models[compareModel].teacher !== task.models[modelKey].teacher
  ? el("p", { class: "hint" }, `A's teacher is ${teacherName()} and B's is ${teacherName(compareModel)}: the teacher shown is A's, and B's cosine is to its own teacher.`) : "");
const partialNote = (panel) => (panel.n_items < panel.n_expected ? el("p", { class: "hint" }, `The overall score is measured on ${panel.n_items} of ${panel.n_expected}.`) : "");     // "", not null: replaceChildren would print null as text

/* ---------- Tracking ---------- */
function trackingPanel() {
  const a = panelA, frames = a.values.length;
  const J = (panel) => [fix(panel.model.j), fix(panel.model.f), fix(panel.model.jf)];
  const own = (panel, letter) => (panel.own_setting ? [[`Propagation setting the ${letter}model used`, "–", "–", fix(panel.own_setting.jf)]] : []);
  const rows = [[compare ? `A ${a.label}` : a.label, ...J(a)], ...own(a, compare ? "A " : ""), ...(panelB ? [[`B ${panelB.label}`, ...J(panelB)], ...own(panelB, "B ")] : []), [teacherRow(), fix(a.teacher.j), fix(a.teacher.f), fix(a.teacher.jf)]];
  const frameTable = el("div", {});
  const evidence = el("div", {});
  refreshers.push(() => {
    const t = state.t, at = t - 1, valid = t >= 1 && a.objects.some((id) => a.model.j_frames[id][at] !== null && a.model.j_frames[id][at] !== undefined);
    frameTable.replaceChildren(valid ? table([`Frame ${t}`, "J", "F", "Teacher J", "Teacher F"], a.objects.map((id) => [`Object ${id}`, ...[a.model.j_frames, a.model.f_frames, a.teacher.j_frames, a.teacher.f_frames].map((table) => (table[id] && table[id][at] !== null && table[id][at] !== undefined ? fix(100 * table[id][at]) : "–"))])) : el("p", { class: "hint" }, `Frame ${t} does not count towards the score. For each object, the frame where its ground-truth mask was given (the frame where it was first seen) and the frames before it are left out, and for DAVIS and MOSE the last frame of the video is also left out.`));
    drawEvidence(evidence);
  });
  $("panel").replaceChildren(
    el("h2", {}, `${sample.id}, ${frames} frames`), el("p", {}, a.head),
    table(["This video", "J", "F", "J&F"], rows), partialNote(a), teacherNote(),
    step("1. Source", "4 truth, 2 teacher input: whole frame", "<b>Each object's ground-truth mask is given once</b>, at the first frame it occupies a cell of the 32×32 grid (the first frame for most objects), and the model has to find the same object on its own in the later frames. The ground truth drawn alongside in the panels is used only for scoring."),
    step("2. Making the model input", panels(2, "looks", false), `${a.scene === "whole, aspect kept" ? `Keeps the whole frame at its own aspect and brings its short side to ${task.models[modelKey].scene_px} px (this model's way), then looks` : `${a.scene === "centre square" ? "Cuts out the centre square of the frame (based on the short side) and makes it" : "Changes the aspect ratio of the whole frame and makes it"} into a ${task.models[modelKey].scene_px}×${task.models[modelKey].scene_px} scene, then looks`} <b>${a.budget}</b> times. <b>${a.policy}:</b> ${POLICY_TEXT[a.policy] || ""} ${STATE_TEXT[a.state] || ""} ${lookText()}`),
    step("3. Model output", `${panels(3, "output")}, 3 change from the last frame`, "After the frame's last look, it reads the " + teacherName() + " features of the whole scene (32×32 cells, one vector per cell). As the numbers cannot be seen as they are, they are coloured with 3 principal components of the teacher features. Similar features mean similar colours. The teacher sees the whole anew every frame, so it follows motion at once. If the model's amount of change is much smaller than the teacher's, it means the output lags behind."),
    step("4. Task output: label propagation", panels(4, "mask"), "No layer is trained. For each cell of the current frame, its features are compared with every cell of the first frame, of any frame where an object was given, and of the latest 7 frames. Mixing the labels of the 5 most similar cells in proportion to their similarity gives that cell's label. It is the answer to <b>“where is the object marked at the start now”, for each frame</b>. Clicking a cell in any panel shows the evidence below.", evidence),
    step("5. Score: J&F", `${panels(5, "J: overlap")}, ${panels(5, "F: boundary")}, 5 J by frame, 5 F by frame`, "<b>J</b> is overlapping pixels ÷ pixels in at least one of the two. <b>F</b> checks whether the boundaries of the prediction and the ground truth match within a small tolerance. Each object is scored from the frame after it was given to the end of the video by the set's own rule (DAVIS and MOSE leave out the last frame, YouTube-VOS scores it); frames are averaged per object, then over objects, and the mean of J and F is J&F.",
      key([[series(1), "Overlap, right boundary"], [series(2), "Model only, wrong boundary"], [series(3), "Ground truth only, missed boundary"]]), frameTable));
}

function drawEvidence(box) {
  const sources = [["model", panelB ? "A" : "Model"], ...(panelB ? [["compare", "B"]] : []), ["teacher", "Teacher"]];
  const chosen = state.evidence === "teacher" ? panelA.teacher_explain : state.evidence === "compare" && panelB ? panelB.explain : panelA.explain;
  const parts = [switcher(sources, state.evidence, (value) => { state.evidence = value; drawEvidence(box); })];
  if (!chosen) { box.replaceChildren(...parts, el("p", { class: "hint" }, "This video is too short, so no evidence was saved.")); return; }
  const nearest = chosen.frames.reduce((best, frame, i) => (Math.abs(frame - state.t) < Math.abs(chosen.frames[best] - state.t) ? i : best), 0);
  parts.push(switcher(chosen.frames.map((frame) => [frame, `Frame ${frame}`]), chosen.frames[nearest], (frame) => moveTo(frame)));
  if (!state.cell) { box.replaceChildren(...parts, el("p", { class: "hint" }, `Evidence is saved for frames ${chosen.frames.join(", ")}. Choose a frame and click a cell in a Rerun panel.`)); return; }
  const [row, col] = state.cell, frameNow = chosen.frames[nearest];
  const at = (nearest * GRID * GRID + row * GRID + col) * 5;
  const context = decode(chosen.context), weight = decode(chosen.weight), label = decode(chosen.label);
  const cell = new Uint16Array(decode(chosen.cell).buffer);
  const picks = [0, 1, 2, 3, 4].map((k) => ({ source: context[at + k], cell: cell[at + k], weight: weight[at + k] / 255, label: label[at + k] }));
  const tileFor = (frame, boxes, caption) => {
    const node = el("canvas", { width: 111, height: 62 });
    const image = new Image();
    image.onload = () => {
      const c = node.getContext("2d");
      c.drawImage(image, 0, 0, node.width, node.height);
      const w = node.width / GRID, h = node.height / GRID;
      for (const b of boxes) { c.strokeStyle = b.color; c.lineWidth = 1 + b.weight * 3; c.strokeRect(b.col * w, b.row * h, Math.max(w, 2), Math.max(h, 2)); }
    };
    image.src = `rrd/${taskKey}/frames/${sample.id}/${frame}.jpg`;
    return el("div", { class: "tile" }, node, caption);
  };
  const framesUsed = chosen.sources[nearest];
  const tiles = framesUsed.map((frame, i) => tileFor(frame, picks.filter((p) => p.source === i).map((p) => ({ row: Math.floor(p.cell / GRID), col: p.cell % GRID, weight: p.weight, color: objectColor(p.label) })), i === 0 ? "First frame (ground truth)" : `Frame ${frame}`));
  const votes = new Map();
  for (const p of picks) votes.set(p.label, (votes.get(p.label) || 0) + p.weight);
  box.replaceChildren(...parts,
    el("p", {}, `These are the places frame ${frameNow}, row ${row + 1}, column ${col + 1} takes its label from. The thicker the box, the larger its weight, and the box colour is that cell's label.`),
    el("div", { class: "tiles" }, tileFor(frameNow, [{ row, col, weight: 0.6, color: "#ffffff" }], "Current frame"), tiles),
    bars([...votes.entries()].sort((a, b) => b[1] - a[1]).map(([id, value]) => ({ name: id ? `Object ${id}` : "Background", value, text: `${fix(100 * value, 0)}%`, color: objectColor(id) }))));
}

/* ---------- Segmentation ---------- */
function classChart(values, classes, average) {
  const rows = values.map((v, i) => ({ v, name: classes[i] })).filter((r) => r.v !== null).map((r) => ({ v: 100 * r.v, name: r.name })).sort((a, b) => b.v - a.v);
  const W = 360, H = 110, left = 22, gap = (W - left) / Math.max(rows.length, 1);
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "IoU per class, highest first");
  const add = (name, attrs, text) => { const n = document.createElementNS(NS, name); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; svg.append(n); return n; };
  const Y = (v) => H - 6 - v / 100 * (H - 14);
  for (const v of [0, 50, 100]) { add("line", { x1: left, x2: W, y1: Y(v), y2: Y(v), stroke: "var(--grid)" }); add("text", { x: left - 4, y: Y(v) + 3, "text-anchor": "end", "font-size": 8, fill: "var(--muted)" }, v); }
  const tip = el("div", { class: "tip" });
  const chart = el("div", { class: "class-chart" }, svg, tip);
  rows.forEach((row, i) => {
    const bar = add("rect", { x: left + i * gap + 0.2, width: Math.max(gap - 0.4, 0.5), y: Y(row.v), height: Y(0) - Y(row.v), fill: "var(--series-1)" });
    const hit = add("rect", { x: left + i * gap, width: gap, y: 0, height: H, fill: "transparent" });
    hit.addEventListener("mousemove", () => { tip.style.display = "block"; tip.textContent = `${row.name}: ${fix(row.v)}`; tip.style.left = `${Math.min(100 * (left + i * gap) / W, 62)}%`; bar.setAttribute("fill", "var(--series-2)"); });
    hit.addEventListener("mouseleave", () => { tip.style.display = "none"; bar.setAttribute("fill", "var(--series-1)"); });
  });
  if (average !== null && average !== undefined) { add("line", { x1: left, x2: W, y1: Y(average), y2: Y(average), stroke: "var(--series-2)", "stroke-width": 1.2 }); add("text", { x: W - 2, y: Y(average) - 3, "text-anchor": "end", "font-size": 9, fill: "var(--ink)" }, `Mean = mIoU ${fix(average)}`); }
  return chart;
}

function segmentationPanel() {
  const a = panelA, classes = a.classes, reads = a.values;
  const summary = el("div", {});
  const cellBox = el("div", {});
  const imageBox = el("div", {});
  const classBox = el("div", {});
  const classKeys = Object.keys(a.per_class || {});
  let classKey = classKeys.includes("21") ? "21" : classKeys[0];
  const topRows = (ids, shares, at) => [0, 1, 2, 3, 4].map((k) => { const i = at(k); return { name: classes[ids[i]], value: shares[i] / 255, text: `${fix(100 * shares[i] / 255, 0)}%` }; });
  const drawClasses = () => {
    if (!classKey) { classBox.replaceChildren(); return; }
    const average = classKey === "teacher" ? a.teacher_same_samples : (a.curve || []).find(([n]) => String(n) === classKey)?.[1];
    classBox.replaceChildren(switcher(classKeys.map((value) => [value, value === "teacher" ? "Teacher" : `after #${value}`]), classKey, (value) => { classKey = value; drawClasses(); }), classChart(a.per_class[classKey], classes, average));
  };
  refreshers.push(() => {
    const r = Math.max(reads.indexOf(state.t), 0);
    const rows = [[compare ? `A ${a.label}` : a.label, fix(a.miou[r]), fix(a.curve?.[r]?.[1])], ...(panelB ? [[`B ${panelB.label}`, fix(panelB.miou[r]), fix(panelB.curve?.[r]?.[1])]] : []), [teacherRow(), fix(a.teacher_miou), fix(a.teacher_same_samples)]];
    summary.replaceChildren(table([`mIoU after glimpse ${reads[r]}`, "This image", "Overall"], rows));
    const [row, col] = state.cell || [16, 16];
    const cellAt = row * GRID + col;
    const ids = decode(a.top5_ids), shares = decode(a.top5_shares), teacherIds = decode(a.teacher_top5_ids), teacherShares = decode(a.teacher_top5_shares);
    cellBox.replaceChildren(...(state.cell ? [] : [el("p", { class: "hint" }, "Click a cell in a Rerun panel to see that cell's values. For now it is the centre cell.")]),
      el("p", {}, `Top 5 classes of row ${row + 1}, column ${col + 1}`), el("div", { class: "where" }, "Model"), bars(topRows(ids, shares, (k) => (r * 5 + k) * GRID * GRID + cellAt)),
      el("div", { class: "where" }, "Teacher"), bars(topRows(teacherIds, teacherShares, (k) => k * GRID * GRID + cellAt), 1));
    const counts = [...a.counts[r]].sort((x, y) => y[2] - x[2]).slice(0, 10);
    imageBox.replaceChildren(table(["Classes in this image (largest first)", "IoU", "Overlap", "Union"], counts.map(([c, overlap, union]) => [classes[c], fix(100 * overlap / Math.max(union, 1)), overlap.toLocaleString(), union.toLocaleString()])));
  });
  drawClasses();
  $("panel").replaceChildren(
    el("h2", {}, sample.id), el("p", {}, a.head), summary, partialNote(a), teacherNote(),
    step("1. Source", "1 photo, 4 truth, 2 teacher input: whole scene", a.scene === "centre square" ? "A photo of an indoor or outdoor scene. In this table, the photo and the ground-truth map are cut together to the centre square (based on the short side) and shrunk to 512². The aspect ratio stays the same, and outside the square is not scored. The ground truth is one of 150 classes for each pixel." : "A photo of an indoor or outdoor scene. As in the CanViT paper's evaluation, the photo and the ground-truth map are stretched together to a square. As nothing is cut off, the aspect ratio changes. The ground truth is one of 150 classes for each pixel."),
    step("2. Making the model input", panels(2, "looks", false), `The model does not receive the whole scene at once. <b>${a.policy}:</b> ${POLICY_TEXT[a.policy] || ""} It stacks up to ${a.budget} looks, and you choose the number of glimpses with the bar at the top. ${lookText()}`),
    step("3. Model output", `${panels(3, "output")}, ${panels(3, "cosine to the teacher", false)}, 3 cosine to the teacher, this image`, "Each time it takes a look, the model outputs the " + teacherName() + " features of <b>the whole scene</b> again. It also fills in, by guessing, the places it has not seen. As the numbers cannot be seen as they are, they are coloured with 3 principal components of the teacher features. The per-cell similarity is lower where lighter and closer to the teacher where darker."),
    step("4. Task output: picking a class for each cell", `4 truth, ${panels(4, "segmentation")}`, `${a.head === "canvas probe" ? "Applies the same linear layer to every canvas cell of the model to give scores for 150 classes. This layer was trained separately on the ADE20K training images with the model frozen (the procedure of Appendix D.3 of the CanViT paper). It is the same method as the probe of the CanViT row." : "Applies the same linear layer to every cell of the output to give scores for 150 classes. This layer is the publicly released layer trained on <b>teacher features</b>, used as it is, and it shows how far the model output can be used in place of the teacher's. It differs from the probe of the CanViT row."} For each pixel, it is the answer to <b>“what is this”</b>.`, cellBox),
    step("5. Score: mIoU", `${panels(5, "right and wrong")}, 5 mIoU, this image`, "For one class, <b>the number of overlapping pixels ÷ the number of pixels in at least one of the two</b> is the IoU. The score is not an average over images; it is computed after adding up the pixels of all images, class by class. The mean of the per-class IoUs obtained that way is the mIoU.",
      key([[series(1), "Right class"], [series(2), "Wrong class"]]), imageBox, el("div", { class: "where" }, "IoU per class over all images, one bar is one class, hover the mouse to see the name"), classBox));
}

/* ---------- Classification ---------- */
function classificationPanel() {
  const a = panelA, classes = a.classes, reads = a.values;
  const paper = () => { const curves = index.curves.imagenet?.[a.policy]; return curves ? Object.values(curves)[0] : null; };
  const summary = el("div", {});
  const answer = el("div", {});
  const bar = (ids, shares) => bars(ids.map((id, k) => ({ name: classes[id], value: shares[k], text: `${fix(100 * shares[k], 0)}%`, color: id === a.label_id ? "var(--series-3)" : "var(--series-1)" })));
  refreshers.push(() => {
    const r = Math.max(reads.indexOf(state.t), 0), n = reads[r];
    const best = a.top5_ids[r][0], right = best === a.label_id;
    const fromPaper = (paper() || []).find(([x]) => x === n);
    const rows = [[compare ? `A ${a.label}` : a.label, fix(a.curve?.[r]?.[1]), fromPaper ? fix(fromPaper[1]) : "–"], ...(panelB ? [[`B ${panelB.label}`, fix(panelB.curve?.[r]?.[1]), "–"]] : []), [teacherRow(), fix(a.teacher_same_samples), "85.0"]];
    summary.replaceChildren(table([`top-1 after glimpse ${n}`, `This run, ${a.n_items} images`, "Paper, 50,000 images"], rows));
    answer.replaceChildren(el("p", {}, "True class: ", el("b", {}, classes[a.label_id]), ` · ranked first now: ${classes[best]} (${right ? "right" : "wrong"})`),
      el("div", { class: "where" }, "Model"), bar(a.top5_ids[r], a.top5_shares[r]), el("div", { class: "where" }, "Teacher"), bar(a.teacher_top5_ids, a.teacher_top5_shares),
      key([["var(--series-3)", "True class"], ["var(--series-1)", "Other class"]]));
  });
  $("panel").replaceChildren(
    el("h2", {}, sample.id), el("p", {}, `${task.models[modelKey].label}, ${a.head}`), summary,
    step("1. Source", "1 photo, 2 teacher input: whole scene", "A single photo has a single true class attached to it. The short side is scaled to 512, and the centre square is cut out and used as the scene."),
    step("2. Making the model input", panels(2, "looks", false), `The model sees only part of the scene. <b>${a.policy}:</b> ${POLICY_TEXT[a.policy] || ""} It stacks up to ${a.budget} looks, and you choose the number of glimpses with the bar at the top. ${lookText()}`),
    step("3. Model output", `${panels(3, "output")}, ${panels(3, "cosine to the teacher", false)}, 3 cells, 3 CLS`, "Along with the per-cell features, the model also outputs <b>one vector (CLS) that summarises the whole image</b>. Classification uses only this one vector. The map is the per-position features coloured with 3 principal components of the teacher features."),
    step("4. Task output: scores for 1,000 classes", "4 share of the right class", "Gives scores for 1,000 classes from the summary vector. It uses the publicly released classifier trained on the teacher, DINOv3, together with CanViT's readout, and nothing is newly trained for this evaluation. It is a one-word answer to <b>“what is this whole photo”</b>.", answer),
    step("5. Score: top-1 accuracy", null, "If the class picked first is the true class, it is right; otherwise it is wrong. The share of validation images answered right is the top-1 accuracy. The table at the top puts the value for the number of images run this time side by side with the paper's value on 50,000 images. The samples were drawn at random, regardless of the results."));
}

/* ---------- Depth ---------- */
function binChart(values, title) {
  const W = 340, H = 64, gap = W / values.length;
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H + 14}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", title);
  const add = (name, attrs, text) => { const n = document.createElementNS(NS, name); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; svg.append(n); return n; };
  values.forEach((v, i) => add("rect", { x: i * gap + 0.5, width: Math.max(gap - 1, 1), y: H - v / 255 * H, height: v / 255 * H, fill: "var(--series-1)" }));
  add("line", { x1: 0, x2: W, y1: H, y2: H, stroke: "var(--axis)" });
  for (const m of [0, 5, 10]) add("text", { x: m / 10 * W, y: H + 11, "font-size": 9, "text-anchor": m === 0 ? "start" : m === 10 ? "end" : "middle", fill: "var(--muted)" }, `${m} m`);
  return el("div", {}, el("div", { class: "where" }, title), el("div", { class: "class-chart" }, svg));
}

function depthPanel() {
  const a = panelA, reads = a.values;
  const summary = el("div", {});
  const cellBox = el("div", {});
  const bins = decode(a.bins), teacherBins = decode(a.teacher_bins);
  refreshers.push(() => {
    const r = Math.max(reads.indexOf(state.t), 0), n = reads[r];
    const rows = [[compare ? `A ${a.label}` : a.label, fix(a.rmse[r], 3), fix(a.curve?.[r]?.[1], 3)], ...(panelB ? [[`B ${panelB.label}`, fix(panelB.rmse[r], 3), fix(panelB.curve?.[r]?.[1], 3)]] : []), [teacherRow(), fix(a.teacher_rmse, 3), fix(a.teacher_same_samples, 3)]];
    summary.replaceChildren(table([`RMSE (m) after glimpse ${n}`, "This image", "Overall"], rows));
    const [row, col] = state.cell || [16, 16];
    const at = row * GRID + col;
    const saved = a.bin_reads.reduce((best, read, i) => (Math.abs(read - n) < Math.abs(a.bin_reads[best] - n) ? i : best), 0);
    const modelValues = Array.from(bins.subarray((saved * GRID * GRID + at) * 32, (saved * GRID * GRID + at + 1) * 32));
    const teacherValues = Array.from(teacherBins.subarray(at * 32, (at + 1) * 32));
    cellBox.replaceChildren(...(state.cell ? [] : [el("p", { class: "hint" }, "Click a cell in a Rerun panel to see that cell's distribution. For now it is the centre cell.")]),
      el("p", {}, `Depth bin weights of row ${row + 1}, column ${col + 1}. The distribution is saved at glimpses ${a.bin_reads.join(", ")}, so glimpse ${a.bin_reads[saved]} is shown.`),
      binChart(modelValues, "Model"), binChart(teacherValues, "Teacher"));
  });
  $("panel").replaceChildren(
    el("h2", {}, sample.id), el("p", {}, a.head), summary, partialNote(a), teacherNote(),
    step("1. Source", "1 photo, 4 truth, 2 teacher input: whole scene", a.scene === "centre square" ? "An indoor RGB photo comes together with a depth map (in metres) that measures the distance at each pixel. From the 640×480 frame, the photo and the depth map are cut together to the centre 480×480 square and used. The photo is shrunk to the scene size and shown to the model, and the score is computed on the cut-out 480×480, leaving out the top and bottom edges of the Eigen crop. Grey marks places that could not be measured." : "An indoor RGB photo comes together with a depth map (in metres) that measures the distance at each pixel. The photo is stretched to the scene and shown to the model, and the score is computed at the original size of 640×480. Grey marks places that could not be measured."),
    step("2. Making the model input", panels(2, "looks", false), `<b>${a.policy}:</b> ${POLICY_TEXT[a.policy] || ""} It stacks up to ${a.budget} looks, and you choose the number of glimpses with the bar at the top. ${lookText()}`),
    step("3. Model output", `${panels(3, "output")}, ${panels(3, "cosine to the teacher", false)}, 3 cosine to the teacher, this image`, "Exactly as in segmentation, features on 32×32 cells come out. What matters is that it outputs not depth directly but <b>task-independent DINOv3 features</b>. Only the linear layer of the next step is for depth."),
    step("4. Task output: picking a distance for each cell", `4 truth, ${panels(4, "depth")}`, `For each cell, it gives weights to the bins made by dividing 0~10 m into 256 parts. Mixing the bins' distances by their weights gives that cell's depth. In the figure they are grouped into 32 bins. ${a.head === "per-model head" ? "This layer was trained on the model output." : "This layer was trained on teacher features and used on the model output as it is."} It is the procedure of Appendix D.2 of the DINOv3 paper. For each pixel it is the answer to <b>“how far is it from the camera”</b>, and the darker the colour, the further away. The colour range is fitted to the ground truth for each scene.`, cellBox),
    step("5. Score: RMSE", `${panels(5, "error")}, 5 RMSE, this image`, "Measures the difference between the prediction and the ground truth at each pixel. As the differences are squared, averaged and then square-rooted, <b>badly wrong pixels count far more heavily</b>. The value is in metres, and lower is better. It is computed for each image and then averaged. In the error map, the darker a place, the more wrong it is, and the colour ends at 2 m."));
}

/* ---------- Action recognition ---------- */
function actionPanel() {
  const a = panelA, classes = a.classes;
  const bar = (ids, shares) => bars(ids.map((id, k) => ({ name: classes[id], value: shares[k], text: `${fix(100 * shares[k], 0)}%`, color: id === a.label_id ? "var(--series-3)" : "var(--series-1)" })));
  const hasTeacher = a.teacher_top5_ids != null;
  const rows = [[compare ? `A ${a.label}` : a.label, fix(a.value), fix(100 * a.right_share)], ...(panelB ? [[`B ${panelB.label}`, fix(panelB.value), fix(100 * panelB.right_share)]] : []),
    ...(hasTeacher || a.teacher_same_samples != null ? [["Teacher features + teacher probe", fix(a.teacher_same_samples), hasTeacher ? fix(100 * a.teacher_right_share) : "–"]] : [])];
  const best = a.top5_ids[0];
  const own = a.head === "model attentive probe";
  const headText = own
    ? "This layer was trained on the model output. For each training video it used R-IID, picking K at random from 1, 2 and 4, and the state between frames at random from carrying it on (keep) and clearing it (reset), so every row of the table is read with this one layer (Appendix D.6 of the DINOv3 paper trains a new probe for each backbone)."
    : "This layer was trained once on teacher features and used on the model output as it is (trained with the procedure of Appendix D.6 of the DINOv3 paper).";
  $("panel").replaceChildren(
    el("h2", {}, `Video ${sample.id}`), el("p", {}, a.head), table(["top-1", "Overall", "True-class share in this video"], rows), partialNote(a), teacherNote(),
    step("1. Source", "2 teacher input: whole frame", `A single short video has the name of an action attached to it. The right answer for this video is <b>${classes[a.label_id]}</b>. As the motion itself, such as "from left to right", decides the right answer, it is hard to solve from a single frame. 16 frames are drawn evenly from the video, and the centre square is used.`),
    step("2. Making the model input", panels(2, "looks", false), `Looks <b>${a.budget}</b> times at each of the 16 frames drawn. <b>${a.policy}:</b> ${POLICY_TEXT[a.policy] || ""} ${STATE_TEXT[a.state] || ""} ${lookText()}`),
    step("3. Model output", panels(3, "output"), "For each frame it reads the features of the whole scene and fits them to 16×16 cells (this model outputs 32×32, so it averages the cells in groups of four). 16 frames × 256 cells = 4,096 tokens are the input to the next step."),
    step("4. Task output: scores for 174 actions", panels(4, "attention"), `It puts the 4,096 tokens into a shallow transformer (4 self-attention layers) to read the relations over time, and after one query token sweeps over everything and gathers it into one vector, it gives scores for 174 actions. ${headText} The bars and attention on the teacher side are the teacher features read with the teacher probe. The attention panel shows where in which frame the query token looked most, and the darker, the more it looked there. It is a one-sentence answer to <b>“what action did the person in the video do”</b>, and what the object is has been blanked out as “something”, so the motion is what matters.`,
      el("p", {}, "True class: ", el("b", {}, classes[a.label_id]), ` · ranked first: ${classes[best]} (${best === a.label_id ? "right" : "wrong"})`), el("div", { class: "where" }, "Model"), bar(a.top5_ids, a.top5_shares),
      ...(hasTeacher ? [el("div", { class: "where" }, "Teacher"), bar(a.teacher_top5_ids, a.teacher_top5_shares)] : [el("p", {}, "The teacher probe results will appear alongside once that job has finished.")]), key([["var(--series-3)", "True action"], ["var(--series-1)", "Other action"]])),
    step("5. Score: top-1 accuracy", null, "If the action picked first is the right answer, it is right. The share answered right over all the validation videos is the top-1 accuracy. The samples were drawn at random, regardless of the results. Under the research licence terms, this video and its derived files must not be taken outside this computer."));
}

/* ---------- Start ---------- */
async function main() {
  index = await (await fetch("index.json")).json();
  $("panel-toggle").onclick = () => { const closed = $("panel").classList.toggle("closed"); $("panel-toggle").setAttribute("aria-pressed", closed ? "false" : "true"); };
  // The stage starts below the bar wherever the bar's height comes from: a narrow window, or text set later (sample names, the time
  // value) that wraps it onto another line. Measured once, a wrapped line slid under the Rerun canvas.
  const fitBar = () => document.documentElement.style.setProperty("--bar-height", `${$("bar").offsetHeight}px`);
  new ResizeObserver(fitBar).observe($("bar"));
  fitBar();
  if (!choose()) { $("message").textContent = "There is no viewer data for the registered models."; return; }
  fitBar();
  const panelUrl = (spec) => `rrd/${taskKey}/panel/${spec}/${sample.id}.json`;
  const pick = `${modelKey}__${setting}`;
  const [a, b] = await Promise.all([pick, compare].map(async (spec) => {
    if (!spec) return null;
    const reply = await fetch(panelUrl(spec));
    if (!reply.ok) throw new Error(`${spec}: ${reply.status}`);
    return reply.json();
  }));
  panelA = a; panelB = b;
  ({ tracking: trackingPanel, segmentation: segmentationPanel, classification: classificationPanel, depth: depthPanel, action: actionPanel })[task.kind]();
  const values = panelA.values;
  $("timeline-name").textContent = task.timeline === "frame" ? "frame" : "glimpse";
  $("time").max = Math.max(values.length - 1, 0);
  $("time").oninput = () => moveTo(values[+$("time").value]);
  if (state.t === null || !values.includes(state.t)) state.t = task.timeline === "frame" ? values[Math.min(8, values.length - 1)] : values[values.length - 1];
  showTime();

  const origin = location.origin;
  const urls = [`${origin}/rrd/${taskKey}/base/${teacherPath()}${sample.id}.rrd`, `${origin}/rrd/${taskKey}/layers/${pick}/${sample.id}.rrd`];
  if (compare) urls.push(`${origin}/rrd/${taskKey}/layers/${compare}/${sample.id}.rrd`);
  urls.push(`${origin}/layouts/${taskKey}/${pick}${compare ? `__and__${compare}` : ""}.rbl`);
  await wasm_bindgen({ module_or_path: "vendor/0.42.0/re_viewer_bg.wasm" });
  handle = new wasm_bindgen.WebHandle({ url: urls, hide_welcome_screen: true, enable_history: false, notebook: false, persist: false, check_for_updates_on_startup: false, on_viewer_event: onEvent });
  await handle.start($("the_canvas_id"));
  window.handle = handle;
  window.viewerReady = true;
  setTimeout(settle, 3000);
}
main().catch((error) => { $("message").textContent = String(error); window.viewerError = String(error); });
