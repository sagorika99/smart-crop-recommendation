import { predict } from "./knn.js";

const GROUPS = { soil: ["N", "P", "K", "ph"], climate: ["temperature", "humidity", "rainfall"] };
const NARROW = window.matchMedia("(max-width: 899px)");  // result stacks under the form
const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)");

const $ = (selector) => document.querySelector(selector);
const num = (n, digits = 1) => Number(n).toLocaleString("en", { maximumFractionDigits: digits });
const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** Create an element. All text goes through textContent, never innerHTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

/** Fill a table: first cell of each row is a row header; numbers get tabular, right-aligned cells. */
function fillTable(table, headers, rows) {
  const head = el("tr", {}, ...headers.map((h, i) =>
    el("th", { scope: "col", class: i && typeof rows[0]?.[i] === "number" ? "num" : "", text: h })));
  const body = rows.map((cells) => el("tr", {}, ...cells.map((cell, i) => {
    if (i === 0) return el("th", { scope: "row", text: cell });
    return typeof cell === "number" ? el("td", { class: "num", text: num(cell, 2) }) : el("td", { text: cell });
  })));
  table.replaceChildren(el("thead", {}, head), el("tbody", {}, ...body));
}

function renderStats(dl, items) {
  dl.replaceChildren(...items.map(([value, label]) =>
    el("div", { class: "stat" }, el("dt", { text: label }), el("dd", { text: value }))));
}

async function loadJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
}

/* ---------- recommend ---------- */

const rangeHint = (f) => `In the data: ${num(f.min)} – ${num(f.max)}`;

function field(f) {
  const id = `f-${f.key}`;
  return el("div", { class: "field" },
    el("label", { for: id, text: f.label }),
    el("input", {
      id, name: f.key, type: "number", inputmode: "decimal", required: "",
      min: f.valid[0], max: f.valid[1], step: f.is_int ? "1" : "any",
      value: f.is_int ? Math.round(f.median) : f.median, "aria-describedby": `${id}-hint`,
    }),
    el("span", { class: "hint", id: `${id}-hint`, text: rangeHint(f) }));
}

/** Validate every input inline; returns the values, or null after focusing the first bad field. */
function readForm(form, features) {
  const values = {};
  for (const f of features) {
    const input = form.elements[f.key];
    const hint = $(`#f-${f.key}-hint`);
    const v = input.valueAsNumber;
    const valid = Number.isFinite(v) && v >= f.valid[0] && v <= f.valid[1];
    input.setAttribute("aria-invalid", String(!valid));
    hint.classList.toggle("error", !valid);
    hint.textContent = valid ? rangeHint(f) : `Enter a number from ${f.valid[0]} to ${f.valid[1]}.`;
    if (valid) values[f.key] = v;
  }
  const firstBad = form.querySelector('[aria-invalid="true"]');
  if (firstBad) firstBad.focus();
  return firstBad ? null : values;
}

function comparisonTable(data, crop, values) {
  const typical = data.crops[crop];
  const rows = data.features.map((f, i) => {
    const v = values[f.key];
    const [lo, hi] = [typical.p10[i], typical.p90[i]];
    const fit = v < lo ? "↓ low" : v > hi ? "↑ high" : "✓ ok";
    return [f.label, v, `${num(lo)} – ${num(hi)}`, fit];
  });
  const table = el("table");
  fillTable(table, ["Measurement", "Yours", "Typical range", "Fit"], rows);
  for (const cell of table.querySelectorAll("tbody td:last-child")) {
    if (cell.textContent.startsWith("✓")) cell.classList.add("fit-ok");
  }
  return el("div", { class: "table-wrap" }, table);
}

function renderResult(node, model, data, values) {
  const { crop, votes } = predict(model, values);
  const k = model.k;
  const agree = votes.find((v) => v.crop === crop).count;
  const others = votes.filter((v) => v.crop !== crop);
  const outside = data.features.filter((f) => values[f.key] < f.min || values[f.key] > f.max);

  const card = el("div", { class: "card result" },
    el("p", { class: "kicker", text: "Recommended crop" }),
    el("h2", { class: "crop-name", text: cap(crop) }),
    el("p", { class: "note", text: `${agree} of the ${k} most similar field samples grew ${crop}.` }));
  if (others.length) {
    card.append(el("p", { text: "Also close: " + others.map((v) => `${cap(v.crop)} (${v.count} of ${k})`).join(", ") }));
  }
  if (outside.length) {
    card.append(el("p", { class: "warning", text:
      `Outside the range seen in training: ${outside.map((f) => f.label).join(", ")}. The recommendation is less reliable.` }));
  }
  card.append(
    el("p", { class: "note", text: `Your field vs. the middle 80% of recorded ${crop} samples` }),
    comparisonTable(data, crop, values));
  node.replaceChildren(card);

  if (NARROW.matches) node.scrollIntoView({ behavior: REDUCED_MOTION.matches ? "auto" : "smooth", block: "start" });
}

function setupRecommend(model, data) {
  const byKey = Object.fromEntries(data.features.map((f) => [f.key, f]));
  for (const [group, keys] of Object.entries(GROUPS)) {
    $(`#${group}`).replaceChildren(...keys.map((key) => field(byKey[key])));
  }
  const form = $("#form");
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const values = readForm(form, data.features);
    if (values) {
      renderResult($("#result"), model, data, values);
    } else {
      // Don't leave an earlier result next to inputs it no longer matches.
      $("#result").replaceChildren(el("div", { class: "card" },
        el("p", { class: "kicker", text: "No recommendation yet" }),
        el("p", { text: "Fix the highlighted measurement, then press Recommend crop again." })));
    }
  });
  form.querySelector("button[type=submit]").disabled = false;
}

/* ---------- explore ---------- */

/** Horizontal bars from [label, value] pairs already sorted highest first. */
function drawBars(container, entries) {
  const max = entries[0][1] || 1;
  container.replaceChildren(...entries.map(([label, value]) => {
    const bar = el("span", { class: "bar" });
    bar.style.width = `${(value / max) * 100}%`;
    return el("div", { class: "bar-row", role: "listitem" },
      el("span", { class: "bar-label", text: label }),
      el("span", { class: "bar-track", "aria-hidden": "true" }, bar),
      el("span", { class: "num", text: num(value) }));
  }));
}

function setupExplore(data) {
  const select = $("#measure");
  select.replaceChildren(...data.features.map((f, i) => el("option", { value: String(i), text: f.label })));

  const draw = () => {
    const i = Number(select.value);
    const entries = Object.entries(data.crops).map(([crop, s]) => [crop, s.mean[i]]).sort((a, b) => b[1] - a[1]);
    drawBars($("#bars"), entries);
    $("#bars-caption").textContent = `Average ${data.features[i].label} per crop, highest first.`;
  };
  select.addEventListener("change", draw);
  draw();

  const counts = Object.values(data.counts);
  $("#balance").textContent = new Set(counts).size === 1
    ? `The dataset is balanced: every crop has exactly ${counts[0]} samples, so overall accuracy is a fair summary of model performance.`
    : `Samples per crop range from ${Math.min(...counts)} to ${Math.max(...counts)}.`;

  fillTable($("#ranges"), ["Measurement", "Min", "Median", "Mean", "Max"],
    data.features.map((f) => [f.label, f.min, f.median, f.mean, f.max]));
}

/* ---------- model ---------- */

function renderConfusion(table, labels, matrix) {
  const max = Math.max(...matrix.flat());
  const head = el("tr", {}, el("td"), ...labels.map((label) => el("th", { scope: "col" }, el("span", { text: label }))));
  const rows = matrix.map((row, i) => el("tr", {}, el("th", { scope: "row", text: labels[i] }),
    ...row.map((value, j) => {
      const cell = el("td", {
        class: i === j ? "diag" : value ? "miss" : "",
        text: value ? String(value) : "",
        title: `True ${labels[i]}, predicted ${labels[j]}: ${value}`,
      });
      cell.style.setProperty("--a", (value / max).toFixed(3));
      return cell;
    })));
  table.replaceChildren(
    el("caption", { class: "sr-only", text: "Confusion matrix: rows are the true crop, columns the predicted crop" }),
    el("thead", {}, head), el("tbody", {}, ...rows));
}

function setupModel(data) {
  const m = data.metrics;
  renderStats($("#kscores"), Object.entries(m.cv_accuracy_by_k).map(([k, score]) =>
    [pct(score, 2), `k = ${k}${Number(k) === m.best_k ? " · selected" : ""}`]));
  $("#accuracy").replaceChildren("The selected model scored ", el("strong", { text: pct(m.test_accuracy, 2) }),
    ` on ${m.n_test} held-out test samples it never saw during training.`);

  renderConfusion($("#cm"), m.labels, m.confusion_matrix);
  const treeCm = m.tree.confusion_matrix;
  const mistakes = m.confusion_matrix.flatMap((row, i) => row.flatMap((knn, j) =>
    i !== j && (knn || treeCm[i][j]) ? [[m.labels[i], m.labels[j], knn, treeCm[i][j]]] : []))
    .sort((a, b) => b[2] - a[2] || b[3] - a[3]);
  fillTable($("#mistakes"), ["True crop", "Predicted as", "KNN", "Tree"], mistakes);

  setupComparison(data);

  const t = m.tree.report;
  fillTable($("#report"), ["Crop", "KNN precision", "KNN recall", "KNN F1", "Tree F1"],
    m.labels.map((c) => [c, m.report[c].precision, m.report[c].recall, m.report[c]["f1-score"], t[c]["f1-score"]]));
}

const TIE_SHARE = 0.01;  // gaps within 1% of the test set are reported as a tie (one split is noisy)

function comparisonVerdict(knnCorrect, treeCorrect, n) {
  const gap = treeCorrect - knnCorrect;
  if (Math.abs(gap) <= TIE_SHARE * n) {
    return `The two models are effectively tied: they differ by ${Math.abs(gap)} of ${n} test samples, ` +
      "which is within the noise of a single train/test split.";
  }
  return `The ${gap > 0 ? "decision tree" : "KNN"} got ${Math.abs(gap)} more of the ${n} test samples right.`;
}

function setupComparison(data) {
  const m = data.metrics, tree = m.tree, n = m.n_test;
  const labelOf = Object.fromEntries(data.features.map((f) => [f.key, f.label]));

  renderStats($("#compare"), [
    [pct(m.test_accuracy, 2), `KNN · k = ${m.best_k}`],
    [pct(tree.test_accuracy, 2), `Decision tree · max depth ${tree.best_depth}`],
  ]);
  $("#verdict").textContent = comparisonVerdict(Math.round(m.test_accuracy * n), Math.round(tree.test_accuracy * n), n);
  const depths = Object.entries(tree.cv_accuracy_by_depth).map(([d, s]) => `${d}: ${pct(s)}`).join(", ");
  $("#depths").textContent = `Tree depth was chosen by 5-fold cross-validation on the training data (${depths}). ` +
    `Shallow trees can't separate 22 crops. The chosen tree has ${tree.n_leaves} leaves.`;

  const importance = Object.entries(tree.feature_importance)
    .map(([key, v]) => [labelOf[key], v * 100]).sort((a, b) => b[1] - a[1]);
  $("#importance").classList.add("compact");
  drawBars($("#importance"), importance);

  $("#rules").textContent = tree.rules;
  $("#rules-note").textContent = `Deeper branches are truncated; the full tree asks up to ${tree.actual_depth} questions.`;
}

/* ---------- tabs & boot ---------- */

function setupTabs() {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const select = (tab) => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      $(`#${t.getAttribute("aria-controls")}`).hidden = !on;
    }
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!step) return;
      const next = tabs[(i + step + tabs.length) % tabs.length];
      select(next);
      next.focus();
    });
  });
}

async function main() {
  setupTabs();
  try {
    const [model, data] = await Promise.all([loadJSON("model.json"), loadJSON("data.json")]);
    $("[data-bind=samples]").textContent = num(data.n_samples, 0);
    renderStats($("#stats"), [
      [num(data.n_samples, 0), "field samples"],
      [String(Object.keys(data.crops).length), "crops"],
      [pct(data.metrics.test_accuracy), "test accuracy"],
    ]);
    setupRecommend(model, data);
    setupExplore(data);
    setupModel(data);
  } catch (err) {
    $("#result").replaceChildren(el("p", { class: "warning", role: "alert",
      text: `Couldn't load the model (${err.message}). Reload the page to try again.` }));
  }
}

main();
