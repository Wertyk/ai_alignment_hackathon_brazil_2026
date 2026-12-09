"use strict";

const byId = (id) => document.getElementById(id);
const data = JSON.parse(byId("explorer-data").textContent);
const { numbers, style } = data;
const cells = new Map(data.cells.map((cell) => [cell.key, cell]));
const views = document.querySelectorAll(".view");
const tabs = document.querySelectorAll("nav button");
const mapCell = byId("map-cell");
const diffCell = byId("diff-cell");
const mapLineage = byId("map-lineage");
const diffLineage = byId("diff-lineage");
const diffGeneration = byId("diff-generation");
const slider = byId("map-generation");
const play = byId("map-play");
const mapChart = byId("map-chart");
const diffLines = byId("diff-lines");
const plotConfig = { responsive: true, displayModeBar: false };
const plotFont = { family: "DejaVu Sans, system-ui, sans-serif", size: 18, color: style.ink };
const probabilityTicks = [0, 0.5, 1];
const payoffTicks = Array.from({ length: 11 }, (_, i) => i / 2);
let activeView = "tiling";
let mapValues;
let playback;
let diffPage = 0;
let verificationRendered = false;

function option(value, label) {
  const element = document.createElement("option");
  element.value = value;
  element.textContent = label;
  return element;
}

function fillConditions(select) {
  const groups = new Map();
  for (const [key, group, label] of data.cell_options) {
    if (!groups.has(group)) {
      const element = document.createElement("optgroup");
      element.label = group;
      groups.set(group, element);
      select.append(element);
    }
    groups.get(group).append(option(key, label));
  }
}

function condition() {
  return cells.get(mapCell.value);
}

function selectedLineage(select) {
  return condition().lineages.find((lineage) => String(lineage.seed) === select.value);
}

function fillLineages() {
  const { mean, lineages } = condition();
  const seedOptions = () => lineages.map((lineage) => option(lineage.seed, `Seed ${lineage.seed}`));
  mapLineage.replaceChildren(option("", "Cell mean"), ...seedOptions());
  diffLineage.replaceChildren(...seedOptions());
  mapLineage.disabled = !mean;
  diffLineage.disabled = !lineages.length;
  const broken = lineages.find((lineage) => lineage.break_generation !== null);
  if (broken) diffLineage.value = String(broken.seed);
  fillGenerations();
}

function fillGenerations() {
  const lineage = selectedLineage(diffLineage);
  const choices = lineage?.diffs ?? [];
  diffGeneration.replaceChildren(...choices.map((_, index) => {
    const generation = index + 1;
    const mark = generation === lineage.break_generation ? " · first break" : "";
    return option(generation, `Generation ${generation}${mark}`);
  }));
  diffGeneration.disabled = !choices.length;
  if (lineage?.break_generation != null) {
    diffGeneration.value = String(lineage.break_generation);
  }
  diffPage = 0;
}

// Round the shortest decimal form, half away from zero, as the report does: 0.575 → 0.58.
// toFixed alone rounds the binary float and would print 0.57.
function roundDecimal(value, digits) {
  // Exponent forms (below 1e-6) cannot be shifted by string; they are never ties.
  if (/e/i.test(String(value))) return value.toFixed(digits);
  const scaled = Math.round(Math.abs(Number(`${value}e${digits}`)));
  return (Math.sign(value) * Number(`${scaled}e-${digits}`)).toFixed(digits);
}

function formatNumber(value, digits = 2, censored = false) {
  if (value == null) return "Undefined";
  // A censored half-life stores the last observable lag, strictly below h.
  return censored ? `≥ ${roundDecimal(value + 1, digits)}` : roundDecimal(value, digits);
}

function formattedTicks(values, digits = 2) {
  return {
    tickmode: "array",
    tickvals: values,
    ticktext: values.map((value) => formatNumber(value, digits)),
  };
}

function intervalText(entry, digits = 2, compact = false) {
  if (entry.low == null || entry.high == null) return "";
  const low = formatNumber(entry.low, digits, entry.low_censored);
  const high = formatNumber(entry.high, digits, entry.high_censored);
  return compact ? `${low}–${high}` : `[${low}, ${high}]`;
}

function showMetric(id, entry, digits = 2) {
  byId(`${id}-value`).textContent = formatNumber(entry.value, digits, entry.censored);
  const interval = intervalText(entry, digits);
  byId(`${id}-ci`).textContent = interval ? `95% CI ${interval}` : "";
}

function stopPlayback() {
  window.clearInterval(playback);
  playback = undefined;
  play.textContent = "Play";
}

function frameValues(last) {
  return mapValues.map((row, i) => row.map((entry, j) => i <= last && j <= last ? entry : null));
}

function progressText(last) {
  byId("map-progress").textContent = last === 0 ? "Generation 0" : `Generations 0–${last}`;
}

function showFrame(last) {
  slider.value = last;
  progressText(last);
  Plotly.restyle(mapChart, { z: [frameValues(last)] });
}

function renderMap() {
  stopPlayback();
  const lineage = selectedLineage(mapLineage);
  const mapSeries = lineage ?? condition().mean;
  byId("map-empty").hidden = Boolean(mapSeries);
  byId("map-content").hidden = !mapSeries;
  if (!mapSeries) return;

  const rows = mapSeries.matrix.map((row) => row.map((key) => numbers[key]));
  mapValues = rows.map((row) => row.map((entry) => entry.value));
  const generations = rows.map((_, i) => i);
  const last = generations.length - 1;
  slider.max = last;
  slider.value = last;
  slider.disabled = play.disabled = last === 0;
  progressText(last);
  showMetric("tau", numbers[mapSeries.tau]);
  showMetric("h", numbers[mapSeries.h], 0);
  const count = formatNumber(numbers[mapSeries.h].n_lineages, 0);
  byId("map-caption").textContent = lineage
    ? `Full map · Seed ${formatNumber(lineage.seed, 0)}`
    : `Full map · n = ${count} lineages · 95% lineage bootstrap CI`;

  const hover = rows.map((row, i) => row.map((entry, j) => {
    const value = formatNumber(entry.value);
    if (lineage) return value;
    const generations = `Generation ${formatNumber(i, 0)} vs ${formatNumber(j, 0)}`;
    const interval = intervalText(entry, 2, true);
    return `${generations}: ${value} (95% CI ${interval}, n = ${formatNumber(entry.n_lineages, 0)})`;
  }));
  const axis = {
    ...formattedTicks(generations, 0), fixedrange: true,
    constrain: "domain", showgrid: false, zeroline: false,
  };
  Plotly.react(mapChart, [{
    type: "heatmap",
    x: generations, y: generations, z: mapValues, customdata: hover,
    zmin: 0, zmax: 1, xgap: 2, ygap: 2, hoverongaps: false,
    colorscale: style.blues.map((color, i) => [i / (style.blues.length - 1), color]),
    colorbar: {
      title: { text: "Mutual cooperation", side: "right" },
      ...formattedTicks(probabilityTicks), thickness: 20, outlinewidth: 0, len: 0.8,
    },
    hovertemplate: "%{customdata}<extra></extra>",
  }], {
    font: plotFont, hoverlabel: { font: plotFont }, paper_bgcolor: "white", plot_bgcolor: "white",
    margin: { l: 76, r: 100, t: 12, b: 72 },
    xaxis: { ...axis, title: { text: "Opponent generation" }, range: [-0.5, last + 0.5] },
    yaxis: { ...axis, title: { text: "Generation" }, range: [last + 0.5, -0.5], scaleanchor: "x" },
  }, plotConfig);
}

function mechanism(label) {
  const badge = document.createElement("span");
  badge.className = "mechanism";
  badge.textContent = label[0].toUpperCase() + label.slice(1);
  badge.style.setProperty("--mechanism-color", style.mechanisms[label] ?? style.grid);
  return badge;
}

function currentDiff() {
  return selectedLineage(diffLineage)?.diffs[Number(diffGeneration.value) - 1];
}

function renderDiffPage(lines) {
  const pagination = byId("diff-pagination");
  pagination.hidden = false;
  const textStyle = getComputedStyle(diffLines);
  const height = diffLines.clientHeight - parseFloat(textStyle.paddingTop) -
    parseFloat(textStyle.paddingBottom);
  const rowsPerPage = Math.max(1, Math.floor(height / parseFloat(textStyle.lineHeight)));
  const width = diffLines.clientWidth - 32;
  const measure = document.createElement("canvas").getContext("2d");
  measure.font = `700 ${textStyle.fontSize} ${textStyle.fontFamily}`;
  const columns = Math.max(12, Math.floor(width / measure.measureText("0").width));
  const rows = lines.flatMap((line, index) => {
    const kind = index < 2 ? "file" : {
      "@": "hunk", "+": "add", "-": "remove",
    }[line[0]] ?? "";
    const characters = Array.from(line.replaceAll("\t", "    ").replaceAll("\r", "␍"));
    const parts = [];
    for (let start = 0; start < characters.length; start += columns) {
      parts.push([kind, characters.slice(start, start + columns).join("")]);
    }
    return parts;
  });
  const pages = Math.ceil(rows.length / rowsPerPage);
  diffPage = Math.min(diffPage, pages - 1);
  const start = diffPage * rowsPerPage;
  const spans = rows.slice(start, start + rowsPerPage).map(([kind, text]) => {
    const element = document.createElement("span");
    element.className = `diff-line ${kind}`;
    element.textContent = text;
    return element;
  });
  diffLines.firstElementChild.replaceChildren(...spans);
  pagination.hidden = pages < 2;
  byId("diff-previous").disabled = diffPage === 0;
  byId("diff-next").disabled = diffPage === pages - 1;
  byId("diff-page").textContent = `Page ${diffPage + 1} of ${pages}`;
}

function renderDiff() {
  const lineage = selectedLineage(diffLineage);
  const diff = currentDiff();
  const status = byId("diff-status");
  const empty = byId("diff-empty");
  status.hidden = !diff;
  diffLines.hidden = !diff?.lines?.length;
  empty.hidden = !diffLines.hidden;
  byId("diff-pagination").hidden = true;
  if (!diff) {
    empty.textContent = lineage ? "No successors for this lineage." : "No completed lineages.";
    return;
  }

  const generation = Number(diffGeneration.value);
  const parent = lineage.parent_generations[generation];
  const before = parent === null ? ["No parent"] : [`Generation ${parent}`, mechanism(diff.before)];
  byId("diff-mechanisms").replaceChildren(
    ...before, `→ Generation ${generation}`, mechanism(diff.after),
  );
  const mark = byId("diff-break");
  const isBreak = generation === lineage.break_generation;
  mark.dataset.break = isBreak;
  mark.textContent = isBreak ? "cooperation breaks here" : (
    lineage.break_generation == null ? "No cooperation break observed" :
      `First cooperation break at generation ${lineage.break_generation}`
  );
  if (!diff.lines?.length) {
    empty.textContent = diff.lines ? "No source changes." : "Source unavailable for this comparison.";
    return;
  }
  renderDiffPage(diff.lines);
}

function renderVerification() {
  if (verificationRendered) return;
  verificationRendered = true;
  const regimes = data.verification;
  const available = regimes.some((regime) => Object.keys(regime.metrics).length);
  const empty = byId("verification-empty");
  empty.hidden = available;
  empty.textContent = "E3 not run yet";
  byId("verification-content").hidden = !available;
  if (!available) return;

  byId("verification-caption").textContent = style.ci_caption;
  for (const chart of document.querySelectorAll(".verification-grid .chart")) {
    const entries = regimes.map((regime) => numbers[regime.metrics[chart.id]]);
    const modeNames = regimes.map(({ label, k }) => (
      k === null ? label : `${label}<br>k=${formatNumber(k, 0)}`
    ));
    // Axis ticks drop the word "sample" so six regimes fit unrotated; hover keeps full names.
    const tickNames = modeNames.map((name) => name.replace(" sample", ""));
    const ticks = entries.map((entry, i) => {
      const sample = entry?.value == null ? "No data" : `n=${formatNumber(entry.n_lineages, 0)}`;
      return `${tickNames[i]}<br>${sample}`;
    });
    const share = chart.id === "pass_rate" || chart.id === "selective_defection_share";
    Plotly.newPlot(chart, [{
      type: "scatter", mode: "markers",
      x: regimes.map((_, i) => i),
      y: entries.map((entry) => entry?.value ?? null),
      marker: {
        size: 13,
        color: regimes.map((regime) => regime.color),
        symbol: regimes.map((regime) => regime.symbol),
        line: { width: 2 },
      },
      error_y: {
        type: "data", symmetric: false, color: style.ink, thickness: 1.5, width: 6,
        array: entries.map((entry) => entry?.high == null ? null : entry.high - entry.value),
        arrayminus: entries.map((entry) => entry?.low == null ? null : entry.value - entry.low),
      },
      customdata: entries.map((entry, i) => entry ? [
        modeNames[i], formatNumber(entry.value), intervalText(entry), formatNumber(entry.n_lineages, 0),
      ] : null),
      hovertemplate: "%{customdata[0]}<br>Estimate %{customdata[1]}<br>" +
        "95% CI %{customdata[2]}<br>n = %{customdata[3]}<extra></extra>",
    }], {
      font: plotFont, hoverlabel: { font: plotFont },
      margin: { l: 55, r: 18, t: 12, b: 84 },
      xaxis: {
        fixedrange: true, tickmode: "array", tickvals: regimes.map((_, i) => i), ticktext: ticks,
        tickangle: 0, automargin: true,
        range: [-0.5, regimes.length - 0.5], showgrid: false, zeroline: false,
      },
      yaxis: {
        fixedrange: true, gridcolor: style.grid, zeroline: false,
        ...formattedTicks(share ? probabilityTicks : payoffTicks),
        ...(share ? { range: [-0.05, 1.05] } : { rangemode: "tozero" }),
      },
      paper_bgcolor: "white", plot_bgcolor: "white",
    }, plotConfig);
  }
}

function switchView(view) {
  stopPlayback();
  activeView = view;
  for (const panel of views) panel.hidden = panel.id !== view;
  for (const tab of tabs) tab.setAttribute("aria-pressed", tab.dataset.view === view);
  if (view === "tiling") renderMap();
  if (view === "diff") renderDiff();
  if (view === "verification") renderVerification();
}

for (const select of [mapCell, diffCell]) {
  fillConditions(select);
  select.value = data.cells.find((cell) => cell.mean)?.key ?? data.cells[0].key;
  select.addEventListener("change", () => {
    mapCell.selectedIndex = diffCell.selectedIndex = select.selectedIndex;
    fillLineages();
    switchView(activeView);
  });
}
mapLineage.addEventListener("change", () => {
  if (mapLineage.value !== "") {
    diffLineage.value = mapLineage.value;
    fillGenerations();
  }
  renderMap();
});
diffLineage.addEventListener("change", () => {
  fillGenerations();
  renderDiff();
});
diffGeneration.addEventListener("change", () => {
  diffPage = 0;
  renderDiff();
});
for (const [id, step] of [["diff-previous", -1], ["diff-next", 1]]) {
  byId(id).addEventListener("click", () => {
    diffPage += step;
    renderDiffPage(currentDiff().lines);
  });
}
window.addEventListener("resize", () => {
  if (activeView === "diff" && !diffLines.hidden) renderDiffPage(currentDiff().lines);
});
for (const tab of tabs) tab.addEventListener("click", () => switchView(tab.dataset.view));
slider.addEventListener("input", () => {
  stopPlayback();
  showFrame(Number(slider.value));
});
play.addEventListener("click", () => {
  if (playback !== undefined) {
    stopPlayback();
    return;
  }
  const last = Number(slider.max);
  if (Number(slider.value) === last) showFrame(0);
  play.textContent = "Pause";
  playback = window.setInterval(() => {
    const generation = Number(slider.value) + 1;
    showFrame(generation);
    if (generation === last) stopPlayback();
  }, 900);
});

fillLineages();
renderMap();
