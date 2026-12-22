"use strict";
const $ = (s) => document.querySelector(s);
const names = {
  "priority-reference": "Exact priority",
  "faiss-flat": "Native Flat",
  "hnsw-low": "Low",
  "hnsw-mid": "Mid",
  "hnsw-high": "High",
  stability: "Agreement rule",
  "matched-width": "Matched width",
  "exact-topk": "Raw top-k",
  "topk-uniform": "Top-k + uniform",
  uniform: "Uniform",
};
let study,
  payload,
  current,
  token = 0,
  step = 3,
  timer = null,
  notes = {};
const esc = (x) =>
  String(x).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const fmt = (x) =>
  Number(x).toLocaleString(undefined, { maximumSignificantDigits: 5 });
try {
  notes = JSON.parse(localStorage.getItem("stable-set-notes") || "{}");
} catch {
  $("#note-storage").textContent =
    "Browser storage is unavailable. Notes remain available for this visit and export.";
}
let dark = false;
try {
  dark = localStorage.getItem("stable-set-theme") === "dark";
} catch {}
function theme() {
  document.body.classList.toggle("dark", dark);
  $("#theme").textContent = dark ? "Light" : "Dark";
  $("#theme").setAttribute(
    "aria-label",
    `Switch to ${dark ? "light" : "dark"} theme`,
  );
}
theme();
$("#theme").onclick = () => {
  dark = !dark;
  theme();
  if (current) renderScatter();
  try {
    localStorage.setItem("stable-set-theme", dark ? "dark" : "light");
  } catch {}
};
async function get(url) {
  const r = await fetch(url, { cache: "no-cache" });
  if (!r.ok) throw Error(`Recorded file returned HTTP ${r.status}`);
  return r.json();
}
function enableCase(enabled) {
  for (const id of [
    "#notes",
    "#export",
    "#play",
    "#next",
    "#error-limit",
    "#work-limit",
  ])
    $(id).disabled = !enabled;
}
function error(message, retry) {
  enableCase(false);
  $("#load-status").setAttribute("role", "alert");
  $("#load-status").replaceChildren();
  const p = document.createElement("p");
  p.textContent = message;
  const b = document.createElement("button");
  b.textContent = "Retry";
  b.onclick = retry;
  $("#load-status").append(p, b);
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("#play").textContent = "Play search steps";
}
function choices() {
  const query = $("#search").value.trim().toLowerCase();
  const items = study.contexts.filter((c) =>
    `${c.id} ${c.book}`.toLowerCase().includes(query),
  );
  const old = $("#context").value;
  $("#context").replaceChildren(
    ...items.map(
      (c) =>
        new Option(
          `${c.document} · ${c.prefix} · L${c.layer} H${c.head} +${c.query_offset}`,
          c.id,
        ),
    ),
  );
  if (items.some((c) => c.id === old)) $("#context").value = old;
  if (!items.length) {
    stop();
    ++token;
    current = null;
    enableCase(false);
    $("#case").replaceChildren();
    $("#case-body").hidden = true;
    $("#load-status").textContent =
      "No matching contexts. Try “alice”, “2048” or “h7”.";
    return;
  }
  $("#case-body").hidden = false;
  loadContext($("#context").value);
}
async function loadContext(id, caseId) {
  const mine = ++token;
  stop();
  current = null;
  enableCase(false);
  $("#load-status").setAttribute("role", "status");
  $("#case-body").setAttribute("aria-busy", "true");
  $("#case-body").hidden = true;
  $("#case").disabled = true;
  $("#counter").disabled = true;
  $("#load-status").textContent = "Loading saved context…";
  try {
    const p = await get(`cases/${encodeURIComponent(id)}.json`);
    if (mine !== token) return;
    payload = p;
    $("#case").replaceChildren(
      ...p.records.map(
        (r) =>
          new Option(
            `Seed ${r.seed} · ${r.budget} keys${r.false_stable_native_flat ? " · false agreement" : ""}`,
            r.id,
          ),
      ),
    );
    if (caseId && p.records.some((r) => r.id === caseId))
      $("#case").value = caseId;
    $("#case").disabled = false;
    $("#counter").disabled = false;
    $("#case-body").hidden = false;
    $("#case-body").setAttribute("aria-busy", "false");
    $("#load-status").textContent = "";
    selectCase();
  } catch (e) {
    if (mine !== token) return;
    $("#counter").disabled = false;
    error(`${e.message}. This case has not loaded.`, () =>
      loadContext(id, caseId),
    );
  }
}
function arm(name) {
  return current.arms.find((a) => a.arm === name);
}
function selectCase() {
  stop();
  current = payload.records.find((r) => r.id === $("#case").value);
  step = 3;
  enableCase(true);
  const c = payload.context;
  $("#case-meta").textContent =
    `${c.document} / ${c.prefix} tokens / layer ${c.layer} / head ${c.head} / query +${c.query_offset} / seed ${current.seed}`;
  $("#decision").textContent = current.stable
    ? current.false_stable_native_flat
      ? "Same set. Still not exact."
      : "Same set; exact Flat agrees here."
    : "Sets differ. Continue to High.";
  $("#case-explanation").textContent =
    `The rule ${current.stable ? "stopped at Mid" : "used High after Low and Mid"}. It charged ${fmt(arm("stability").ndis)} distance evaluations versus ${fmt(arm("hnsw-high").ndis)} for High alone. Normalized error: ${fmt(arm("stability").normalized_error)} versus ${fmt(arm("hnsw-high").normalized_error)}.`;
  renderSets();
  renderScatter();
  $("#arms").innerHTML = current.arms
    .map(
      (a) =>
        `<tr><th scope="row">${names[a.arm]}</th><td>${fmt(a.normalized_error)}</td><td>${fmt(a.ndis)}</td><td>${fmt(a.returned_key_charge)}</td><td>${a.priority_recall_float64 === null ? "Not applicable" : fmt(a.priority_recall_float64)}</td></tr>`,
    )
    .join("");
  review();
  const url = new URL(location.href);
  url.searchParams.set("case", current.id);
  history.replaceState(null, "", url);
}
function renderSets() {
  if (!current) return;
  const rows = ["hnsw-low", "hnsw-mid", "hnsw-high", "faiss-flat"];
  const union = [...new Set(rows.flatMap((n) => arm(n).ids))].sort(
    (a, b) => current.priority_rank[a] - current.priority_rank[b],
  );
  const x = (id) => 156 + union.indexOf(id) * (810 / Math.max(union.length, 1));
  let svg = `<svg viewBox="0 0 1000 228" role="img" aria-label="Returned sets for Low, Mid, High and exhaustive Flat. ${union.length} distinct keys, ordered by mathematical priority."><text x="156" y="20">Higher priority ← ${union.length} distinct returned keys → lower priority</text>`;
  rows.forEach((name, i) => {
    const a = arm(name),
      visible = step === 3 || i <= step || i === 3;
    svg += `<g class="stage-row ${visible ? "current" : ""}"><text class="row-label" x="0" y="${60 + i * 44}">${names[name]}</text>`;
    const set = new Set(a.ids);
    union.forEach((id) => {
      const yes = set.has(id),
        threshold = a.ids.at(-1) === id;
      svg += `<rect x="${x(id)}" y="${44 + i * 44}" width="${Math.max(1, Math.min(16, 750 / union.length))}" height="22" rx="1" class="set-dot ${yes ? "chosen" : ""} ${yes && name === (current.stable ? "hnsw-mid" : "hnsw-high") ? "candidate" : ""} ${yes && threshold ? "threshold" : ""}"><title>Key ${id + 1}; mathematical rank ${current.priority_rank[id] + 1}; ${yes ? "returned" : "absent"}${threshold ? "; threshold item" : ""}</title></rect>`;
    });
    svg += "</g>";
  });
  svg += "</svg>";
  const overlap = arm("hnsw-mid").ids.filter((id) =>
    new Set(arm("faiss-flat").ids).has(id),
  ).length;
  $("#sets").innerHTML =
    `<div class="setfigure" tabindex="0" role="region" aria-label="Returned set comparison">${svg}</div><p class="set-summary">Mid / Flat overlap: <strong>${overlap} / ${current.budget}</strong>. Filled = returned; muted = absent; outlined = threshold item. Orange = selected search.</p>`;
  $("#stage").textContent = [
    "1 / 4 · Low search",
    "2 / 4 · Mid search",
    "3 / 4 · High reference",
    "4 / 4 · Decision and exact comparison",
  ][step];
}
const palette = [
  "#665b69",
  "#315e91",
  "#7d5d91",
  "#6d8432",
  "#276347",
  "#993d22",
  "#774e16",
  "#a03763",
  "#326e79",
  "#474d9c",
];
function renderScatter() {
  const maxX = Math.max(...current.arms.map((a) => a.ndis)) * 1.12,
    maxY = Math.max(...current.arms.map((a) => a.normalized_error)) * 1.15 || 1;
  let svg =
    '<svg class="plot" viewBox="0 0 540 300" role="img" aria-label="All ten recorded arms plotted by work and normalized error; exact values are in the comparison table.">';
  for (let i = 0; i < 5; i++) {
    const x = 60 + (i * 450) / 4,
      y = 250 - (i * 210) / 4;
    svg += `<path class="grid" d="M60 ${y}H510 M${x} 40V250"/><text x="${x}" y="270" text-anchor="middle">${fmt((maxX * i) / 4)}</text><text x="51" y="${y + 4}" text-anchor="end">${fmt((maxY * i) / 4)}</text>`;
  }
  svg +=
    '<text x="285" y="297" text-anchor="middle">Distance work →</text><text x="60" y="22">Normalized error ↑</text>';
  current.arms.forEach((a, i) => {
    const x = 60 + (a.ndis / maxX) * 450,
      y = 250 - (a.normalized_error / maxY) * 210;
    svg += `<circle class="point" cx="${x}" cy="${y}" r="${a.arm === "stability" ? 8 : 5}" fill="${dark ? ["#c7bacb", "#9dc3f0", "#c8a7e0", "#d4d58e", "#a1d8b7", "#f4ad8b", "#e3c681", "#eaa5bf", "#92d6dd", "#afb8f4"][i] : palette[i]}"><title>${names[a.arm]}: error ${fmt(a.normalized_error)}, work ${a.ndis}</title></circle>`;
  });
  svg += "</svg>";
  $("#scatter").innerHTML =
    svg +
    `<div class="legend">${current.arms.map((a, i) => `<span style="--legend:${dark ? ["#c7bacb", "#9dc3f0", "#c8a7e0", "#d4d58e", "#a1d8b7", "#f4ad8b", "#e3c681", "#eaa5bf", "#92d6dd", "#afb8f4"][i] : palette[i]}">${names[a.arm]}</span>`).join("")}</div>`;
}
function review() {
  if (!current) return;
  const e = $("#error-limit").valueAsNumber,
    w = $("#work-limit").valueAsNumber;
  if (!Number.isFinite(e) || !Number.isFinite(w) || e < 0 || w < 0) {
    $("#recommendation").textContent =
      "Enter nonnegative error and work limits.";
    return;
  }
  const eligible = current.arms
    .filter(
      (a) => a.normalized_error <= e && a.ndis <= w * arm("hnsw-high").ndis,
    )
    .sort((a, b) => a.ndis - b.ndis || a.normalized_error - b.normalized_error);
  $("#recommendation").textContent = eligible.length
    ? `${names[eligible[0].arm]} uses the least saved distance work among ${eligible.length} eligible arms. Error ${fmt(eligible[0].normalized_error)}; work ${fmt(eligible[0].ndis / arm("hnsw-high").ndis)}× High.`
    : "No saved arm meets both limits for this case.";
}
$("#search").oninput = () => {
  if (study) choices();
};
$("#context").onchange = () => loadContext($("#context").value);
$("#case").onchange = selectCase;
$("#counter").onclick = () => {
  const candidates = study.contexts.filter((c) => c.false_stable);
  const i = candidates.findIndex((c) => c.id === payload?.context.id);
  const c = candidates[(i + 1) % candidates.length];
  $("#search").value = "";
  $("#context").replaceChildren(
    ...study.contexts.map(
      (x) =>
        new Option(
          `${x.document} · ${x.prefix} · L${x.layer} H${x.head} +${x.query_offset}`,
          x.id,
        ),
    ),
  );
  $("#context").value = c.id;
  loadContext(c.id).then(() => {
    if (payload?.context.id === c.id) {
      $("#case").value = payload.records.find(
        (r) => r.false_stable_native_flat,
      ).id;
      selectCase();
    }
  });
};
$("#play").onclick = (e) => {
  if (!current) return;
  if (timer) {
    stop();
    return;
  }
  if (
    matchMedia("(prefers-reduced-motion: reduce)").matches ||
    e.detail === 0
  ) {
    step = (step + 1) % 4;
    renderSets();
    return;
  }
  step = 0;
  renderSets();
  $("#play").textContent = "Stop replay";
  timer = setInterval(() => {
    step++;
    renderSets();
    if (step === 3) stop();
  }, 900);
};
$("#next").onclick = () => {
  stop();
  step = (step + 1) % 4;
  renderSets();
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
matchMedia("(prefers-reduced-motion: reduce)").addEventListener(
  "change",
  () => {
    stop();
    step = 3;
    if (current) renderSets();
  },
);
$("#error-limit").oninput = review;
$("#work-limit").oninput = review;
$("#notes").onclick = () => {
  if (!current) return;
  stop();
  $("#note-context").textContent = current.id;
  $("#note-text").value = notes[current.id] || "";
  $("#note-dialog").showModal();
};
$("#save-note").onclick = () => {
  notes[current.id] = $("#note-text").value;
  try {
    localStorage.setItem("stable-set-notes", JSON.stringify(notes));
  } catch {
    $("#export-status").textContent =
      "Saved for this visit only; browser storage unavailable.";
  }
};
$("#export").onclick = () => {
  if (!current) return;
  stop();
  const data = {
    study: "Stable Set",
    scope:
      "Saved native projection diagnostic; not live inference or a safety certificate",
    source: study.source,
    research_revision: study.research_revision,
    context: payload.context,
    case: current,
    calls: payload.calls.filter((c) => c.case === current.id),
    review: {
      maximum_error: $("#error-limit").valueAsNumber,
      maximum_work_multiple_of_high: $("#work-limit").valueAsNumber,
      notes: notes[current.id] || "",
    },
  };
  const blob = new Blob([JSON.stringify(data, null, 2) + "\n"], {
      type: "application/json",
    }),
    url = URL.createObjectURL(blob),
    a = document.createElement("a");
  a.href = url;
  a.download = `stable-set-${current.id}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  $("#export-status").textContent =
    "Case export requested. Check your browser downloads.";
};
async function init() {
  try {
    study = await get("study.json");
    const requested = new URL(location.href).searchParams.get("case");
    const c =
      study.contexts.find((c) => requested?.startsWith(c.id + "-s")) ||
      study.contexts.find((c) => c.id === study.default_context);
    $("#context").replaceChildren(
      ...study.contexts.map(
        (x) =>
          new Option(
            `${x.document} · ${x.prefix} · L${x.layer} H${x.head} +${x.query_offset}`,
            x.id,
          ),
      ),
    );
    $("#context").value = c.id;
    $("#app").hidden = false;
    await loadContext(c.id, requested || study.default_case);
  } catch (e) {
    error(`${e.message}. The study index has not loaded.`, init);
  }
}
enableCase(false);
init();
