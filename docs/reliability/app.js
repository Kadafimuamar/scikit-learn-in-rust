const $ = id => document.getElementById(id);
const sitePath = path => {
  if (path.startsWith("docs/reliability/")) {
    return path.slice("docs/reliability/".length).split("/").map(encodeURIComponent).join("/");
  }
  if (path.startsWith("docs/")) {
    return `../${path.slice("docs/".length).split("/").map(encodeURIComponent).join("/")}`;
  }
  return `https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/${path.split("/").map(encodeURIComponent).join("/")}`;
};
const link = (path, label) => {
  const a = document.createElement("a");
  a.href = sitePath(path);
  if (a.host !== location.host) {
    a.rel = "noreferrer";
  }
  a.textContent = label;
  return a;
};
const text = (tag, value, className) => {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
};
const number = value => Number(value.toPrecision(6)).toString();

function comparisonTable(title, columns, rows) {
  const table = document.createElement("table");
  table.className = "quality";
  table.append(text("caption", title));
  const head = document.createElement("thead");
  const header = document.createElement("tr");
  for (const label of columns) {
    const th = text("th", label);
    th.scope = "col";
    header.append(th);
  }
  head.append(header);
  table.append(head);
  const body = document.createElement("tbody");
  for (const [name, ...values] of rows) {
    const row = document.createElement("tr");
    const label = text("th", name);
    label.scope = "row";
    row.append(label, ...values.map(value => text("td", value == null ? "Not reported" : number(value))));
    body.append(row);
  }
  table.append(body);
  const region = text("div", "", "table-wrap");
  region.tabIndex = 0;
  region.setAttribute("role", "region");
  region.setAttribute("aria-label", title);
  region.append(table);
  return region;
}

function render(row, runs) {
  const card = text("article", "", "card");
  const head = text("div", "", "card-head");
  const identity = document.createElement("div");
  identity.append(text("h3", row.name), text("div", `${row.module} · ${row.implementation === "core" ? "Rust core" : "FerroLearn"}${row.python ? " · Python binding" : ""}`, "path"));
  head.append(identity, text("span", row.status, `badge ${row.status}`));
  card.append(head);
  const refs = text("div", "", "refs");
  row.source.forEach(path => {
    const label = row.source.length === 1 ? "Source" : path.split("/").at(-1);
    refs.append(link(path, label));
  });
  row.tests.forEach(path => {
    const label = path.startsWith("benchmarks/") ? "Reference test" :
      path.endsWith(".py") ? "Binding test" : "Rust test";
    refs.append(link(path, label));
  });
  if (!refs.childElementCount) refs.append(text("span", "No imported references"));
  card.append(refs);

  for (const item of row.checks) {
    const details = document.createElement("details");
    details.append(text("summary", `${item.test} · ${item.status} · ${item.date}`));
    for (const [label, value] of [
      ["Test", item.test], ["Version", item.version], ["Training rows", String(item.samples)],
      ["Options", item.options], ["Command", item.command],
    ]) details.append(text("p", `${label}: ${value}`, "detail"));
    details.append(link(item.report, "Recorded test output"));
    card.append(details);
  }
  for (const item of row.theorems) {
    const details = document.createElement("details");
    details.append(text("summary", `Lean · ${item.name}`), text("p", item.scope, "detail"),
      link(item.path, "Read the proof"));
    card.append(details);
  }

  for (const item of runs) {
    const details = document.createElement("details");
    const run = [item.case, `${item.train.toLocaleString()} train`, `${item.threads} thread${item.threads === 1 ? "" : "s"}`, item.revision, item.date];
    details.append(text("summary", run.filter(Boolean).join(" · ")), text("p", item.dataset, "detail"));
    details.append(comparisonTable(`Held-out scores · ${item.test.toLocaleString()} rows`,
      ["Metric", "Rust", "scikit-learn", "Baseline"],
      item.scores.map(score => [`${score.name} ${score.higher_is_better ? "↑" : "↓"}`, score.rust, score.python, score.dummy])));
    const timings = [];
    for (const [engine, measurements] of [["Rust", item.rust], ["scikit-learn", item.python]]) {
      for (const phase of ["fit", "inference"]) {
        const m = measurements[phase];
        timings.push([`${engine} ${phase}`, m.median_ms, m.peak_mib, m.extra_mib]);
      }
    }
    details.append(comparisonTable("Time and sampled process memory",
      ["Phase", "Median ms", "Peak MiB", "Extra MiB"], timings));
    details.append(text("p", "Extra memory is the peak above each phase’s starting RSS. Memory was sampled in a separate warm-up.", "detail"));
    const data = [
      [item.output_gap_name, number(item.output_gap)],
      ...(item.prepare_ms == null ? [] : [["Shared preparation", `${number(item.prepare_ms)} ms outside the model clocks`]]),
      ["Workload", `${item.train.toLocaleString()} train / ${item.test.toLocaleString()} test · ${item.features.toLocaleString()} features`],
      ["Sampling", `${item.repeats} repeats · seed ${item.seed} · ${item.threads} thread(s)`],
      ["Job options", [
        item.train_prefix == null ? null : `train_prefix=${item.train_prefix}`,
        item.batch_rows == null ? null : `batch_rows=${item.batch_rows}`,
        item.average == null ? null : `average=${item.average}`,
      ].filter(Boolean).join(", ") || "No extra job options recorded"],
      ["Options", item.options],
      ["Rust runtime", item.system],
      ["Reference runtime", item.reference],
      ...(item.revision ? [["Run at commit", item.revision]] : []),
      ...(item.fetch ? [["Download", item.fetch]] : []),
      ["Reproduce", item.command],
    ];
    for (const [label, value] of data) {
      const line = text("p", "", "detail");
      line.append(text("strong", `${label}: `), text(value.startsWith("cargo ") ? "code" : "span", value));
      details.append(line);
    }
    const raw = link(item.report, "Raw report JSON");
    raw.className = "detail";
    details.append(raw);
    card.append(details);
  }

  return card;
}

fetch("evidence.json").then(response => {
  if (!response.ok) throw new Error(`Could not load evidence (${response.status})`);
  return response.json();
}).then(data => {
  for (const key of ["inventory_count", "imported_count", "unknown_count",
    "untested_count", "passed_count", "failed_count"]) {
    const id = key === "inventory_count" ? "total" : key.replace("_count", "");
    $(id).textContent = data[key].toLocaleString();
  }
  const modules = [...new Set(data.estimators.map(row => row.module))].sort();
  for (const module of modules) {
    const option = document.createElement("option");
    option.value = module;
    option.textContent = module;
    $("module").append(option);
  }
  const estimators = data.estimators.sort((a, b) => Number(b.imported) - Number(a.imported));
  const update = () => {
    const query = $("search").value.trim().toLowerCase();
    const status = $("status").value;
    const module = $("module").value;
    const rows = [];
    for (const row of estimators) {
      if ((status && row.status !== status) || (module && row.module !== module)) continue;
      const modelMatches = `${row.module}.${row.name}`.toLowerCase().includes(query);
      const runs = modelMatches ? row.benchmarks : row.benchmarks.filter(item =>
        `${item.dataset} ${item.case}`.toLowerCase().includes(query));
      if (modelMatches || runs.length) rows.push(render(row, runs));
    }
    $("cards").replaceChildren(...rows);
    $("matches").textContent = `${rows.length} of ${data.inventory_count} paths`;
  };
  ["search", "status", "module"].forEach(id => $(id).addEventListener("input", update));
  update();
}).catch(error => {
  $("matches").textContent = error.message;
});
