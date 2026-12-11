const dialog = document.querySelector("#index-dialog");
const readingStorageKey = "atlas-last-reading:" + new URL(".", location.href).pathname;
// Return from the quick reader to the last chapter and its current bookmark.
function rememberReadingLocation() {
  const current = (location.pathname.split("/").pop() || "index.html") + location.hash;
  try { sessionStorage.setItem(readingStorageKey, current); } catch {}
  for (const link of document.querySelectorAll('a[href^="quick.html"]')) {
    link.href = "quick.html?from=" + encodeURIComponent(current) + "#quick";
  }
}
rememberReadingLocation();
window.addEventListener("hashchange", rememberReadingLocation);
const query = document.querySelector("#query");
const results = document.querySelector("#results");
const resultCount = document.querySelector("#result-count");
function searchText(text) {
  return text.normalize("NFKC").toLowerCase()
    .replace(/(?<=[a-z])[-‐‑–](?=[a-z])/g, "")
    .replace(/([a-z0-9])(?=\p{Script=Han})|(\p{Script=Han})(?=[a-z0-9])/gu, "$& ")
    .replace(/[^\p{Letter}\p{Number}]+/gu, " ")
    .trim();
}

const aliasGroups = [
  ["ag", "allgather", "全收集"],
  ["rs", "reducescatter", "归约散发"],
  ["ar", "allreduce", "全归约"],
  ["a2a", "alltoall", "全交换"],
  ["cp", "contextparallel", "上下文并行"],
  ["dspark", "dspart"],
  ["rope", "旋转位置编码"],
  ["pp", "pipelineparallel", "流水线并行"],
  ["tp", "tensorparallel", "张量并行"],
  ["mfu", "模型算力利用率"],
  ["oom", "显存不足"],
  ["气泡", "空泡", "空槽", "bubble", "流水线气泡", "流水线空泡", "调度空泡"],
  ["重叠", "通信重叠", "overlap"],
  ["维度", "通道", "配对", "维数"],
  ["未使用参数", "参数缺席", "未用参数", "unused"],
  ["重试", "retry", "幂等"],
  ["logprob", "对数概率"],
];
const searchAliases = new Map(aliasGroups.flatMap(group =>
  group.map(term => [term, group.filter(alias => alias !== term)])
));

// Keep a full term attached to the numbered section where the mechanism is taught.
const sectionTerms = {
  "6-2": ["网线", "铜缆", "光纤", "网络线缆"],
  "7-1": ["dp", "ddp", "数据并行", "分布式数据并行", "data parallel", "data parallelism", "distributed data parallel"],
  "7-2": ["zero", "fsdp", "fully sharded data parallel"],
  "8-1": ["tp", "sp", "张量并行", "序列并行", "tensor parallel", "tensor parallelism", "sequence parallel", "sequence parallelism"],
  "8-2": ["cp", "上下文并行", "context parallel", "context parallelism"],
  "8-3": ["pp", "流水线并行", "pipeline parallel", "pipeline parallelism"],
  "9-1": ["ep", "etp", "专家并行", "专家张量并行", "expert parallel", "expert tensor parallel"],
  "10-1": ["gtp", "generalized tensor parallelism"],
  "12-2": ["重算", "激活重算", "activation checkpointing", "activation recomputation", "gradient checkpointing"],
  "17-2": ["checkpoint", "checkpointing", "断点续训", "异步保存"],
  "17-3": ["cpt", "持续预训练", "continual pretraining"],
  "18-2": ["lora", "qlora", "peft", "低秩适配"],
  "19-1": ["dpo", "direct preference optimization"],
  "19-3": ["ppo", "grpo", "proximal policy optimization", "group relative policy optimization"],
};

const sectionNames = new Map(atlasIndex.map(([url, title]) => [url, title]));
const topics = atlasIndex.map(([url, title, chapter, body, number]) => {
  const code = number.toLowerCase().replaceAll(".", "-");
  const sectionUrl = url.split("#")[0] + "#topic-" + code;
  return {
    url, title, chapter, number, sectionUrl,
    normalizedTitle: searchText(title),
    terms: url === sectionUrl ? sectionTerms[code] ?? [] : [],
    section: searchText(sectionNames.get(sectionUrl) ?? ""),
    body: searchText(body),
    keywords: searchText(chapter),
  };
});

function revealSection() {
  const legacy = document.querySelector('[data-reading-destination]');
  const fragment = location.hash.slice(1);
  if (!fragment) {
    if (legacy) location.replace(legacy.getAttribute('href'));
    return;
  }
  let id;
  try {
    id = decodeURIComponent(fragment);
  } catch {
    return;
  }
  const encoded = encodeURIComponent(id);
  const target = document.getElementById(id);
  if (!target) {
    const page = location.pathname.split('/').pop();
    const destination = atlasRedirects[`${page}#${encoded}`] ?? atlasRedirects[encoded]
      ?? legacy?.getAttribute('href');
    if (destination && new URL(destination, location.href).href !== location.href) location.replace(destination);
    return;
  }
  let opened = false;
  for (let group = target.closest("details"); group; group = group.parentElement.closest("details")) {
    if (!group.open) {
      group.open = true;
      opened = true;
    }
  }
  if (opened) requestAnimationFrame(() => target.scrollIntoView({ block: "start" }));
}
revealSection();
window.addEventListener("hashchange", revealSection);

function matchesSearchTerm(text, term) {
  if (/^[a-z0-9]{1,3}$/.test(term)) return (" " + text + " ").includes(" " + term + " ");
  return text.includes(term);
}

function renderResults() {
  const phrase = searchText(query.value);
  const words = phrase.split(" ").filter(Boolean);
  const section = query.value.trim().match(/^§?\s*([a-z]|\d+)(\.\d+){1,2}$/i);
  const sectionAnchor = section && ("topic-" + section[0].replace(/^§?\s*/, "").toLowerCase().replaceAll(".", "-"));
  const matches = topics.flatMap(topic => {
    if (sectionAnchor) {
      const anchor = topic.url.split("#")[1];
      if (anchor === sectionAnchor) return [{topic, score: 20}];
      if (anchor.startsWith(sectionAnchor + "-")) return [{topic, score: 1}];
      return [];
    }
    const weights = words.map(word => {
      const variations = [word, ...(searchAliases.get(word) ?? [])];
      if (variations.some(term => matchesSearchTerm(topic.normalizedTitle, term))) return 10;
      if (variations.some(term => matchesSearchTerm(topic.section, term))) return 5;
      if (variations.some(term => matchesSearchTerm(topic.body, term))) return 3;
      if (variations.some(term => matchesSearchTerm(topic.keywords, term))) return 1;
      return 0;
    });
    const namedSection = topic.terms.includes(phrase);
    if (!namedSection && !weights.every(Boolean)) return [];
    const exactTitleBonus = phrase && topic.normalizedTitle === phrase ? 20 :
      phrase && topic.normalizedTitle.includes(phrase) ? 5 : 0;
    return [{ topic, score: (namedSection ? 40 : 0) + exactTitleBonus + weights.reduce((sum, weight) => sum + weight, 0) }];
  }).sort((a, b) => b.score - a.score);

  resultCount.textContent = matches.length ? `共 ${matches.length} 个知识点` : "没有匹配的知识点。试试更短的词。";
  results.replaceChildren(...matches.map(({ topic }) => {
    const item = document.createElement("li");
    const link = document.createElement("a");
    const chapter = document.createElement("small");
    link.href = topic.url;
    link.textContent = topic.title;
    const parentTitle = sectionNames.get(topic.sectionUrl);
    chapter.textContent = `§${topic.number} · ${parentTitle && parentTitle !== topic.title ? parentTitle : topic.chapter}`;
    link.append(chapter);
    item.append(link);
    link.addEventListener("click", () => dialog.close());
    return item;
  }));
}

function openIndex() {
  if (!dialog.open) dialog.showModal();
  renderResults();
  query.focus();
}

document.querySelector("#open-search").addEventListener("click", openIndex);
document.querySelector("#hero-search")?.addEventListener("click", openIndex);
document.querySelector("#close-search").addEventListener("click", () => dialog.close());
query.addEventListener("input", renderResults);
query.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.isComposing) results.querySelector("a")?.click();
});
document.querySelectorAll(".chips button").forEach(button => button.addEventListener("click", () => {
  query.value = button.textContent;
  renderResults();
  query.focus();
}));
document.addEventListener("keydown", event => {
  if (event.key === "/" && !event.metaKey && !event.ctrlKey &&
      !event.target.closest?.("input,textarea,[contenteditable]")) {
    event.preventDefault();
    openIndex();
  }
});
const slider = document.querySelector("#nodes");
slider?.addEventListener("input", () => {
  document.querySelector("#scale-value").value = `${slider.value} 节点 · ${Number(slider.value) * 8} 卡`;
});

const estimateResult = document.querySelector("#estimate-result");
if (estimateResult) {
  const fields = ["bytes", "low", "high", "skew", "work"].map(
    id => document.querySelector("#estimate-" + id)
  );
  function renderEstimate() {
    const [message, low, high, skew, windowMs] = fields.map(field => field.valueAsNumber);
    if (!fields.every(field => field.validity.valid) || low > high) {
      estimateResult.textContent = "请输入有效参数，且带宽上界应大于或等于下界。";
      return;
    }
    const min = message * skew / high;
    const max = message * skew / low;
    const exposed = time => Math.max(0, time - windowMs).toFixed(2);
    estimateResult.textContent = `带宽项 ${min.toFixed(2)}–${max.toFixed(2)} ms；理想暴露 ${exposed(min)}–${exposed(max)} ms`;
  }
  const layout = document.querySelector("#estimate-layout");
  const layoutDetail = document.querySelector("#estimate-layout-detail");
  const messageField = fields[0];
  let manualMessage = messageField.value;
  function updateLayout() {
    if (layout.value === "manual") {
      messageField.readOnly = false;
      messageField.value = manualMessage;
      layoutDetail.textContent = "按实际进程组、算法和环次序计算切面消息量。";
    } else {
      if (!messageField.readOnly) manualMessage = messageField.value;
      messageField.readOnly = true;
      const replicas = slider.valueAsNumber / 4;
      const groupSize = replicas * 2;
      const exits = Number(layout.value);
      const mib = 4 * exits * 2 * (groupSize - 1) / groupSize * 24;
      messageField.value = (mib * 2 ** 20 / 1e6).toFixed(6);
      layoutDetail.textContent = `TP4 × PP4 × CP2，DP=${replicas}；梯度组 P=${groupSize}。每 rank 输入 24 MiB。四环在此出口共发 ${Number(mib.toFixed(3))} MiB，已换算为下方的 MB。`;
    }
    renderEstimate();
  }
  layout.addEventListener("change", updateLayout);
  slider.addEventListener("input", () => { if (layout.value !== "manual") updateLayout(); });
  fields.forEach(field => field.addEventListener("input", renderEstimate));
  updateLayout();
}

const ringStep = document.querySelector("#ring-step");
const ringGrid = document.querySelector("#ring-grid");

function simulateRing(rounds) {
  const size = 4;
  const mod = index => ((index % size) + size) % size;
  const ranks = Array.from({ length: size }, (_, rank) =>
    Array.from({ length: size }, (_, block) => ({
      value: 10 * rank + block, count: 1,
    }))
  );
  let transfers = [];
  for (let round = 0; round < rounds; round++) {
    const reducing = round < size - 1;
    transfers = ranks.map((blocks, from) => {
      const block = mod(from - round);
      return { from, to: mod(from + 1), block, ...blocks[block] };
    });
    for (const { to, block, value, count } of transfers) {
      const local = ranks[to][block];
      ranks[to][block] = reducing
        ? { value: local.value + value, count: local.count + count }
        : { value, count };
    }
  }
  return { ranks, transfers };
}

function renderRing() {
  const step = Number(ringStep.value);
  const phase = step === 0 ? "初始分块" : step <= 3 ?
    `ReduceScatter · 第 ${step} 轮` : `AllGather · 第 ${step - 3} 轮`;
  document.querySelector("#ring-phase").value = phase;
  const { ranks, transfers } = simulateRing(step);
  ringGrid.replaceChildren(...ranks.map((values, rank) => {
    const cell = document.createElement("div");
    const label = document.createElement("strong");
    const blocks = document.createElement("div");
    cell.className = "ring-rank";
    label.textContent = "R" + rank;
    blocks.className = "ring-blocks";
    for (const [block, { value, count }] of values.entries()) {
      const tile = document.createElement("span");
      tile.textContent = `B${block} = ${value}`;
      tile.classList.toggle("complete", count === ranks.length);
      tile.setAttribute("aria-label", `块 ${block} 值 ${value}，${count} 个 rank 的贡献`);
      blocks.append(tile);
    }
    cell.append(label, blocks);
    return cell;
  }));
  const route = document.querySelector("#ring-transfers");
  route.textContent = transfers.length
    ? transfers.map(t => `R${t.from} → R${t.to}：B${t.block} (${t.value})`).join("　")
    : "各 rank 持有输入块，各块目前只有本地贡献。";
}
if (ringStep) {
  ringStep.addEventListener("input", renderRing);
  renderRing();
}

for (const canvas of document.querySelectorAll(".curve")) {
  const ctx = canvas.getContext("2d");
  const series = JSON.parse(canvas.dataset.series);
  const colors = ["#007661", "#8356a0", "#b25022"];
  const points = series.flatMap(([, coordinates]) => coordinates);
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const xMin = Math.min(...xs);
  const yMin = Math.min(...ys);
  const xSpan = Math.max(...xs) - xMin || 1;
  const ySpan = Math.max(...ys) - yMin || 1;
  const sampledX = [...new Set(xs)].sort((a, b) => a - b);
  // With a short grid, put the ticks exactly at the data points (including clip thresholds).
  const xTicks = sampledX.length === 5 ? sampledX :
    Array.from({length: 5}, (_, i) => xMin + i * xSpan / 4);
  const draw = () => {
    const {width: outerWidth, height: outerHeight} = canvas.getBoundingClientRect();
    if (outerWidth < 1 || outerHeight < 1) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(outerWidth * scale);
    canvas.height = Math.round(outerHeight * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.font = outerWidth < 400 ? "13px system-ui" : "16px system-ui";
    const label = value => Number(value.toPrecision(3)).toString();
    const yTicks = Array.from({length: 5}, (_, i) => label(yMin + (1 - i / 4) * ySpan));
    const left = Math.ceil(Math.max(...yTicks.map(tick => ctx.measureText(tick).width))) + 16;
    const top = 15, width = outerWidth - left - 24, height = outerHeight - top - 36;
    const xPosition = x => left + width * (x - xMin) / xSpan;
    const yPosition = y => top + height * (1 - (y - yMin) / ySpan);
    ctx.fillStyle = "#fcfefa";
    ctx.fillRect(0, 0, outerWidth, outerHeight);
    for (let i = 0; i <= 4; i++) {
      const x = xPosition(xTicks[i]);
      const y = top + i * height / 4;
      ctx.strokeStyle = "#d6e5dc";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + height);
      ctx.moveTo(left, y);
      ctx.lineTo(left + width, y);
      ctx.stroke();
      ctx.fillStyle = "#314943";
      ctx.textAlign = "center";
      ctx.fillText(label(xTicks[i]), x, top + height + 23);
      ctx.textAlign = "right";
      ctx.fillText(yTicks[i], left - 9, y + 5);
    }
    series.forEach(([, coordinates], index) => {
      ctx.beginPath();
      ctx.lineWidth = 3;
      ctx.strokeStyle = colors[index % colors.length];
      ctx.setLineDash(index === 0 ? [] : index === 1 ? [10, 5] : [3, 6]);
      coordinates.forEach(([x, y], i) => {
        if (i === 0) ctx.moveTo(xPosition(x), yPosition(y));
        else ctx.lineTo(xPosition(x), yPosition(y));
      });
      ctx.stroke();
    });
  };
  new ResizeObserver(draw).observe(canvas);
}

function pipelineSchedule(stages, batches, policy) {
  const queues = Array.from({length: stages}, (_, stage) => {
    const operations = [];
    const warmup = Math.min(batches, stages - stage - 1);
    if (policy === "fill") {
      for (let batch = 1; batch <= batches; batch++) operations.push(["F", batch]);
      for (let batch = batches; batch > 0; batch--) operations.push(["B", batch]);
    } else {
      for (let batch = 1; batch <= warmup; batch++) operations.push(["F", batch]);
      for (let batch = 1; batch <= batches - warmup; batch++) {
        operations.push(["F", warmup + batch], ["B", batch]);
      }
      for (let batch = batches - warmup + 1; batch <= batches; batch++) operations.push(["B", batch]);
    }
    return operations;
  });
  const finish = new Set();
  const rows = queues.map(() => []);
  const live = queues.map(() => 0);
  const peaks = queues.map(() => 0);
  while (queues.some(queue => queue.length)) {
    // Read the previous slot for every stage before committing this slot.
    const active = queues.map((queue, stage) => {
      if (!queue.length) return false;
      const [direction, batch] = queue[0];
      if (direction === "F") return stage === 0 || finish.has([stage - 1, "F", batch].join());
      return finish.has([stage, "F", batch].join()) &&
        (stage === stages - 1 || finish.has([stage + 1, "B", batch].join()));
    });
    if (!active.some(Boolean)) throw new Error("Pipeline dependency cycle");
    active.forEach((running, stage) => {
      if (!running) { rows[stage].push("·"); return; }
      const [direction, batch] = queues[stage].shift();
      finish.add([stage, direction, batch].join());
      rows[stage].push(direction + batch);
      live[stage] += direction === "F" ? 1 : -1;
      peaks[stage] = Math.max(peaks[stage], live[stage]);
    });
  }
  return {rows, peaks};
}

document.querySelectorAll(".pipeline-demo").forEach(demo => {
  const render = () => {
    const value = name => demo.querySelector('[name="' + name + '"]').value;
    const batches = Number(value("batches"));
    const {rows, peaks} = pipelineSchedule(Number(value("stages")), batches, value("policy"));
    const slots = rows[0].length;
    const table = demo.querySelector("table");
    table.replaceChildren();
    const header = table.createTHead().insertRow();
    for (const text of ["时隙", ...Array.from({length: slots}, (_, i) => i + 1)]) {
      const th = document.createElement("th"); th.scope = "col"; th.textContent = text; header.append(th);
    }
    const body = table.createTBody();
    rows.forEach((steps, stage) => {
      const row = body.insertRow();
      const name = document.createElement("th");
      name.scope = "row"; name.textContent = "Stage " + stage; row.append(name);
      steps.forEach(step => {
        const cell = row.insertCell(); cell.textContent = step;
        if (step !== "·") cell.className = "stage-" + step[0];
      });
    });
    const idle = 100 * (slots - 2 * batches) / slots;
    demo.querySelector("output").textContent = '总时隙 ' + slots + ' · 空闲占比 ' +
      idle.toFixed(1) + '% · 各 stage 同时存活的激活峰值（微批份数） ' + peaks.join(" / ");
  };
  demo.addEventListener("change", render);
  render();
});
