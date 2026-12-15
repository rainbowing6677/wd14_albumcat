"""The self-contained gallery served by ``albumcat serve`` at ``/ui``.

The browser owns the imported files and search index. It sends resized images
to ``/classify`` only when indexing is requested and text to ``/encode_text``
when a semantic search is submitted.
"""

from __future__ import annotations

INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>albumcat · 图库</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #111716;
    --panel: #17201e;
    --panel-2: #1e2a26;
    --line: #32413a;
    --text: #eff5ed;
    --muted: #a5b6ac;
    --accent: #b9f0aa;
    --ok: #b9f0aa;
    --warn: #f0b429;
    --bad: #f7768e;
    --draw: #7aa2f7;
    --meme: #f0b429;
    --photo: #7ee787;
    --shot: #c792ea;
    --none: #6c7688;
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body {
    margin: 0 auto; padding: 0 clamp(16px, 4vw, 56px) 60px; max-width: 1536px;
    background: var(--bg); color: var(--text);
    font: 14px/1.5 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
  }
  header {
    min-height: 76px; display: flex; gap: 16px; align-items: center;
    flex-wrap: wrap; border-bottom: 1px solid var(--line);
  }
  .brand { display: flex; gap: 11px; align-items: center; font-weight: 700; letter-spacing: .03em; }
  .brand-mark { width: 14px; height: 14px; border: 2px solid var(--accent); border-radius: 4px; }
  .status { color: var(--muted); font-size: 12px; }
  h1 { font-size: clamp(26px, 4vw, 40px); margin: 28px 0 12px; line-height: 1.2; letter-spacing: -.03em; }
  .sub { color: var(--muted); font-size: 12px; }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .grow { flex: 1; }
  code { background: var(--panel-2); padding: 0 4px; border-radius: 4px; }

  .bar {
    display: flex; gap: 10px; align-items: center; flex-wrap: wrap;
    margin: 12px 0 20px; padding: 12px;
    border: 1px solid var(--line); border-radius: 12px; background: var(--panel);
  }
  button {
    background: var(--panel-2); color: var(--text);
    border: 1px solid var(--line); border-radius: 7px;
    padding: 8px 12px; font: inherit; cursor: pointer;
  }
  button:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button:disabled { opacity: .55; cursor: default; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #152317; font-weight: 700; }
  button.primary:hover:not(:disabled) { background: #d4fac9; }
  button.on { border-color: var(--accent); color: var(--accent); }
  input[type=password] {
    background: var(--panel-2); color: var(--text);
    border: 1px solid var(--line); border-radius: 8px; padding: 5px 9px; font: inherit; width: 140px;
  }
  .drop {
    margin: 18px 0 0; padding: 38px 18px; text-align: center;
    border: 1px dashed #647d6b; border-radius: 14px;
    background: #1d2a23; color: var(--muted);
    transition: border-color .15s, background .15s;
  }
  .drop .row { justify-content: center; margin-top: 14px; }
  .drop.hot { border-color: var(--accent); background: #263b2b; }
  .drop b { color: var(--text); }
  .drop.slim { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; text-align: left; padding: 12px; }
  .drop.slim .row { margin-top: 0; }
  .hint { color: var(--muted); font-size: 12px; margin-top: 6px; }

  .search { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .mode { display: flex; gap: 4px; }
  .search input {
    flex: 1 1 220px; min-width: 0; padding: 9px 12px; font: inherit; color: var(--text);
    border: 1px solid var(--line); border-radius: 7px; background: var(--panel);
  }
  .feedback { min-height: 21px; margin: 7px 0 10px; color: var(--muted); font-size: 12px; }
  .gallery-head { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 16px 0 10px; }
  .gallery-head .chips { flex: 1; }
  .pager { display: flex; justify-content: center; align-items: center; gap: 12px; margin: 18px 0 0; }
  .pager[hidden] { display: none; }

  .chips { display: flex; gap: 8px; flex-wrap: wrap; }
  .chip {
    padding: 3px 10px; border-radius: 999px; border: 1px solid var(--line);
    background: var(--panel); color: var(--muted); cursor: pointer; font-size: 12px;
  }
  .chip.on { border-color: var(--accent); color: var(--accent); background: #29372d; }
  .chip b { color: var(--text); font-weight: 600; }
  .chip .dot, .section .dot {
    display: inline-block; width: 8px; height: 8px; border-radius: 50%;
    margin-right: 5px; vertical-align: 0;
  }

  .progress { flex: 1 1 220px; min-width: 160px; }
  .progress .track { height: 6px; border-radius: 999px; background: #0b0d11; overflow: hidden; }
  .progress .fill { height: 100%; width: 0; background: var(--accent); transition: width .2s; }
  .progress .text { font-size: 12px; color: var(--muted); margin-bottom: 3px; }

  .tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(155px, 46%), 1fr)); gap: 10px; }
  .tile {
    position: relative; border-radius: 10px; overflow: hidden;
    background: var(--panel); border: 1px solid var(--line); padding: 0; min-width: 0;
    text-align: left;
  }
  .tile { cursor: zoom-in; }
  .tile img {
    display: block; width: 100%; aspect-ratio: 1 / 1; object-fit: cover; background: #0b0d11;
  }
  .tile .tag {
    position: absolute; top: 5px; left: 5px; max-width: calc(100% - 10px);
    font-size: 10px; padding: 1px 6px; border-radius: 999px;
    background: rgba(0, 0, 0, .62); color: var(--text);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .tile .cap {
    display: block; padding: 6px 8px; font-size: 11px; color: var(--muted);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .tile .spin {
    position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
    background: rgba(8, 10, 14, .45);
  }
  .spinner {
    width: 14px; height: 14px; border-radius: 50%;
    border: 2px solid var(--line); border-top-color: var(--accent);
    display: inline-block; animation: spin .7s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .section { margin: 20px 0 6px; }
  .section h2 {
    font-size: 14px; margin: 0 0 8px;
    display: flex; gap: 8px; align-items: baseline;
    background: var(--bg); padding: 4px 0;
  }
  .section h2 .n { color: var(--muted); font-weight: 400; font-size: 12px; }
  .section h2 .rule { flex: 1; height: 1px; background: var(--line); }
  .empty { color: var(--muted); padding: 40px 0; text-align: center; }

  /* detail sheet: the four bars live here now, one click away from the tile */
  #detail {
    position: fixed; inset: 0; margin: 0; width: 100%; height: 100%;
    max-width: none; max-height: none; border: 0; color: var(--text);
    background: transparent; padding: 24px; overflow: auto;
  }
  #detail::backdrop { background: rgba(6, 8, 12, .8); }
  #detail .panel {
    max-width: 700px; margin: 0 auto;
    background: var(--panel); border: 1px solid var(--line); border-radius: 14px; overflow: hidden;
  }
  #detail .pic { background: #0b0d11; display: flex; justify-content: center; }
  #detail .pic img { max-width: 100%; max-height: 46vh; object-fit: contain; }
  #detail .body { padding: 12px 16px 16px; display: flex; flex-direction: column; gap: 10px; }
  #detail .head { display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
  #detail .name { font-weight: 600; word-break: break-all; }
  #detail .close { margin-left: auto; }
  /* scoped: an unscoped .bar would also hit the toolbar below */
  #detail .bars { display: flex; flex-direction: column; gap: 6px; }
  #detail .score-row { display: grid; grid-template-columns: 46px 1fr 52px; gap: 8px; align-items: center; font-size: 12px; }
  #detail .score-row .label { color: var(--muted); }
  #detail .score-row .track { height: 8px; border-radius: 999px; background: #0b0d11; overflow: hidden; }
  #detail .score-row .fill { height: 100%; width: 0; background: #2f3a4d; }
  #detail .score-row.win .label { color: var(--text); }
  #detail .score-row.win .fill { background: var(--accent); }
  #detail .score-row .num { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); }
  #detail .score-row.win .num { color: var(--text); }
  .tags { font-size: 12px; color: var(--muted); word-break: break-word; }
  .tags button { margin: 3px 4px 0 0; }
  .chars { font-size: 12px; color: var(--ok); }
  .meta { font-size: 11px; color: #6c7688; display: flex; justify-content: space-between; gap: 8px; }
  .prior { font-size: 11px; color: var(--warn); }
  .err { color: var(--bad); font-size: 12px; }

  /* 准确度：只有服务端带了 --truth-dir 才出现，平时整块隐藏 */
  .score {
    display: none; margin: 14px 0 4px; padding: 14px 16px;
    background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
  }
  .score .head { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
  .score .big { font-size: 32px; font-weight: 700; letter-spacing: -.5px; line-height: 1.1; }
  .score .big.hit { color: var(--ok); }
  .score .big.mid { color: var(--warn); }
  .score .big.low { color: var(--bad); }
  .score .lines { margin-top: 12px; display: grid; gap: 7px; }
  .score .line {
    display: grid; grid-template-columns: 58px 74px minmax(90px, 1fr) 250px;
    gap: 10px; align-items: center; font-size: 12px;
  }
  .score .line .who { display: flex; align-items: center; gap: 6px; }
  .score .meter { height: 8px; border-radius: 999px; background: #0b0d11; overflow: hidden; max-width: 420px; }
  .score .meter i { display: block; height: 100%; background: var(--ok); border-radius: 999px; }
  .score .wrong { color: var(--muted); }
  .score .wrong b { color: var(--bad); font-weight: 600; }
  .tile .mark {
    position: absolute; top: 5px; right: 5px; z-index: 2;
    width: 18px; height: 18px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 700; color: #0b0d11;
  }
  .tile .mark.ok { background: var(--ok); }
  .tile .mark.bad { background: var(--bad); }
  #detail .truth { font-size: 12px; color: var(--ok); }
  #detail .truth.bad { color: var(--bad); }
  @media (max-width: 560px) {
    header { padding: 14px 0; }
    .score .line { grid-template-columns: 50px 52px 1fr; gap: 5px; }
    .score .wrong { grid-column: 1 / -1; }
    .search .mode { flex: 1 0 100%; }
  }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="brand-mark" aria-hidden="true"></span>albumcat</div>
  <span class="status grow" id="serviceStatus" role="status">正在连接本地服务…</span>
  <div class="row">
    <label class="sub" for="token">令牌</label>
    <input id="token" type="password" placeholder="服务端设了才要填" autocomplete="off">
  </div>
</header>

<main>
<h1>图库</h1>
<form class="search" id="search" aria-label="搜索图库">
  <div class="mode" role="group" aria-label="搜索方式">
    <button type="button" class="on" id="tagMode" aria-pressed="true">标签搜索</button>
    <button type="button" id="semanticMode" aria-pressed="false">语义搜索</button>
  </div>
  <input id="query" type="search" placeholder="搜索标签，例如 初音未来、蓝发" aria-label="搜索词" autocomplete="off">
  <button type="submit">搜索</button>
  <button id="resetSearch" type="button" hidden>清除搜索</button>
</form>
<div class="feedback" id="searchStatus" role="status"></div>

<div class="drop" id="drop">
  <div>
    <b>导入图片文件夹</b>
    <div class="hint" id="importStatus">支持拖放文件夹和图片。建立索引时仅向当前服务发送缩小后的图片。</div>
  </div>
  <div class="row">
    <button class="primary" id="pickDir">选文件夹</button>
    <button id="pickFiles">选图片</button>
  </div>
</div>

<div class="bar">
  <button class="primary" id="run" disabled>建立索引</button>
  <button id="stop" disabled>停止</button>
  <div class="progress">
    <div class="text" id="ptext" role="status">还没有图片</div>
    <div class="track" id="progress" role="progressbar" aria-label="索引进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="fill" id="pfill"></div></div>
  </div>
  <button id="clear" disabled>清空图库</button>
</div>

<input id="dir" type="file" webkitdirectory directory multiple hidden>
<input id="files" type="file" accept="image/*" multiple hidden>

<div class="score" id="score"></div>
<div class="gallery-head" id="galleryHead" hidden>
  <div class="chips" id="chips" role="group" aria-label="图片类型"></div>
  <div class="row" role="group" aria-label="图库视图">
    <button class="chip on" id="viewPool" aria-pressed="true">平铺</button>
    <button class="chip" id="viewGroups" aria-pressed="false">按类型分组</button>
  </div>
</div>

<div class="tiles" id="pool"></div>
<div id="groups"></div>
<div class="empty" id="empty" hidden></div>
<nav class="pager" id="pager" aria-label="图库分页" hidden>
  <button id="previous">上一页</button><span id="pageInfo"></span><button id="next">下一页</button>
</nav>
</main>

<dialog id="detail" aria-labelledby="dname">
  <div class="panel">
    <div class="pic"><img id="dimg" alt=""></div>
    <div class="body">
      <div class="head">
        <span class="name" id="dname"></span>
        <span class="sub" id="dmeta"></span>
        <button class="chip close" id="dclose">关闭</button>
      </div>
      <div class="bars" id="dbars"></div>
      <div class="prior" id="dprior"></div>
      <div class="truth" id="dtruth"></div>
      <div class="chars" id="dchars"></div>
      <div class="tags" id="dtags"></div>
      <div class="err" id="derr"></div>
    </div>
  </div>
</dialog>

<script>
"use strict";

const MAX_EDGE = 1024;
const BATCH = 4;
const PAGE_SIZE = 96;
const CLASS_FALLBACK = ["插画", "梗图", "照片", "截图"];
const CLASS_COLOR = { "插画": "var(--draw)", "梗图": "var(--meme)", "照片": "var(--photo)", "截图": "var(--shot)" };
const NONE_LABEL = "未识别";

const items = [];
let view = "auto";
let filter = "";
let page = 0;
let nextId = 0;
let galleryGeneration = 0;
let running = false;
let stopFlag = false;
let doneCount = 0;
let totalCount = 0;
let renderQueued = false;
let mode = "tag";
let query = "";
let terms = [];
let queryVector = null;
let searchJob = null;
let searchError = "";
let semanticReady = null;
// filled from /truth when the server was started with --truth-dir; empty
// otherwise, in which case the page just never mentions accuracy
let truth = { available: false, classes: {}, counts: {}, reason: "" };

const $ = (id) => document.getElementById(id);
const tokenInput = $("token");
try {
  tokenInput.value = localStorage.getItem("albumcat-token") || "";
} catch (_) { /* Storage can be disabled by the browser. */ }
tokenInput.addEventListener("change", () => {
  try { localStorage.setItem("albumcat-token", tokenInput.value); } catch (_) {}
  loadService();
});

function head() {
  const headers = { "Content-Type": "application/json" };
  const token = tokenInput.value.trim();
  if (token) headers["X-Albumcat-Token"] = token;
  return headers;
}

function pct(x) { return (x * 100).toFixed(1); }
function colorOf(label) { return CLASS_COLOR[label] || "var(--none)"; }

async function requestJson(path, options = {}) {
  const response = await fetch(path, { headers: head(), ...options });
  const data = await response.json().catch(() => null);
  if (response.status === 401) throw new Error("令牌不对，请核对服务端的 --token");
  if (!response.ok || !data || data.ok === false) {
    throw new Error(data?.error || "请求失败（HTTP " + response.status + "）");
  }
  return data;
}

async function loadService() {
  try {
    const data = await requestJson("/semantic");
    semanticReady = Boolean(data.available && (data.text_available ?? data.text_model));
    $("serviceStatus").textContent = semanticReady ? "服务已连接 · 语义搜索可用" : "服务已连接 · 语义搜索未就绪";
  } catch (_) {
    semanticReady = null;
    $("serviceStatus").textContent = "未能连接服务";
  }
  schedule();
}

async function decode(file) {
  if (window.createImageBitmap) {
    try { return await createImageBitmap(file); } catch (err) { /* fall back to <img> */ }
  }
  return await new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("浏览器打不开这张图片"));
    };
    img.src = url;
  });
}

async function toDataUrl(file, edge, quality) {
  const bitmap = await decode(file);
  const w0 = bitmap.width || bitmap.naturalWidth;
  const h0 = bitmap.height || bitmap.naturalHeight;
  const scale = Math.min(1, edge / Math.max(w0, h0));
  const w = Math.max(1, Math.round(w0 * scale));
  const h = Math.max(1, Math.round(h0 * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  try {
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(bitmap, 0, 0, w, h);
  } finally {
    if (bitmap.close) bitmap.close();
  }
  return { url: canvas.toDataURL("image/jpeg", quality), width: w0, height: h0 };
}

// ---------------------------------------------------------------- adding files

function isImage(file) {
  return !!file && (file.type.startsWith("image/") || /\.(jpe?g|png|webp|gif|bmp|avif|heic|heif)$/i.test(file.name || ""));
}

function addFiles(entries) {
  const seen = new Set(items.map((it) => it.key));
  let added = 0;
  let images = 0;
  for (const entry of entries) {
    const file = entry.file || entry;
    if (!isImage(file)) continue;
    images++;
    const path = entry.path || file.webkitRelativePath || file.name || "pasted.jpg";
    const key = JSON.stringify([path, file.size, file.lastModified]);
    if (seen.has(key)) continue;
    seen.add(key);
    items.push({
      id: String(++nextId), key,
      name: file.name || "pasted.jpg",
      path,
      file,
      preview: "",
      result: null,
      tags: [],
      vector: null,
      rankedWith: null,
      similarity: null,
      state: "idle",
      error: "",
    });
    added++;
  }
  $("importStatus").textContent = added ? "已导入 " + added + " 张 · 共 " + items.length + " 张"
    : images ? "这些图片已经在图库中" : "没有发现浏览器支持的图片";
  schedule();
}

function entriesFrom(dt) {
  const entries = [];
  const plain = [];
  for (const item of dt.items || []) {
    const entry = item.webkitGetAsEntry && item.webkitGetAsEntry();
    if (entry) entries.push(entry);
    else if (item.kind === "file") {
      const file = item.getAsFile();
      if (file) plain.push(file);
    }
  }
  if (!entries.length && !plain.length) plain.push(...dt.files);
  return { entries, plain };
}

async function walkEntry(entry, out) {
  if (entry.isFile) {
    const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
    out.push({ file, path: (entry.fullPath || file.name).replace(/^\//, "") });
    return;
  }
  if (!entry.isDirectory) return;
  const reader = entry.createReader();
  while (true) {
    const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) break;
    for (const child of batch) await walkEntry(child, out);
  }
}

async function filesFromDrop(dt) {
  const { entries, plain } = entriesFrom(dt);
  const out = plain;
  for (const entry of entries) await walkEntry(entry, out);
  return out;
}

function previewOf(it) {
  if (!it.preview) it.preview = URL.createObjectURL(it.file);
  return it.preview;
}

// ---------------------------------------------------------------- classifying

async function indexBatch(batch, payload) {
  let results;
  try {
    const data = await requestJson("/classify", {
      method: "POST", body: JSON.stringify({ images: payload }),
    });
    results = new Map((data.items || []).map((item) => [item.id, item]));
  } catch (err) {
    for (const it of batch) {
      if (it.state !== "busy") continue;
      it.state = "error";
      it.error = String(err.message || err);
    }
    return;
  }
  for (const it of batch) {
    if (it.state !== "busy") continue;
    const hit = results.get(it.id);
    if (!hit?.ok) {
      it.state = "error";
      it.error = hit?.error || "服务端没有返回这张图片的索引";
      continue;
    }
    const index = hit.index;
    delete hit.index;
    it.result = hit;
    const tags = index?.tags || (hit.tags || []).concat(hit.hierarchical || []);
    it.tags = tags.map(normalizeTag);
    it.vector = decodeVector(index?.semantic);
    it.rankedWith = null;
    it.state = "done";
    it.error = "";
  }
}

async function classifyAll() {
  const todo = items.filter((it) => it.state === "idle" || it.state === "error");
  if (!todo.length || running) return;
  running = true;
  stopFlag = false;
  doneCount = 0;
  totalCount = todo.length;
  todo.forEach((it) => { it.state = "queued"; it.error = ""; it.result = null; });
  updateControls();
  schedule();

  try {
    for (let offset = 0; offset < todo.length && !stopFlag; offset += BATCH) {
      const batch = todo.slice(offset, offset + BATCH);
      batch.forEach((it) => { it.state = "busy"; });
      schedule();
      const prepared = await Promise.all(batch.map(async (it) => {
        try {
          const { url, width: w0, height: h0 } = await toDataUrl(it.file, MAX_EDGE, 0.85);
          return { id: it.id, name: it.name, image: url, width: w0, height: h0, index: true };
        } catch (err) {
          it.state = "error";
          it.error = String(err.message || err);
          return null;
        }
      }));
      if (stopFlag) break;
      const payload = prepared.filter(Boolean);
      if (payload.length) await indexBatch(batch, payload);
      doneCount += batch.length;
      schedule();
    }
  } finally {
    todo.forEach((it) => { if (it.state === "queued" || it.state === "busy") it.state = "idle"; });
    running = false;
    stopFlag = false;
    schedule();
  }
}

// ---------------------------------------------------------------- searching

function normalizeTag(value) {
  return String(value).normalize("NFKC").toLowerCase().replace(/[\s_\-]+/g, "").trim();
}

function decodeVector(block) {
  if (!block || block.dtype !== "float32" || !block.model || !Number.isInteger(block.dim) || block.dim <= 0) {
    return null;
  }
  try {
    const bytes = Uint8Array.from(atob(block.vector), (c) => c.charCodeAt(0));
    if (bytes.length !== 4 * block.dim) return null;
    const buffer = new DataView(bytes.buffer);
    const values = new Float32Array(block.dim);
    let sum = 0;
    for (let i = 0; i < values.length; i++) {
      values[i] = buffer.getFloat32(i * 4, true);
      sum += values[i] * values[i];
    }
    if (!Number.isFinite(sum) || sum <= 0) return null;
    const norm = Math.sqrt(sum);
    for (let i = 0; i < values.length; i++) values[i] /= norm;
    return { model: block.model, values };
  } catch (_) {
    return null;
  }
}

function similarity(it) {
  if (!queryVector || !it.vector || queryVector.model !== it.vector.model
      || queryVector.values.length !== it.vector.values.length) return null;
  if (it.rankedWith !== queryVector) {
    const a = queryVector.values;
    const b = it.vector.values;
    let dot = 0;
    for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
    it.similarity = Math.min(1, Math.max(-1, dot));
    it.rankedWith = queryVector;
  }
  return it.similarity;
}

function clearSearch({ keepInput = false } = {}) {
  searchJob?.abort();
  searchJob = null;
  query = "";
  terms = [];
  queryVector = null;
  searchError = "";
  page = 0;
  if (!keepInput) $("query").value = "";
}

function chooseMode(value) {
  if (value === mode) return;
  clearSearch({ keepInput: true });
  mode = value;
  if (mode === "tag") runSearch();
  schedule();
}

async function runSearch() {
  const text = $("query").value.trim();
  clearSearch({ keepInput: true });
  query = text;
  if (!text) { schedule(); return; }
  if (mode === "tag") {
    terms = text.split(/[,，、]/).map(normalizeTag).filter(Boolean);
    schedule();
    return;
  }
  if (semanticReady === false) {
    searchError = "当前服务没有加载可用的 Chinese-CLIP 文本模型";
    schedule();
    return;
  }
  if (!items.some((it) => it.vector)) {
    searchError = items.length ? "请先建立语义索引，或检查服务端是否加载了 Chinese-CLIP" : "先导入图片并建立索引";
    schedule();
    return;
  }
  const job = new AbortController();
  searchJob = job;
  schedule();
  try {
    const data = await requestJson("/encode_text", {
      method: "POST", body: JSON.stringify({ text, dtype: "float32" }), signal: job.signal,
    });
    if (searchJob !== job) return;
    queryVector = decodeVector(data);
    if (!queryVector) throw new Error("服务端返回了无效的语义向量");
    if (!items.some((it) => similarity(it) !== null)) throw new Error("索引的语义模型与当前服务不一致，请重新导入");
  } catch (err) {
    if (searchJob === job) searchError = String(err.message || err);
  } finally {
    if (searchJob === job) {
      searchJob = null;
      schedule();
    }
  }
}

// ---------------------------------------------------------------- verdicts

function winner(result) {
  if (!result || !result.classifiers || !result.classifiers.length) return null;
  const cl = result.classifiers.find((item) => item.id === "kind")
    || result.classifiers.find((item) => CLASS_FALLBACK.every((label) => item.labels.includes(label)));
  if (!cl || !cl.scores.length) return null;
  let best = 0;
  cl.scores.forEach((s, i) => { if (s > cl.scores[best]) best = i; });
  return { cl, index: best, label: cl.labels[best], score: cl.scores[best] };
}

function verdict(it) {
  if (it.state === "error") return { key: NONE_LABEL, label: "读不了", score: null, win: null };
  const win = winner(it.result);
  if (!win) return { key: NONE_LABEL, label: it.state === "done" ? "未识别" : "待索引", score: null, win: null };
  const picked = "picked" in win.cl ? win.cl.picked : (win.score >= win.cl.threshold ? win.label : null);
  if (picked) return { key: picked, label: picked, score: win.score, win };
  return { key: NONE_LABEL, label: "弃权", score: win.score, win };
}

function classLabels() {
  for (const it of items) {
    const win = winner(it.result);
    if (win && win.cl.labels && win.cl.labels.length) return win.cl.labels.slice();
  }
  return CLASS_FALLBACK.slice();
}

// ---------------------------------------------------------------- ground truth

async function loadTruth() {
  try {
    const res = await fetch("/truth", { headers: head() });
    const data = await res.json().catch(() => null);
    if (data && data.ok && data.classes && Object.keys(data.classes).length) {
      truth = { available: true, classes: data.classes, counts: data.counts || {}, reason: "" };
    } else {
      truth.reason = (data && data.reason) || "";
    }
  } catch (err) {
    truth.reason = String(err.message || err);
  }
  schedule();
}

function truthOf(it) { return truth.available ? (truth.classes[it.name] || "") : ""; }
function judged(it) { return it.state === "done" || it.state === "error"; }

function isWrong(it) {
  const real = truthOf(it);
  if (!real || !judged(it)) return false;
  return verdict(it).key !== real;
}

// one truth row per class, plus the total: what the folder promised vs what came out
function scoreRows() {
  const rows = new Map();
  let n = 0, hit = 0, pending = 0, unknown = 0;
  for (const it of items) {
    const real = truthOf(it);
    if (!real) { unknown++; continue; }
    if (!judged(it)) { pending++; continue; }
    if (!rows.has(real)) rows.set(real, { truth: real, n: 0, hit: 0, wrong: new Map() });
    const row = rows.get(real);
    const got = verdict(it).key;
    row.n++; n++;
    if (got === real) { row.hit++; hit++; }
    else row.wrong.set(got, (row.wrong.get(got) || 0) + 1);
  }
  return { rows, n, hit, pending, unknown };
}

function renderScore() {
  const el = $("score");
  el.textContent = "";
  if (!truth.available) { el.style.display = "none"; return; }
  const { rows, n, hit, pending, unknown } = scoreRows();
  if (!n && !pending) { el.style.display = "none"; return; }
  el.style.display = "block";

  const head = document.createElement("div");
  head.className = "head";
  const big = document.createElement("div");
  big.className = "big " + (n ? (hit / n >= 0.8 ? "hit" : hit / n >= 0.6 ? "mid" : "low") : "mid");
  big.textContent = n ? pct(hit / n) + "%" : "—";
  head.appendChild(big);
  const said = document.createElement("div");
  said.className = "sub";
  said.textContent = "准确度：判对 " + hit + " / " + n + " 张"
    + (pending ? "（还有 " + pending + " 张没分类）" : "")
    + (unknown ? "，" + unknown + " 张没有标准答案" : "")
    + " · 标准答案来自服务端 --truth-dir";
  head.appendChild(said);
  el.appendChild(head);

  const lines = document.createElement("div");
  lines.className = "lines";
  const order = classLabels();
  for (const label of order) {
    const row = rows.get(label);
    if (!row) continue;
    const line = document.createElement("div");
    line.className = "line";

    const who = document.createElement("div");
    who.className = "who";
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = colorOf(label);
    who.appendChild(dot);
    who.appendChild(document.createTextNode(label));
    line.appendChild(who);

    const nb = document.createElement("div");
    nb.className = "sub";
    nb.textContent = row.n + " 张";
    line.appendChild(nb);

    const meter = document.createElement("div");
    meter.className = "meter";
    const fill = document.createElement("i");
    fill.style.width = Math.max(1, Math.round((row.hit / row.n) * 100)) + "%";
    meter.appendChild(fill);
    line.appendChild(meter);

    const detail = document.createElement("div");
    detail.className = "wrong";
    const rate = Math.round((row.hit / row.n) * 100);
    const parts = [row.hit + " 张判对 · " + rate + "%"];
    if (row.wrong.size) {
      const list = [];
      row.wrong.forEach((count, got) => list.push(got + " " + count));
      parts.push("误判 " + list.join("、"));
    }
    detail.textContent = parts.join("  ");
    line.appendChild(detail);
    lines.appendChild(line);
  }
  el.appendChild(lines);
}



// ---------------------------------------------------------------- rendering

function schedule() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(render);
}

function render() {
  renderQueued = false;
  const semanticSearch = mode === "semantic" && Boolean(query);
  const automaticGroups = view === "auto" && !query && !running && items.some((it) => it.state === "done");
  const showPool = semanticSearch || !(view === "groups" || automaticGroups);
  $("pool").style.display = showPool ? "" : "none";
  $("groups").style.display = showPool ? "none" : "";
  setPressed("viewPool", showPool);
  setPressed("viewGroups", !showPool);
  setPressed("tagMode", mode === "tag");
  setPressed("semanticMode", mode === "semantic");
  $("viewGroups").disabled = semanticSearch;
  $("query").placeholder = mode === "tag" ? "搜索标签，例如 初音未来、蓝发" : "描述想找的图片，例如 海边黄昏";
  $("resetSearch").hidden = !$("query").value && !query;
  $("galleryHead").hidden = !items.length;
  $("drop").classList.toggle("slim", items.length > 0);

  const matches = searchMatches();
  const filtered = matches.filter(matchesCategory);
  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  page = Math.min(page, pageCount - 1);
  if (!showPool) {
    const order = classLabels().concat([NONE_LABEL]);
    filtered.sort((a, b) => {
      const va = verdict(a);
      const vb = verdict(b);
      return order.indexOf(va.key) - order.indexOf(vb.key) || (vb.score ?? -1) - (va.score ?? -1);
    });
  }
  const pageItems = filtered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  $("pool").replaceChildren();
  $("groups").replaceChildren();
  if (showPool) renderPool(pageItems); else renderGroups(pageItems);
  $("empty").hidden = !items.length || Boolean(pageItems.length) || Boolean(searchJob) || Boolean(searchError);
  $("empty").textContent = query ? "没有符合当前搜索和类型筛选的图片。" : "这个类型下还没有图片。";
  $("pager").hidden = pageCount <= 1;
  $("previous").disabled = page <= 0;
  $("next").disabled = page >= pageCount - 1;
  $("pageInfo").textContent = "第 " + (page + 1) + " / " + pageCount + " 页 · " + filtered.length + " 张";

  const indexed = items.filter((it) => it.state === "done").length;
  const vectorCount = items.filter((it) => it.vector).length;
  $("searchStatus").textContent = searchError || (searchJob ? "正在编码搜索词…"
    : query ? "找到 " + filtered.length + " 张" + (indexed < items.length ? " · 部分图片尚未建立索引" : "")
    : items.length ? (mode === "semantic" ? vectorCount + " 张可进行语义搜索" : indexed + " 张已建立标签索引")
      : "");
  $("searchStatus").classList.toggle("err", Boolean(searchError));
  renderScore();
  renderChips(matches);
  updateControls();
}

function setPressed(id, pressed) {
  $(id).classList.toggle("on", pressed);
  $(id).setAttribute("aria-pressed", String(pressed));
}

function searchMatches() {
  if (!query) return items;
  if (mode === "tag") {
    return items.filter((it) => it.state === "done"
      && terms.every((term) => it.tags.some((tag) => tag.includes(term))));
  }
  return items.filter((it) => similarity(it) !== null)
    .sort((a, b) => similarity(b) - similarity(a));
}

function matchesCategory(it) {
  if (filter === "__wrong") return isWrong(it);
  if (!filter) return true;
  return verdict(it).key === filter;
}

function renderPool(list) {
  const pool = $("pool");
  pool.append(...list.map(tile));
}

function renderGroups(pageItems) {
  const groups = $("groups");
  const by = new Map();
  for (const it of pageItems) {
    const key = verdict(it).key;
    if (!by.has(key)) by.set(key, []);
    by.get(key).push(it);
  }
  const labels = classLabels();
  const order = labels.concat([NONE_LABEL]);
  for (const key of order) {
    const list = by.get(key) || [];
    if (!list.length) continue;
    const section = document.createElement("section");
    section.className = "section";
    const h2 = document.createElement("h2");
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = colorOf(key);
    h2.appendChild(dot);
    h2.appendChild(document.createTextNode(key));
    const n = document.createElement("span");
    n.className = "n";
    n.textContent = "本页 " + list.length + " 张";
    h2.appendChild(n);
    const rule = document.createElement("span");
    rule.className = "rule";
    h2.appendChild(rule);
    section.appendChild(h2);
    const grid = document.createElement("div");
    grid.className = "tiles";
    for (const it of list) grid.appendChild(tile(it));
    section.appendChild(grid);
    groups.appendChild(section);
  }
}

function tile(it) {
  const v = verdict(it);
  const el = document.createElement("button");
  el.type = "button";
  el.className = "tile";
  el.title = (truthOf(it) ? "标准答案 " + truthOf(it) + " · " : "") + (it.path || it.name);

  const img = document.createElement("img");
  img.alt = it.name;
  img.loading = "lazy";
  img.src = previewOf(it);
  el.appendChild(img);

  // a tick/cross only means something once the server answered
  const real = truthOf(it);
  if (real && judged(it)) {
    const mark = document.createElement("span");
    const wrong = v.key !== real;
    mark.className = "mark " + (wrong ? "bad" : "ok");
    mark.textContent = wrong ? "✗" : "✓";
    mark.title = "标准答案 " + real + "，判成 " + v.key;
    el.appendChild(mark);
  }

  if (it.state === "busy") {
    const spin = document.createElement("div");
    spin.className = "spin";
    const dot = document.createElement("span");
    dot.className = "spinner";
    spin.appendChild(dot);
    el.appendChild(spin);
  } else {
    const tag = document.createElement("span");
    tag.className = "tag";
    const sim = similarity(it);
    tag.textContent = sim === null
      ? (v.score === null ? v.label : v.label + " " + pct(v.score) + "%")
      : v.label + " · 相似度 " + sim.toFixed(2);
    el.appendChild(tag);
  }

  const cap = document.createElement("span");
  cap.className = "cap";
  cap.textContent = it.name;
  el.appendChild(cap);

  el.addEventListener("click", () => openDetail(it));
  return el;
}

function renderChips(matches) {
  const counts = new Map();
  for (const it of matches) {
    const key = verdict(it).key;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const chips = $("chips");
  const focused = chips.contains(document.activeElement) ? document.activeElement.dataset.filter : null;
  chips.textContent = "";
  const mk = (label, value, n, color) => {
    const el = document.createElement("button");
    el.className = "chip" + (filter === value ? " on" : "");
    el.dataset.filter = value;
    el.setAttribute("aria-pressed", String(filter === value));
    if (color) {
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.style.background = color;
      el.appendChild(dot);
    }
    el.appendChild(document.createTextNode(label + " "));
    const b = document.createElement("b");
    b.textContent = n;
    el.appendChild(b);
    el.onclick = () => { filter = filter === value ? "" : value; page = 0; schedule(); };
    chips.appendChild(el);
    if (focused === value) el.focus({ preventScroll: true });
  };
  mk("全部", "", matches.length, "");
  for (const label of classLabels().concat([NONE_LABEL])) {
    mk(label, label, counts.get(label) || 0, colorOf(label));
  }
  const wrong = matches.filter(isWrong).length;
  if (wrong || filter === "__wrong") mk("只看判错的", "__wrong", wrong, "");
}

function updateControls() {
  const idle = items.filter((it) => it.state === "idle").length;
  const failed = items.filter((it) => it.state === "error").length;
  const done = items.filter((it) => it.state === "done").length;

  const run = $("run");
  run.disabled = running || !(idle || failed);
  run.textContent = running ? "正在建立索引" : idle ? "建立索引（" + (idle + failed) + " 张）"
    : failed ? "重试（" + failed + " 张）" : "建立索引";
  $("stop").disabled = !running;
  $("clear").disabled = !items.length;

  const total = items.length;
  let text, frac;
  if (running) {
    text = "索引进度 " + doneCount + " / " + totalCount;
    frac = totalCount ? doneCount / totalCount : 0;
  } else if (total) {
    text = done + " / " + total + " 张已索引" + (failed ? " · " + failed + " 张失败" : "");
    frac = total ? done / total : 0;
  } else {
    text = "还没有图片";
    frac = 0;
  }
  $("ptext").textContent = text;
  $("pfill").style.width = Math.round(frac * 100) + "%";
  $("progress").setAttribute("aria-valuenow", String(Math.round(frac * 100)));
}

// ---------------------------------------------------------------- detail sheet

function openDetail(it) {
  const v = verdict(it);
  $("dimg").src = previewOf(it);
  $("dimg").alt = it.name;
  $("dname").textContent = it.name;
  const size = it.result && it.result.size;
  const px = size && size.width && size.height ? size.width + "×" + size.height
    : (it.size ? it.size.width + "×" + it.size.height : "尺寸未知");
  $("dmeta").textContent = (it.path !== it.name ? it.path + " · " : "") + px;

  const bars = $("dbars");
  bars.textContent = "";
  const win = v.win;
  if (win) {
    const cl = win.cl;
    cl.labels.forEach((label, i) => {
      const row = document.createElement("div");
      row.className = "score-row" + (label === v.key ? " win" : "");
      const l = document.createElement("div");
      l.className = "label";
      l.textContent = label;
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill";
      fill.style.width = Math.max(1, Math.round(cl.scores[i] * 100)) + "%";
      track.appendChild(fill);
      const num = document.createElement("div");
      num.className = "num";
      num.textContent = pct(cl.scores[i]) + "%";
      row.appendChild(l);
      row.appendChild(track);
      row.appendChild(num);
      bars.appendChild(row);
    });
    const meta = document.createElement("div");
    meta.className = "meta";
    const left = document.createElement("span");
    left.textContent = cl.id + " · 阈值 " + cl.threshold.toFixed(2)
      + (win.score >= cl.threshold ? "" : " · 冠军没过阈值，弃权")
      + (it.result.ms ? " · " + it.result.ms + " ms" : "");
    meta.appendChild(left);
    bars.appendChild(meta);
  } else {
    const note = document.createElement("div");
    note.className = "sub";
    note.textContent = it.state === "error" ? "这张图没能分类" : "还没有分类结果";
    bars.appendChild(note);
  }

  const prior = win && win.cl.size_prior;
  if (prior && prior.delta) {
    const idx = win.cl.labels.indexOf(prior.label);
    const raw = win.cl.raw_scores?.[idx];
    const adjusted = win.cl.scores[idx];
    const moved = Number.isFinite(raw) && Math.abs(raw - adjusted) > 0.0005
      ? "（" + prior.label + " " + pct(raw) + "% → " + pct(adjusted) + "%）"
      : "";
    const sign = prior.delta > 0 ? "+" : "";
    $("dprior").textContent = "尺寸先验 " + prior.label + " " + sign + prior.delta.toFixed(2) + moved;
    $("dprior").style.display = "block";
  } else {
    $("dprior").style.display = "none";
  }

  const real = truthOf(it);
  if (real && judged(it)) {
    const wrong = v.key !== real;
    $("dtruth").textContent = wrong
      ? "标准答案 " + real + " · 判成 " + v.key + (v.score === null ? "" : " " + pct(v.score) + "%") + " ✗"
      : "标准答案 " + real + " · 判对 ✓";
    $("dtruth").className = "truth" + (wrong ? " bad" : "");
    $("dtruth").style.display = "block";
  } else {
    $("dtruth").style.display = "none";
  }

  if (it.result && it.result.characters && it.result.characters.length) {
    $("dchars").textContent = it.result.characters.slice(0, 5).map((c) => c.label + " " + pct(c.score) + "%").join(" · ");
    $("dchars").style.display = "block";
  } else {
    $("dchars").style.display = "none";
  }
  const tags = $("dtags");
  tags.replaceChildren();
  for (const label of it.result?.tags || []) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = label;
    button.onclick = () => {
      closeDetail();
      mode = "tag";
      $("query").value = label;
      runSearch();
      $("query").focus();
    };
    tags.appendChild(button);
  }
  tags.hidden = !tags.childElementCount;
  $("derr").textContent = it.error || "";
  $("derr").style.display = it.error ? "block" : "none";

  $("detail").showModal();
}

function closeDetail() { $("detail").close(); }

// ---------------------------------------------------------------- wiring

const drop = $("drop");
$("pickDir").addEventListener("click", () => $("dir").click());
$("pickFiles").addEventListener("click", () => $("files").click());
$("dir").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
$("files").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });

["dragenter", "dragover"].forEach((name) => drop.addEventListener(name, (e) => {
  e.preventDefault(); drop.classList.add("hot");
}));
["dragleave", "drop"].forEach((name) => drop.addEventListener(name, (e) => {
  e.preventDefault(); drop.classList.remove("hot");
}));
document.addEventListener("dragover", (e) => { if (e.dataTransfer) e.preventDefault(); });
document.addEventListener("drop", async (e) => {
  if (!e.dataTransfer) return;
  e.preventDefault();
  const generation = galleryGeneration;
  $("importStatus").textContent = "正在读取导入的文件…";
  try {
    const entries = await filesFromDrop(e.dataTransfer);
    if (generation === galleryGeneration) addFiles(entries);
  } catch (_) {
    if (generation === galleryGeneration) $("importStatus").textContent = "无法读取拖放的文件，请通过按钮选择文件夹";
  }
});
document.addEventListener("paste", (e) => {
  const files = Array.from((e.clipboardData || {}).files || []);
  if (files.length) { e.preventDefault(); addFiles(files); }
});

$("run").addEventListener("click", classifyAll);
$("stop").addEventListener("click", () => { stopFlag = true; });
$("clear").addEventListener("click", () => {
  if (running) stopFlag = true;
  galleryGeneration++;
  if ($("detail").open) closeDetail();
  items.forEach((it) => { if (it.preview) URL.revokeObjectURL(it.preview); });
  items.length = 0;
  clearSearch();
  filter = "";
  doneCount = totalCount = 0;
  view = "auto";
  $("importStatus").textContent = "支持拖放文件夹和图片。建立索引时仅向当前服务发送缩小后的图片。";
  schedule();
});
$("tagMode").addEventListener("click", () => chooseMode("tag"));
$("semanticMode").addEventListener("click", () => chooseMode("semantic"));
$("search").addEventListener("submit", (e) => { e.preventDefault(); runSearch(); });
$("query").addEventListener("input", () => {
  if (mode === "tag") runSearch();
  else { clearSearch({ keepInput: true }); schedule(); }
});
$("resetSearch").addEventListener("click", () => { clearSearch(); $("query").focus(); schedule(); });
$("viewPool").addEventListener("click", () => { view = "pool"; page = 0; schedule(); });
$("viewGroups").addEventListener("click", () => { view = "groups"; page = 0; schedule(); });
$("previous").addEventListener("click", () => { page--; schedule(); });
$("next").addEventListener("click", () => { page++; schedule(); });
$("dclose").addEventListener("click", closeDetail);
$("detail").addEventListener("click", (e) => { if (e.target === $("detail")) closeDetail(); });
$("detail").addEventListener("close", () => $("dimg").removeAttribute("src"));

loadTruth();
loadService();
render();
</script>
</body>
</html>
"""

__all__ = ["INDEX_HTML"]
