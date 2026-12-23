#!/usr/bin/env python3
"""
Small browser-based annotation service for GA3T image pairs.

It serves the task list and images from the server filesystem and writes
annotations back to a JSON file on the server. It is intended to be accessed
through SSH port forwarding.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import posixpath
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse


DEFAULT_TASKS = Path("data/collection/tasks_GA3T.json")
DEFAULT_OUTPUT = DEFAULT_TASKS.with_name("annotations_GA3T.json")

CHOICE_FIELDS = {
    "size_ab": ["A大", "相当", "B大", "难说"],
    "size_ac": ["A大", "相当", "C大", "难说"],
    "size_bc": ["B大", "相当", "C大", "难说"],
    "dist_to_c": ["A近", "相当", "B近", "难说"],
    "lr_ab": ["左", "对齐", "右", "难说"],
    "lr_ac": ["左", "对齐", "右", "难说"],
    "lr_bc": ["左", "对齐", "右", "难说"],
    "fb_ab": ["前", "对齐", "后", "难说"],
    "fb_ac": ["前", "对齐", "后", "难说"],
    "fb_bc": ["前", "对齐", "后", "难说"],
    "closer_a": ["UAV", "UGV", "相当", "难说"],
    "closer_b": ["UAV", "UGV", "相当", "难说"],
    "closer_c": ["UAV", "UGV", "相当", "难说"],
    "tdir_a": ["正前方", "身后", "左边", "右边"],
    "tdir_b": ["正前方", "身后", "左边", "右边"],
    "tdir_c": ["正前方", "身后", "左边", "右边"],
    "view_b_dir": ["正前方", "身后", "左边", "右边"],
    "view_closer": ["B近", "C近", "相当", "难说"],
    "loc_ab_line": ["左侧", "右侧", "线上", "难说"],
    "loc_abc_tri": ["内部", "外部", "边界", "难说"],
}

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GA3T 标注工具</title>
<style>
:root {
  --bg: #f3f0e8;
  --panel: #ffffff;
  --ink: #1d2730;
  --muted: #66717e;
  --line: #d7d0c4;
  --soft: #ece5d8;
  --accent: #21736c;
  --accent2: #a25336;
  --danger: #b83737;
  --ok: #257446;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
button, input, textarea { font: inherit; }
button {
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--ink);
  border-radius: 6px;
  min-height: 34px;
  padding: 6px 10px;
  cursor: pointer;
}
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
button.warn { color: var(--danger); }
button.active { background: var(--ink); border-color: var(--ink); color: #fff; }
button:disabled { opacity: .45; cursor: not-allowed; }
.app { min-height: 100vh; display: grid; grid-template-rows: auto 1fr; }
header {
  position: sticky;
  top: 0;
  z-index: 20;
  background: rgba(243, 240, 232, .96);
  border-bottom: 1px solid var(--line);
  backdrop-filter: blur(12px);
}
.topbar {
  padding: 12px 16px;
  display: grid;
  grid-template-columns: minmax(220px, 1fr) auto;
  gap: 12px;
  align-items: center;
}
.title { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; min-width: 0; }
h1 { margin: 0; font-size: 20px; line-height: 1.1; letter-spacing: 0; }
.subtle { color: var(--muted); font-size: 13px; }
.actions { display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
.status { font-size: 13px; color: var(--muted); min-width: 160px; text-align: right; }
.status.saved { color: var(--ok); }
.status.error { color: var(--danger); }
.main {
  display: grid;
  grid-template-columns: 260px minmax(0, 1fr);
  min-height: 0;
}
.sidebar {
  border-right: 1px solid var(--line);
  background: #faf8f3;
  min-height: calc(100vh - 61px);
  padding: 12px;
  position: sticky;
  top: 61px;
  align-self: start;
  max-height: calc(100vh - 61px);
  overflow: auto;
}
.search {
  width: 100%;
  border: 1px solid var(--line);
  border-radius: 6px;
  min-height: 34px;
  padding: 7px 10px;
  background: #fff;
}
.progress {
  margin: 10px 0 12px;
  display: grid;
  gap: 6px;
  color: var(--muted);
  font-size: 13px;
}
.bar { height: 8px; border-radius: 999px; background: var(--soft); overflow: hidden; }
.bar span { display: block; height: 100%; width: 0; background: var(--accent); }
.task-list { display: grid; gap: 6px; }
.task {
  width: 100%;
  text-align: left;
  border-radius: 6px;
  padding: 8px;
  display: grid;
  gap: 2px;
  background: #fff;
}
.task.current { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
.task.done .task-id::after { content: " 已完成"; color: var(--ok); font-size: 12px; font-weight: 500; }
.task-id { font-weight: 700; font-size: 13px; overflow-wrap: anywhere; }
.task-meta { color: var(--muted); font-size: 12px; }
.workspace { min-width: 0; padding: 14px 16px 28px; display: grid; gap: 14px; }
.pair-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.pair-name { font-size: 18px; font-weight: 800; overflow-wrap: anywhere; }
.toolrow {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.label-buttons { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.label-btn[data-label="A"] { border-color: #e53935; color: #b52222; }
.label-btn[data-label="B"] { border-color: #1e88e5; color: #125f9f; }
.label-btn[data-label="C"] { border-color: #43a047; color: #2b7132; }
.label-btn[data-label="DA"] { border-color: #fb8c00; color: #9b5600; }
.label-btn[data-label="UGV"] { border-color: #8a7c00; color: #796d00; }
.label-btn[data-label="DG"] { border-color: #8e24aa; color: #6f1686; }
.label-btn.active { color: #fff; border-color: var(--ink); }
.image-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.image-panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
  min-width: 0;
}
.image-head {
  height: 38px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 10px;
  border-bottom: 1px solid var(--line);
  font-weight: 800;
}
.hint { color: var(--muted); font-size: 12px; font-weight: 500; }
.stage {
  position: relative;
  background: #111820;
  width: 100%;
  user-select: none;
  touch-action: none;
}
.stage img { display: block; width: 100%; height: auto; }
.stage canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  cursor: crosshair;
}
.path {
  padding: 8px 10px;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: 12px;
  overflow-wrap: anywhere;
}
.form {
  display: grid;
  gap: 12px;
}
.group {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
}
.group-title {
  padding: 9px 11px;
  font-weight: 800;
  background: #f8f6f0;
  border-bottom: 1px solid var(--line);
}
.fields {
  padding: 10px;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px;
}
.field {
  border: 1px solid #e2dcd2;
  border-radius: 6px;
  padding: 8px;
  display: grid;
  gap: 7px;
  align-content: start;
}
.field-label { font-weight: 700; font-size: 13px; }
.choices { display: flex; gap: 6px; flex-wrap: wrap; }
.choice {
  min-height: 30px;
  padding: 5px 8px;
  font-size: 13px;
}
.choice.active { background: var(--accent2); border-color: var(--accent2); color: #fff; }
.notes-panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 10px;
  display: grid;
  gap: 8px;
}
textarea {
  min-height: 72px;
  resize: vertical;
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 8px 10px;
}
.checkline {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
}
.toast {
  position: fixed;
  right: 16px;
  bottom: 16px;
  max-width: min(420px, calc(100vw - 32px));
  background: #1d2730;
  color: #fff;
  border-radius: 8px;
  padding: 10px 12px;
  display: none;
  z-index: 100;
  font-size: 14px;
}
.toast.show { display: block; }
@media (max-width: 1100px) {
  .main { grid-template-columns: 1fr; }
  .sidebar {
    position: static;
    min-height: auto;
    max-height: none;
    border-right: 0;
    border-bottom: 1px solid var(--line);
  }
  .task-list { grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); }
}
@media (max-width: 820px) {
  .topbar { grid-template-columns: 1fr; }
  .actions { justify-content: flex-start; }
  .status { text-align: left; }
  .image-grid { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="topbar">
      <div class="title">
        <h1>GA3T 标注工具</h1>
        <span class="subtle" id="outputPath"></span>
      </div>
      <div class="actions">
        <span class="status" id="saveStatus">正在加载</span>
        <button id="prevBtn">上一对</button>
        <button id="nextBtn">下一对</button>
        <button class="primary" id="saveBtn">保存</button>
        <button class="primary" id="saveNextBtn">保存并下一对</button>
      </div>
    </div>
  </header>
  <div class="main">
    <aside class="sidebar">
      <input class="search" id="taskSearch" type="search" placeholder="搜索 pair / trail / frame">
      <div class="progress">
        <div><span id="doneCount">0</span> / <span id="totalCount">0</span> 已完成</div>
        <div class="bar"><span id="progressBar"></span></div>
      </div>
      <div class="task-list" id="taskList"></div>
    </aside>
    <main class="workspace">
      <section class="pair-meta">
        <div>
          <div class="pair-name" id="pairName">-</div>
          <div class="subtle" id="pairMeta"></div>
        </div>
        <div class="toolrow">
          <span class="subtle">当前框标签</span>
          <div class="label-buttons" id="labelButtons"></div>
          <button class="warn" id="deleteBoxBtn">删除选中框</button>
        </div>
      </section>
      <section class="image-grid">
        <article class="image-panel">
          <div class="image-head"><span>无人机视角 UAV_S</span><span class="hint">拖拽画框</span></div>
          <div class="stage" id="uavStage"><img id="uavImg" alt="UAV image"><canvas id="uavCanvas"></canvas></div>
          <div class="path" id="uavPath"></div>
        </article>
        <article class="image-panel">
          <div class="image-head"><span>地面视角 UGV_S</span><span class="hint">拖拽画框</span></div>
          <div class="stage" id="ugvStage"><img id="ugvImg" alt="UGV image"><canvas id="ugvCanvas"></canvas></div>
          <div class="path" id="ugvPath"></div>
        </article>
      </section>
      <section class="form" id="choiceForm"></section>
      <section class="notes-panel">
        <label class="checkline"><input type="checkbox" id="completedBox"> 标记这一对已完成</label>
        <label>
          <div class="field-label">备注</div>
          <textarea id="notes" placeholder="可选"></textarea>
        </label>
      </section>
    </main>
  </div>
</div>
<div class="toast" id="toast"></div>
<script>
const labelColors = {
  A: "#e53935",
  B: "#1e88e5",
  C: "#43a047",
  DA: "#fb8c00",
  UGV: "#d6bd19",
  DG: "#8e24aa",
};
const uavLabels = ["A", "B", "C", "DA", "UGV"];
const ugvLabels = ["A", "B", "C", "DG"];
const groups = [
  {title: "尺寸比较", fields: [
    ["size_ab", "A 与 B", ["A大", "相当", "B大", "难说"]],
    ["size_ac", "A 与 C", ["A大", "相当", "C大", "难说"]],
    ["size_bc", "B 与 C", ["B大", "相当", "C大", "难说"]],
  ]},
  {title: "距离与 UGV 视角位置", fields: [
    ["dist_to_c", "谁离 C 更近", ["A近", "相当", "B近", "难说"]],
    ["lr_ab", "A 在 B 的左右", ["左", "对齐", "右", "难说"]],
    ["lr_ac", "A 在 C 的左右", ["左", "对齐", "右", "难说"]],
    ["lr_bc", "B 在 C 的左右", ["左", "对齐", "右", "难说"]],
    ["fb_ab", "A 在 B 的前后", ["前", "对齐", "后", "难说"]],
    ["fb_ac", "A 在 C 的前后", ["前", "对齐", "后", "难说"]],
    ["fb_bc", "B 在 C 的前后", ["前", "对齐", "后", "难说"]],
  ]},
  {title: "目标离 UAV / UGV 谁更近", fields: [
    ["closer_a", "物体 A", ["UAV", "UGV", "相当", "难说"]],
    ["closer_b", "物体 B", ["UAV", "UGV", "相当", "难说"]],
    ["closer_c", "物体 C", ["UAV", "UGV", "相当", "难说"]],
  ]},
  {title: "目标在 UGV 的方位", fields: [
    ["tdir_a", "物体 A", ["正前方", "身后", "左边", "右边"]],
    ["tdir_b", "物体 B", ["正前方", "身后", "左边", "右边"]],
    ["tdir_c", "物体 C", ["正前方", "身后", "左边", "右边"]],
  ]},
  {title: "从 A 的位置看", fields: [
    ["view_b_dir", "B 在你的", ["正前方", "身后", "左边", "右边"]],
    ["view_closer", "B 和 C 谁更近", ["B近", "C近", "相当", "难说"]],
  ]},
  {title: "UGV 相对位置", fields: [
    ["loc_ab_line", "在 AB 连线的", ["左侧", "右侧", "线上", "难说"]],
    ["loc_abc_tri", "在 ABC 三角形的", ["内部", "外部", "边界", "难说"]],
  ]},
];

let tasks = [];
let annotations = {};
let currentIndex = 0;
let selectedLabel = "A";
let selectedBox = null;
let saveTimer = null;
let dirty = false;

const els = {
  outputPath: document.getElementById("outputPath"),
  saveStatus: document.getElementById("saveStatus"),
  prevBtn: document.getElementById("prevBtn"),
  nextBtn: document.getElementById("nextBtn"),
  saveBtn: document.getElementById("saveBtn"),
  saveNextBtn: document.getElementById("saveNextBtn"),
  pairName: document.getElementById("pairName"),
  pairMeta: document.getElementById("pairMeta"),
  labelButtons: document.getElementById("labelButtons"),
  deleteBoxBtn: document.getElementById("deleteBoxBtn"),
  choiceForm: document.getElementById("choiceForm"),
  completedBox: document.getElementById("completedBox"),
  notes: document.getElementById("notes"),
  taskList: document.getElementById("taskList"),
  taskSearch: document.getElementById("taskSearch"),
  doneCount: document.getElementById("doneCount"),
  totalCount: document.getElementById("totalCount"),
  progressBar: document.getElementById("progressBar"),
  toast: document.getElementById("toast"),
  uavImg: document.getElementById("uavImg"),
  ugvImg: document.getElementById("ugvImg"),
  uavCanvas: document.getElementById("uavCanvas"),
  ugvCanvas: document.getElementById("ugvCanvas"),
  uavPath: document.getElementById("uavPath"),
  ugvPath: document.getElementById("ugvPath"),
};

function newAnnotation(task) {
  return {
    pair_id: task.pair_id,
    scene: task.scene,
    trail: task.trail,
    frame: task.frame,
    completed: false,
    boxes: {uav_box: [], ugv_box: []},
    choices: {},
    notes: "",
    image_sizes: {},
  };
}

function currentTask() {
  return tasks[currentIndex];
}

function currentAnnotation() {
  const task = currentTask();
  if (!annotations[task.pair_id]) annotations[task.pair_id] = newAnnotation(task);
  const ann = annotations[task.pair_id];
  if (!ann.boxes) ann.boxes = {uav_box: [], ugv_box: []};
  if (!ann.boxes.uav_box) ann.boxes.uav_box = [];
  if (!ann.boxes.ugv_box) ann.boxes.ugv_box = [];
  if (!ann.choices) ann.choices = {};
  return ann;
}

function setStatus(text, cls) {
  els.saveStatus.className = "status" + (cls ? " " + cls : "");
  els.saveStatus.textContent = text;
}

function showToast(text) {
  els.toast.textContent = text;
  els.toast.classList.add("show");
  setTimeout(() => els.toast.classList.remove("show"), 1600);
}

class CanvasAnnotator {
  constructor(kind, img, canvas) {
    this.kind = kind;
    this.boxKey = kind === "uav" ? "uav_box" : "ugv_box";
    this.imgKey = kind === "uav" ? "uav_image" : "ugv_image";
    this.img = img;
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.drag = null;
    this.pendingClick = null;
    this.img.addEventListener("load", () => this.resize());
    this.canvas.addEventListener("pointerdown", (event) => this.onDown(event));
    this.canvas.addEventListener("pointermove", (event) => this.onMove(event));
    this.canvas.addEventListener("pointerup", (event) => this.onUp(event));
    this.canvas.addEventListener("pointercancel", () => this.cancel());
    window.addEventListener("resize", () => this.resize());
  }
  boxes() {
    return currentAnnotation().boxes[this.boxKey] || [];
  }
  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const width = Math.max(1, Math.round(rect.width * devicePixelRatio));
    const height = Math.max(1, Math.round(rect.height * devicePixelRatio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.draw();
  }
  point(event) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(100, ((event.clientX - rect.left) / rect.width) * 100)),
      y: Math.max(0, Math.min(100, ((event.clientY - rect.top) / rect.height) * 100)),
    };
  }
  hit(p) {
    const boxes = this.boxes();
    for (let i = boxes.length - 1; i >= 0; i--) {
      const b = boxes[i];
      if (p.x >= b.x && p.x <= b.x + b.width && p.y >= b.y && p.y <= b.y + b.height) {
        return b.id;
      }
    }
    return null;
  }
  onDown(event) {
    this.canvas.setPointerCapture(event.pointerId);
    const p = this.point(event);
    const hitId = this.hit(p);
    if (hitId) {
      selectedBox = {kind: this.kind, id: hitId};
      this.pendingClick = p;
      redrawAll();
      return;
    }
    this.drag = {start: p, current: p};
    selectedBox = null;
    redrawAll();
  }
  onMove(event) {
    if (!this.drag) return;
    this.drag.current = this.point(event);
    this.draw();
  }
  onUp(event) {
    if (this.pendingClick) {
      this.pendingClick = null;
      return;
    }
    if (!this.drag) return;
    const end = this.point(event);
    const start = this.drag.start;
    this.drag = null;
    const x = Math.min(start.x, end.x);
    const y = Math.min(start.y, end.y);
    const width = Math.abs(end.x - start.x);
    const height = Math.abs(end.y - start.y);
    if (width < 0.6 || height < 0.6) {
      this.draw();
      return;
    }
    const allowed = this.kind === "uav" ? uavLabels : ugvLabels;
    const label = allowed.includes(selectedLabel) ? selectedLabel : allowed[0];
    const box = {
      id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now() + Math.random()),
      label,
      x: round2(x),
      y: round2(y),
      width: round2(width),
      height: round2(height),
    };
    currentAnnotation().boxes[this.boxKey].push(box);
    selectedBox = {kind: this.kind, id: box.id};
    markDirty();
    redrawAll();
  }
  cancel() {
    this.drag = null;
    this.pendingClick = null;
    this.draw();
  }
  draw() {
    const rect = this.canvas.getBoundingClientRect();
    const sx = this.canvas.width / 100;
    const sy = this.canvas.height / 100;
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.ctx.save();
    this.ctx.lineWidth = Math.max(2, 2 * devicePixelRatio);
    this.ctx.font = `${13 * devicePixelRatio}px system-ui, sans-serif`;
    for (const box of this.boxes()) {
      this.drawBox(box, sx, sy, selectedBox && selectedBox.kind === this.kind && selectedBox.id === box.id);
    }
    if (this.drag) {
      const x = Math.min(this.drag.start.x, this.drag.current.x);
      const y = Math.min(this.drag.start.y, this.drag.current.y);
      const width = Math.abs(this.drag.current.x - this.drag.start.x);
      const height = Math.abs(this.drag.current.y - this.drag.start.y);
      this.drawBox({label: selectedLabel, x, y, width, height}, sx, sy, true, true);
    }
    this.ctx.restore();
  }
  drawBox(box, sx, sy, selected, preview) {
    const color = labelColors[box.label] || "#ffffff";
    const x = box.x * sx;
    const y = box.y * sy;
    const w = box.width * sx;
    const h = box.height * sy;
    this.ctx.strokeStyle = color;
    this.ctx.fillStyle = color;
    this.ctx.globalAlpha = preview ? .8 : 1;
    this.ctx.strokeRect(x, y, w, h);
    if (selected) {
      this.ctx.save();
      this.ctx.strokeStyle = "#ffffff";
      this.ctx.setLineDash([6 * devicePixelRatio, 4 * devicePixelRatio]);
      this.ctx.strokeRect(x - 2 * devicePixelRatio, y - 2 * devicePixelRatio, w + 4 * devicePixelRatio, h + 4 * devicePixelRatio);
      this.ctx.restore();
    }
    const text = box.label || "?";
    const metrics = this.ctx.measureText(text);
    const pad = 5 * devicePixelRatio;
    const labelW = metrics.width + pad * 2;
    const labelH = 20 * devicePixelRatio;
    this.ctx.fillRect(x, Math.max(0, y - labelH), labelW, labelH);
    this.ctx.fillStyle = "#ffffff";
    this.ctx.fillText(text, x + pad, Math.max(14 * devicePixelRatio, y - 5 * devicePixelRatio));
    this.ctx.globalAlpha = 1;
  }
}

const uavAnno = new CanvasAnnotator("uav", els.uavImg, els.uavCanvas);
const ugvAnno = new CanvasAnnotator("ugv", els.ugvImg, els.ugvCanvas);

function round2(value) {
  return Math.round(value * 100) / 100;
}

function redrawAll() {
  uavAnno.resize();
  ugvAnno.resize();
}

function renderLabelButtons() {
  const all = ["A", "B", "C", "DA", "UGV", "DG"];
  els.labelButtons.innerHTML = all.map(label => `<button class="label-btn" data-label="${label}">${label}</button>`).join("");
  els.labelButtons.querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      selectedLabel = btn.dataset.label;
      renderLabelButtons();
    });
  });
  els.labelButtons.querySelectorAll("button").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.label === selectedLabel);
  });
}

function renderChoiceForm() {
  els.choiceForm.innerHTML = groups.map(group => `
    <section class="group">
      <div class="group-title">${group.title}</div>
      <div class="fields">
        ${group.fields.map(([name, label, values]) => `
          <div class="field" data-field="${name}">
            <div class="field-label">${label}</div>
            <div class="choices">
              ${values.map(value => `<button class="choice" data-field="${name}" data-value="${value}">${value}</button>`).join("")}
            </div>
          </div>
        `).join("")}
      </div>
    </section>
  `).join("");
  els.choiceForm.querySelectorAll(".choice").forEach(btn => {
    btn.addEventListener("click", () => {
      const ann = currentAnnotation();
      const field = btn.dataset.field;
      const value = btn.dataset.value;
      ann.choices[field] = ann.choices[field] === value ? "" : value;
      renderChoices();
      markDirty();
    });
  });
}

function renderChoices() {
  const choices = currentAnnotation().choices || {};
  els.choiceForm.querySelectorAll(".choice").forEach(btn => {
    btn.classList.toggle("active", choices[btn.dataset.field] === btn.dataset.value);
  });
}

function renderTasks() {
  const q = els.taskSearch.value.trim().toLowerCase();
  const visible = tasks
    .map((task, index) => ({task, index}))
    .filter(({task}) => !q || `${task.pair_id} ${task.trail} ${task.frame}`.toLowerCase().includes(q));
  els.taskList.innerHTML = visible.map(({task, index}) => {
    const ann = annotations[task.pair_id];
    const done = ann && ann.completed;
    return `<button class="task ${index === currentIndex ? "current" : ""} ${done ? "done" : ""}" data-index="${index}">
      <span class="task-id">${task.pair_id}</span>
      <span class="task-meta">${task.trail} / frame ${task.frame}</span>
    </button>`;
  }).join("");
  els.taskList.querySelectorAll(".task").forEach(btn => {
    btn.addEventListener("click", async () => {
      await saveNow(false);
      currentIndex = Number(btn.dataset.index);
      loadCurrent();
    });
  });
  const doneCount = tasks.filter(t => annotations[t.pair_id] && annotations[t.pair_id].completed).length;
  els.doneCount.textContent = doneCount;
  els.totalCount.textContent = tasks.length;
  els.progressBar.style.width = tasks.length ? `${Math.round(doneCount * 100 / tasks.length)}%` : "0%";
}

function loadCurrent() {
  const task = currentTask();
  const ann = currentAnnotation();
  selectedBox = null;
  els.pairName.textContent = task.pair_id;
  els.pairMeta.textContent = `${task.scene} · ${task.trail} · frame ${task.frame}`;
  els.uavPath.textContent = task.uav_image_rel;
  els.ugvPath.textContent = task.ugv_image_rel;
  els.uavImg.src = task.uav_url;
  els.ugvImg.src = task.ugv_url;
  els.completedBox.checked = Boolean(ann.completed);
  els.notes.value = ann.notes || "";
  renderChoices();
  renderTasks();
  redrawAll();
  setStatus(dirty ? "有未保存修改" : "已加载");
}

function markDirty() {
  dirty = true;
  setStatus("正在自动保存");
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => saveNow(false), 700);
}

function captureImageSizes() {
  const ann = currentAnnotation();
  ann.image_sizes = {
    uav_image: {width: els.uavImg.naturalWidth || null, height: els.uavImg.naturalHeight || null},
    ugv_image: {width: els.ugvImg.naturalWidth || null, height: els.ugvImg.naturalHeight || null},
  };
}

async function saveNow(showMessage = true) {
  if (!tasks.length) return;
  clearTimeout(saveTimer);
  const task = currentTask();
  const ann = currentAnnotation();
  captureImageSizes();
  ann.completed = els.completedBox.checked;
  ann.notes = els.notes.value;
  ann.pair_id = task.pair_id;
  ann.scene = task.scene;
  ann.trail = task.trail;
  ann.frame = task.frame;
  try {
    setStatus("正在保存");
    const response = await fetch(`/api/annotations/${encodeURIComponent(task.pair_id)}`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({annotation: ann}),
    });
    if (!response.ok) throw new Error(await response.text());
    const payload = await response.json();
    annotations[task.pair_id] = payload.annotation;
    dirty = false;
    setStatus("已保存", "saved");
    renderTasks();
    if (showMessage) showToast("已保存到服务器");
  } catch (error) {
    console.error(error);
    setStatus("保存失败", "error");
    showToast("保存失败，请检查服务是否仍在运行");
  }
}

async function go(delta) {
  await saveNow(false);
  currentIndex = Math.max(0, Math.min(tasks.length - 1, currentIndex + delta));
  loadCurrent();
}

function deleteSelectedBox() {
  if (!selectedBox) return;
  const ann = currentAnnotation();
  const key = selectedBox.kind === "uav" ? "uav_box" : "ugv_box";
  ann.boxes[key] = (ann.boxes[key] || []).filter(box => box.id !== selectedBox.id);
  selectedBox = null;
  markDirty();
  redrawAll();
}

async function init() {
  renderLabelButtons();
  renderChoiceForm();
  const response = await fetch("/api/bootstrap");
  if (!response.ok) throw new Error(await response.text());
  const payload = await response.json();
  tasks = payload.tasks;
  annotations = payload.annotations || {};
  els.outputPath.textContent = payload.output_path;
  els.totalCount.textContent = tasks.length;
  loadCurrent();
}

els.prevBtn.addEventListener("click", () => go(-1));
els.nextBtn.addEventListener("click", () => go(1));
els.saveBtn.addEventListener("click", () => saveNow(true));
els.saveNextBtn.addEventListener("click", async () => {
  currentAnnotation().completed = els.completedBox.checked;
  await saveNow(true);
  if (currentIndex < tasks.length - 1) {
    currentIndex += 1;
    loadCurrent();
  }
});
els.deleteBoxBtn.addEventListener("click", deleteSelectedBox);
els.completedBox.addEventListener("change", markDirty);
els.notes.addEventListener("input", markDirty);
els.taskSearch.addEventListener("input", renderTasks);
document.addEventListener("keydown", event => {
  if (event.target.matches("input, textarea")) return;
  if (event.key === "Delete" || event.key === "Backspace") deleteSelectedBox();
  if (event.key === "s" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    saveNow(true);
  }
});
window.addEventListener("beforeunload", event => {
  if (!dirty) return;
  event.preventDefault();
  event.returnValue = "";
});

init().catch(error => {
  console.error(error);
  setStatus("加载失败", "error");
  showToast("加载失败，请检查服务器日志");
});
</script>
</body>
</html>
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_tasks(tasks_path: Path) -> list[dict]:
    raw_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    tasks = []
    for raw in raw_tasks:
        data = raw.get("data", raw)
        task = dict(data)
        for key in ("uav_image", "ugv_image"):
            value = task[key]
            if "?d=" in value:
                rel = value.split("?d=", 1)[1]
            else:
                rel = value.lstrip("/")
            task[f"{key}_rel"] = rel
            task[f"{key.split('_')[0]}_url"] = "/media/" + quote(rel)
        tasks.append(task)
    return tasks


def empty_store(tasks_path: Path, output_path: Path) -> dict:
    return {
        "version": 1,
        "tool": "ga3t_pair_annotator",
        "source_tasks": str(tasks_path),
        "output_path": str(output_path),
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "annotations": {},
    }


class AnnotationState:
    def __init__(self, tasks_path: Path, output_path: Path):
        self.tasks_path = tasks_path.resolve()
        self.output_path = output_path.resolve()
        self.data_root = self.tasks_path.parent.resolve()
        self.tasks = load_tasks(self.tasks_path)
        self.task_ids = {task["pair_id"] for task in self.tasks}
        self.lock = threading.Lock()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_store()

    def ensure_store(self) -> None:
        if self.output_path.exists():
            return
        self.write_store(empty_store(self.tasks_path, self.output_path))

    def read_store(self) -> dict:
        if not self.output_path.exists():
            return empty_store(self.tasks_path, self.output_path)
        with self.output_path.open("r", encoding="utf-8") as handle:
            store = json.load(handle)
        store.setdefault("version", 1)
        store.setdefault("tool", "ga3t_pair_annotator")
        store.setdefault("source_tasks", str(self.tasks_path))
        store.setdefault("output_path", str(self.output_path))
        store.setdefault("created_at", now_iso())
        store.setdefault("annotations", {})
        return store

    def write_store(self, store: dict) -> None:
        store["updated_at"] = now_iso()
        tmp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(store, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_path, self.output_path)

    def save_annotation(self, pair_id: str, annotation: dict) -> dict:
        if pair_id not in self.task_ids:
            raise ValueError(f"Unknown pair_id: {pair_id}")
        annotation = dict(annotation)
        annotation["pair_id"] = pair_id
        annotation["saved_at"] = now_iso()
        with self.lock:
            store = self.read_store()
            store["annotations"][pair_id] = annotation
            self.write_store(store)
        return annotation

    def bootstrap(self) -> dict:
        with self.lock:
            store = self.read_store()
        return {
            "tasks": self.tasks,
            "annotations": store.get("annotations", {}),
            "output_path": str(self.output_path),
            "source_tasks": str(self.tasks_path),
            "choice_fields": CHOICE_FIELDS,
        }

    def media_path(self, rel: str) -> Path:
        normalized = posixpath.normpath(unquote(rel)).lstrip("/")
        if normalized.startswith("../"):
            raise ValueError("Path escapes data root")
        path = (self.data_root / normalized).resolve()
        path.relative_to(self.data_root)
        return path


class Handler(BaseHTTPRequestHandler):
    state: AnnotationState

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{now_iso()}] {self.address_string()} {fmt % args}", flush=True)

    def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text: str, status: HTTPStatus = HTTPStatus.OK, content_type: str = "text/plain") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path in ("/", "/index.html"):
                self.send_text(HTML, content_type="text/html")
                return
            if parsed.path == "/api/bootstrap":
                self.send_json(self.state.bootstrap())
                return
            if parsed.path == "/health":
                self.send_json({"ok": True, "output_path": str(self.state.output_path)})
                return
            if parsed.path == "/download/annotations":
                self.serve_file(self.state.output_path, download=True)
                return
            if parsed.path.startswith("/media/"):
                self.serve_file(self.state.media_path(parsed.path[len("/media/") :]))
                return
            self.send_text("Not found", HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self.send_text(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path.startswith("/api/annotations/"):
                pair_id = unquote(parsed.path[len("/api/annotations/") :])
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                annotation = self.state.save_annotation(pair_id, payload.get("annotation", {}))
                self.send_json({"ok": True, "annotation": annotation, "output_path": str(self.state.output_path)})
                return
            self.send_text("Not found", HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self.send_text(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self.send_text(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def serve_file(self, path: Path, download: bool = False) -> None:
        if not path.exists() or not path.is_file():
            self.send_text("File not found", HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Cache-Control", "private, max-age=3600")
        self.end_headers()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the GA3T pair annotation UI.")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8878)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state = AnnotationState(args.tasks, args.output)
    Handler.state = state
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"GA3T annotator: http://{args.host}:{args.port}/", flush=True)
    print(f"Tasks: {state.tasks_path}", flush=True)
    print(f"Output: {state.output_path}", flush=True)
    print(f"Pairs: {len(state.tasks)}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
