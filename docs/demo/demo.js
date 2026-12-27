"use strict";
const $ = (id) => document.getElementById(id), dial = $("dial"), pen = dial.getContext("2d"), TAU = 2 * Math.PI, C = 600, R = 430;
const PHOTOS = [["astronaut", "Astronaut"], ["cat", "Cat"], ["rocket", "Rocket"], ["letter", "Letter"], ["coffee", "Coffee, from above"]];
const square = document.createElement("canvas"), eye = (square.width = square.height = 448, square.getContext("2d", { willReadFrequently: true }));
let engine, disc, turned = 0, answer, moving = 0, waiting = false; // turned: how far the photo has been spun clockwise, in degrees
const norm = (a) => ((a % 360) + 360) % 360, near = (a) => norm(a + 180) - 180, rad = (d) => d * TAU / 360;

// ---- The same steps as the Python package, for one square ----
function look(x, y, size) {
  if (!engine.look(448, x, y, size)) throw new Error("the engine could not look at this picture");
  const s = new Float32Array(engine.memory.buffer, engine.scores_at(), 120), top = Math.max(...s);
  const e = Array.from(s, (v) => Math.exp(v - top)), sum = e.reduce((a, b) => a + b);
  return e.map((v) => Math.log(v / sum + 1e-30));
}
function quarters(log, soften) {
  const p = log.map((v) => Math.exp(v / soften)), all = p.reduce((a, b) => a + b);
  return [0, 1, 2, 3].map((k) => p.slice(30 * k, 30 * k + 30).reduce((a, b) => a + b) / all);
}
function isPage() {
  const v = new Float32Array(engine.memory.buffer, engine.view_at(), 224 * 224 * 3), px = [];
  for (let y = 0; y < 224; y += 2) for (let x = 0; x < 224; x += 2) px.push(v.slice(3 * (y * 224 + x), 3 * (y * 224 + x) + 3));
  const paper = [0, 1, 2].map((c) => px.map((p) => p[c]).sort((a, b) => a - b)[px.length >> 1]), light = (paper[0] + paper[1] + paper[2]) / 3;
  let close = 0, tint = 0, dark = 0, bright = 0;
  for (const p of px) {
    const g = (p[0] + p[1] + p[2]) / 3;
    close += Math.max(...p.map((a, c) => Math.abs(a - paper[c]))) < .1;
    tint += Math.max(...p.map((a, c) => Math.abs(a - g - paper[c] + light))) < .08;
    dark += g < light - .15; bright += g > light + .1;
  }
  const n = px.length;
  return light > .45 && close > .5 * n && tint > .9 * n && dark > .01 * n && bright < .05 * n;
}
function think() {
  eye.setTransform(1, 0, 0, 1, 0, 0); eye.fillStyle = "#fff"; eye.fillRect(0, 0, 448, 448);
  const k = 448 * Math.SQRT2 / disc.width; // the largest square inside the circle
  eye.translate(224, 224); eye.rotate(rad(turned)); eye.scale(k, k); eye.drawImage(disc, -disc.width / 2, -disc.height / 2);
  const data = eye.getImageData(0, 0, 448, 448).data;
  new Uint8Array(engine.memory.buffer, engine.square_at(), data.length).set(data);
  const t = performance.now(), looks = [look(0, 0, 448)];
  if (Math.max(...quarters(looks[0], 1)) < .98 && isPage()) for (const [x, y] of [[0, 0], [1, 0], [0, 1], [1, 1], [.5, .5]]) looks.push(look(x * 179, y * 179, 269));
  const log = looks[0].map((_, i) => looks.reduce((a, l) => a + l[i], 0) / looks.length), q = quarters(log, .85);
  const turn = q.indexOf(Math.max(...q)), part = log.slice(30 * turn, 30 * turn + 30), best = 30 * turn + part.indexOf(Math.max(...part));
  let sum = 0, at = 0;
  for (let i = best - 2; i <= best + 2; i++) { const p = Math.exp(log[(i + 120) % 120] - log[best]); sum += p; at += i * p; }
  const soft = log.map((v) => Math.exp(v / .85)), all = soft.reduce((a, b) => a + b); let close = 0;
  for (let i = best - 14; i < best + 16; i++) close += soft[(i + 120) % 120] / all; // within 45 degrees of the best angle
  const confidence = Math.min(1, Math.max(q[turn], close));
  answer = { log, turn: 90 * turn, tilt: Math.max(-45, Math.min(45, (at / sum + .5) * 3 - 45 - 90 * turn)), confidence, sure: confidence >= .85, ms: performance.now() - t };
}

// ---- Drawing ----
function draw() {
  const ink = getComputedStyle(document.querySelector(".box")).color, fold = getComputedStyle(document.querySelector(".box")).borderBottomColor;
  pen.clearRect(0, 0, 2 * C, 2 * C);
  if (answer) {
    const top = Math.max(...answer.log);
    for (let i = 0; i < 120; i++) { // each score sits where the photo's top would be
      const a = rad(-((i + .5) * 3 - 45)) - TAU / 4, p = Math.exp((answer.log[i] - top) / 2.5), r = R + 22;
      pen.strokeStyle = fold; pen.lineWidth = 13; pen.lineCap = "butt";
      pen.beginPath(); pen.moveTo(C + r * Math.cos(a), C + r * Math.sin(a)); pen.lineTo(C + (r + 9) * Math.cos(a), C + (r + 9) * Math.sin(a)); pen.stroke();
      if (p < .02) continue;
      pen.strokeStyle = ink; pen.beginPath(); pen.moveTo(C + r * Math.cos(a), C + r * Math.sin(a)); pen.lineTo(C + (r + 9 + 62 * p) * Math.cos(a), C + (r + 9 + 62 * p) * Math.sin(a)); pen.stroke();
    }
  }
  if (!disc) return;
  pen.save(); pen.translate(C, C); pen.beginPath(); pen.arc(0, 0, R, 0, TAU); pen.fillStyle = "#fff"; pen.fill(); pen.clip(); pen.rotate(rad(turned)); pen.drawImage(disc, -R, -R, 2 * R, 2 * R); pen.restore();
  if (answer) { // the box's own arrow, pointing to the top it found
    pen.save(); pen.translate(C, C); pen.rotate(-rad(answer.turn + answer.tilt)); pen.translate(0, -R + 78);
    pen.beginPath(); pen.moveTo(0, -52); pen.lineTo(46, 6); pen.lineTo(19, 6); pen.lineTo(19, 58); pen.lineTo(-19, 58); pen.lineTo(-19, 6); pen.lineTo(-46, 6); pen.closePath();
    pen.lineWidth = 12; pen.lineJoin = "round"; pen.strokeStyle = "#fff"; pen.stroke(); pen.fillStyle = answer.sure ? "#1d140c" : "#c8401f"; pen.fill(); pen.restore();
  }
}
function say() {
  const need = near(answer.turn + answer.tilt), size = Math.abs(need), sure = answer.sure;
  $("big").textContent = !sure ? "Not sure" : size < 3 ? "This way up" : size > 176 ? "Upside down" : `Turn it ${Math.round(size)}° ${need > 0 ? "right" : "left"}`;
  $("more").textContent = `${sure ? "" : `Best guess: turn it ${Math.round(size)}° ${need > 0 ? "right" : "left"}. `}${Math.round(100 * answer.confidence)}% confident, worked out in ${Math.max(1, Math.round(answer.ms))} ms.`;
  $("label").dataset.sure = sure ? "yes" : "no";
  dial.setAttribute("aria-valuenow", Math.round(norm(turned)) % 360);
  dial.setAttribute("aria-valuetext", `Spun ${Math.round(norm(turned)) % 360} degrees. ${$("big").textContent}`);
}
function show() {
  if (waiting) return;
  waiting = true;
  requestAnimationFrame(() => { waiting = false; if (engine && disc) { think(); say(); } draw(); });
}
function glide(by, ms = 650) {
  cancelAnimationFrame(moving);
  const from = turned, start = performance.now();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) ms = 1;
  const step = (now) => { const t = Math.min(1, Math.max(0, (now - start) / ms)); turned = from + by * (1 - (1 - t) ** 3); show(); if (t < 1) moving = requestAnimationFrame(step); };
  moving = requestAnimationFrame(step);
}

// ---- Photos ----
async function use(source, by) {
  const im = await createImageBitmap(source, { imageOrientation: "from-image" }), side = Math.min(im.width, im.height), n = Math.min(1100, side);
  const c = document.createElement("canvas"); c.width = c.height = n;
  c.getContext("2d").drawImage(im, (im.width - side) / 2, (im.height - side) / 2, side, side, 0, 0, n, n); im.close();
  disc = c; turned = by; answer = null; cancelAnimationFrame(moving); show();
}
async function example(name, by) {
  for (const b of $("photos").children) b.setAttribute("aria-pressed", b.dataset.name === name);
  await use(await (await fetch(`demo/${name}.jpg`)).blob(), by);
}
async function own(file) {
  if (!file) return;
  try { await use(file, 0); for (const b of $("photos").children) b.setAttribute("aria-pressed", false); $("note").textContent = "Your photos stay on your device."; }
  catch { $("note").textContent = `${file.name} can't be opened here. Try a JPEG or PNG.`; }
}
for (const [name, title] of PHOTOS) {
  const b = document.createElement("button"), i = new Image();
  b.type = "button"; b.dataset.name = name; b.setAttribute("aria-label", title); b.title = title; i.src = `demo/${name}.jpg`; i.alt = "";
  b.append(i); b.onclick = () => example(name, 40 + Math.random() * 280); $("photos").append(b);
}

// ---- Hands ----
let grip = null;
const angle = (e) => { const r = dial.getBoundingClientRect(); return Math.atan2(e.clientY - r.top - r.height / 2, e.clientX - r.left - r.width / 2) * 360 / TAU; };
dial.onpointerdown = (e) => { cancelAnimationFrame(moving); dial.setPointerCapture(e.pointerId); grip = angle(e); };
dial.onpointermove = (e) => { if (grip === null) return; const a = angle(e); turned += near(a - grip); grip = a; show(); };
dial.onpointerup = dial.onpointercancel = () => { grip = null; };
dial.onkeydown = (e) => { const d = { ArrowRight: 3, ArrowUp: 3, ArrowLeft: -3, ArrowDown: -3, PageUp: 30, PageDown: -30 }[e.key]; if (d) { e.preventDefault(); turned += d; show(); } };
$("fix").onclick = () => answer && glide(near(answer.turn + answer.tilt));
$("spin").onclick = () => glide(400 + Math.random() * 290, 1400);
$("own").onclick = () => $("file").click();
$("file").onchange = (e) => { own(e.target.files[0]); e.target.value = ""; };
$("copy").onclick = async () => { try { await navigator.clipboard.writeText("pip install thiswayup"); $("copy").textContent = "Copied"; } catch { $("copy").textContent = "Couldn't copy"; } setTimeout(() => $("copy").textContent = "Copy install line", 1600); };
addEventListener("dragover", (e) => { e.preventDefault(); $("stage").classList.add("drag"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("stage").classList.remove("drag"); });
addEventListener("drop", (e) => { e.preventDefault(); $("stage").classList.remove("drag"); own(e.dataTransfer.files[0]); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", show);

(async () => {
  try {
    example("astronaut", 205);
    const [code, net] = await Promise.all(["thiswayup.wasm", "net.bin"].map(async (f) => { const r = await fetch(`demo/${f}`); if (!r.ok) throw new Error(f); return r.arrayBuffer(); }));
    const w = (await WebAssembly.instantiate(code, {})).instance.exports;
    w._initialize(); new Uint8Array(w.memory.buffer, w.bytes_at(), w.bytes_size()).set(new Uint8Array(net));
    if (!w.start()) throw new Error("net.bin");
    engine = w; $("fix").disabled = $("spin").disabled = false; show();
  } catch (e) { $("big").textContent = "It didn't load"; $("more").textContent = "The network could not be fetched. Reload the page to try again."; console.error(e); }
})();
