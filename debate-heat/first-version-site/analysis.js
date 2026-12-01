/* Analysis of a debate video, shared by the Analyze and Demo pages. Needs engine.js, debate.js and asr.js. */
const $ = id => document.getElementById(id);
const K = 0.3, clamp = (x, a, b) => Math.max(a, Math.min(b, x)), tf = DEBATE.tfmt;
const temp = (a, v) => a == null || v == null ? null : clamp(a + K * (50 - v), 0, 100);
let cfg = DEBATE.loadCfg();
let cues = [], D = null, now = 0, vurl = null, total = 0, SEGS = null, NAMES = [], busy = false, timer = null, label = "";
const video = $("pvideo"), hasVideo = () => !!vurl;
const live = () => $("f-live").checked;
const upTo = () => live() ? now : Infinity;
const tagOf = (T, rel) => T == null ? ["–", "v-no"] : rel < cfg.rel ? ["not enough data", "v-no"] : T >= 90 ? ["very heated", "v-bad"] : T >= cfg.hot ? ["heated", "v-bad"] : T >= 30 ? ["usual", "v-ok"] : ["calm", "v-ok"];
const initials = s => s.split(/\s+/).map(w => w[0]).join("").slice(0, 2).toUpperCase();

// ---------------------------------------------------------------- analysis
function analyse() {
  if (!cues.length) { D = null; render(); return; }
  D = DEBATE.build(cues, LANG === "french" ? "fr" : LANG === "english" ? "en" : "auto", Object.assign({}, cfg, {spks: SEGS ? NAMES : undefined, mods: PRE ? PRE.mods : undefined}));
  for (const p of D.steps) { p.T = temp(p.a, p.v); for (const s in p.spk) { const q = p.spk[s]; q.T = temp(q.a, q.v); } }
  for (const t of D.turns) t.T = t.p ? temp(t.p.a, t.p.v) : null;
  WINS = PRE ? PRE.wins : LM ? windows() : [];
  if (WINS.some(w => w.iw != null)) fuse();
  scoreMissing();
  buildWords();
  D.total = Math.max(D.end, total || 0, 1);
  D.moments = moments();
  drawSet(); render();
}
// Pre-trained text models (local helper): the transcript is cut into windows of one speaker, each scored for
// tone and emotion by the helper. The scores are brought to 0..100, averaged over the reading window, and
// replace the lexicon reading, which stays as a reference line. Where a window is not scored yet, the lexicon
// reading stays. All constants are design choices of the team, not values fitted on data.
const FUSION = {lo: 0.35, hi: 0.80, words: 40, win: 10, gap: 2};
const scale = x => 100 * clamp((x - FUSION.lo) / (FUSION.hi - FUSION.lo), 0, 1);
let LM = null, WINS = [], scoring = false, PRE = null;   // PRE: a debate analysed beforehand (debates/<id>.json)
const SCORES = new Map();
const mlang = () => LANG === "french" ? "fr" : LANG === "english" ? "en" : ENGINE.detectLang(cues.map(c => c.text).join(" ")).lang === "fr" ? "fr" : "en";
function windows() {
  const out = []; let w = null;
  for (const c of D.cues) { if (!c.text || !c.text.trim()) continue;
    if (!w || w.spk !== c.spk || c.t0 - w.t1 > FUSION.gap || c.t1 - w.t0 > FUSION.win) { w = {t0: c.t0, t1: c.t1, spk: c.spk, text: c.text.trim()}; out.push(w); }
    else { w.t1 = c.t1; w.text += " " + c.text.trim(); } }
  const lang = mlang();
  for (const w of out) { w.key = lang + "|" + w.text; w.n = DEBATE.nWords(w.text); const sc = SCORES.get(w.key); if (sc) { w.wv = sc.v; w.wa = sc.a; w.iw = scale(sc.a); } }
  return out;
}
async function scoreMissing() {
  if (scoring || !LM || !D || PRE) return;
  const todo = [...new Map(WINS.filter(w => w.iw == null).map(w => [w.key, w.text])).entries()].slice(0, 48);
  if (!todo.length) return;
  scoring = true;
  try {
    const r = await fetch("api/score", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({texts: todo.map(x => x[1]), lang: mlang()})});
    const j = await r.json(); if (!r.ok || !j.scores || j.scores.length !== todo.length) throw new Error(j.error || "scoring failed");
    todo.forEach((x, i) => SCORES.set(x[0], j.scores[i]));
  } catch (e) { LM = null; mode(); console.warn("Local models unavailable, team lexicon used:", e.message); }
  scoring = false; analyse();
}
function mode() { const el = $("tbmode"); if (!el) return;
  if (PRE) { el.textContent = "Pre-analyzed"; el.title = "Transcript, speakers and tone computed beforehand with pre-trained models" + (PRE.models ? ": " + Object.values(PRE.models).join(" · ") : "") + "."; return; }
  el.textContent = LM ? "Local models" : "In-browser";
  el.title = LM ? `Speech-to-text in the browser (Whisper base). Tone and emotion by pre-trained text models on this computer (${LM.device}): ${Object.values(LM.models_list).join(" · ")}` : "Whisper base in the browser, scored by the team lexicon. Run tools/serve_local.py with the model packages for the pre-trained tone and emotion models."; }
function fuse() {
  for (const p of D.steps) {
    p.lex = {T: p.T, rel: p.rel};
    let n = 0, sw = 0, iw = 0, vw = 0;
    for (const w of WINS) { if (w.iw == null) continue; const o = Math.min(w.t1, p.t) - Math.max(w.t0, p.t - cfg.window); if (o <= 0) continue;
      n += w.n * o / Math.max(0.1, w.t1 - w.t0); sw += o; iw += o * w.iw; vw += o * 100 * w.wv; }
    if (!sw) continue;
    p.a = iw / sw; p.v = vw / sw; p.T = temp(p.a, p.v);
    p.rel = Math.round(100 * Math.min(1, n / FUSION.words));
    const cur = D.cues.filter(c => c.t0 <= p.t).pop();
    for (const sp in p.spk) { const q = p.spk[sp]; if (cur && cur.spk === sp && q.active) { q.T = p.T; q.rel = p.rel; } else q.T = null; }
  }
}
// Words with their times, grouped in subtitle lines. Times come from speech-to-text when it gives them
// (local models), otherwise they are spread over the passage in proportion to word length.
let LINES = [];
function buildWords() {
  const eff = {};
  for (const t of D.turns) { if (!t.p) continue; for (const e of t.r.events) { const d = (e.a - t.p.med.arousal) - K * (e.v - t.p.med.valence) / 2; if (Math.abs(d) >= 0.2 && e.w.length >= 3) eff[t.text.slice(e.at, e.at + e.len).toLowerCase()] = d; } }
  const ws = [];
  for (const c of [...cues].sort((a, b) => a.t0 - b.t0)) { if (!c.text) continue;
    if (c.ws && c.ws.length) { for (const [w, a, b] of c.ws) ws.push({w, t0: a, t1: b, spk: c.spk}); continue; }
    const tk = c.text.split(/\s+/).filter(Boolean), tot = tk.reduce((a, w) => a + w.length + 1, 0); let acc = 0;
    for (const w of tk) { const a = c.t0 + (c.t1 - c.t0) * acc / tot; acc += w.length + 1; ws.push({w, t0: a, t1: c.t0 + (c.t1 - c.t0) * acc / tot, spk: c.spk}); } }
  LINES = []; let L = null, len = 0;
  for (const w of ws) { const prev = L && L.words[L.words.length - 1];
    if (!L || w.spk !== L.spk || w.t0 - prev.t1 > 1.5 || len + w.w.length > 62 || (/[.!?…]$/.test(prev.w) && len >= 28)) { L = {spk: w.spk, t0: w.t0, t1: w.t1, words: []}; LINES.push(L); len = 0; }
    const d = eff[w.w.toLowerCase().replace(/^[^\p{L}]+|[^\p{L}]+$/gu, "")];
    L.words.push(Object.assign(w, {d: d == null ? 0 : d})); L.t1 = w.t1; len += w.w.length + 1; }
  capLine = null;
}
function runs(test) {
  const out = []; let cur = null;
  for (const p of D.steps) { if (test(p)) { if (!cur) cur = {t0: p.t - DEBATE.FIXED.step, t1: p.t, pts: []}; cur.t1 = p.t; cur.pts.push(p); } else if (cur) { out.push(cur); cur = null; } }
  if (cur) out.push(cur);
  return out.filter(e => e.t1 - e.t0 >= cfg.hotFor);
}
function moments() {
  const out = [], peak = (e, f) => e.pts.reduce((m, p) => f(p) > f(m) ? p : m, e.pts[0]);
  for (const e of runs(p => p.T != null && p.T >= cfg.hot && p.rel >= cfg.rel)) { const p = peak(e, p => p.T);
    out.push({kind: "debate", t0: e.t0, ta: e.t0 + cfg.hotFor, t1: e.t1, T: p.T, rel: p.rel, x: p.x}); }
  for (const s of D.spks.filter(s => !D.isMod(s))) {
    for (const e of runs(p => { const q = p.spk[s]; return q && q.active && q.T != null && q.T >= cfg.hot && q.rel >= cfg.rel; })) { const p = peak(e, p => p.spk[s].T);
      out.push({kind: "speaker", spk: s, t0: e.t0, ta: e.t0 + cfg.hotFor, t1: e.t1, T: p.spk[s].T, rel: p.spk[s].rel, x: p.spk[s].x}); }
  }
  for (const a of D.alerts.filter(a => a.kind === "rapid")) out.push({kind: "rapid", t0: a.t0, ta: a.ta, t1: a.t1, n: a.level});
  for (const e of runs(p => p.T != null && p.T >= cfg.hot && p.rel < cfg.rel)) { const p = peak(e, p => p.T);
    out.push({kind: "low", t0: e.t0, ta: e.t0 + cfg.hotFor, t1: e.t1, T: p.T, rel: p.rel, x: p.x}); }
  for (const m of out) m.words = m.x ? DEBATE.drivers(m.x, "arousal", 1, 5) : [];
  return out.sort((a, b) => a.ta - b.ta);
}
const MTITLE = {debate: () => "The debate heats up", speaker: m => `Sustained heat: ${m.spk}`, rapid: () => "Rapid exchanges", low: () => "High reading, not reliable enough"};
function mtext(m) {
  if (m.kind === "rapid") return `${m.n} changes of speaker in ${DEBATE.FIXED.rapidWin} s`;
  const w = m.words.length ? ` · ${m.words.slice(0, 3).map(esc).join(", ")}` : "";
  return `${Math.round(m.t1 - m.t0)} s, reliability ${m.rel}${m.kind === "low" ? " (too low: not flagged)" : ""}${w}`;
}

// ---------------------------------------------------------------- rendering
function render() {
  const was = $("an").hidden; $("an").hidden = !D && !vurl;
  if (was && !$("an").hidden) fit();
  if (!D) return;
  chartT(); chartAV(); lists(); tick();
}
let W = 960;
const cw = id => Math.max(320, Math.round($(id).clientWidth || 960));
function axis(H, x) { let g = ""; const step = D.total > 1200 ? 300 : D.total > 400 ? 60 : 30;
  for (let t = 0; t <= D.total; t += step) g += `<text x="${x(t)}" y="${H - 4}" text-anchor="${t === 0 ? "start" : "middle"}">${tf(t)}</text>`; return g; }
function path(pts, x, y) { let d = "", pen = false; for (const [t, v] of pts) { if (v == null) { pen = false; continue; } d += `${pen ? "L" : "M"}${x(t).toFixed(1)},${y(v).toFixed(1)}`; pen = true; } return d; }
function hit(el, x, w) { const svg = el.querySelector("svg"); svg.onclick = e => { const b = svg.getBoundingClientRect(); seek(D.total * ((e.clientX - b.left) / b.width * w - 8) / (w - 16)); }; el._x = x; }
function chartT() {
  const W = cw("chartT"), big = document.fullscreenElement === $("cinema");
  const H = big ? 132 : innerHeight < 900 ? 100 : 116, l = 8, r = 8, lane = 7, top = 16, h = H - 38, x = t => l + (W - l - r) * t / D.total, y = v => top + h * (1 - v / 100), lim = upTo();
  const st = D.steps.filter(p => p.t <= lim + 0.01);
  let g = "";
  for (const c of D.cues.filter(c => c.t0 <= lim)) g += `<rect x="${x(c.t0)}" width="${Math.max(1, x(Math.min(c.t1, lim)) - x(c.t0))}" y="0" height="${lane}" style="fill:${DEBATE.color(D, c.spk)}"><title>${esc(c.spk)} · ${tf(c.t0)}</title></rect>`;
  for (const m of D.moments.filter(m => m.kind !== "rapid" && m.ta <= lim)) g += `<rect x="${x(m.t0)}" width="${Math.max(2, x(Math.min(m.t1, lim)) - x(m.t0))}" y="${top}" height="${h}" class="${m.kind === "low" ? "an-low" : "an-flag"}"><title>${esc(MTITLE[m.kind](m))} · ${tf(m.ta)}</title></rect>`;
  for (const v of [0, 50, 100]) g += `<line x1="${l}" x2="${W - r}" y1="${y(v)}" y2="${y(v)}" class="grid"></line>`;
  g += `<line x1="${l}" x2="${W - r}" y1="${y(cfg.hot)}" y2="${y(cfg.hot)}" class="thr"></line><text x="${W - r}" y="${y(cfg.hot) - 4}" text-anchor="end" class="thrl">threshold ${cfg.hot}</text>`;
  const ref = st.some(p => p.lex);
  if (ref) g += `<path d="${path(st.map(p => [p.t, p.lex ? p.lex.T : null]), x, y)}" class="tline lex"></path>`;
  g += `<path d="${path(st.map(p => [p.t, p.rel < cfg.rel ? p.T : null]), x, y)}" class="tline low"></path><path d="${path(st.map(p => [p.t, p.rel >= cfg.rel ? p.T : null]), x, y)}" class="tline"></path>`;
  for (const m of D.moments.filter(m => m.kind === "speaker" && m.ta <= lim)) g += `<path d="M${x(m.ta) - 6},${top - 9} l6,9 l6,-9 z" style="fill:${DEBATE.color(D, m.spk)}"><title>${esc(MTITLE.speaker(m))} · ${tf(m.ta)}</title></path>`;
  g += axis(H, x) + `<line class="cursor" x1="${l}" x2="${l}" y1="0" y2="${top + h}"></line>`;
  $("chartT").innerHTML = `<svg class="tl pg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Temperature of the debate over time">${g}</svg>`; hit($("chartT"), x, W);
  $("chartLeg").innerHTML = D.spks.map(s => `<span><i style="background:${DEBATE.color(D, s)}"></i>${esc(s)}</span>`).join("") + '<span><i class="lg-flag"></i>flagged</span><span><i class="lg-dash"></i>not reliable</span>' + (ref ? '<span><i class="lg-lex"></i>team lexicon</span>' : "");
  $("chartNote").textContent = "";
}
const hasData = () => D && D.steps.length;
function chartAV() {
  const W = cw("chartAV"), H = 150, l = 8, r = 8, top = 8, h = 118, x = t => l + (W - l - r) * t / D.total, y = v => top + h * (1 - v / 100), lim = upTo();
  const st = D.steps.filter(p => p.t <= lim + 0.01);
  let g = `<line x1="${l}" x2="${W - r}" y1="${y(50)}" y2="${y(50)}" class="grid"></line>`;
  g += `<path d="${path(st.map(p => [p.t, p.a]), x, y)}" class="an-a"></path><path d="${path(st.map(p => [p.t, p.v]), x, y)}" class="an-v"></path>`;
  g += `<text x="${l + 4}" y="${top + 10}" class="an-a-l">intensity</text><text x="${l + 80}" y="${top + 10}" class="an-v-l">tone (low = negative)</text>`;
  g += axis(H, x) + `<line class="cursor" x1="${l}" x2="${l}" y1="0" y2="${top + h}"></line>`;
  $("chartAV").innerHTML = `<svg class="tl pg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Intensity and tone over time">${g}</svg>`; hit($("chartAV"), x, W);
}
const tl = t => `<button type="button" class="tlink" data-t="${t}">${tf(t)}</button>`;
function lists() {
  const lim = upTo();
  const ms = D.moments.filter(m => m.ta <= lim);
  $("moments").innerHTML = ms.length ? ms.map(m => `<div class="an-m ${m.kind}"${m.spk ? ` style="--c:${DEBATE.color(D, m.spk)}"` : ""} data-a="${m.ta}" data-b="${m.t1}">${tl(m.ta)} <b>${esc(MTITLE[m.kind](m))}</b><p class="small">${mtext(m)}</p></div>`).join("")
    : `<p class="small an-quiet">${busy ? "Nothing yet." : "Nothing flagged" + (live() && D.total - now > 1 ? " so far." : ".")}</p>`;
  const turns = D.turns.filter(t => t.t0 <= lim && t.T != null);
  const top = [...turns].sort((a, b) => b.T - a.T).slice(0, 5);
  $("hot").innerHTML = top.length ? `<div class="tbl"><table><thead><tr><th>Time</th><th>Speaker</th><th>Temp.</th><th>Reliability</th><th>Passage</th></tr></thead><tbody>${top.map(t => `<tr><td>${tl(t.t0)}</td><td>${esc(t.spk)}</td><td class="num">${Math.round(t.T)}</td><td class="num">${t.rel.score}</td><td>${DEBATE.marked(t)}</td></tr>`).join("")}</tbody></table></div>` : '<p class="small">–</p>';
  // Word effect on the temperature, relative to the parliamentary median: intensity minus 0.3 × tone (tone on 0..1).
  const agg = {};
  for (const t of turns) { if (!t.p) continue; for (const e of t.r.events) { const d = (e.a - t.p.med.arousal) - K * (e.v - t.p.med.valence) / 2; const g = agg[e.w] = agg[e.w] || {n: 0, d: 0}; g.n++; g.d += d; } }
  const ws = Object.entries(agg).filter(([, g]) => g.d > 0).sort((a, b) => b[1].d - a[1].d).slice(0, 12);
  $("words").innerHTML = ws.length ? `<div class="tbl"><table><thead><tr><th>Word</th><th>Times</th><th>Effect (sum)</th></tr></thead><tbody>${ws.map(([w, g]) => `<tr><td>${esc(w)}</td><td class="num">${g.n}</td><td class="num">+${(100 * g.d).toFixed(0)}</td></tr>`).join("")}</tbody></table></div><p class="small">Effect: how far the word's scores sit above the parliamentary median, in hundredths, summed over its uses.</p>` : '<p class="small">–</p>';
  $("passages").innerHTML = turns.length ? `<div class="tbl an-scroll"><table><thead><tr><th>Time</th><th>Speaker</th><th>Words</th><th>Temp.</th><th>Intensity</th><th>Tone</th><th>Reliability</th><th>Text</th></tr></thead><tbody>${turns.map(t => `<tr><td>${tl(t.t0)}</td><td>${esc(t.spk)}</td><td class="num">${t.words}</td><td class="num">${Math.round(t.T)}</td><td class="num">${Math.round(t.p.a)}</td><td class="num">${Math.round(t.p.v)}</td><td class="num">${t.rel.score}</td><td>${esc(t.text.slice(0, 90))}${t.text.length > 90 ? "…" : ""}</td></tr>`).join("")}</tbody></table></div>` : '<p class="small">–</p>';
  document.querySelectorAll("#moments .tlink, #hot .tlink, #passages .tlink").forEach(b => b.onclick = () => seek(+b.dataset.t + 0.01));
}
function wordsHtml(t) {
  if (!t || !t.p) return t ? esc(t.text) : "";
  let html = "", pos = 0; const txt = t.text.replace(/’/g, "'");
  for (const e of t.r.events) {
    const d = (e.a - t.p.med.arousal) - K * (e.v - t.p.med.valence) / 2, a = Math.min(1, Math.abs(d) / 0.3);
    if (a < 0.5 || e.w.length < 3) continue;
    html += esc(t.text.slice(pos, e.at)) + `<mark class="${d > 0 ? "hot" : "cool"}" style="--a:${Math.round(a * 70)}%" title="${d > 0 ? "+" : "−"}${Math.abs(100 * d).toFixed(0)}">${esc(t.text.slice(e.at, e.at + e.len))}</mark>`;
    pos = e.at + e.len;
  }
  return html + esc(t.text.slice(pos));
}
// Subtitle on the video, word by word: the line being spoken, each word lit when it is said.
// Driven by the animation frame, so it follows the video smoothly between two readings.
let capLine = null, capSpans = [];
function caption(t) {
  let L = null;
  for (let i = LINES.length - 1; i >= 0; i--) if (LINES[i].t0 <= t + 0.05) { L = LINES[i]; break; }
  if (L && t > L.t1 + 1.6) L = null;
  if (L !== capLine) { capLine = L; $("cap").hidden = !L;
    if (L) { $("capN").textContent = L.spk; $("capN").style.background = DEBATE.color(D, L.spk);
      $("capT").innerHTML = L.words.map(w => `<span${w.d ? ` class="${w.d > 0 ? "hot" : "cool"}" style="--a:${Math.round(Math.min(1, Math.abs(w.d) / 0.3) * 80)}%"` : ""}>${esc(w.w)}</span>`).join(" ");
      capSpans = [...$("capT").children]; $("capT").classList.remove("in"); void $("capT").offsetWidth; $("capT").classList.add("in"); } }
  if (L) L.words.forEach((w, i) => { const on = t >= w.t0 - 0.04; if (capSpans[i]._on !== on) { capSpans[i]._on = on; capSpans[i].classList.toggle("said", on); } });
}
function cursor(t) { for (const id of ["chartT"]) { const el = $(id), c = el.querySelector(".cursor"); if (c && el._x) { const X = el._x(Math.min(t, D.total)); c.setAttribute("x1", X); c.setAttribute("x2", X); } } }
let lastTick = 0;
function frame(ts) {
  requestAnimationFrame(frame);
  if (!D) return;
  if (hasVideo()) now = video.currentTime;
  else if (playing) { now = Math.min(D.total, now + (ts - (frame.last || ts)) / 1000 * +$("pspeed").value); if (now >= D.total) stop(); }
  frame.last = ts;
  caption(now); cursor(now);
  if (ts - lastTick > 250) { lastTick = ts; tick(); }
}
requestAnimationFrame(frame);
let lastLines = -1;
function tick() {
  if (!D) return;
  $("pclock").textContent = `${tf(now)} / ${tf(D.total)}`;
  for (const id of ["chartT", "chartAV"]) { const el = $(id), c = el.querySelector(".cursor"); if (c && el._x) { const X = el._x(Math.min(now, D.total)); c.setAttribute("x1", X); c.setAttribute("x2", X); } }
  const p = D.steps.filter(x => x.t <= now + 0.01).pop();
  const [lab, cl] = tagOf(p && p.T, p ? p.rel : 0);
  const hotNow = !!(p && p.T >= cfg.hot && p.rel >= cfg.rel), Tn = p && p.T != null ? Math.round(p.T) : "–";
  $("sT").textContent = Tn; $("sT").className = "sd-v num" + (hotNow ? " hot" : p && p.rel < cfg.rel ? " low" : "");
  $("hT").textContent = Tn; $("hud").className = "hud" + (hotNow ? " hot" : ""); $("hTag").textContent = lab;
  $("sG").style.width = (p && p.T != null ? p.T : 0) + "%"; $("sG").className = hotNow ? "hot" : ""; $("sGt").style.left = cfg.hot + "%";
  $("sTag").textContent = lab; $("sTag").className = "chip " + cl;
  $("sA").textContent = p && p.a != null ? Math.round(p.a) : "–"; $("sV").textContent = p && p.v != null ? Math.round(p.v) : "–";
  $("sR").textContent = p ? `${p.rel}` : "–"; $("sR").className = "v num" + (p && p.rel < cfg.rel ? " low" : "");
  const t = D.turns.filter(x => x.t0 <= now + 0.01).pop(), cur = D.cues.filter(c => c.t0 <= now && c.t1 > now).pop();
  const key = t ? D.turns.indexOf(t) : -1;
  if (key !== lastLines) { lastLines = key;
    $("nowText").innerHTML = t ? `<b style="color:${DEBATE.color(D, t.spk)}">${esc(t.spk)}</b> ${wordsHtml(t)}` : '<span class="small">The current passage appears here, its words coloured by how they move the temperature.</span>';
    $("nowMeta").textContent = t && t.T != null ? `· this passage: temperature ${Math.round(t.T)}, reliability ${t.rel.score}/100` : ""; }
  const sp = D.spks.filter(s => !D.isMod(s));
  $("spkNow").innerHTML = p && sp.length > 1 ? sp.map(s => { const q = p.spk[s]; const [l2, c2] = !q || !q.active ? ["not speaking", "v-no"] : tagOf(q.T, q.rel);
    return `<span class="an-sp" style="--c:${DEBATE.color(D, s)}"><i></i>${esc(s)} <b class="num">${q && q.active && q.T != null ? Math.round(q.T) : "–"}</b> <span class="chip ${c2}">${l2}</span></span>`; }).join("") : "";
  // On the drawn set (no video): who speaks, lower third and subtitle.
  $("hSp").innerHTML = $("spkNow").innerHTML ? sp.map(s => { const q = p.spk[s]; return `<span style="--c:${DEBATE.color(D, s)}">${esc(s)} <b class="num">${q && q.active && q.T != null ? Math.round(q.T) : "–"}</b></span>`; }).join("") : "";
  document.querySelectorAll(".pl-tile").forEach(el => el.classList.toggle("on", !!cur && el.dataset.s === cur.spk));
  document.querySelectorAll("#moments .an-m").forEach(el => el.classList.toggle("now", +el.dataset.a <= now && now < Math.max(+el.dataset.b, +el.dataset.a + 12)));
  if (SEGS) document.querySelectorAll(".edrow").forEach(el => { const g = SEGS[+el.dataset.i]; el.classList.toggle("now", g.t0 <= now && g.t1 > now); });
  if (live() && Math.floor(now / 2) !== tick.k) { tick.k = Math.floor(now / 2); chartT(); chartAV(); lists(); }
}
function drawSet() {
  $("pset").hidden = hasVideo();
  $("pset").innerHTML = D.spks.map(s => `<div class="pl-tile${D.isMod(s) ? " mod" : ""}" data-s="${esc(s)}" style="--c:${DEBATE.color(D, s)}"><div class="pl-av">${esc(initials(s))}<i></i><i></i><i></i></div><div class="pl-tn">${esc(s)}</div></div>`).join("");
}

// ---------------------------------------------------------------- playback
let playing = false;
function stop() { playing = false; $("pplay").textContent = "Play"; }
function play() {
  if (!D) return;
  if (hasVideo()) { video.paused ? video.play().catch(() => {}) : video.pause(); return; }
  if (playing) { stop(); return; }
  if (now >= D.total - 0.1) now = 0;
  $("pplay").textContent = "Pause"; playing = true;
}
function seek(t) { now = clamp(t, 0, D ? D.total : 0); if (hasVideo()) video.currentTime = now; tick.k = null; tick(); }
video.addEventListener("seeked", () => { now = video.currentTime; tick.k = null; tick(); });
video.addEventListener("loadedmetadata", () => { if (isFinite(video.duration)) { total = video.duration; if (D) { D.total = Math.max(D.end, total); render(); } } });
function setMedia(url) {
  stop(); vurl = url; now = 0; total = 0; tick.k = null; capLine = null; lastLines = -1;
  video.hidden = !url; $("psim").hidden = !!url;
  if (url) video.src = url; else video.removeAttribute("src");
}
// Full screen: the video, its subtitle, a temperature badge and the curve below.
function fullscreen() { const el = $("cinema"); try { document.fullscreenElement ? document.exitFullscreen() : (el.requestFullscreen || el.webkitRequestFullscreen).call(el); } catch (e) { /* refused */ } }
$("fs").onclick = e => { fullscreen(); e.currentTarget.blur(); };
document.addEventListener("fullscreenchange", () => { $("fs").textContent = document.fullscreenElement ? "Exit full screen" : "Full screen"; fit(); });
// The stage fills the window below the toolbar, so the video takes the space it can.
function fit() { const st = $("an"); if (!st.hidden) st.style.setProperty("--top", Math.round(st.getBoundingClientRect().top + window.scrollY) + "px"); if (D) { chartT(); chartAV(); tick(); } }
let fitT = null;
if (window.ResizeObserver && $("tb")) new ResizeObserver(() => { clearTimeout(fitT); fitT = setTimeout(fit, 120); }).observe($("tb"));
window.addEventListener("resize", () => { clearTimeout(fitT); fitT = setTimeout(fit, 120); });
$("f-live").onchange = () => { tick.k = null; if (D) render(); };
$("pplay").onclick = e => { play(); e.currentTarget.blur(); };
document.addEventListener("keydown", e => {
  if (!D || e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable) return;
  if (SEGS && /^[1-9]$/.test(e.key)) { assign(+e.key - 1); return; }
  if (e.key === "f" || e.key === "F") { fullscreen(); return; }
  if (e.key === " " && e.target === document.body) { play(); e.preventDefault(); }
  else if (e.key === "ArrowRight" && !hasVideo()) seek(now + 5); else if (e.key === "ArrowLeft" && !hasVideo()) seek(now - 5);
});

// ---------------------------------------------------------------- sources
// Language of the debate: English or French (Analyze page); the demo detects it.
let LANG = "english", FROMAN = false;
const MODEL = "onnx-community/whisper-base";
const say = t => $("pprogt").textContent = t;
const segCues = () => SEGS.map(g => ({t0: g.t0, t1: g.t1, spk: g.spk, text: g.text, ws: g.ws}));
// Pre-trained models on this computer, through the local helper (tools/serve_local.py), when it offers them.
async function localModels() { try { const r = await fetch("api/ping", {cache: "no-store"}); if (r.ok) { const j = await r.json(); return j.ok && j.models ? j : null; } } catch (e) { /* no helper */ } return null; }
let reT = null;
const reanalyse = () => { clearTimeout(reT); reT = setTimeout(() => { cues = segCues(); analyse(); }, 300); };
function names() { NAMES = $("f-names").value.split(",").map(x => x.trim()).filter(Boolean); if (!NAMES.length) NAMES = ["Speaker 1"]; return NAMES; }
const signal = {cancelled: false};
// Entry screen and analysis view (Analyze page only).
function view(stage) { const e = $("entry"); if (!e) return; e.hidden = stage; $("tb").hidden = !stage; if (stage) { scrollTo(0, 0); fit(); } }
async function transcribe(f, name) {
  if (busy || !f) return;
  busy = true; signal.cancelled = false; names(); view(true);
  SEGS = []; cues = []; PRE = null; mode(); label = name || f.name || "video"; setMedia(URL.createObjectURL(f)); analyse();
  $("tbname").textContent = label;
  $("psrc").textContent = "You can start the video now.";
  $("pprog").hidden = false; $("f-cancel").hidden = false; $("pbar").removeAttribute("value");
  const mmss = x => x < 90 ? `${Math.max(1, Math.round(x))} s` : `${Math.round(x / 60)} min`;
  const dflt = NAMES[Math.min(1, NAMES.length - 1)];
  try {
    await ASR.transcribeFile(f, {model: MODEL, lang: LANG || null, signal, onStatus: say,
      onSegment: g => { SEGS.push(Object.assign(g, {spk: dflt, manual: false})); reanalyse(); editor(); },
      onProgress: p => { $("pbar").value = p.done / p.total; say(`Transcribed up to ${tf(p.upTo)} · ${p.done} of ${p.total} passages · about ${mmss(p.eta)} left`); }});
    if (!SEGS.length) throw new Error("No speech recognised in this file.");
    say(`Done: ${SEGS.length} passages.`); $("psrc").textContent = "";
  } catch (e) { say(/no speech/i.test(e.message) && FROMAN ? "No speech in this excerpt. Assemblée nationale videos often open with 15 to 20 minutes of silent test card: go back and start later (for example at 25:00)." : e.message); $("pbar").value = 0; }
  busy = false; $("f-cancel").hidden = true; reanalyse();
}
$("f-names").onchange = () => { if (!SEGS) return; const old = NAMES; names(); SEGS.forEach(g => { const i = old.indexOf(g.spk); g.spk = NAMES[Math.min(Math.max(i, 0), NAMES.length - 1)]; }); editor(); reanalyse(); };

// Video by link. A direct link to a video file is read by the browser when the other site allows it.
// A page of the Assemblée nationale video site needs the local helper (tools/serve_local.py), which
// downloads one excerpt on request: organisers allowed it for the innovation task only.
const secs = t => { const p = String(t).trim().split(":").map(Number); return p.some(x => !isFinite(x)) ? NaN : p.reduce((a, x) => a * 60 + x, 0); };
const anLink = u => { try { const h = new URL(u); return h.protocol === "https:" && /(^|\.)assemblee-nationale\.fr$/.test(h.hostname); } catch (e) { return false; } };
async function fromLink(url, start, dur) {
  const msg = t => $("l-msg").textContent = t;
  try { new URL(url); } catch (e) { return msg("Paste a full link, starting with https://"); }
  msg("Retrieving the video… This can take a minute or more.");
  try {
    let blob;
    if (anLink(url)) {
      let ping = null; try { const r = await fetch("api/ping", {cache: "no-store"}); if (r.ok) ping = await r.json(); } catch (e) { /* no helper */ }
      if (!ping || !ping.ok) return msg("Videos from the Assemblée nationale site can only be retrieved when the platform runs on your computer (python tools/serve_local.py). Otherwise, download the video and choose the file.");
      if (!ping.ytdlp || !ping.ffmpeg) return msg("The local helper is running, but yt-dlp or ffmpeg is missing on this computer.");
      const r = await fetch(`api/fetch?url=${encodeURIComponent(url)}&start=${start}&dur=${dur}`, {cache: "no-store"});
      if (!r.ok) { let m = "the local helper failed."; try { m = (await r.json()).error || m; } catch (e) { /* not json */ } throw new Error(m); }
      blob = await r.blob();
    } else {
      const r = await fetch(url); if (!r.ok) throw new Error(`the site answered ${r.status}.`);
      blob = await r.blob();
      if (!/^(video|audio)\//.test(blob.type) && blob.type) throw new Error("this link is a web page, not a video file. Use a direct link to an .mp4 or .webm file, or download the video and choose the file.");
    }
    if (!blob.size) throw new Error("empty file.");
    msg(""); FROMAN = anLink(url); await transcribe(blob, url.replace(/^https?:\/\//, "").slice(0, 70)); FROMAN = false;
  } catch (e) { msg("The video could not be read: " + (e.message === "Failed to fetch" ? "the other site does not let a browser read its videos. Download the video and choose the file instead." : e.message)); }
}

// Speaker attribution of transcribed passages.
function editor() {
  $("tbkeys").hidden = false; $("ped-vtt").hidden = false;
  $("pedkeys").innerHTML = NAMES.map((n, i) => `<span class="small"><kbd>${i + 1}</kbd> ${esc(n)}</span>`).join("");
  $("pedrows").innerHTML = SEGS.map((g, i) => `<p class="passage edrow" data-i="${i}"><button type="button" class="tlink" data-t="${g.t0}">${tf(g.t0)}</button>
    <select data-i="${i}" aria-label="Speaker">${NAMES.map(n => `<option${n === g.spk ? " selected" : ""}>${esc(n)}</option>`).join("")}</select>
    <span class="edtxt" contenteditable="true" data-i="${i}">${esc(g.text)}</span></p>`).join("");
  $("pedrows").querySelectorAll(".tlink").forEach(b => b.onclick = () => seek(+b.dataset.t + 0.01));
  $("pedrows").querySelectorAll("select").forEach(el => el.onchange = () => { const g = SEGS[+el.dataset.i]; g.spk = el.value; g.manual = true; reanalyse(); });
  $("pedrows").querySelectorAll(".edtxt").forEach(el => el.onblur = () => { const g = SEGS[+el.dataset.i], v = el.textContent.trim(); if (v && v !== g.text) { g.text = v; reanalyse(); } });
}
function assign(k) {
  const n = NAMES[k]; if (!n || !SEGS || !SEGS.length) return;
  const i = SEGS.findIndex(g => g.t1 > now); if (i < 0) return;
  SEGS[i].spk = n; SEGS[i].manual = true;
  for (let j = i + 1; j < SEGS.length && !SEGS[j].manual; j++) SEGS[j].spk = n;
  SEGS.forEach((g, j) => { const el = $("pedrows").querySelector(`select[data-i="${j}"]`); if (el) el.value = g.spk; });
  reanalyse();
}
const vtt = () => DEBATE.toVtt(SEGS ? segCues() : cues, 0, "Automatic transcript (Whisper), speakers assigned by hand");
if ($("ped-vtt")) $("ped-vtt").onclick = () => { try { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([vtt()], {type: "text/vtt;charset=utf-8"})); a.download = (label || "debate").replace(/\.[^.]+$/, "") + ".vtt"; document.body.appendChild(a); a.click(); a.remove(); } catch (e) { /* blocked */ } };
if ($("ped-copy")) $("ped-copy").onclick = async () => { try { await navigator.clipboard.writeText(vtt()); $("ped-copy").textContent = "Copied ✓"; } catch (e) { /* refused */ } };

// Settings.
const CK = ["hot", "hotFor", "rel", "window"];
function showCfg() { for (const k of CK) $("c-" + k).value = cfg[k]; }
for (const k of CK) $("c-" + k).onchange = e => { const v = +e.target.value; if (isFinite(v)) { cfg[k] = v; DEBATE.saveCfg(cfg); analyse(); } };
$("c-reset").onclick = () => { cfg = Object.assign({}, DEBATE.DEFAULTS); DEBATE.saveCfg(cfg); showCfg(); analyse(); };

// Pre-analysed demo: the team's recorded debate at demo/debat.mp4 with its subtitles at demo/debat.vtt.
// Without them, the sample script is played on a drawn set, at speaking pace.
async function demo() {
  SEGS = null; PRE = null; $("ped").hidden = true; LANG = "";
  try {
    const r = await fetch("demo/debat.vtt", {cache: "no-store"});
    if (r.ok) { const c = DEBATE.parseCues(await r.text());
      if (c.length) { let v = false; try { v = (await fetch("demo/debat.mp4", {method: "HEAD", cache: "no-store"})).ok; } catch (e) { /* none */ }
        cues = c; setMedia(v ? "demo/debat.mp4" : null);
        $("psrc").textContent = v ? "Already transcribed · press play" : "Transcript only (video not yet added)";
        analyse(); return; } }
  } catch (e) { /* fall back */ }
  const sc = DEBATE.parseScript(await fetch("demo/debate_script.txt").then(r => r.text())).filter(l => !l.dir);
  let t = 1; const lines = [];
  for (const l of sc) { if (lines.length) lines[lines.length - 1].t1 = t; lines.push({spk: l.spk, text: l.text, t0: t, t1: null}); t += DEBATE.nWords(l.text) / 2.5 + 0.8; }
  lines[lines.length - 1].t1 = t;
  cues = DEBATE.liveCues(lines, t); setMedia(null);
  $("psrc").textContent = "Drawn set until the team's video is added · press Play";
  analyse();
}

// Suggested debates, analysed beforehand: debates/index.json lists them, debates/<id>.json holds the transcript
// with speakers (segments) and the tone and emotion scores (windows). A click opens the analysis at once.
// Format "debate-heat-v1", written by tools/precompute_debate.py.
async function openDebate(d) {
  const msg = $("s-msg"); msg.textContent = "Opening…";
  let j; try { const r = await fetch(d.analysis, {cache: "no-store"}); if (!r.ok) throw new Error(); j = await r.json(); } catch (e) { msg.textContent = "This debate could not be loaded."; return; }
  const segs = j.segments || j.cues;      // "debate-heat-v1" (segments) or "debate-heat-suggestion-v1" (cues)
  if (!segs || !segs.length) { msg.textContent = "This debate has no transcript."; return; }
  msg.textContent = ""; signal.cancelled = true; SEGS = null; LANG = j.lang === "fr" ? "french" : "english";
  cues = segs.map(g => ({t0: g.t0, t1: g.t1, spk: g.spk, text: g.text, ws: g.ws}));
  const wins = (j.windows || []).filter(w => w.a != null && w.v != null).map(w => ({t0: w.t0, t1: w.t1, spk: w.spk, n: w.n || (w.text ? DEBATE.nWords(w.text) : 0), wv: w.v, wa: w.a, iw: scale(w.a)}));
  const roles = (j.speakers || []).filter(x => x && typeof x === "object");
  PRE = {wins, mods: roles.length ? roles.filter(x => x.role === "moderator").map(x => x.name) : undefined, models: j.models};
  label = d.title || j.title || "debate"; setMedia(d.video); view(true);
  $("tbname").textContent = label; $("psrc").textContent = j.source ? "Source: " + j.source : ""; $("pprog").hidden = true; $("ped").hidden = true; $("tbkeys").hidden = true; $("ped-vtt").hidden = true;
  mode(); analyse(); play();
}
async function suggestions() {
  let list = null;
  for (const dir of ["debates", "suggested"]) {
    try { const r = await fetch(dir + "/index.json", {cache: "no-store"}); if (!r.ok) continue; const j = await r.json();
      if (Array.isArray(j) && j.length) { list = j.map(d => { const id = d.id || d.name; return Object.assign({title: id, video: `${dir}/${id}.mp4`, analysis: `${dir}/${id}.json`}, d); }); break; } } catch (e) { /* next */ }
  }
  if (!list) return;
  const box = document.querySelector(".en-cards");
  box.innerHTML = list.slice(0, 3).map((d, i) => `<button type="button" class="en-card en-deb" data-i="${i}"><b>${esc(d.title)}</b><span>${esc(d.subtitle || "")}</span><em>${d.minutes ? esc(String(d.minutes)) + " min · " : ""}already analyzed · Analyze →</em></button>`).join("");
  box.querySelectorAll(".en-deb").forEach(b => b.onclick = () => openDebate(list[+b.dataset.i]));
}

// Page start.
function startAnalyze() {
  const pick = f => { if (f) transcribe(f); };
  $("f-media").onchange = e => pick(e.target.files[0]);
  const dz = $("drop");
  dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", e => { e.preventDefault(); dz.classList.remove("over"); pick(e.dataTransfer.files[0]); });
  document.querySelectorAll('[name="lang"]').forEach(el => el.onchange = () => { LANG = el.value; if (D) analyse(); });
  const range = () => { const on = anLink($("l-url").value.trim()); $("l-range").hidden = !on; };
  $("l-url").oninput = range;
  $("l-form").onsubmit = e => { e.preventDefault();
    const start = secs($("l-start").value), dur = Math.round(+$("l-dur").value * 60);
    if (anLink($("l-url").value.trim()) && (!isFinite(start) || start < 0 || !(dur >= 60 && dur <= 900))) { $("l-msg").textContent = "Start as 1:02:30, duration between 1 and 15 minutes."; return; }
    fromLink($("l-url").value.trim(), start || 0, dur || 300); };
  document.querySelectorAll("[data-url]").forEach(b => b.onclick = () => { $("l-url").value = b.dataset.url; $("l-start").value = b.dataset.start || "20:00"; $("l-dur").value = b.dataset.dur || 5; range(); $("l-url").focus(); });
  $("f-cancel").onclick = () => { signal.cancelled = true; };
  $("tb-new").onclick = () => { signal.cancelled = true; stop(); setMedia(null); cues = []; SEGS = null; PRE = null; mode(); LANG = (document.querySelector('[name="lang"]:checked') || {value: "english"}).value; D = null; $("ped").hidden = true; render(); $("f-media").value = ""; $("tbkeys").hidden = true; $("ped-vtt").hidden = true; $("pprog").hidden = true; view(false); };
  view(false); suggestions();
}
loadPlatform().then(async () => { LM = await localModels(); mode(); const analyze = !!$("entry"); chrome(analyze ? "index.html" : "demo.html"); showCfg(); if (analyze) startAnalyze(); else demo(); });
