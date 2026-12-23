import { FaceLandmarker } from './vision_bundle.mjs';

{
  const $ = id => document.getElementById(id);
  const vid = $('vid'), ov = $('ov'), octx = ov.getContext('2d');
  const strip = $('strip'), sctx = strip.getContext('2d');
  const frame = $('frame'), msgEl = $('msg');
  const clamp = x => Math.max(0, Math.min(1, x));
  const say = t => { msgEl.textContent = t; };
  const mb = b => (b / 1048576).toFixed(1).replace('.', ',') + ' Mo';
  const mmss = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');

  const SIG = [
    { k: 'gaze', n: 'Regard fuyant', w: 1.2, face: true,
      d: v => `${Math.round(v * 100)} % du temps à regarder ailleurs`,
      s: v => clamp((v - 0.05) / 0.35) },
    { k: 'blink', n: 'Clignements', w: 1, face: true,
      d: v => `${Math.round(v)} par minute (habituel : 10 à 20)`,
      s: v => clamp((v - 15) / 25) },
    { k: 'head', n: 'Tête agitée', w: 1, face: true,
      d: v => `${Math.round(v)} degrés par seconde en moyenne`,
      s: v => clamp((v - 6) / 30) },
    { k: 'lips', n: 'Lèvres pincées', w: 0.8, face: true,
      d: v => `${Math.round(v * 100)} % du temps`,
      s: v => clamp(v / 0.25) },
    { k: 'smile', n: 'Sourire de façade', w: 0.6, face: true,
      d: v => `${Math.round(v * 100)} % du temps, sourire sans les yeux`,
      s: v => clamp(v / 0.3) },
    { k: 'pauses', n: 'Hésitations', w: 1.2, face: false,
      d: v => `${Math.round(v)} pauses par minute`,
      s: v => clamp((v - 8) / 20) },
    { k: 'rate', n: 'Débit de parole', w: 0.8, face: false,
      d: v => `${v.toFixed(1).replace('.', ',')} syllabes par seconde (habituel : 4 à 5)`,
      s: v => clamp(Math.abs(v - 4.5) / 2.5) }
  ];
  const LABELS = [[20, 'Zen absolu'], [40, 'Plutôt tranquille'], [60, 'Petite pression'], [80, 'Ça chauffe'], [101, 'Cocotte-minute']];
  const labelOf = s => LABELS.find(([m]) => s < m)[1];

  const QUESTIONS = [
    "As-tu déjà fait semblant d'aimer un cadeau ?",
    "As-tu déjà mangé le dernier gâteau en disant que ce n'était pas toi ?",
    "As-tu déjà dit « j'arrive dans 5 minutes » alors que tu étais encore chez toi ?",
    "As-tu déjà fait semblant de ne pas voir un message ?",
    "As-tu déjà dit avoir vu un film que tu n'as jamais vu ?",
    "As-tu déjà regardé la suite d'une série sans attendre les autres ?",
    "As-tu déjà fait semblant de connaître les paroles d'une chanson ?",
    "As-tu déjà réécouté ton propre message vocal avant de l'envoyer ?",
    "As-tu déjà accusé le réseau pour ne pas répondre au téléphone ?",
    "Raconte deux vérités et un bobard sur ton week-end."
  ];

  let lm = null, loading = null, mode = null, lastMode = null, running = false;
  let ac = null, elSrc = null, anEl = null, anCam = null, camSrc = null, stream = null;
  let S = null, result = null, prevNow = 0, lastTs = 0, lastCT = -1, lastFaceT = null, lastLive = 0;
  const buf = new Float32Array(1024);
  const traceF = [], traceV = [];

  // ---------- chargement du suivi du visage ----------
  async function grab(url, cb) {
    const r = await fetch(url);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const rd = r.body && r.body.getReader ? r.body.getReader() : null;
    if (!rd) { const b = new Uint8Array(await r.arrayBuffer()); cb(b.length); return b; }
    const parts = []; let got = 0;
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      parts.push(value); got += value.length; cb(got);
    }
    const out = new Uint8Array(got); let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  function load() {
    if (lm) return Promise.resolve(lm);
    return loading ??= (async () => {
      const base = new URL('./', location.href);
      let w = 0, m = 0;
      const show = () => say(`Préparation du suivi du visage : ${mb(w + m)} reçus sur 18,8 Mo (une seule fois).`);
      show();
      const [wasm, model] = await Promise.all([
        grab(new URL('wasm/vision_wasm_internal.wasm', base), b => { w = b; show(); }),
        grab(new URL('models/face_landmarker.task', base), b => { m = b; show(); })
      ]);
      const fileset = {
        wasmLoaderPath: new URL('wasm/vision_wasm_internal.js', base).href,
        wasmBinaryPath: new URL('wasm/vision_wasm_internal.wasm', base).href
      };
      const make = async delegate => {
        self.Module = { wasmBinary: wasm, locateFile: p => p.endsWith('.wasm') ? fileset.wasmBinaryPath : p };
        return FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetBuffer: model, delegate },
          runningMode: 'VIDEO', numFaces: 1,
          outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true
        });
      };
      try { lm = await make('GPU'); } catch (e) { lm = await make('CPU'); }
      return lm;
    })().catch(e => { loading = null; throw e; });
  }

  // ---------- audio ----------
  function ensureAudio() {
    try {
      if (!ac) ac = new (window.AudioContext || window.webkitAudioContext)();
      if (ac.state !== 'running') ac.resume();
      if (!elSrc) {
        elSrc = ac.createMediaElementSource(vid);
        anEl = ac.createAnalyser(); anEl.fftSize = 1024;
        elSrc.connect(anEl); elSrc.connect(ac.destination);
      }
    } catch (e) { /* sans son : la voix ne sera pas mesurée */ }
  }

  // ---------- mesures ----------
  function fresh() {
    return { t: 0, face: 0, blinks: 0, blinkOn: false, gaze: 0, lips: 0, smile: 0, head: 0, ang: null,
      speech: 0, syl: 0, pauses: 0, silRun: 0, speakRun: 0, hadSpeech: false,
      floor: null, env: 0, envPrev: 0, rising: false, valley: 1, lastPeak: -1, inst: 0, tl: [] };
  }

  function audioTick(dt) {
    const an = mode === 'cam' ? anCam : anEl;
    if (!an) { traceV.push(0); return; }
    an.getFloatTimeDomainData(buf);
    let sum = 0; for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
    const rms = Math.sqrt(sum / buf.length);
    if (S.floor === null) S.floor = rms;
    else if (rms < S.floor) S.floor = rms;
    else S.floor += (rms - S.floor) * 0.0015;
    const thr = Math.max(S.floor * 3, 0.006);
    if (rms > thr) {
      S.speakRun += dt;
      if (S.speakRun > 0.08) {
        if (S.silRun > 0) {
          if (S.hadSpeech && S.silRun >= 0.35 && S.silRun <= 2.5) S.pauses++;
          S.silRun = 0;
        }
        S.hadSpeech = true;
        S.speech += dt;
      }
    } else { S.speakRun = 0; S.silRun += dt; }
    S.env = S.env * 0.5 + rms * 0.5;
    if (S.env > S.envPrev) S.rising = true;
    else if (S.rising) {
      if (S.envPrev > thr * 1.2 && S.envPrev > S.valley * 1.25 && S.t - S.lastPeak > 0.11) { S.syl++; S.lastPeak = S.t; }
      S.rising = false; S.valley = S.env;
    }
    if (!S.rising) S.valley = Math.min(S.valley, S.env);
    S.envPrev = S.env;
    traceV.push(clamp((rms - S.floor) / (thr * 4)));
  }

  function bs(cats) { const o = {}; for (const c of cats) o[c.categoryName] = c.score; return o; }

  function faceTick(now) {
    const ts = Math.max(lastTs + 1, now); lastTs = ts;
    let r;
    try { r = lm.detectForVideo(vid, ts); } catch (e) { return 0; }
    const t = mode === 'file' ? vid.currentTime : now / 1000;
    const fdt = lastFaceT === null ? 0 : Math.max(0, Math.min(0.2, t - lastFaceT));
    lastFaceT = t;
    octx.clearRect(0, 0, ov.width, ov.height);
    if (!r.faceLandmarks || !r.faceLandmarks.length || !r.faceBlendshapes || !r.faceBlendshapes.length) {
      S.ang = null; return 0;
    }
    drawFace(r.faceLandmarks[0]);
    const b = bs(r.faceBlendshapes[0].categories);
    S.face += fdt;
    const blink = Math.max(b.eyeBlinkLeft, b.eyeBlinkRight);
    if (!S.blinkOn && blink > 0.5) { S.blinkOn = true; S.blinks++; }
    else if (S.blinkOn && blink < 0.35) S.blinkOn = false;
    const horiz = Math.max((b.eyeLookOutLeft + b.eyeLookInRight) / 2, (b.eyeLookInLeft + b.eyeLookOutRight) / 2);
    const up = (b.eyeLookUpLeft + b.eyeLookUpRight) / 2, down = (b.eyeLookDownLeft + b.eyeLookDownRight) / 2;
    const away = blink < 0.4 && (horiz > 0.5 || up > 0.45 || down > 0.55) ? 1 : 0;
    const lip = Math.max((b.mouthPressLeft + b.mouthPressRight) / 2, (b.mouthRollLower + b.mouthRollUpper) / 2) > 0.4 ? 1 : 0;
    const smile = (b.mouthSmileLeft + b.mouthSmileRight) / 2 > 0.4 && (b.cheekSquintLeft + b.cheekSquintRight) / 2 < 0.2 ? 1 : 0;
    S.gaze += away * fdt; S.lips += lip * fdt; S.smile += smile * fdt;
    let speed = 0;
    const M = r.facialTransformationMatrixes && r.facialTransformationMatrixes[0] && r.facialTransformationMatrixes[0].data;
    if (M) {
      const D = 180 / Math.PI;
      const a = [Math.asin(Math.max(-1, Math.min(1, -M[2]))) * D, Math.atan2(M[6], M[10]) * D, Math.atan2(M[1], M[0]) * D];
      if (S.ang && fdt > 0) {
        const sm = S.ang.map((v, i) => v * 0.5 + a[i] * 0.5);
        const moved = sm.reduce((s, v, i) => s + Math.abs(v - S.ang[i]), 0);
        S.head += moved; speed = moved / fdt; S.ang = sm;
      } else S.ang = a;
    }
    return clamp(0.4 * away + 0.3 * (blink > 0.5 ? 1 : 0) + 0.3 * clamp(speed / 40) + 0.2 * lip + 0.15 * smile);
  }

  function drawFace(pts) {
    const W = ov.width, H = ov.height, rad = Math.max(1.5, W / 260);
    octx.fillStyle = 'rgba(255,217,59,.85)';
    for (let i = 0; i < pts.length; i += 2) {
      octx.beginPath(); octx.arc(pts[i].x * W, pts[i].y * H, rad, 0, 6.283); octx.fill();
    }
    octx.fillStyle = '#ff5d4a';
    for (const i of [468, 473, 13, 14]) if (pts[i]) {
      octx.beginPath(); octx.arc(pts[i].x * W, pts[i].y * H, rad * 2.2, 0, 6.283); octx.fill();
    }
  }

  function compute(s) {
    const v = {
      gaze: s.face ? s.gaze / s.face : 0,
      blink: s.face ? s.blinks / (s.face / 60) : 0,
      head: s.face ? s.head / s.face : 0,
      lips: s.face ? s.lips / s.face : 0,
      smile: s.face ? s.smile / s.face : 0,
      pauses: s.t ? s.pauses / (s.t / 60) : 0,
      rate: s.speech ? s.syl / s.speech : 0
    };
    const okFace = s.face >= 3, okVoice = s.speech >= 3;
    let num = 0, den = 0;
    const rows = SIG.map(g => {
      const on = g.face ? okFace : okVoice;
      const sc = on ? g.s(v[g.k]) : 0;
      if (on) { num += sc * g.w; den += g.w; }
      return { k: g.k, on, sc, val: v[g.k] };
    });
    let peak = null;
    for (const p of s.tl) if (p.t > 2 && (!peak || p.v > peak.v)) peak = p;
    const score = den ? Math.round(num / den * 100) : null;
    return { score, rows, okFace, okVoice, peak: peak && peak.v > 0.25 ? peak.t : null, dur: s.t };
  }

  // ---------- boucle ----------
  function loop(now) {
    if (!running) return;
    requestAnimationFrame(loop);
    const dt = prevNow ? Math.min(0.1, (now - prevNow) / 1000) : 0; prevNow = now;
    const active = mode === 'cam' || (!vid.paused && !vid.ended);
    if (!active || !dt) return;
    S.t += dt;
    audioTick(dt);
    let inst = null;
    if (vid.readyState >= 2) {
      const ct = vid.currentTime;
      if (mode === 'cam' || ct !== lastCT) { lastCT = ct; inst = faceTick(now); }
    }
    if (inst !== null) {
      const pause = S.hadSpeech && S.silRun >= 0.35 && S.silRun <= 2.5 ? 0.3 : 0;
      S.inst = S.inst * 0.9 + clamp(inst + pause) * 0.1;
    }
    traceF.push(S.inst);
    const t = mode === 'file' ? vid.currentTime : S.t;
    const lastT = S.tl.length ? S.tl[S.tl.length - 1].t : -1;
    if (t - lastT >= 0.1) S.tl.push({ t, v: S.inst });
    const cap = 300;
    if (traceF.length > cap) traceF.splice(0, traceF.length - cap);
    if (traceV.length > cap) traceV.splice(0, traceV.length - cap);
    drawStrip();
    if (now - lastLive > 500) { lastLive = now; showLive(compute(S)); }
  }

  function sizeStrip() {
    const d = window.devicePixelRatio || 1;
    strip.width = Math.round(strip.clientWidth * d); strip.height = Math.round(120 * d);
    drawStrip();
  }
  function drawStrip() {
    const W = strip.width, H = strip.height, d = window.devicePixelRatio || 1;
    sctx.clearRect(0, 0, W, H);
    sctx.strokeStyle = 'rgba(255,93,74,.18)'; sctx.lineWidth = 1;
    for (let x = 0; x < W; x += 20 * d) { sctx.beginPath(); sctx.moveTo(x, 0); sctx.lineTo(x, H); sctx.stroke(); }
    for (let y = 0; y < H; y += 20 * d) { sctx.beginPath(); sctx.moveTo(0, y); sctx.lineTo(W, y); sctx.stroke(); }
    const line = (arr, col, lo, hi) => {
      if (arr.length < 2) return;
      sctx.strokeStyle = col; sctx.lineWidth = 2 * d; sctx.beginPath();
      const step = W / 299, x0 = W - (arr.length - 1) * step;
      arr.forEach((v, i) => { const x = x0 + i * step, y = hi - v * (hi - lo); i ? sctx.lineTo(x, y) : sctx.moveTo(x, y); });
      sctx.stroke();
    };
    line(traceV, '#1d3fd8', H * 0.55, H * 0.95);
    line(traceF, '#ff5d4a', H * 0.06, H * 0.5);
  }

  function setNeedle(score) {
    $('needle').style.transform = `rotate(${score === null ? -90 : -90 + score * 1.8}deg)`;
  }
  function showLive(r) {
    setNeedle(r.score);
    $('live').textContent = r.score === null ? '…' : r.score;
    $('liveLab').textContent = r.score === null ? 'Mesure en cours, il faut un visage et un peu de parole' : labelOf(r.score);
  }

  // ---------- résultat ----------
  function render(r) {
    result = r;
    const res = $('res');
    if (r.score === null) {
      $('rScore').textContent = '?';
      $('rLab').textContent = 'Pas assez de données';
      $('rPeak').textContent = "Il faut un visage bien visible et quelques secondes de parole.";
    } else {
      $('rScore').textContent = r.score;
      $('rLab').textContent = labelOf(r.score);
      $('rPeak').textContent = r.peak !== null ? `Moment le plus tendu : vers ${mmss(r.peak)}.` : 'Aucun pic de tension marqué.';
    }
    $('rows').innerHTML = r.rows.map(row => {
      const g = SIG.find(x => x.k === row.k);
      const pct = Math.round(row.sc * 100);
      const desc = row.on ? g.d(row.val) : (g.face ? 'Non mesuré : visage trop peu visible' : 'Non mesuré : pas assez de parole');
      return `<div class="row${row.on ? '' : ' off'}${pct >= 60 ? ' hot' : ''}"><b>${g.n}</b><div class="bar"><span style="width:${row.on ? pct : 0}%"></span></div><span class="v">${row.on ? pct : '–'}</span><small>${desc}</small></div>`;
    }).join('');
    res.hidden = false;
    setNeedle(r.score);
    $('live').textContent = r.score === null ? '?' : r.score;
    $('liveLab').textContent = r.score === null ? 'Pas assez de données' : labelOf(r.score);
  }

  function finish() {
    if (!running) return;
    running = false;
    if (mode === 'file') vid.pause();
    stopCam();
    $('stop').hidden = true;
    render(compute(S));
    say('Analyse terminée. Le score est en dessous.');
    $('res').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
    lastMode = mode; mode = null;
  }

  function stopCam() {
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    if (camSrc) { try { camSrc.disconnect(); } catch (e) {} camSrc = null; }
  }

  function begin(m) {
    mode = m; S = fresh(); running = true;
    prevNow = 0; lastCT = -1; lastFaceT = null; lastLive = 0;
    traceF.length = 0; traceV.length = 0;
    $('res').hidden = true; $('stop').hidden = false;
    $('ph').hidden = true;
    say(m === 'cam' ? 'Analyse en cours. Pose ta question, puis touche « Arrêter et voir le score ».' : 'Analyse en cours pendant la lecture.');
    requestAnimationFrame(loop);
  }

  function fitFrame() {
    if (!vid.videoWidth) return;
    frame.style.aspectRatio = vid.videoWidth + ' / ' + vid.videoHeight;
    ov.width = vid.videoWidth; ov.height = vid.videoHeight;
  }
  vid.addEventListener('loadedmetadata', fitFrame);
  vid.addEventListener('ended', () => { if (mode === 'file') finish(); });

  // ---------- importer une vidéo ----------
  let fileUrl = null;
  $('file').addEventListener('change', async e => {
    const f = e.target.files && e.target.files[0];
    e.target.value = '';
    if (!f) return;
    if (running) finish();
    stopCam();
    frame.classList.remove('mirror');
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    fileUrl = URL.createObjectURL(f);
    vid.srcObject = null; vid.muted = false; vid.src = fileUrl; vid.load();
    $('ph').hidden = true; $('res').hidden = true;
    octx.clearRect(0, 0, ov.width, ov.height);
    lastMode = 'file';
    try { await load(); } catch (err) { say("Le suivi du visage n'a pas pu se charger. Recharge la page et réessaie."); return; }
    say('Vidéo prête. Touche « Lancer l\'analyse » pour la lire et mesurer.');
    showStart();
  });

  function showStart() {
    let b = $('go');
    if (!b) {
      b = document.createElement('button');
      b.id = 'go'; b.type = 'button'; b.className = 'btn main'; b.textContent = "Lancer l'analyse";
      b.addEventListener('click', () => { b.remove(); playFile(); });
      $('stop').before(b);
    }
    b.focus();
  }

  function playFile() {
    ensureAudio();
    vid.currentTime = 0;
    const p = vid.play();
    begin('file');
    if (p && p.catch) p.catch(() => { running = false; mode = null; $('stop').hidden = true; say('La lecture a été bloquée. Touche à nouveau « Lancer l\'analyse ».'); showStart(); });
  }

  // ---------- caméra ----------
  $('cam').addEventListener('click', async () => {
    if (running) finish();
    ensureAudio();
    const go = $('go'); if (go) go.remove();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { camFail(); return; }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      });
    } catch (err) { camFail(err); return; }
    try { await load(); } catch (err) { stopCam(); say("Le suivi du visage n'a pas pu se charger. Recharge la page et réessaie."); return; }
    vid.removeAttribute('src'); vid.srcObject = stream; vid.muted = true;
    frame.classList.add('mirror');
    try { await vid.play(); } catch (err) {}
    try {
      camSrc = ac.createMediaStreamSource(stream);
      anCam = ac.createAnalyser(); anCam.fftSize = 1024; camSrc.connect(anCam);
    } catch (err) { anCam = null; }
    lastMode = 'cam';
    begin('cam');
  });

  function camFail(err) {
    stopCam();
    const denied = err && err.name === 'NotAllowedError';
    say(denied
      ? "L'accès à la caméra a été refusé. Autorise-le dans les réglages du navigateur, ou importe une vidéo."
      : "La caméra n'est pas disponible ici. Importe plutôt une vidéo : sur iPhone, ce bouton propose aussi de filmer.");
  }

  $('stop').addEventListener('click', finish);

  $('again').addEventListener('click', () => {
    if (lastMode === 'cam') { $('cam').click(); return; }
    if (vid.src) { const go = $('go'); if (go) go.remove(); playFile(); }
  });

  $('copy').addEventListener('click', () => {
    if (!result) return;
    const t = result.score === null
      ? 'Nervomètre : pas assez de données.'
      : `Nervomètre : ${result.score}/100, « ${labelOf(result.score)} ». Juste un jeu : ça mesure la nervosité, pas la vérité.`;
    const p = navigator.clipboard && navigator.clipboard.writeText ? navigator.clipboard.writeText(t) : Promise.reject();
    p.then(() => say('Résultat copié.'), () => say(t));
  });

  let qi = 0;
  $('qNext').addEventListener('click', () => {
    let n = qi; while (n === qi) n = Math.floor(Math.random() * QUESTIONS.length);
    qi = n; $('qText').textContent = QUESTIONS[qi];
  });

  new ResizeObserver(sizeStrip).observe(strip);
  setNeedle(null);
}
