// Повтори мем · оценка сходства гостя с мемом (MediaPipe Face Landmarker, всё локально из vendor/)
import { FilesetResolver, FaceLandmarker } from './vendor/vision_bundle.mjs';

const BASE = new URL('./vendor/', import.meta.url).href;
let fl = null, loading = null;
const memeCache = new Map(); // id мема → результат анализа (или {face:false})

export function init() {
  if (fl) return Promise.resolve(fl);
  if (!loading) loading = (async () => {
    quietWasmLogs();
    const vision = await FilesetResolver.forVisionTasks(BASE + 'wasm');
    fl = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: BASE + 'face_landmarker.task', delegate: 'CPU' },
      runningMode: 'IMAGE', numFaces: 1,
      minFaceDetectionConfidence: 0.4, minFacePresenceConfidence: 0.4,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
    });
    return fl;
  })().catch(e => { loading = null; throw e; });
  return loading;
}

// MediaPipe пишет служебные строки («INFO: Created TensorFlow Lite XNNPACK delegate…») через console.error — это не ошибки, глушим только их
function quietWasmLogs() {
  if (console.__msQuiet) return;
  const orig = console.error.bind(console);
  console.error = (...a) => { if (typeof a[0] === 'string' && /^(INFO:|I\d{4} |W\d{4} )|XNNPACK delegate/.test(a[0])) return; orig(...a); };
  console.__msQuiet = true;
}

// ---------- признаки ----------
// Вес каждого blendshape: чем заметнее на лице и важнее для «рожи», тем больше
const W = {
  jawOpen: 1.6, mouthSmileLeft: 1.3, mouthSmileRight: 1.3, mouthFrownLeft: 1, mouthFrownRight: 1,
  mouthPucker: 1, mouthFunnel: 1, browInnerUp: 1.3, browDownLeft: 1.1, browDownRight: 1.1,
  browOuterUpLeft: 1, browOuterUpRight: 1, eyeWideLeft: 1, eyeWideRight: 1,
  eyeSquintLeft: .8, eyeSquintRight: .8, eyeBlinkLeft: .9, eyeBlinkRight: .9, cheekPuff: 1.2,
  cheekSquintLeft: .6, cheekSquintRight: .6, mouthPressLeft: .7, mouthPressRight: .7,
  mouthRollLower: .5, mouthRollUpper: .5, mouthLeft: .7, mouthRight: .7,
  noseSneerLeft: .7, noseSneerRight: .7, mouthStretchLeft: .6, mouthStretchRight: .6,
  mouthShrugUpper: .4, mouthShrugLower: .5, mouthUpperUpLeft: .5, mouthUpperUpRight: .5,
  mouthLowerDownLeft: .5, mouthLowerDownRight: .5, jawLeft: .4, jawRight: .4, jawForward: .4,
  eyeLookOutLeft: .5, eyeLookOutRight: .5, eyeLookInLeft: .5, eyeLookInRight: .5,
  eyeLookUpLeft: .4, eyeLookUpRight: .4, eyeLookDownLeft: .3, eyeLookDownRight: .3,
};
const KEYS = Object.keys(W);
const swapLR = k => k.includes('Left') ? k.replace('Left', 'Right') : k.includes('Right') ? k.replace('Right', 'Left') : k;

function anglesFromMatrix(m) {
  if (!m || !m.data || m.data.length < 16) return null;
  const d = m.data;
  // перенос (translation) лежит либо в d[12..14] (по столбцам), либо в d[3,7,11] (по строкам)
  const colMajor = Math.abs(d[12]) + Math.abs(d[13]) + Math.abs(d[14]) > Math.abs(d[3]) + Math.abs(d[7]) + Math.abs(d[11]);
  const R = (r, c) => colMajor ? d[c * 4 + r] : d[r * 4 + c];
  const deg = 180 / Math.PI;
  return {
    pitch: Math.atan2(R(2, 1), R(2, 2)) * deg,
    yaw: Math.asin(Math.max(-1, Math.min(1, -R(2, 0)))) * deg,
    roll: Math.atan2(R(1, 0), R(0, 0)) * deg,
  };
}

function toCanvas(src) {
  const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  c.getContext('2d').drawImage(src, 0, 0, w, h); return c;
}
function crop(c, fx, fy, fw, fh) {
  const o = document.createElement('canvas'); o.width = Math.round(c.width * fw); o.height = Math.round(c.height * fh);
  o.getContext('2d').drawImage(c, c.width * fx, c.height * fy, o.width, o.height, 0, 0, o.width, o.height); return o;
}

// Лицо на картинке → {face:true, bs:{имя:0..1}, pose:{yaw,pitch,roll}} или {face:false}
export async function analyze(src) {
  await init();
  let c;
  try { c = toCanvas(src); } catch (e) { return { face: false }; }
  if (!c.width || !c.height) return { face: false };
  // если лицо мелкое и детектор его не видит — пробуем центр и верх кадра крупнее
  const tries = [c, () => crop(c, .2, .1, .6, .6), () => crop(c, .25, 0, .5, .5)];
  for (const t of tries) {
    const img = typeof t === 'function' ? t() : t;
    let r;
    try { r = fl.detect(img); } catch (e) { console.warn('detect', e); continue; }
    if (r && r.faceBlendshapes && r.faceBlendshapes.length) {
      const bs = {};
      for (const k of r.faceBlendshapes[0].categories) bs[k.categoryName] = k.score;
      return { face: true, bs, pose: anglesFromMatrix(r.facialTransformationMatrixes && r.facialTransformationMatrixes[0]) };
    }
  }
  return { face: false };
}

export async function analyzeMeme(id, src) {
  if (id && memeCache.has(id)) return memeCache.get(id);
  const r = await analyze(src);
  if (id) memeCache.set(id, r);
  return r;
}

// ---------- запасные «целевые выражения» для 15 встроенных мемов ----------
// Только то, что на меме выражено; остальное считается 0. pose — примерный поворот головы, если важен.
export const TARGET = {
  'harold':          { mouthSmileLeft: .45, mouthSmileRight: .45, browInnerUp: .35, eyeSquintLeft: .35, eyeSquintRight: .35, cheekSquintLeft: .25, cheekSquintRight: .25 },
  'disaster-girl':   { mouthSmileLeft: .45, mouthSmileRight: .3, eyeSquintLeft: .35, eyeSquintRight: .35, browDownLeft: .2, browDownRight: .2, mouthPressLeft: .3, mouthPressRight: .3 },
  'pikachu':         { jawOpen: .7, mouthFunnel: .35, eyeWideLeft: .7, eyeWideRight: .7, browInnerUp: .65, browOuterUpLeft: .55, browOuterUpRight: .55 },
  'roll-safe':       { mouthSmileLeft: .55, mouthSmileRight: .55, browInnerUp: .3, browOuterUpLeft: .3, browOuterUpRight: .3, eyeSquintLeft: .25, eyeSquintRight: .25 },
  'success-kid':     { mouthPressLeft: .6, mouthPressRight: .6, mouthRollLower: .45, mouthRollUpper: .3, browDownLeft: .4, browDownRight: .4, eyeSquintLeft: .3, eyeSquintRight: .3 },
  'bad-luck-brian':  { mouthSmileLeft: .8, mouthSmileRight: .8, mouthStretchLeft: .3, mouthStretchRight: .3, jawOpen: .2, eyeWideLeft: .2, eyeWideRight: .2 },
  'laughing-leo':    { jawOpen: .45, mouthSmileLeft: .9, mouthSmileRight: .9, eyeSquintLeft: .65, eyeSquintRight: .65, cheekSquintLeft: .6, cheekSquintRight: .6 },
  'fry':             { eyeSquintLeft: .85, eyeSquintRight: .85, eyeBlinkLeft: .45, eyeBlinkRight: .45, browDownLeft: .45, browDownRight: .45, mouthPressLeft: .2, mouthPressRight: .2 },
  'leo-cheers':      { mouthSmileLeft: .65, mouthSmileRight: .65, browInnerUp: .25, eyeSquintLeft: .25, eyeSquintRight: .25, cheekSquintLeft: .3, cheekSquintRight: .3 },
  'grandma':         { mouthSmileLeft: .75, mouthSmileRight: .75, jawOpen: .2, eyeSquintLeft: .3, eyeSquintRight: .3, cheekSquintLeft: .35, cheekSquintRight: .35 },
  'megamind':        { mouthSmileLeft: .6, mouthSmileRight: .6, browDownLeft: .5, browDownRight: .5, eyeSquintLeft: .4, eyeSquintRight: .4, browInnerUp: .2 },
  'look-at-me':      { browDownLeft: .6, browDownRight: .6, eyeWideLeft: .35, eyeWideRight: .35, mouthPressLeft: .3, mouthPressRight: .3, mouthFrownLeft: .3, mouthFrownRight: .3, jawOpen: .15 },
  'oprah':           { jawOpen: .75, mouthSmileLeft: .7, mouthSmileRight: .7, browInnerUp: .5, browOuterUpLeft: .4, browOuterUpRight: .4, eyeWideLeft: .4, eyeWideRight: .4 },
  'absolute-cinema': { eyeBlinkLeft: .75, eyeBlinkRight: .75, browInnerUp: .45, mouthSmileLeft: .15, mouthSmileRight: .15, mouthPressLeft: .2, mouthPressRight: .2 },
  'monkey-puppet':   { eyeLookOutRight: .65, eyeLookInLeft: .65, mouthPressLeft: .4, mouthPressRight: .4, mouthRollLower: .3, pose: { yaw: -25, pitch: 0, roll: 0 } },
};
// Мультяшные мемы: детектор может «найти» лицо, но верить ему нельзя — всегда по таблице
const CARTOON = new Set(['pikachu', 'megamind', 'monkey-puppet']);

// ---------- сравнение ----------
const isLook = k => k.startsWith('eyeLook');
// Похожесть 0..1 по каждому признаку: 1 — совпало, 0 — совсем мимо
const close = (gv, mv) => 1 - Math.abs(gv - mv) / Math.max(gv, mv, .15);
function exprSim(g, m, swap, useLook) {
  const gv = k => g[swap ? swapLR(k) : k] || 0;
  const wk = k => isLook(k) ? (useLook ? 1 : 0) : W[k];
  // 1) «попадание»: насколько гость повторил то, что ярко выражено на меме (вес = сила признака на меме)
  let hit = 0, hitW = 0;
  for (const k of KEYS) { const mv = m[k] || 0, w = wk(k) * mv; if (mv >= .2 && w) { hit += w * close(gv(k), mv); hitW += w; } }
  // 2) общая близость всех признаков (взвешенное расстояние Ружички; нули с обеих сторон сходство не «надувают»)
  let num = 0, den = 0;
  for (const k of KEYS) { const a = gv(k), b = m[k] || 0, w = wk(k); if (!w) continue; num += w * Math.abs(a - b); den += w * Math.max(a, b, .1); }
  const ruz = den ? 1 - num / den : 0;
  // 3) лишняя «рожа», которой на меме нет, немного штрафуется
  let extra = 0;
  for (const k of KEYS) { const w = wk(k); if (!w) continue; extra += w * Math.max(0, gv(k) - (m[k] || 0) - .15); }
  const pen = Math.min(.35, extra / 4);
  // мем почти без выражения → решает общая близость
  const salient = Math.min(1, hitW / 1.2);
  const base = hitW ? salient * (hit / hitW) + (1 - salient) * ruz : ruz;
  return Math.max(0, (.8 * base + .2 * ruz) * (1 - pen));
}
function poseSim(gp, mp, swap) {
  if (!gp || !mp) return null;
  const s = swap ? -1 : 1;
  const dy = gp.yaw * s - mp.yaw, dp = gp.pitch - mp.pitch, dr = gp.roll * s - mp.roll;
  return Math.exp(-(dy * dy + dp * dp + dr * dr) / (2 * 25 * 25));
}
function rawSim(g, mBs, mPose, useLook) {
  let best = 0;
  for (const swap of [false, true]) { // гость мог повторить мем зеркально — берём лучшее
    const e = exprSim(g.bs, mBs, swap, useLook), p = poseSim(g.pose, mPose, swap);
    const v = p == null ? e : .85 * e + .15 * p;
    if (v > best) best = v;
  }
  return best;
}
// «Выразительность» — насколько сильно скорчил рожу (для своих мемов без лица)
function expressiveness(bs) {
  const v = KEYS.filter(k => !k.startsWith('eyeLook')).map(k => (bs[k] || 0) * W[k]).sort((a, b) => b - a);
  return Math.min(.9, (v[0] + v[1] + v[2] + v[3] + v[4]) / 3.4); // потолок ~95%: «повторить» мем без лица идеально нельзя
}

// Шкала: честный расчёт, слегка растянутый — средняя попытка ~50–70, хорошая 80–95, 100 почти никогда
const CURVE = [[0, 4], [.2, 14], [.35, 32], [.5, 55], [.62, 72], [.75, 86], [.88, 95], [1, 99]];
export function stretch(raw) {
  raw = Math.max(0, Math.min(1, raw));
  for (let i = 1; i < CURVE.length; i++) {
    const [x1, y1] = CURVE[i], [x0, y0] = CURVE[i - 1];
    if (raw <= x1) return y0 + (y1 - y0) * (raw - x0) / (x1 - x0);
  }
  return 99;
}

export const PHRASES = {
  noface: ['Лицо спряталось 🙈'],
  p90: ['Это вы на мем похожи или мем на вас?!', 'Мем, подвинься, тут оригинал!', 'Хоть сейчас в интернет!'],
  p75: ['Почти оригинал!', 'Мем узнал себя!', 'Ещё чуть-чуть — и в музей мемов'],
  p50: ['Неплохо, мем одобряет', 'Зачёт, есть сходство!', 'Мем кивает: похоже'],
  p25: ['Мем немного обиделся 😂', 'Старались, но мем не узнал себя', 'Похоже… если прищуриться'],
  p0:  ['Это был другой мем?', 'Мем в шоке 😅', 'Смело! Но мимо'],
};
export function phraseFor(pct, face = true) {
  const L = !face ? PHRASES.noface : pct >= 90 ? PHRASES.p90 : pct >= 75 ? PHRASES.p75 : pct >= 50 ? PHRASES.p50 : pct >= 25 ? PHRASES.p25 : PHRASES.p0;
  return L[Math.floor(Math.random() * L.length)];
}

// Главная функция: guestSrc — кадр гостя, memeSrc — картинка/кадр мема, memeId — ключ кеша, builtinKey — 'harold' и т.п.
export async function rate(guestSrc, memeSrc, memeId, builtinKey) {
  const g = await analyze(guestSrc);
  if (!g.face) { const pct = 3 + Math.floor(Math.random() * 13); return { pct, raw: 0, face: false, mode: 'noface', phrase: phraseFor(pct, false) }; }
  const target = builtinKey && TARGET[builtinKey];
  let raw, mode;
  let m = null;
  if (!(builtinKey && CARTOON.has(builtinKey)) && memeSrc) { try { m = await analyzeMeme(memeId, memeSrc); } catch (e) { m = null; } }
  if (m && m.face) { raw = rawSim(g, m.bs, m.pose, false); mode = 'face'; }
  else if (target) { const { pose, ...bs } = target; raw = rawSim(g, bs, pose || null, true); mode = 'target'; }
  else { raw = expressiveness(g.bs); mode = 'expr'; }
  let pct = Math.round(stretch(raw));
  pct = Math.max(1, Math.min(99, pct));
  return { pct, raw: +raw.toFixed(3), face: true, mode, phrase: phraseFor(pct, true) };
}

const api = { init, analyze, analyzeMeme, rate, stretch, phraseFor, TARGET, clearCache: () => memeCache.clear() };
window.MemeScore = api;
if (window.__msResolve) window.__msResolve(api);
