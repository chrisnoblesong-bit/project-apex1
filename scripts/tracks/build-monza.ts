/**
 * Deterministically generates the Autodromo Nazionale Monza (Italy, 5.793 km, 11 turns, clockwise) as a
 * LibreCorsa circuit: `public/tracks/monza/track_data.json` and its licence file.
 *
 * The centreline comes from the MIT-licensed f1-circuits GeoJSON (`scripts/tracks/data/monza-1922.geojson`,
 * © Tomislav Bacinger): 5.793 km, 11 turns, clockwise. The corner order and sides match the official layout:
 * T1-T2 Rettifilo chicane (R/L), T3 Curva Grande (R), T4-T5 Roggia chicane (L/R), T6-T7 Lesmo 1 & 2 (R/R),
 * T8-T10 Ascari chicane (L/R/L), T11 Curva Alboreto / Parabolica (R).
 *
 * Built from code like the Test Pad and Yas Marina (`build-yas-marina.ts`): no 3D mesh URL is emitted (the
 * simulator draws its procedural stand-in plus `src/lib/render/monza-scenery.ts`), and every surface feature
 * is written into the track data:
 *   - road width 13 m, 15 m along the start/finish straight and widened at the Parabolica exit
 *   - kerbs on the inside of every corner and outside on corner exits (red / white / green kerb blocks)
 *   - gravel/sand run-off aprons and barrier distances kept clear of every other stretch of the lap
 *   - two DRS zones: the main straight (after the Parabolica) and the back straight into Ascari
 *   - 3 sectors, 30 timing checkpoints, 20-slot starting grid, 12 trackside TV cameras
 *   - a racing line (minimum-curvature relaxation) and a quasi-steady speed profile for the AI (top ~340 km/h)
 *
 *   npx tsx scripts/tracks/build-monza.ts
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import * as THREE from "three";

const ROOT = path.resolve(__dirname, "../..");
const GEOJSON_PATH = path.join(ROOT, "scripts/tracks/data/monza-1922.geojson");
const OUT_DIR = path.join(ROOT, "public/tracks/monza");

const TARGET_LENGTH_M = 5793;
const NUM_SAMPLES = 1159; // 5793 / 1159 = 4.9983 m between samples
const SAMPLE_SPACING_M = TARGET_LENGTH_M / NUM_SAMPLES;
const DS = SAMPLE_SPACING_M;
const LAT_PROFILE_OFFSETS = [-12, -8, -5, -2.5, 0, 2.5, 5, 8, 12];
const GRID_SLOTS = 20;
const GRID_SPACING_M = 8;
const GRID_POLE_BACK_M = 6;
const GRID_LATERAL_M = 2.8;

const DEG = Math.PI / 180;
const round = (n: number, dp = 3): number => {
  const f = 10 ** dp;
  const v = Math.round(n * f) / f;
  return Object.is(v, -0) ? 0 : v;
};
const wrapS = (s: number, L = TARGET_LENGTH_M): number => ((s % L) + L) % L;
const smoothstep = (a: number, b: number, x: number): number => {
  if (b <= a) return x >= b ? 1 : 0;
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Official 11-turn table with entry / apex / exit distances (m) measured from the start/finish line. */
interface CornerSpec {
  number: number;
  name: string;
  complexName: string;
  direction: "left" | "right";
  entry: number;
  apex: number;
  exit: number;
  angleDeg: number;
  note: string;
}
const CORNERS: CornerSpec[] = [
  { number: 1, name: "Turn 1 - Rettifilo", complexName: "Rettifilo", direction: "right", entry: 590, apex: 625, exit: 646, angleDeg: 78, note: "Right-hand first half of the Rettifilo chicane at the end of the 1.3 km main straight, braking from ~340 km/h." },
  { number: 2, name: "Turn 2 - Rettifilo", complexName: "Rettifilo", direction: "left", entry: 646, apex: 660, exit: 705, angleDeg: 105, note: "Left-hand exit of Rettifilo, opening onto the long Curva Grande." },
  { number: 3, name: "Turn 3 - Curva Grande", complexName: "Curva Grande", direction: "right", entry: 745, apex: 830, exit: 1420, angleDeg: 98, note: "The famous flat-out right-hand sweep through the Monza park at over 300 km/h." },
  { number: 4, name: "Turn 4 - Roggia", complexName: "Roggia", direction: "left", entry: 1810, apex: 1839, exit: 1864, angleDeg: 63, note: "Left-hand entry of the Variante della Roggia chicane after the short straight from Curva Grande." },
  { number: 5, name: "Turn 5 - Roggia", complexName: "Roggia", direction: "right", entry: 1864, apex: 1879, exit: 1910, angleDeg: 62, note: "Right-hand exit of the Roggia chicane, leading into the Lesmo section." },
  { number: 6, name: "Turn 6 - Lesmo 1", complexName: "Lesmo", direction: "right", entry: 2170, apex: 2289, exit: 2326, angleDeg: 102, note: "Fast right-hander around the trees of the park; the first of the two Lesmo curves." },
  { number: 7, name: "Turn 7 - Lesmo 2", complexName: "Lesmo", direction: "right", entry: 2535, apex: 2574, exit: 2615, angleDeg: 66, note: "Tighter second Lesmo right-hander that opens the long back straight to Ascari." },
  { number: 8, name: "Turn 8 - Ascari", complexName: "Ascari", direction: "left", entry: 3615, apex: 3644, exit: 3688, angleDeg: 53, note: "Left-hand entry of the fast Variante Ascari chicane at the end of the back straight." },
  { number: 9, name: "Turn 9 - Ascari", complexName: "Ascari", direction: "right", entry: 3688, apex: 3719, exit: 3812, angleDeg: 56, note: "Right-hand middle of the flowing Ascari chicane." },
  { number: 10, name: "Turn 10 - Ascari", complexName: "Ascari", direction: "left", entry: 3812, apex: 3834, exit: 3880, angleDeg: 44, note: "Left-hand exit of Ascari, opening the run to Curva Alboreto." },
  { number: 11, name: "Turn 11 - Curva Alboreto", complexName: "Curva Alboreto", direction: "right", entry: 4790, apex: 4833, exit: 5200, angleDeg: 171, note: "The long right-hand Parabolica (renamed Curva Alboreto in 2021) onto the main straight." },
];

const SEC2_START_M = 1930;
const SEC3_START_M = 3760;

interface GeomSample {
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  k: number; // signed curvature, + = right turn (game convention: x east, z south)
}

function loadCentreline(): { lon0: number; lat0: number; points: [number, number][] } {
  const geo = JSON.parse(readFileSync(GEOJSON_PATH, "utf8")) as {
    features: { geometry: { coordinates: [number, number][] } }[];
  };
  const coords = geo.features[0].geometry.coordinates;
  const open = coords.slice(0, -1);
  const lon0 = open[0][0];
  const lat0 = open[0][1];
  const mPerDegLat = 111320;
  const mPerDegLon = 111320 * Math.cos(lat0 * DEG);
  const points = open.map(([lon, lat]) => [(lon - lon0) * mPerDegLon, -(lat - lat0) * mPerDegLat] as [number, number]);
  return { lon0, lat0, points };
}

function resample(): GeomSample[] {
  const { points } = loadCentreline();
  const curvePts = points.map(([x, z]) => new THREE.Vector3(x, 0, z));
  const curve = new THREE.CatmullRomCurve3(curvePts, true, "centripetal", 0.5);
  curve.arcLengthDivisions = 24000;
  const spaced = curve.getSpacedPoints(NUM_SAMPLES);
  const pts = spaced.slice(0, NUM_SAMPLES);
  let rawLen = 0;
  for (let i = 0; i < NUM_SAMPLES; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % NUM_SAMPLES];
    rawLen += Math.hypot(b.x - a.x, b.z - a.z);
  }
  const scale = TARGET_LENGTH_M / rawLen;
  const P0 = pts.map((p) => [p.x * scale, p.z * scale] as [number, number]);
  const cum = new Float64Array(NUM_SAMPLES + 1);
  for (let i = 0; i < NUM_SAMPLES; i++) {
    const a = P0[i];
    const b = P0[(i + 1) % NUM_SAMPLES];
    cum[i + 1] = cum[i] + Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  const polyLen = cum[NUM_SAMPLES];
  const P: [number, number][] = [];
  let seg = 0;
  for (let i = 0; i < NUM_SAMPLES; i++) {
    const target = (i / NUM_SAMPLES) * polyLen;
    while (seg < NUM_SAMPLES - 1 && cum[seg + 1] < target) seg++;
    const a = P0[seg];
    const b = P0[(seg + 1) % NUM_SAMPLES];
    const span = cum[seg + 1] - cum[seg] || 1;
    const t = Math.min(1, Math.max(0, (target - cum[seg]) / span));
    P.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
  }

  const tx = new Float64Array(NUM_SAMPLES);
  const tz = new Float64Array(NUM_SAMPLES);
  const heading = new Float64Array(NUM_SAMPLES);
  for (let i = 0; i < NUM_SAMPLES; i++) {
    const a = P[(i - 2 + NUM_SAMPLES) % NUM_SAMPLES];
    const b = P[(i + 2) % NUM_SAMPLES];
    const dx = b[0] - a[0];
    const dz = b[1] - a[1];
    const l = Math.hypot(dx, dz) || 1;
    tx[i] = dx / l;
    tz[i] = dz / l;
    heading[i] = Math.atan2(tz[i], tx[i]);
  }
  const kRaw = new Float64Array(NUM_SAMPLES);
  const angWrap = (a: number) => ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  for (let i = 0; i < NUM_SAMPLES; i++) {
    const dTh = angWrap(heading[(i + 2) % NUM_SAMPLES] - heading[(i - 2 + NUM_SAMPLES) % NUM_SAMPLES]);
    kRaw[i] = dTh / (4 * DS);
  }
  let k = kRaw;
  for (let pass = 0; pass < 3; pass++) {
    const next = new Float64Array(NUM_SAMPLES);
    for (let i = 0; i < NUM_SAMPLES; i++) {
      next[i] = 0.25 * k[(i - 1 + NUM_SAMPLES) % NUM_SAMPLES] + 0.5 * k[i] + 0.25 * k[(i + 1) % NUM_SAMPLES];
    }
    k = next;
  }

  // Align s = 0 with the official start/finish line: the GeoJSON's first point is the S/F line; cross-check by
  // scoring curvature peaks at the official apex distances (rot within +-90 m).
  const baseIdx = 0;
  let bestRot = 0;
  let bestScore = -Infinity;
  for (let rot = -18; rot <= 18; rot++) {
    let score = 0;
    for (const c of CORNERS) {
      const idx = (((baseIdx + rot + Math.round(c.apex / DS)) % NUM_SAMPLES) + NUM_SAMPLES) % NUM_SAMPLES;
      score += Math.abs(k[idx]);
    }
    if (score > bestScore) {
      bestScore = score;
      bestRot = rot;
    }
  }

  const out: GeomSample[] = [];
  for (let i = 0; i < NUM_SAMPLES; i++) {
    const j = (((i + bestRot) % NUM_SAMPLES) + NUM_SAMPLES) % NUM_SAMPLES;
    out.push({ x: P[j][0], y: 0, z: P[j][1], tx: tx[j], tz: tz[j], k: k[j] });
  }
  console.log(`Centreline: raw ${rawLen.toFixed(1)} m scaled to ${TARGET_LENGTH_M} m; start rotation ${bestRot} samples (${(bestRot * DS).toFixed(1)} m)`);
  return out;
}

/** Road width (m) at distance s: 13 m base, 15 m main straight, widened Parabolica. */
function roadWidthAt(s: number): number {
  const w = wrapS(s);
  let width = 13;
  const parab = Math.min(smoothstep(4740, 4860, w), 1 - smoothstep(5140, 5320, w));
  width = Math.max(width, 13 + 1.5 * parab);
  const straight = Math.max(smoothstep(5520, 5600, w), smoothstep(0, 40, w) * (1 - smoothstep(520, 600, w)));
  width = Math.max(width, 13 + 2 * straight);
  return width;
}

function buildTrackJson() {
  const base = resample();
  const N = NUM_SAMPLES;

  const idxAt = (s: number) => Math.round(wrapS(s) / DS) % N;
  const sampleAtS = (s: number): GeomSample & { rightX: number; rightZ: number } => {
    const w = wrapS(s);
    const f = w / DS;
    const i0 = Math.floor(f) % N;
    const i1 = (i0 + 1) % N;
    const t = f - Math.floor(f);
    const a = base[i0];
    const b = base[i1];
    const tx = a.tx + (b.tx - a.tx) * t;
    const tz = a.tz + (b.tz - a.tz) * t;
    const l = Math.hypot(tx, tz) || 1;
    return {
      x: a.x + (b.x - a.x) * t,
      y: 0,
      z: a.z + (b.z - a.z) * t,
      tx: tx / l,
      tz: tz / l,
      k: a.k + (b.k - a.k) * t,
      rightX: -(tz / l),
      rightZ: tx / l,
    };
  };

  const kArr = base.map((s) => s.k);

  const widths: number[] = [];
  for (let i = 0; i < N; i++) widths.push(round(roadWidthAt(i * DS), 2));

  // Kerbs: inside of every corner (entry-10 .. exit+5), outside on corner exits (exit-15 .. exit+20)
  const kL = new Uint8Array(N);
  const kR = new Uint8Array(N);
  const setFlag = (arr: Uint8Array, s0: number, s1: number) => {
    const i0 = Math.floor(s0 / DS);
    const i1 = Math.ceil(s1 / DS);
    for (let i = i0; i <= i1; i++) arr[((i % N) + N) % N] = 1;
  };
  for (const c of CORNERS) {
    const inside = c.direction === "left" ? kL : kR;
    const outside = c.direction === "left" ? kR : kL;
    setFlag(inside, c.entry - 10, c.exit + 5);
    setFlag(outside, c.exit - 15, c.exit + 20);
  }

  // ---- Walls / runoff --------------------------------------------------------------------
  const baseWallL = new Float64Array(N);
  const baseWallR = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const hw = widths[i] / 2;
    const kk = kArr[i];
    const s = i * DS;
    if (kk < -0.004) {
      baseWallL[i] = Math.min(hw + 9, Math.max(hw + 2.5, 0.8 / Math.abs(kk)));
      baseWallR[i] = hw + 18;
    } else if (kk > 0.004) {
      baseWallR[i] = Math.min(hw + 9, Math.max(hw + 2.5, 0.8 / Math.abs(kk)));
      baseWallL[i] = hw + 18;
    } else {
      baseWallL[i] = hw + 10;
      baseWallR[i] = hw + 10;
    }
    // Extra braking run-off on the outside of Rettifilo (T1) and the Parabolica (T11)
    if (s >= 500 && s <= 700) baseWallR[i] = Math.max(baseWallR[i], hw + 22);
    if (s >= 4700 && s <= 5250) baseWallL[i] = Math.max(baseWallL[i], hw + 22);
  }
  const clearance = new Float64Array(N);
  clearance.fill(Infinity);
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      const sep = Math.min((j - i) * DS, TARGET_LENGTH_M - (j - i) * DS);
      if (sep < 110) continue;
      const d = Math.hypot(base[i].x - base[j].x, base[i].z - base[j].z);
      const allowed = d - widths[j] / 2 - 4.0;
      if (allowed < clearance[i]) clearance[i] = allowed;
      if (allowed < clearance[j]) clearance[j] = allowed;
    }
  }
  let wallL: Float64Array = new Float64Array(N);
  let wallR: Float64Array = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const minWall = widths[i] / 2 + 1.5;
    wallL[i] = Math.max(minWall, Math.min(baseWallL[i], clearance[i]));
    wallR[i] = Math.max(minWall, Math.min(baseWallR[i], clearance[i]));
  }
  const smoothWalls = (arr: Float64Array): Float64Array => {
    const out = new Float64Array(arr);
    const tmp = new Float64Array(N);
    for (let pass = 0; pass < 6; pass++) {
      for (let i = 0; i < N; i++) {
        tmp[i] = 0.25 * out[(i - 1 + N) % N] + 0.5 * out[i] + 0.25 * out[(i + 1) % N];
      }
      out.set(tmp);
    }
    for (let i = 0; i < N; i++) out[i] = Math.max(widths[i] / 2 + 1.5, Math.min(out[i], clearance[i]));
    return out;
  };
  wallL = smoothWalls(wallL);
  wallR = smoothWalls(wallR);

  // ---- Racing line (minimum-curvature relaxation) ---------------------------------------
  const maxOff = widths.map((w) => w / 2 - 2.3);
  const ro = new Float64Array(N);
  {
    const reg = 2e-6;
    const step = 0.08 * DS * DS * DS * DS;
    const grad = new Float64Array(N);
    const kLine = new Float64Array(N);
    for (let iter = 0; iter < 2200; iter++) {
      for (let i = 0; i < N; i++) {
        const im = (i - 1 + N) % N;
        const ip = (i + 1) % N;
        kLine[i] = base[i].k - (ro[ip] - 2 * ro[i] + ro[im]) / (DS * DS);
      }
      const invDs2 = 1 / (DS * DS);
      for (let i = 0; i < N; i++) {
        const im = (i - 1 + N) % N;
        const ip = (i + 1) % N;
        grad[i] = 2 * (-kLine[im] + 2 * kLine[i] - kLine[ip]) * invDs2 + 2 * reg * ro[i];
      }
      for (let i = 0; i < N; i++) {
        let v = ro[i] - step * grad[i];
        if (v > maxOff[i]) v = maxOff[i];
        else if (v < -maxOff[i]) v = -maxOff[i];
        ro[i] = v;
      }
    }
    const tmp = new Float64Array(N);
    for (let pass = 0; pass < 4; pass++) {
      for (let i = 0; i < N; i++) {
        tmp[i] = 0.25 * ro[(i - 1 + N) % N] + 0.5 * ro[i] + 0.25 * ro[(i + 1) % N];
      }
      ro.set(tmp);
    }
  }

  // ---- Speed profile (quasi-steady, aero-assisted) --------------------------------------
  const vKmh: number[] = [];
  const gas: number[] = [];
  const brk: number[] = [];
  {
    const linePts = base.map((s, i) => {
      const rx = -s.tz;
      const rz = s.tx;
      return [s.x + rx * ro[i], s.z + rz * ro[i]] as const;
    });
    const vMaxMs = 95; // ~342 km/h
    const v = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const p0 = linePts[(i - 3 + N) % N];
      const p1 = linePts[i];
      const p2 = linePts[(i + 3) % N];
      const ax = p1[0] - p0[0];
      const az = p1[1] - p0[1];
      const bx = p2[0] - p1[0];
      const bz = p2[1] - p1[1];
      const al = Math.hypot(ax, az) || 1;
      const bl = Math.hypot(bx, bz) || 1;
      const cross = (ax * bz - az * bx) / (al * bl);
      const dot = Math.max(-1, Math.min(1, (ax * bx + az * bz) / (al * bl)));
      const dTheta = Math.abs(Math.atan2(cross, dot));
      const chord = Math.hypot(p2[0] - p0[0], p2[1] - p0[1]) || 1;
      const k = dTheta / (0.5 * chord);
      if (k < 1e-4) {
        v[i] = vMaxMs;
      } else {
        let vi = Math.sqrt(18 / k);
        for (let it = 0; it < 5; it++) {
          const aLat = 18.5 + 0.0042 * vi * vi;
          vi = Math.min(vMaxMs, Math.sqrt(aLat / k));
        }
        v[i] = vi;
      }
    }
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < N; i++) {
        const next = (i + 1) % N;
        const vi = v[i];
        const aLong = Math.max(1.5, 13.5 * (1 - (vi / vMaxMs) ** 1.6));
        const vNext = Math.sqrt(vi * vi + 2 * aLong * DS);
        if (vNext < v[next]) v[next] = vNext;
      }
    }
    for (let pass = 0; pass < 3; pass++) {
      for (let i = N - 1; i >= 0; i--) {
        const prev = (i - 1 + N) % N;
        const vi = v[i];
        const aBrk = 22 + 0.0045 * vi * vi;
        const vPrev = Math.sqrt(vi * vi + 2 * aBrk * DS);
        if (vPrev < v[prev]) v[prev] = vPrev;
      }
    }
    for (let i = 0; i < N; i++) {
      const v0 = v[i];
      const v1 = v[(i + 1) % N];
      const dv = v1 - v0;
      vKmh.push(round(v0 * 3.6, 1));
      if (dv < -0.35) {
        gas.push(0);
        brk.push(1);
      } else if (dv < 0.05 && v0 < vMaxMs - 2) {
        gas.push(0.5);
        brk.push(0);
      } else {
        gas.push(1);
        brk.push(0);
      }
    }
  }

  const estimateGear = (speedKmh: number): number => {
    if (speedKmh < 85) return 2;
    if (speedKmh < 125) return 3;
    if (speedKmh < 165) return 4;
    if (speedKmh < 210) return 5;
    if (speedKmh < 255) return 6;
    if (speedKmh < 295) return 7;
    return 8;
  };

  const sectorOfS = (s: number): 1 | 2 | 3 => (wrapS(s) < SEC2_START_M ? 1 : wrapS(s) < SEC3_START_M ? 2 : 3);

  const turnAtS = (s: number): number => {
    const w = wrapS(s);
    for (const c of CORNERS) {
      if (w >= c.entry - 5 && w <= c.exit + 5) return c.number;
    }
    return 0;
  };

  const gateAt = (s: number) => {
    const w = wrapS(s);
    const pt = sampleAtS(w);
    const hw = roadWidthAt(w) / 2;
    return {
      s: round(w, 1),
      left: [round(pt.x - pt.rightX * hw), 0, round(pt.z - pt.rightZ * hw)],
      right: [round(pt.x + pt.rightX * hw), 0, round(pt.z + pt.rightZ * hw)],
      normal: [round(pt.tx, 5), 0, round(pt.tz, 5)],
    };
  };

  const sectors = [
    { id: 1, startS: 0, endS: SEC2_START_M, gate: gateAt(0) },
    { id: 2, startS: SEC2_START_M, endS: SEC3_START_M, gate: gateAt(SEC2_START_M) },
    { id: 3, startS: SEC3_START_M, endS: TARGET_LENGTH_M, gate: gateAt(SEC3_START_M) },
  ];
  const NUM_CHECKPOINTS = 30;
  const checkpoints = [];
  for (let id = 0; id < NUM_CHECKPOINTS; id++) {
    const s = round((id * TARGET_LENGTH_M) / NUM_CHECKPOINTS / DS) * DS;
    const g = gateAt(s);
    checkpoints.push({ id, s: g.s, left: g.left, right: g.right, normal: g.normal });
  }

  const spawnGrid = [];
  for (let i = 0; i < GRID_SLOTS; i++) {
    const slot = i + 1;
    const s = TARGET_LENGTH_M - GRID_POLE_BACK_M - i * GRID_SPACING_M;
    const lateral = slot % 2 === 1 ? GRID_LATERAL_M : -GRID_LATERAL_M;
    const pt = sampleAtS(s);
    const x = pt.x + pt.rightX * lateral;
    const z = pt.z + pt.rightZ * lateral;
    const yawRad = Math.atan2(pt.tx, pt.tz);
    spawnGrid.push({
      slot,
      s: round(s, 2),
      lateral: round(lateral, 2),
      position: [round(x), 0, round(z)],
      yawRad: round(yawRad, 5),
      forward: [round(pt.tx, 5), 0, round(pt.tz, 5)],
    });
  }

  const turnMetadata = CORNERS.map((c) => {
    let minV = Infinity;
    for (let s = c.entry; s <= c.exit; s += DS) {
      const idx = idxAt(s);
      if (vKmh[idx] < minV) minV = vKmh[idx];
    }
    const apexIdx = idxAt(c.apex);
    const kApex = Math.abs(kArr[apexIdx]);
    const radius = Math.max(10, Math.min(500, Math.round(1 / Math.max(kApex, 1 / 500))));
    const apexKmh = Math.round(minV);
    const gear = estimateGear(apexKmh);
    const dir = c.direction;
    return {
      number: c.number,
      name: c.name,
      complexName: c.complexName,
      sector: sectorOfS(c.apex),
      elevationM: 0,
      bankingDeg: 0,
      apexSpeedKmh: apexKmh,
      gear,
      direction: dir,
      radiusM: radius,
      angleDeg: c.angleDeg,
      description: `${dir === "right" ? "Right" : "Left"}-hander, ${c.angleDeg} deg at R=${radius} m, apex ${apexKmh} km/h in gear ${gear}. ${c.note}`,
      sApprox: c.apex,
    };
  });

  // ---- DRS zones: the main straight (after Curva Alboreto) and the back straight into Ascari ----
  const drsZones = [
    {
      id: "DRS_1",
      detection: round(4700 / TARGET_LENGTH_M, 4), // before the Parabolica
      start: round(5200 / TARGET_LENGTH_M, 4), // after Curva Alboreto
      end: round(520 / TARGET_LENGTH_M, 4), // before Rettifilo braking (wraps the line)
    },
    {
      id: "DRS_2",
      detection: round(2615 / TARGET_LENGTH_M, 4), // after Lesmo 2
      start: round(2760 / TARGET_LENGTH_M, 4),
      end: round(3550 / TARGET_LENGTH_M, 4), // before Ascari braking
    },
  ];

  // ---- Trackside TV cameras ----------------------------------------------------------------
  const numCams = 12;
  const cameras = [];
  for (let c = 0; c < numCams; c++) {
    const inPoint = round(c / numCams, 4);
    const outPoint = round((c + 1) / numCams, 4);
    const midS = wrapS(((c + 0.5) / numCams) * TARGET_LENGTH_M);
    const pt = sampleAtS(midS);
    const lookPt = sampleAtS(midS - 40);
    const idx = idxAt(midS);
    const side = pt.k > 0.002 ? -1 : pt.k < -0.002 ? 1 : c % 2 === 0 ? -1 : 1;
    const dist = (side < 0 ? wallL[idx] : wallR[idx]) + 4;
    const camX = pt.x + pt.rightX * side * dist;
    const camY = 9;
    const camZ = pt.z + pt.rightZ * side * dist;
    const dx = lookPt.x - camX;
    const dy = 1 - camY;
    const dz = lookPt.z - camZ;
    const dl = Math.hypot(dx, dy, dz) || 1;
    cameras.push({
      name: `CAM_${c + 1}`,
      position: [round(camX), camY, round(camZ)],
      forward: [round(dx / dl, 5), round(dy / dl, 5), round(dz / dl, 5)],
      up: [0, 1, 0],
      minFov: 16,
      maxFov: 46,
      inPoint,
      outPoint,
    });
  }

  const leftBnd: number[][] = [];
  const rightBnd: number[][] = [];
  const wallLeftBnd: number[][] = [];
  const wallRightBnd: number[][] = [];
  const rawSamples = [];

  for (let i = 0; i < N; i++) {
    const pt = base[i];
    const s = round(i * DS, 4);
    const rx = -pt.tz;
    const rz = pt.tx;
    const hw = widths[i] / 2;
    const wl = wallL[i];
    const wr = wallR[i];
    const runoffL = round(wl - hw, 2);
    const runoffR = round(wr - hw, 2);
    const yProf = LAT_PROFILE_OFFSETS.map(() => 0);

    leftBnd.push([round(pt.x - rx * hw), 0, round(pt.z - rz * hw)]);
    rightBnd.push([round(pt.x + rx * hw), 0, round(pt.z + rz * hw)]);
    wallLeftBnd.push([round(pt.x - rx * wl), 0, round(pt.z - rz * wl)]);
    wallRightBnd.push([round(pt.x + rx * wr), 0, round(pt.z + rz * wr)]);

    const turn = turnAtS(s);
    rawSamples.push({
      s,
      p: [round(pt.x, 2), 0, round(pt.z, 2)],
      r: [round(pt.x + rx * ro[i], 2), 0, round(pt.z + rz * ro[i], 2)],
      t: [round(pt.tx, 5), 0, round(pt.tz, 5)],
      yProf,
      ro: round(ro[i], 3),
      w: widths[i],
      b: 0,
      g: 1,
      v: vKmh[i],
      gas: gas[i],
      brk: brk[i],
      sec: sectorOfS(s),
      turn,
      zone: s < 560 || s > 5200 ? "main_straight" : "runoff",
      kL: kL[i],
      kR: kR[i],
      rL: runoffL,
      rR: runoffR,
      gL: 0,
      gR: 0,
      wL: round(wl, 2),
      wR: round(wr, 2),
      roGt3: round(ro[i], 3),
    });
  }

  const data = {
    metadata: {
      name: "Autodromo Nazionale Monza",
      shortName: "Monza",
      description:
        "Italy's Temple of Speed: 5.793 km, 11 turns, clockwise through the Parco di Monza. The Rettifilo chicane, " +
        "Curva Grande, Roggia, Lesmo 1 & 2, Ascari and the long Curva Alboreto (Parabolica), with the historic banked " +
        "oval visible behind the park. Centreline from the MIT-licensed f1-circuits GeoJSON, built from code by " +
        "scripts/tracks/build-monza.ts (procedural stand-in surfaces).",
      country: "Italy",
      city: "Monza",
      lengthMeters: TARGET_LENGTH_M,
      widthMeters: "13-15m",
      pitboxes: 0,
      direction: "clockwise",
      geotags: ["Monza", "Lombardy", "Italy"],
      author: "project-apex1 (scripts/tracks/build-monza.ts)",
      originOffset: [0, 0, 0],
      latProfileOffsets: LAT_PROFILE_OFFSETS,
      sampleSpacingM: round(SAMPLE_SPACING_M, 6),
      elevationRangeM: [0, 0],
      baseAltitudeM: 162,
      /** Monza's classic gravel/sand run-off colour (read by the procedural stand-in renderer) */
      runoffTint: "#c2a97e",
      /** Italian green used as the third kerb block (red / white / green) on the procedural stand-in */
      kerbThirdColor: "#16a34a",
      surfaces: {
        roadGrip: 1,
        tarmacGrip: 0.78,
        kerbGrip: 0.96,
      },
      surfaceTable: {
        kerb: {
          bumpHeightM: 0.016,
          bumpLengthM: 0.8,
          bumpRise: 0.8125,
        },
      },
      otherLayoutRoads: [],
    },
    drsZones,
    cameras,
    turns: turnMetadata,
    sectors,
    checkpoints,
    spawnGrid,
    pitLane: { none: true },
    boundaries: {
      spacingM: round(SAMPLE_SPACING_M, 6),
      left: leftBnd,
      right: rightBnd,
      wallLeft: wallLeftBnd,
      wallRight: wallRightBnd,
    },
    samples: rawSamples,
  };

  return { data, minClearance: Math.min(...Array.from(clearance).filter((v) => Number.isFinite(v))) };
}

const LICENSE_TEXT = `# Autodromo Nazionale Monza track data licence and credits

The Monza track data in this folder (\`track_data.json\`) was generated from code for project-apex1 (a
fork of LibreCorsa) by \`scripts/tracks/build-monza.ts\`. That generator and the generated track data are
released under the **MIT License**, with attribution:

- **Centreline geometry:** "f1-circuits" by Tomislav Bacinger (bacinger/f1-circuits, MIT License,
  https://github.com/bacinger/f1-circuits), file \`circuits/it-1922.geojson\` (Autodromo Nazionale Monza,
  5.793 km, 11 turns, clockwise). Cross-checked with OpenStreetMap raceway ways
  (© OpenStreetMap contributors, ODbL, https://www.openstreetmap.org/copyright).
- **Corner data:** corner order, sides, entry/apex/exit distances and turn angles measured from the
  centreline and matched to the official 11-turn layout (Rettifilo, Curva Grande, Roggia, Lesmo 1 & 2,
  Ascari, Curva Alboreto / Parabolica).
- **Everything else** (widths, kerbs, run-off, barriers, DRS zones, sectors, checkpoints, grid, cameras,
  racing line, speed profile): generated by project-apex1.

Autodromo Nazionale Monza and "Italian Grand Prix" are names of the venue and the event; this is an
unofficial, not-for-profit fan-made circuit for LibreCorsa with no affiliation with the circuit,
Formula 1 or the FIA. This track data includes no 3D model from those parties: the simulator draws its
own procedural stand-in from this data.
`;

function main(): void {
  const { data, minClearance } = buildTrackJson();
  mkdirSync(OUT_DIR, { recursive: true });
  const trackFile = path.join(OUT_DIR, "track_data.json");
  const licenseFile = path.join(OUT_DIR, "LICENSE.md");
  writeFileSync(trackFile, `${JSON.stringify(data)}\n`);
  writeFileSync(licenseFile, LICENSE_TEXT);

  console.log(`Wrote ${path.relative(ROOT, trackFile)} (${data.samples.length} samples, ${data.metadata.lengthMeters} m, ${(JSON.stringify(data).length / 1024).toFixed(0)} KB)`);
  console.log(`Wrote ${path.relative(ROOT, licenseFile)}`);
  console.log(`Min clearance between non-adjacent stretches: ${minClearance.toFixed(1)} m`);
  console.log(`Turns (${data.turns.length}):`);
  for (const t of data.turns) {
    console.log(
      `  T${String(t.number).padStart(2)} ${t.complexName.padEnd(14)} ${t.direction.padEnd(5)} ${String(t.angleDeg).padStart(3)} deg  R=${String(t.radiusM).padStart(3)} m  apex ${String(t.apexSpeedKmh).padStart(3)} km/h (G${t.gear})  s=${t.sApprox}`
    );
  }
  console.log(`DRS zones:`, data.drsZones.map((z) => `${z.id} det ${(z.detection * TARGET_LENGTH_M).toFixed(0)} m, ${(z.start * TARGET_LENGTH_M).toFixed(0)}-${(z.end * TARGET_LENGTH_M).toFixed(0)} m`).join("; "));
  console.log(`Width range: ${Math.min(...data.samples.map((s) => s.w))} - ${Math.max(...data.samples.map((s) => s.w))} m; top speed ${Math.max(...data.samples.map((s) => s.v)).toFixed(0)} km/h`);
}

main();
