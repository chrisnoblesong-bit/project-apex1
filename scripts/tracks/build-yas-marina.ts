/**
 * Deterministically generates the Yas Marina Circuit (Abu Dhabi, 2021+ Grand Prix layout) as a
 * LibreCorsa circuit: `public/tracks/yas_marina/track_data.json` and its licence file.
 *
 * 5.281 km, 16 turns, anticlockwise. The centreline comes from the MIT-licensed f1-circuits
 * GeoJSON (`scripts/tracks/data/yas-marina-2021.geojson`, © Tomislav Bacinger), cross-checked
 * against OpenStreetMap raceway ways and the FIA 2021 circuit map: the corner order, sides and
 * lap distances match the official 16-turn table (T1 left, T2 left, T3 right, T4 left, T5 North
 * Hairpin, T6-T8 chicane, T9 banked Marsa Corner, T10-T16 hotel section).
 *
 * The lap is built from code, like the Test Pad (`build-test-pad.ts`): no 3D mesh URL is emitted
 * (the simulator draws its procedural stand-in), and every surface feature is written into the
 * track data:
 *   - road width 14 m, widening to 20 m at Turn 5 (the 2021-widened North Hairpin) and 17 m at
 *     Turn 9 (Marsa Corner)
 *   - Turn 9 banked at 5.2 degrees (left-hand, negative in the simulator's right-positive banking)
 *   - kerbs on the inside of every corner and on corner exits
 *   - run-off aprons and barrier distances (single-seater street-circuit style, kept clear of
 *     every other stretch of the lap)
 *   - two DRS zones: Turn 5 -> Turn 6 back straight (detection 40 m before T5, activation 210 m
 *     after T5) and Turn 7 -> Turn 9 (detection 50 m after T7, activation 165 m after T7)
 *   - sectors at 0 m, 1,210 m and 3,540 m; 30 timing checkpoints; 20-slot starting grid on the
 *     main straight; 12 trackside TV cameras
 *   - a racing line (minimum-curvature relaxation) and a quasi-steady speed profile for the AI
 *
 *   npx tsx scripts/tracks/build-yas-marina.ts
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import * as THREE from "three";

const ROOT = path.resolve(__dirname, "../..");
const GEOJSON_PATH = path.join(ROOT, "scripts/tracks/data/yas-marina-2021.geojson");
const OUT_DIR = path.join(ROOT, "public/tracks/yas_marina");

const TARGET_LENGTH_M = 5281;
const NUM_SAMPLES = 1056; // 5281 / 1056 = 5.000947 m between samples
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

/** The official 2021+ 16-turn table: entry / apex / exit distances (m) and turn angle (degrees). */
interface CornerSpec {
  number: number;
  name: string;
  complexName: string;
  direction: "left" | "right";
  entry: number;
  apex: number;
  exit: number;
  angleDeg: number;
  bankingDeg?: number;
  note: string;
}
const CORNERS: CornerSpec[] = [
  { number: 1, name: "Turn 1", complexName: "Turn 1", direction: "left", entry: 351, apex: 406, exit: 466, angleDeg: 96, note: "Left-hander at the end of the main straight, braking from top speed." },
  { number: 2, name: "Turn 2", complexName: "Turn 2", direction: "left", entry: 606, apex: 651, exit: 701, angleDeg: 59, note: "Quick left that leads onto the short run toward Turn 3." },
  { number: 3, name: "Turn 3", complexName: "Turn 3", direction: "right", entry: 813, apex: 886, exit: 921, angleDeg: 90, note: "Long right-hand sweep around the marina-side grandstands." },
  { number: 4, name: "Turn 4", complexName: "Turn 4", direction: "left", entry: 1011, apex: 1121, exit: 1141, angleDeg: 14, note: "Flat-out left kink onto the long run to the North Hairpin." },
  { number: 5, name: "Turn 5 - North Hairpin", complexName: "North Hairpin", direction: "left", entry: 1376, apex: 1456, exit: 1541, angleDeg: 154, note: "The 2021-widened 20 m hairpin, approached at around 300 km/h; opens the 1.075 km back straight." },
  { number: 6, name: "Turn 6", complexName: "Chicane", direction: "left", entry: 2616, apex: 2656, exit: 2696, angleDeg: 116, note: "First, tight left of the chicane at the end of the 1.075 km back straight." },
  { number: 7, name: "Turn 7", complexName: "Chicane", direction: "right", entry: 2701, apex: 2736, exit: 2776, angleDeg: 82, note: "Right at the heart of the chicane; DRS detection 2 sits 50 m after it." },
  { number: 8, name: "Turn 8", complexName: "Chicane", direction: "left", entry: 2856, apex: 2896, exit: 2966, angleDeg: 19, note: "Fast left that opens the run to Marsa Corner." },
  { number: 9, name: "Turn 9 - Marsa Corner", complexName: "Marsa Corner", direction: "left", entry: 3621, apex: 3696, exit: 3921, angleDeg: 201, bankingDeg: 5.2, note: "The 2021 signature corner: a 300 m banked left-hander (5.2°) taken at around 240 km/h, replacing the old Turns 11-14." },
  { number: 10, name: "Turn 10", complexName: "Hotel Section", direction: "right", entry: 4081, apex: 4111, exit: 4151, angleDeg: 27, note: "Fast right as the lap turns toward the marina." },
  { number: 11, name: "Turn 11", complexName: "Hotel Section", direction: "right", entry: 4206, apex: 4246, exit: 4296, angleDeg: 46, note: "Right-hander leading into the hotel sequence." },
  { number: 12, name: "Turn 12", complexName: "Hotel Section", direction: "right", entry: 4356, apex: 4381, exit: 4403, angleDeg: 94, note: "Right-hand corner of the opened-up hotel section." },
  { number: 13, name: "Turn 13", complexName: "Hotel Section", direction: "left", entry: 4466, apex: 4491, exit: 4521, angleDeg: 81, note: "Left through the hotel section, under the W Abu Dhabi hotel." },
  { number: 14, name: "Turn 14", complexName: "Hotel Section", direction: "left", entry: 4583, apex: 4616, exit: 4653, angleDeg: 99, note: "Left-hander beside the marina water." },
  { number: 15, name: "Turn 15", complexName: "Hotel Section", direction: "right", entry: 4836, apex: 4896, exit: 4966, angleDeg: 70, note: "Right-hander that opens onto the run to the final corner." },
  { number: 16, name: "Turn 16", complexName: "Hotel Section", direction: "right", entry: 5041, apex: 5116, exit: 5181, angleDeg: 114, note: "Final right-hander back onto the start/finish straight; the pit lane exits through a tunnel under the track here." },
];

/** Sector timing lines (m from the start line): Overcut's measurement of the FIA lines (205 m before T5 / 100 m before T9) */
const SEC2_START_M = 1210;
const SEC3_START_M = 3540;

interface GeomSample {
  x: number;
  z: number;
  tx: number;
  tz: number;
  k: number; // signed curvature, + = right turn (game convention: x east, z south)
}

/** Load the GeoJSON centreline, project it to the simulator's XZ plane (x east, z south, metres). */
function loadCentreline(): { lon0: number; lat0: number; points: [number, number][] } {
  const geo = JSON.parse(readFileSync(GEOJSON_PATH, "utf8")) as {
    features: { geometry: { coordinates: [number, number][] } }[];
  };
  const coords = geo.features[0].geometry.coordinates;
  // Drop the closing duplicate point; CatmullRomCurve3 closed=true closes the loop itself
  const open = coords.slice(0, -1);
  const lon0 = open[0][0];
  const lat0 = open[0][1];
  const mPerDegLat = 111320;
  const mPerDegLon = 111320 * Math.cos(lat0 * DEG);
  const points = open.map(([lon, lat]) => [(lon - lon0) * mPerDegLon, -(lat - lat0) * mPerDegLat] as [number, number]);
  return { lon0, lat0, points };
}

/** Resample the closed spline at uniform arc length (NUM_SAMPLES points over TARGET_LENGTH_M). */
function resample(): GeomSample[] {
  const { points } = loadCentreline();
  const curvePts = points.map(([x, z]) => new THREE.Vector3(x, 0, z));
  const curve = new THREE.CatmullRomCurve3(curvePts, true, "centripetal", 0.5);
  curve.arcLengthDivisions = 24000;
  const spaced = curve.getSpacedPoints(NUM_SAMPLES); // NUM_SAMPLES + 1 points, last == first
  const pts = spaced.slice(0, NUM_SAMPLES);
  // Scale so the lap is exactly TARGET_LENGTH_M long
  let rawLen = 0;
  for (let i = 0; i < NUM_SAMPLES; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % NUM_SAMPLES];
    rawLen += Math.hypot(b.x - a.x, b.z - a.z);
  }
  const scale = TARGET_LENGTH_M / rawLen;
  const P0 = pts.map((p) => [p.x * scale, p.z * scale] as [number, number]);
  // Second pass: exact uniform spacing along the scaled polyline (removes the spline lookup's ~10 cm jitter)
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
  // Light smoothing of curvature [1,2,1] x 3
  let k = kRaw;
  for (let pass = 0; pass < 3; pass++) {
    const next = new Float64Array(NUM_SAMPLES);
    for (let i = 0; i < NUM_SAMPLES; i++) {
      next[i] = 0.25 * k[(i - 1 + NUM_SAMPLES) % NUM_SAMPLES] + 0.5 * k[i] + 0.25 * k[(i + 1) % NUM_SAMPLES];
    }
    k = next;
  }

  // Align s = 0 with the official start/finish line: choose the rotation whose curvature peaks land
  // on the official corner apex distances.
  let bestRot = 0;
  let bestScore = -Infinity;
  for (let rot = 0; rot < NUM_SAMPLES; rot++) {
    let score = 0;
    for (const c of CORNERS) {
      const idx = (rot + Math.round(c.apex / DS)) % NUM_SAMPLES;
      score += Math.abs(k[idx]);
    }
    if (score > bestScore) {
      bestScore = score;
      bestRot = rot;
    }
  }

  const out: GeomSample[] = [];
  for (let i = 0; i < NUM_SAMPLES; i++) {
    const j = (i + bestRot) % NUM_SAMPLES;
    out.push({ x: P[j][0], z: P[j][1], tx: tx[j], tz: tz[j], k: k[j] });
  }
  console.log(`Centreline: raw ${rawLen.toFixed(1)} m scaled to ${TARGET_LENGTH_M} m; start rotation ${bestRot} samples (${(bestRot * DS).toFixed(1)} m)`);
  return out;
}

/** Road width (m) at distance s: 14 m base, 20 m at Turn 5 (2021 widening) and 17 m at Turn 9. */
function roadWidthAt(s: number): number {
  const w = wrapS(s);
  let width = 14;
  // Turn 5 (North Hairpin): 20 m wide entry/apex/exit
  const t5 = Math.min(smoothstep(1260, 1370, w), 1 - smoothstep(1520, 1650, w));
  width = Math.max(width, 14 + 6 * t5);
  // Turn 9 (Marsa Corner): 17 m wide banked sweeper
  const t9 = Math.min(smoothstep(3530, 3630, w), 1 - smoothstep(3860, 3990, w));
  width = Math.max(width, 14 + 3 * t9);
  // Main straight: 15 m
  const straight = Math.max(1 - smoothstep(5060, 5140, w), smoothstep(0, 60, w) * (1 - smoothstep(280, 360, w)));
  width = Math.max(width, 14 + 1 * straight);
  return width;
}

/** Turn 9 banking in degrees at distance s (left-hand corner -> negative bank in the simulator's right-positive convention). */
function bankingRadAt(s: number): number {
  const w = wrapS(s);
  const bank = 5.2 * Math.min(smoothstep(3560, 3700, w), 1 - smoothstep(3830, 3970, w));
  return -bank * DEG;
}

function buildTrackJson() {
  const base = resample();
  const N = NUM_SAMPLES;

  // Rotate helpers: sample at s (m from start line), wrapped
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
      z: a.z + (b.z - a.z) * t,
      tx: tx / l,
      tz: tz / l,
      k: a.k + (b.k - a.k) * t,
      rightX: -(tz / l),
      rightZ: tx / l,
    };
  };

  const kArr = base.map((s) => s.k);

  // ---- Surfaces per sample ---------------------------------------------------------------
  const widths: number[] = [];
  const banks: number[] = [];
  for (let i = 0; i < N; i++) {
    const s = i * DS;
    widths.push(round(roadWidthAt(s), 2));
    banks.push(bankingRadAt(s));
  }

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
    if (c.bankingDeg) {
      // Turn 9: double-width kerb on the exit, and a kerb along the outside entry as well
      setFlag(outside, c.entry, c.exit + 30);
    }
  }

  // Layout style per sample
  const isMainStraight = (s: number) => s < 330 || s > 5200;

  // ---- Walls / runoff --------------------------------------------------------------------
  // Base wall distance from the centreline (m). Single-seater street circuit: close barriers on the
  // straights, longer run-off on the outside of corners, tucked inside tight apexes.
  const baseWallL = new Float64Array(N);
  const baseWallR = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const hw = widths[i] / 2;
    const kk = kArr[i];
    const s = i * DS;
    if (kk < -0.004) {
      // left-hand corner: left is inside, right is outside
      baseWallL[i] = Math.min(hw + 8, Math.max(hw + 2.5, 0.8 / Math.abs(kk)));
      baseWallR[i] = hw + (s >= 3500 && s <= 4000 ? 20 : 16); // Marsa Corner gets extra outside run-off
    } else if (kk > 0.004) {
      // right-hand corner: right is inside, left is outside
      baseWallR[i] = Math.min(hw + 8, Math.max(hw + 2.5, 0.8 / Math.abs(kk)));
      baseWallL[i] = hw + 16;
    } else {
      baseWallL[i] = hw + 9;
      baseWallR[i] = hw + 9;
    }
  }
  // Keep every wall clear of every other stretch of the lap (at least 110 m apart along the lap)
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
    const vMaxMs = 92; // ~331 km/h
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

  /** Interpolated gate across the road at distance s, using the road's own width there */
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

  // ---- Sectors & checkpoints -------------------------------------------------------------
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

  // ---- Starting grid: 20 staggered slots behind the start/finish line on the main straight ---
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

  // ---- Turn metadata ----------------------------------------------------------------------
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
    const bankTxt = c.bankingDeg ? ` Banked at ${c.bankingDeg}°.` : "";
    return {
      number: c.number,
      name: c.name,
      complexName: c.complexName,
      sector: sectorOfS(c.apex),
      elevationM: 0,
      bankingDeg: c.bankingDeg ?? 0,
      apexSpeedKmh: apexKmh,
      gear,
      direction: dir,
      radiusM: radius,
      angleDeg: c.angleDeg,
      description: `${dir === "right" ? "Right" : "Left"}-hander, ${c.angleDeg} deg at R=${radius} m, apex ${apexKmh} km/h in gear ${gear}.${bankTxt} ${c.note}`,
      sApprox: c.apex,
    };
  });

  // ---- DRS zones (2021+ FIA: detection 40 m before T5 / 50 m after T7) ---------------------
  const drsZones = [
    {
      id: "DRS_1",
      detection: round((CORNERS[4].entry - 40) / TARGET_LENGTH_M, 4), // 40 m before Turn 5
      start: round((CORNERS[4].exit + 210) / TARGET_LENGTH_M, 4), // 210 m after Turn 5
      end: round((CORNERS[5].entry - 40) / TARGET_LENGTH_M, 4), // into Turn 6 braking
    },
    {
      id: "DRS_2",
      detection: round((CORNERS[6].exit + 50) / TARGET_LENGTH_M, 4), // 50 m after Turn 7
      start: round((CORNERS[6].exit + 165) / TARGET_LENGTH_M, 4), // 165 m after Turn 7
      end: round((CORNERS[8].entry - 40) / TARGET_LENGTH_M, 4), // into Turn 9 braking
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
    // Outside of a corner (left turn -> right side outside; right turn -> left side outside)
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

  // ---- Samples, boundaries and the rest of the JSON ---------------------------------------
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
    const bank = banks[i];
    const yProf = LAT_PROFILE_OFFSETS.map((lat) => round(-Math.sin(bank) * lat, 3));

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
      b: round(bank, 5),
      g: 1,
      v: vKmh[i],
      gas: gas[i],
      brk: brk[i],
      sec: sectorOfS(s),
      turn,
      zone: isMainStraight(s) ? "main_straight" : "runoff",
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
      name: "Yas Marina Circuit",
      shortName: "Yas Marina",
      description:
        "Abu Dhabi's 2021+ Grand Prix layout: 5.281 km, 16 turns, anticlockwise, raced at twilight. " +
        "The 1.075 km Turn 5-Turn 6 back straight, the Turn 6-8 chicane, the 5.2-degree banked Marsa Corner " +
        "(Turn 9) and the opened-up hotel section under the W Abu Dhabi hotel. Centreline from the MIT-licensed " +
        "f1-circuits GeoJSON, built from code by scripts/tracks/build-yas-marina.ts (procedural stand-in surfaces).",
      country: "United Arab Emirates",
      city: "Abu Dhabi",
      lengthMeters: TARGET_LENGTH_M,
      widthMeters: "14-20m",
      pitboxes: 0,
      direction: "anticlockwise",
      geotags: ["Yas Island", "Abu Dhabi", "United Arab Emirates"],
      author: "project-apex1 (scripts/tracks/build-yas-marina.ts)",
      originOffset: [0, 0, 0],
      latProfileOffsets: LAT_PROFILE_OFFSETS,
      sampleSpacingM: round(SAMPLE_SPACING_M, 6),
      elevationRangeM: [0, 0],
      baseAltitudeM: 9,
      /** Yas Marina's signature light-blue painted run-off (read by the procedural stand-in renderer) */
      runoffTint: "#2b7cc4",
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

const LICENSE_TEXT = `# Yas Marina Circuit track data licence and credits

The Yas Marina Circuit track data in this folder (\`track_data.json\`) was generated from code for
project-apex1 (a fork of LibreCorsa) by \`scripts/tracks/build-yas-marina.ts\`. That generator and the
generated track data are released under the **MIT License**, with attribution:

- **Centreline geometry:** "f1-circuits" by Tomislav Bacinger (bacinger/f1-circuits, MIT License,
  https://github.com/bacinger/f1-circuits), file \`circuits/ae-2009.geojson\`, the post-2021 Yas
  Marina Circuit layout (5.281 km). Cross-checked with OpenStreetMap raceway ways
  (© OpenStreetMap contributors, ODbL, https://www.openstreetmap.org/copyright) and the FIA 2021
  Abu Dhabi Grand Prix circuit map (5.281 km, 16 turns).
- **Corner data:** corner order, sides, entry/apex/exit distances and turn angles from the FIA 2021
  circuit map and public track references; the 2021 renovation details (Turn 5 widened to 20 m,
  Turn 9 Marsa Corner banked at 5.2°, hotel section opened up) from Yas Marina Circuit's
  November 2021 track reveal and Formula 1.
- **Everything else** (widths, kerbs, run-off, barriers, banking profile, DRS zones, sectors,
  checkpoints, grid, cameras, racing line, speed profile): generated by project-apex1.

Yas Marina Circuit and "Abu Dhabi Grand Prix" are names of the venue and the event; this is an
unofficial, not-for-profit fan-made circuit for LibreCorsa with no affiliation with Yas Marina
Circuit, Formula 1 or the FIA. This track data includes no 3D model from those parties: the
simulator draws its own procedural stand-in from this data.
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
      `  T${String(t.number).padStart(2)} ${t.complexName.padEnd(14)} ${t.direction.padEnd(5)} ${String(t.angleDeg).padStart(3)} deg  R=${String(t.radiusM).padStart(3)} m  apex ${String(t.apexSpeedKmh).padStart(3)} km/h (G${t.gear})  s=${t.sApprox}${t.bankingDeg ? `  bank ${t.bankingDeg} deg` : ""}`
    );
  }
  console.log(`DRS zones:`, data.drsZones.map((z) => `${z.id} det ${(z.detection * TARGET_LENGTH_M).toFixed(0)} m, ${(z.start * TARGET_LENGTH_M).toFixed(0)}-${(z.end * TARGET_LENGTH_M).toFixed(0)} m`).join("; "));
  console.log(`Width range: ${Math.min(...data.samples.map((s) => s.w))} - ${Math.max(...data.samples.map((s) => s.w))} m; top speed ${Math.max(...data.samples.map((s) => s.v)).toFixed(0)} km/h`);
}

main();
