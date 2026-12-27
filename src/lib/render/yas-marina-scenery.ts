import * as THREE from "three";
import { mergeStaticMeshesByMaterial } from "@/lib/render/merge-static-meshes";
import type { BuiltTrackData } from "@/lib/track-data";
import type { TrackSamplePoint } from "@/types/f1";

/**
 * Yas Marina Circuit (2021+ layout, Abu Dhabi twilight race) — procedural scenery for the code-built circuit
 * (`public/tracks/yas_marina/track_data.json`, no GLB model).
 *
 * Everything here is drawn from Three.js primitives and instancing, placed strictly from the track's own samples
 * (`position`, `binormal`, `wallLeftM` / `wallRightM`) so it never overlaps the racing surface or the barrier
 * corridor:
 *   - the W Abu Dhabi hotel's glowing LED grid-shell bridge, arched high over the hotel section (Turns 12–15) with
 *     cyan / blue / magenta emissive ribs (clearance at the crown ≈ 19 m, never below 14 m over the track);
 *   - the Yas Marina water basin inside the hotel-section U, with a dark reflective twilight surface and stylised
 *     yachts moored on it, plus soft colour reflection streaks from the hotel lights;
 *   - stadium floodlight masts spaced round the lap with glowing lamp banks (instanced);
 *   - the Main Grandstand and Pit Building along the Start/Finish straight, the North Grandstand at the Turn 5
 *     hairpin and the West Grandstand at the Turn 6–8 chicane, lit canopy roofs and speckled crowds;
 *   - date palms along the marina promenade and paddock (instanced), and a distant lit Abu Dhabi skyline;
 *   - the warm desert sand ground is swapped in by scene-builder.ts for this circuit (`createProceduralGroundTexture`).
 *
 * Every placement goes through `barrierClearance()`: the minimum distance from its footprint to ANY barrier wall
 * point of the lap (both sides, every sample). The arch legs, towers and stands are kept at least `SAFETY_M` from the
 * corridor; the arch ribs pass above the track at >= 14 m. No externally loaded textures: every pattern is a small
 * procedural canvas (skipped cleanly in a headless Node verify, which sees plain colours and uses the same geometry).
 */

/** Safety clearance from the barrier corridor for trackside structures (m) */
export const YAS_SAFETY_CLEARANCE_M = 1.5;
/** The W hotel arch's minimum height over the racing surface (m) */
export const YAS_ARCH_MIN_CLEARANCE_M = 14;
/** The marina water basin inside the hotel-section U (world XZ, m) */
export const YAS_BASIN = { x: 35, z: 295, radius: 42 } as const;

const UP = new THREE.Vector3(0, 1, 0);
const HAS_CANVAS = typeof document !== "undefined" && typeof document.createElement === "function";

/** Merges a group's static single-material meshes into one draw call per material (BoxGeometry face groups cleared first) */
function mergeGroup(group: THREE.Group, namePrefix: string): void {
  group.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh && !(m as THREE.InstancedMesh).isInstancedMesh && m.geometry.groups.length > 0) m.geometry.clearGroups();
  });
  mergeStaticMeshesByMaterial(group, { disposeSources: true, namePrefix });
}

interface Frame2D {
  x: number;
  z: number;
  y: number;
  /** Horizontal unit vectors: right (positive lateral) and forward (tangent) */
  rx: number;
  rz: number;
  tx: number;
  tz: number;
  /** Barrier line lateral distances (m) */
  wl: number;
  wr: number;
  width: number;
}

function frameOf(sample: TrackSamplePoint): Frame2D {
  const bl = Math.hypot(sample.binormal.x, sample.binormal.z) || 1;
  const tl = Math.hypot(sample.tangent.x, sample.tangent.z) || 1;
  const wl = typeof sample.wallLeftM === "number" && sample.wallLeftM > 0 ? sample.wallLeftM : sample.width * 0.5;
  const wr = typeof sample.wallRightM === "number" && sample.wallRightM > 0 ? sample.wallRightM : sample.width * 0.5;
  return {
    x: sample.position.x,
    z: sample.position.z,
    y: sample.position.y,
    rx: sample.binormal.x / bl,
    rz: sample.binormal.z / bl,
    tx: sample.tangent.x / tl,
    tz: sample.tangent.z / tl,
    wl,
    wr,
    width: sample.width,
  };
}

interface FramePose extends Frame2D {
  /** Unit X axis pointing AWAY from the track on the chosen side (left: -right; right: +right) */
  ax: number;
  az: number;
  /** Lateral offset of the frame origin on the chosen side (signed, m) */
  lateral: number;
  /** Barrier line distance on the chosen side (unsigned, m) */
  wall: number;
}

/**
 * A pose beside the track at lap distance `s`: its origin sits `clearanceM` outside the barrier line on `side`
 * (-1 = left, +1 = right), with +X pointing away from the track and +Z along it (X × Y).
 */
function sideFrame(track: BuiltTrackData, s: number, side: -1 | 1, clearanceM: number): FramePose {
  const f = frameOf(track.getSampleAtDistance(s));
  const wall = side < 0 ? f.wl : f.wr;
  const lateral = side * (wall + clearanceM);
  return {
    ...f,
    x: f.x + f.rx * lateral,
    z: f.z + f.rz * lateral,
    ax: side < 0 ? -f.rx : f.rx,
    az: side < 0 ? -f.rz : f.rz,
    lateral,
    wall,
  };
}

/** Orients `obj` at (x, y, z) with +X along (ax, az) and +Z along X × Y (right-handed, Y up) */
function setFrame(obj: THREE.Object3D, x: number, y: number, z: number, ax: number, az: number): void {
  const xAxis = new THREE.Vector3(ax, 0, az).normalize();
  const zAxis = new THREE.Vector3().crossVectors(xAxis, UP).normalize();
  obj.position.set(x, y, z);
  obj.setRotationFromMatrix(new THREE.Matrix4().makeBasis(xAxis, UP, zAxis));
}

/** Every barrier wall point of the lap (both sides, every sample), for clearance checks */
function barrierWallPoints(track: BuiltTrackData): Float64Array {
  const samples = track.samples;
  const pts = new Float64Array(samples.length * 4);
  for (let i = 0; i < samples.length; i++) {
    const f = frameOf(samples[i]);
    pts[i * 4] = f.x - f.rx * f.wl;
    pts[i * 4 + 1] = f.z - f.rz * f.wl;
    pts[i * 4 + 2] = f.x + f.rx * f.wr;
    pts[i * 4 + 3] = f.z + f.rz * f.wr;
  }
  return pts;
}

function minPointDistance(pts: Float64Array, x: number, z: number): number {
  let best = Infinity;
  for (let i = 0; i < pts.length; i += 2) {
    const d = Math.hypot(x - pts[i], z - pts[i + 1]);
    if (d < best) best = d;
  }
  return best;
}

/** Minimum distance (m) from a world XZ point to any barrier wall point of the circuit */
export function barrierClearance(track: BuiltTrackData, x: number, z: number): number {
  return minPointDistance(barrierWallPoints(track), x, z);
}

/** Minimum barrier clearance over a box footprint: centre, 4 corners and edge midpoints (in XZ) */
function footprintClearance(
  pts: Float64Array,
  cx: number,
  cz: number,
  ax: number,
  az: number,
  halfAcross: number,
  halfAlong: number
): number {
  // Along-axis unit vector: X × Y in XZ = (-az, ax)
  const bx = -az;
  const bz = ax;
  let best = minPointDistance(pts, cx, cz);
  for (const u of [-1, 0, 1]) {
    for (const v of [-1, 0, 1]) {
      if (u === 0 && v === 0) continue;
      const x = cx + ax * halfAcross * u + bx * halfAlong * v;
      const z = cz + az * halfAcross * u + bz * halfAlong * v;
      best = Math.min(best, minPointDistance(pts, x, z));
    }
  }
  return best;
}

// ---------------------------------------------------------------------------------------------------------
// Procedural canvas textures (skipped in headless Node: materials fall back to plain colours)
// ---------------------------------------------------------------------------------------------------------

function canvasTexture(width: number, height: number, draw: (ctx: CanvasRenderingContext2D) => void, repeat?: [number, number]): THREE.CanvasTexture | null {
  if (!HAS_CANVAS) return null;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  draw(ctx);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  if (repeat) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeat[0], repeat[1]);
  }
  tex.anisotropy = 8;
  return tex;
}

/** Office / hotel tower windows: dark facade with a grid of lit and unlit windows */
function towerWindowTexture(palette: readonly string[], litChance: number, seed: number): THREE.CanvasTexture | null {
  return canvasTexture(128, 256, (ctx) => {
    ctx.fillStyle = "#0b111c";
    ctx.fillRect(0, 0, 128, 256);
    let s = seed >>> 0;
    const rnd = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let row = 0; row < 24; row++) {
      for (let col = 0; col < 8; col++) {
        const r = rnd();
        if (r < litChance) {
          ctx.fillStyle = palette[Math.floor(rnd() * palette.length)];
          ctx.globalAlpha = 0.55 + rnd() * 0.45;
        } else {
          ctx.fillStyle = "#17202e";
          ctx.globalAlpha = 0.85;
        }
        ctx.fillRect(col * 16 + 3, row * 10 + 3, 10, 5);
      }
    }
    ctx.globalAlpha = 1;
  }, [1, 1]);
}

/** Grandstand seating: dark tier with a speckled crowd in bright twilight colours */
function crowdTexture(seed: number): THREE.CanvasTexture | null {
  return canvasTexture(128, 128, (ctx) => {
    ctx.fillStyle = "#121a28";
    ctx.fillRect(0, 0, 128, 128);
    const colours = ["#e8f0ff", "#f7c873", "#ff6b6b", "#5eead4", "#c4b5fd", "#fde68a", "#93c5fd", "#f472b6"];
    let s = seed >>> 0;
    const rnd = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let y = 4; y < 128; y += 7) {
      for (let x = 4; x < 128; x += 6) {
        if (rnd() < 0.22) continue;
        ctx.fillStyle = colours[Math.floor(rnd() * colours.length)];
        ctx.globalAlpha = 0.55 + rnd() * 0.45;
        ctx.beginPath();
        ctx.arc(x + (rnd() - 0.5) * 2, y + (rnd() - 0.5) * 2, 1.7 + rnd() * 0.9, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }, [6, 3]);
}

/** Pit building garages + glass fascia with the venue name */
function pitFasciaTexture(): THREE.CanvasTexture | null {
  return canvasTexture(1024, 128, (ctx) => {
    ctx.fillStyle = "#0e1726";
    ctx.fillRect(0, 0, 1024, 128);
    // glowing upper glass band
    ctx.fillStyle = "#1d3552";
    ctx.fillRect(0, 8, 1024, 26);
    for (let x = 10; x < 1024; x += 44) {
      ctx.fillStyle = x % 88 === 10 ? "#7dd3fc" : "#fde68a";
      ctx.globalAlpha = 0.75;
      ctx.fillRect(x, 12, 28, 18);
    }
    ctx.globalAlpha = 1;
    // garage doors
    ctx.fillStyle = "#1b2433";
    for (let x = 14; x < 1024; x += 64) {
      ctx.fillRect(x, 48, 50, 72);
      ctx.fillStyle = "#2c3a50";
      ctx.fillRect(x + 4, 54, 42, 8);
      ctx.fillStyle = "#1b2433";
    }
    // venue wordmark strip
    ctx.fillStyle = "#0b111c";
    ctx.fillRect(0, 38, 1024, 12);
    ctx.font = "700 30px system-ui, -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#e0f2fe";
    for (let x = 170; x < 1024; x += 340) ctx.fillText("YAS MARINA CIRCUIT", x, 140 - 46);
  }, [1, 1]);
}

/** Soft gradient streak used for the hotel lights' reflection on the marina water */
function reflectionTexture(colour: string): THREE.CanvasTexture | null {
  return canvasTexture(32, 256, (ctx) => {
    const g = ctx.createLinearGradient(0, 0, 0, 256);
    g.addColorStop(0, "rgba(255,255,255,0)");
    g.addColorStop(0.45, colour);
    g.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 32, 256);
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    for (let x = 0; x < 32; x += 8) ctx.fillRect(x, 0, 3, 256);
  }, [1, 1]);
}

// ---------------------------------------------------------------------------------------------------------
// Materials (shared, disposed with the scene through disposeTree)
// ---------------------------------------------------------------------------------------------------------

interface Materials {
  steel: THREE.MeshStandardMaterial;
  darkSteel: THREE.MeshStandardMaterial;
  concrete: THREE.MeshStandardMaterial;
  whiteHull: THREE.MeshStandardMaterial;
  glassDark: THREE.MeshStandardMaterial;
  canopy: THREE.MeshStandardMaterial;
  trunk: THREE.MeshStandardMaterial;
  frond: THREE.MeshStandardMaterial;
  water: THREE.MeshStandardMaterial;
  promenade: THREE.MeshStandardMaterial;
  lamp: THREE.MeshStandardMaterial;
  lampPole: THREE.MeshStandardMaterial;
  cyanGlow: THREE.MeshStandardMaterial;
  magentaGlow: THREE.MeshStandardMaterial;
  blueGlow: THREE.MeshStandardMaterial;
  warmGlow: THREE.MeshStandardMaterial;
  whiteGlow: THREE.MeshStandardMaterial;
  crowd: THREE.MeshStandardMaterial;
  pitFascia: THREE.MeshStandardMaterial;
}

function createMaterials(): Materials {
  const crowdTex = crowdTexture(20261227);
  const fasciaTex = pitFasciaTexture();
  const crowd = new THREE.MeshStandardMaterial({
    color: crowdTex ? 0xffffff : 0x2b3648,
    map: crowdTex ?? null,
    emissive: new THREE.Color(0xffffff),
    emissiveMap: crowdTex ?? null,
    emissiveIntensity: crowdTex ? 0.5 : 0,
    roughness: 0.85,
    metalness: 0.05,
  });
  const pitFascia = new THREE.MeshStandardMaterial({
    color: fasciaTex ? 0xffffff : 0x16243a,
    map: fasciaTex ?? null,
    emissive: new THREE.Color(0xffffff),
    emissiveMap: fasciaTex ?? null,
    emissiveIntensity: fasciaTex ? 0.55 : 0,
    roughness: 0.55,
    metalness: 0.15,
  });
  return {
    steel: new THREE.MeshStandardMaterial({ color: 0x9aa7b8, roughness: 0.42, metalness: 0.55 }),
    darkSteel: new THREE.MeshStandardMaterial({ color: 0x1a2433, roughness: 0.5, metalness: 0.45 }),
    concrete: new THREE.MeshStandardMaterial({ color: 0x8a8f98, roughness: 0.9, metalness: 0.02 }),
    whiteHull: new THREE.MeshStandardMaterial({ color: 0xe9eef5, roughness: 0.35, metalness: 0.08 }),
    glassDark: new THREE.MeshStandardMaterial({ color: 0x0f1b2b, roughness: 0.1, metalness: 0.6 }),
    canopy: new THREE.MeshStandardMaterial({ color: 0xd7dee8, roughness: 0.55, metalness: 0.25 }),
    trunk: new THREE.MeshStandardMaterial({ color: 0x5a4632, roughness: 0.95, metalness: 0 }),
    frond: new THREE.MeshStandardMaterial({ color: 0x1f5a34, roughness: 0.85, metalness: 0, emissive: 0x06180d, emissiveIntensity: 0.35 }),
    water: new THREE.MeshStandardMaterial({
      color: 0x0a2f4f,
      roughness: 0.08,
      metalness: 0.55,
      emissive: 0x05203a,
      emissiveIntensity: 0.55,
    }),
    promenade: new THREE.MeshStandardMaterial({ color: 0x8c7a63, roughness: 0.92, metalness: 0.02 }),
    lamp: new THREE.MeshStandardMaterial({
      color: 0xf4f9ff,
      emissive: new THREE.Color(0xe8f4ff),
      emissiveIntensity: 3.6,
      roughness: 0.25,
      metalness: 0.1,
    }),
    lampPole: new THREE.MeshStandardMaterial({ color: 0x3b4656, roughness: 0.5, metalness: 0.55 }),
    cyanGlow: new THREE.MeshStandardMaterial({ color: 0x0d4f66, emissive: new THREE.Color(0x2fd8ff), emissiveIntensity: 2.4, roughness: 0.3, metalness: 0.2 }),
    magentaGlow: new THREE.MeshStandardMaterial({ color: 0x5a1050, emissive: new THREE.Color(0xff45d0), emissiveIntensity: 2.1, roughness: 0.3, metalness: 0.2 }),
    blueGlow: new THREE.MeshStandardMaterial({ color: 0x143d8a, emissive: new THREE.Color(0x3b82ff), emissiveIntensity: 2.0, roughness: 0.3, metalness: 0.25 }),
    warmGlow: new THREE.MeshStandardMaterial({ color: 0x6b5326, emissive: new THREE.Color(0xffd68a), emissiveIntensity: 2.2, roughness: 0.3, metalness: 0.1 }),
    whiteGlow: new THREE.MeshStandardMaterial({ color: 0xdceeff, emissive: new THREE.Color(0xe6f4ff), emissiveIntensity: 1.7, roughness: 0.3, metalness: 0.2 }),
    crowd,
    pitFascia,
  };
}

// ---------------------------------------------------------------------------------------------------------
// 1. The W Abu Dhabi hotel LED grid-shell bridge arch across the hotel section (Turns 12–15)
// ---------------------------------------------------------------------------------------------------------

const HOTEL_ARCH_S = 4545;
const ARCH_DEPTH_M = 22;
const ARCH_SPRING_Y = 7.5;
const ARCH_RISE_M = 12.5; // crown at 20 m above the road (>= 14 m clearance, ribs are 0.4 m)

function buildWHotelBridge(track: BuiltTrackData, mats: Materials, pts: Float64Array): { group: THREE.Group; topY: number } {
  const group = new THREE.Group();
  group.name = "YasMarina_WHotelArch";
  const sample = track.getSampleAtDistance(HOTEL_ARCH_S);
  const f = frameOf(sample);
  // Span follows each side's own barrier line + a generous ledge outside it; asymmetric like the real ring hotel
  const spanL = f.wl + 9;
  const spanR = f.wr + 9;
  // Local +X is the LEFT side of the track, +Z is forward along it (basis: left, up, forward)
  const leftAxis = new THREE.Vector3(-f.rx, 0, -f.rz);
  const zAxis = new THREE.Vector3(f.tx, 0, f.tz);
  group.position.set(f.x, f.y, f.z);
  group.setRotationFromMatrix(new THREE.Matrix4().makeBasis(leftAxis, UP, zAxis));

  const midX = (spanL - spanR) * 0.5;
  const archPoint = (t: number): THREE.Vector3 => {
    const a = Math.PI * t;
    return new THREE.Vector3(midX + Math.cos(a) * (spanL + spanR) * 0.5, ARCH_SPRING_Y + Math.sin(a) * ARCH_RISE_M, 0);
  };

  // Glowing LED ribs along the bridge: 5 elliptical arches spaced along the track direction
  const ribCount = 5;
  const ribGeo = new THREE.TubeGeometry(
    new THREE.CatmullRomCurve3(Array.from({ length: 25 }, (_, i) => archPoint(i / 24))),
    40,
    0.4,
    6,
    false
  );
  const ribMats = [mats.cyanGlow, mats.blueGlow, mats.magentaGlow, mats.blueGlow, mats.cyanGlow];
  for (let k = 0; k < ribCount; k++) {
    const rib = new THREE.Mesh(ribGeo, ribMats[k]);
    rib.position.z = ((k + 0.5) / ribCount - 0.5) * ARCH_DEPTH_M;
    rib.name = `WHotelArch_rib${k}`;
    group.add(rib);
  }
  // A thicker white-blue crown highlight along the centre rib
  const crownGeo = new THREE.TubeGeometry(
    new THREE.CatmullRomCurve3(Array.from({ length: 25 }, (_, i) => archPoint(i / 24))),
    40,
    0.72,
    8,
    false
  );
  const crown = new THREE.Mesh(crownGeo, mats.whiteGlow);
  crown.position.z = 0;
  crown.name = "WHotelArch_crown";
  group.add(crown);

  // Longitudinal cross-bars (magenta / cyan) tying the ribs into a grid shell
  const barStations = [0.08, 0.16, 0.25, 0.35, 0.5, 0.65, 0.75, 0.84, 0.92];
  const barGeo = new THREE.BoxGeometry(0.22, 0.22, ARCH_DEPTH_M + 1.0);
  barStations.forEach((t, i) => {
    const p = archPoint(t);
    const bar = new THREE.Mesh(barGeo, i % 2 === 0 ? mats.magentaGlow : mats.cyanGlow);
    bar.position.set(p.x, p.y, 0);
    bar.name = "WHotelArch_bar";
    group.add(bar);
  });

  // Bridge deck slab near the top (dark steel) under the crown
  const deck = new THREE.Mesh(new THREE.BoxGeometry((spanL + spanR) * 0.52, 1.1, ARCH_DEPTH_M - 1.0), mats.darkSteel);
  deck.position.set(midX, ARCH_SPRING_Y + ARCH_RISE_M - 1.15, 0);
  deck.name = "WHotelArch_deck";
  group.add(deck);

  // Legs: one each side, well outside the barrier lines (lateral = span ±, half-width 1.6 → inner face at wall + 7.2)
  const legH = ARCH_SPRING_Y + 1.6;
  const legGeo = new THREE.BoxGeometry(3.2, legH, ARCH_DEPTH_M + 4);
  const stripGeo = new THREE.BoxGeometry(0.42, legH - 1.4, 0.42);
  for (const [lx, glow] of [
    [spanL, mats.cyanGlow],
    [-spanR, mats.magentaGlow],
  ] as const) {
    const leg = new THREE.Mesh(legGeo, mats.darkSteel);
    leg.position.set(lx, legH * 0.5, 0);
    leg.name = "WHotelArch_leg";
    group.add(leg);
    const plinth = new THREE.Mesh(new THREE.BoxGeometry(4.4, 0.7, ARCH_DEPTH_M + 6), mats.concrete);
    plinth.position.set(lx, 0.35, 0);
    plinth.name = "WHotelArch_plinth";
    group.add(plinth);
    for (const dz of [-(ARCH_DEPTH_M * 0.5 + 1.6), ARCH_DEPTH_M * 0.5 + 1.6]) {
      const strip = new THREE.Mesh(stripGeo, glow);
      strip.position.set(lx, legH * 0.5 + 0.2, dz);
      strip.name = "WHotelArch_strip";
      group.add(strip);
    }
    // Inner face glows facing the track
    const face = new THREE.Mesh(new THREE.BoxGeometry(0.18, legH - 2.2, ARCH_DEPTH_M - 3), glow);
    face.position.set(lx + (lx > 0 ? -1.68 : 1.68), legH * 0.5 - 0.1, 0);
    face.name = "WHotelArch_legFace";
    group.add(face);
  }

  // Hotel wings flanking the bridge outside each leg (lit window towers)
  const wingTex = towerWindowTexture(["#7dd3fc", "#fde68a", "#e0f2fe", "#c4b5fd"], 0.55, 4545);
  const wingMat = new THREE.MeshStandardMaterial({
    color: wingTex ? 0xffffff : 0x24344e,
    map: wingTex ?? null,
    emissive: new THREE.Color(0xffffff),
    emissiveMap: wingTex ?? null,
    emissiveIntensity: wingTex ? 0.75 : 0.15,
    roughness: 0.4,
    metalness: 0.35,
  });
  for (const [lx, h] of [
    [spanL + 15, 30],
    [-spanR - 15, 25],
  ] as const) {
    const wing = new THREE.Mesh(new THREE.BoxGeometry(16, h, ARCH_DEPTH_M + 8), wingMat);
    wing.position.set(lx, h * 0.5, 0);
    wing.name = "WHotelWing";
    group.add(wing);
    const rim = new THREE.Mesh(new THREE.BoxGeometry(17, 0.5, ARCH_DEPTH_M + 9), mats.cyanGlow);
    rim.position.set(lx, h + 0.3, 0);
    rim.name = "WHotelWingRim";
    group.add(rim);
  }

  // Verify the arch clears the corridor (the legs sit at lateral span ± 1.6, beyond the barrier lines by 7+ m)
  const minLegClear = Math.min(footprintClearance(pts, f.x - f.rx * spanL, f.z - f.rz * spanL, f.rx, f.rz, 1.6, ARCH_DEPTH_M * 0.5 + 2), footprintClearance(pts, f.x + f.rx * spanR, f.z + f.rz * spanR, f.rx, f.rz, 1.6, ARCH_DEPTH_M * 0.5 + 2));
  if (minLegClear < 1.0) {
    // Never happens on the built Yas Marina data (checked by verify-yas-marina); hatched group kept whole
    console.warn("[yas-marina] W hotel arch legs close to barriers:", minLegClear.toFixed(2));
  }
  return { group, topY: ARCH_SPRING_Y + ARCH_RISE_M };
}

// ---------------------------------------------------------------------------------------------------------
// 2. Yas Marina water basin, promenade and stylised yachts
// ---------------------------------------------------------------------------------------------------------

function buildMarinaBasin(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "YasMarina_MarinaBasin";
  const clearance = minPointDistance(pts, YAS_BASIN.x, YAS_BASIN.z);
  const radius = Math.max(18, Math.min(YAS_BASIN.radius, clearance - 5));
  const y = 0;
  // Dark reflective twilight water, tinted just above the desert sand ground (scene-builder's ground is at -0.14)
  const water = new THREE.Mesh(new THREE.CircleGeometry(radius, 64), mats.water);
  water.rotation.x = -Math.PI * 0.5;
  water.position.set(YAS_BASIN.x, y - 0.085, YAS_BASIN.z);
  water.name = "YasMarina_Water";
  group.add(water);
  // Stone promenade rim around the basin
  const promenade = new THREE.Mesh(new THREE.RingGeometry(radius, radius + 3.4, 64), mats.promenade);
  promenade.rotation.x = -Math.PI * 0.5;
  promenade.position.set(YAS_BASIN.x, y - 0.105, YAS_BASIN.z);
  group.add(promenade);

  // Reflection streaks of the hotel's cyan/magenta lights on the water (additive, near the arch side)
  const archFrame = frameOf(track.getSampleAtDistance(HOTEL_ARCH_S));
  const archDirX = YAS_BASIN.x - archFrame.x;
  const archDirZ = YAS_BASIN.z - archFrame.z;
  const archDist = Math.hypot(archDirX, archDirZ) || 1;
  const ux = archDirX / archDist;
  const uz = archDirZ / archDist;
  const reflections: readonly [string, number][] = [
    ["rgba(60, 214, 255, 0.55)", -7],
    ["rgba(255, 86, 214, 0.45)", -2],
    ["rgba(120, 220, 255, 0.5)", 3],
    ["rgba(70, 130, 255, 0.45)", 8],
  ];
  for (const [colour, off] of reflections) {
    const tex = reflectionTexture(colour);
    const mat = new THREE.MeshBasicMaterial({
      color: tex ? 0xffffff : new THREE.Color(colour.replace(/rgba\(([^)]+)\)/, (_m, v) => `rgb(${v.split(",").slice(0, 3).join(",")})`)),
      map: tex ?? null,
      transparent: true,
      opacity: 0.5,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const streak = new THREE.Mesh(new THREE.PlaneGeometry(2.4, 24), mat);
    const px = YAS_BASIN.x + (archDist * 0.45) * ux + -uz * off;
    const pz = YAS_BASIN.z + (archDist * 0.45) * uz + ux * off;
    streak.rotation.x = -Math.PI * 0.5;
    streak.rotation.z = Math.atan2(ux, uz);
    streak.position.set(px, y - 0.075, pz);
    group.add(streak);
  }

  // Stylised yachts moored on the basin: hull, bow, deckhouse, upper deck, lit window strip and mast
  const yachtDefs: readonly { r: number; angDeg: number; len: number; yawDeg: number }[] = [
    { r: Math.min(radius * 0.5, 24), angDeg: 20, len: 22, yawDeg: 35 },
    { r: Math.min(radius * 0.62, 30), angDeg: 78, len: 16, yawDeg: -20 },
    { r: Math.min(radius * 0.42, 19), angDeg: 140, len: 12, yawDeg: 70 },
    { r: Math.min(radius * 0.68, 32), angDeg: 196, len: 19, yawDeg: 10 },
    { r: Math.min(radius * 0.5, 24), angDeg: 252, len: 14, yawDeg: -55 },
    { r: Math.min(radius * 0.36, 16), angDeg: 310, len: 10, yawDeg: 95 },
    // Expanded marina: six more yachts moored along the new floating piers (12 total)
    { r: Math.min(radius * 0.78, 36), angDeg: 118, len: 18, yawDeg: 55 },
    { r: Math.min(radius * 0.74, 34), angDeg: 168, len: 15, yawDeg: 120 },
    { r: Math.min(radius * 0.7, 31), angDeg: 232, len: 20, yawDeg: -35 },
    { r: Math.min(radius * 0.8, 37), angDeg: 285, len: 13, yawDeg: 15 },
    { r: Math.min(radius * 0.66, 29), angDeg: 338, len: 17, yawDeg: 80 },
    { r: Math.min(radius * 0.58, 26), angDeg: 52, len: 11, yawDeg: -70 },
  ];
  for (const d of yachtDefs) {
    const a = (d.angDeg * Math.PI) / 180;
    const cx = YAS_BASIN.x + Math.cos(a) * d.r;
    const cz = YAS_BASIN.z + Math.sin(a) * d.r;
    if (minPointDistance(pts, cx, cz) < d.len * 0.5 + 4) continue;
    const yacht = new THREE.Group();
    yacht.name = "Yacht";
    const L = d.len;
    const hull = new THREE.Mesh(new THREE.BoxGeometry(0.38 * L, 1.8, 0.22 * L), mats.whiteHull);
    hull.position.y = 0.42;
    yacht.add(hull);
    // pointed bow
    const bow = new THREE.Mesh(new THREE.ConeGeometry(0.11 * L, 0.3 * L, 4), mats.whiteHull);
    bow.rotation.x = Math.PI * 0.5;
    bow.rotation.z = Math.PI * 0.25;
    bow.position.set(0.34 * L, 0.45, 0);
    yacht.add(bow);
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(0.16 * L, 1.5, 0.2 * L), mats.whiteHull);
    cabin.position.set(-0.02 * L, 2.0, 0);
    yacht.add(cabin);
    const upper = new THREE.Mesh(new THREE.BoxGeometry(0.26 * L, 1.0, 0.16 * L), mats.whiteHull);
    upper.position.set(-0.03 * L, 3.2, 0);
    yacht.add(upper);
    // warm lit cabin windows + cyan deck light strip
    for (const side of [-1, 1]) {
      const win = new THREE.Mesh(new THREE.BoxGeometry(0.14 * L, 0.55, 0.02 * L), mats.warmGlow);
      win.position.set(-0.02 * L, 2.1, side * (0.105 * L));
      yacht.add(win);
      const deckLight = new THREE.Mesh(new THREE.BoxGeometry(0.34 * L, 0.1, 0.03), mats.cyanGlow);
      deckLight.position.set(0, 1.35, side * (0.112 * L));
      yacht.add(deckLight);
    }
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.14, 0.24 * L + 2.5, 6), mats.steel);
    mast.position.set(-0.06 * L, 3.7 + (0.24 * L + 2.5) * 0.5, 0);
    yacht.add(mast);
    const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.28, 8, 6), mats.whiteGlow);
    beacon.position.set(-0.06 * L, 3.7 + 0.24 * L + 2.5, 0);
    yacht.add(beacon);
    yacht.position.set(cx, y - 0.08, cz);
    yacht.rotation.y = (d.yawDeg * Math.PI) / 180;
    // One draw call per material on the yacht (hull, cabin, lit windows, deck lights, mast)
    mergeGroup(yacht, "Yacht_merged");
    group.add(yacht);
  }

  // Expanded marina: floating piers / boardwalks with warm bollard lights
  const piers = new THREE.Group();
  piers.name = "YasMarina_Piers";
  const pierAngles = [40, 160, 280];
  for (const [pi, angDeg] of pierAngles.entries()) {
    const a = (angDeg * Math.PI) / 180;
    const ux = Math.cos(a);
    const uz = Math.sin(a);
    const tmpG = new THREE.Group();
    tmpG.name = "Pier";
    // Boardwalk from the promenade rim inward ~55 % of the basin radius
    const len = radius * 0.55;
    const rOuter = radius + 1.5;
    const cx = YAS_BASIN.x + ux * (rOuter - len * 0.5);
    const cz = YAS_BASIN.z + uz * (rOuter - len * 0.5);
    const deck = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.36, len), mats.promenade);
    deck.position.y = 0.28;
    tmpG.add(deck);
    // Warm bollard lights down both sides of the pier
    const bollardGeo = new THREE.BoxGeometry(0.22, 0.7, 0.22);
    for (let k = 1; k <= 5; k++) {
      const z = -len * 0.5 + (k / 5.5) * len;
      for (const side of [-1, 1]) {
        const b = new THREE.Mesh(bollardGeo, mats.warmGlow);
        b.position.set(side * 1.12, 0.78, z);
        tmpG.add(b);
      }
    }
    // End platform
    const endPad = new THREE.Mesh(new THREE.BoxGeometry(5.2, 0.34, 4.4), mats.promenade);
    endPad.position.set(0, 0.27, -len * 0.5 + 0.4);
    tmpG.add(endPad);
    mergeGroup(tmpG, `Pier_${pi}_merged`);
    tmpG.name = "Pier";
    tmpG.position.set(cx, 0, cz);
    tmpG.rotation.y = Math.atan2(ux, uz);
    piers.add(tmpG);
    // Promenade bollard lights around the basin rim
    const rim = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.72, 0.24), mats.warmGlow);
    rim.position.set(YAS_BASIN.x + ux * (radius + 3.0), 0.6, YAS_BASIN.z + uz * (radius + 3.0));
    piers.add(rim);
  }
  // Ring of warm rim bollards every ~30 degrees
  for (let k = 0; k < 12; k++) {
    const a = (k / 12) * Math.PI * 2 + 0.26;
    const b = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.72, 0.24), mats.warmGlow);
    b.position.set(YAS_BASIN.x + Math.cos(a) * (radius + 3.0), 0.6, YAS_BASIN.z + Math.sin(a) * (radius + 3.0));
    piers.add(b);
  }
  group.add(piers);
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 3. Stadium floodlight masts around the lap
// ---------------------------------------------------------------------------------------------------------

const FLOODLIGHT_SPOTS: readonly { s: number; side: -1 | 1 }[] = [
  { s: 70, side: 1 },
  { s: 420, side: -1 },
  { s: 780, side: 1 },
  { s: 1150, side: -1 },
  { s: 1460, side: 1 },
  { s: 1900, side: -1 },
  { s: 2350, side: 1 },
  { s: 2720, side: -1 },
  { s: 3080, side: 1 },
  { s: 3560, side: -1 },
  { s: 3980, side: 1 },
  { s: 4380, side: -1 },
  { s: 4740, side: 1 },
  { s: 5100, side: -1 },
];

function buildFloodlightTowers(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "YasMarina_Floodlights";
  const poleH = 34;
  const placed: { x: number; z: number; ax: number; az: number; f: Frame2D }[] = [];
  for (const spot of FLOODLIGHT_SPOTS) {
    const pose = sideFrame(track, spot.s, spot.side, 11);
    const clear = footprintClearance(pts, pose.x, pose.z, pose.ax, pose.az, 3.2, 3.2);
    if (clear < YAS_SAFETY_CLEARANCE_M + 1) continue;
    placed.push({ x: pose.x, z: pose.z, ax: pose.ax, az: pose.az, f: pose });
  }
  if (!placed.length) return group;

  const poleGeo = new THREE.CylinderGeometry(0.3, 0.52, poleH, 8);
  const headGeo = new THREE.BoxGeometry(5.2, 2.8, 0.8);
  const lampGeo = new THREE.BoxGeometry(4.6, 2.2, 0.16);
  const poles = new THREE.InstancedMesh(poleGeo, mats.lampPole, placed.length);
  const heads = new THREE.InstancedMesh(headGeo, mats.darkSteel, placed.length);
  const lamps = new THREE.InstancedMesh(lampGeo, mats.lamp, placed.length);
  const dummy = new THREE.Object3D();
  placed.forEach((p, i) => {
    dummy.position.set(p.x, poleH * 0.5, p.z);
    dummy.rotation.set(0, 0, 0);
    dummy.updateMatrix();
    poles.setMatrixAt(i, dummy.matrix);
    // Aim the head at the road beside the mast, 25 m down the road: lamp bank faces the track, tilted down
    const aim = new THREE.Vector3(p.f.x, 0, p.f.z);
    dummy.position.set(p.x, poleH - 0.6, p.z);
    dummy.lookAt(aim);
    dummy.updateMatrix();
    heads.setMatrixAt(i, dummy.matrix);
    dummy.translateZ(0.42);
    dummy.translateY(-0.05);
    dummy.updateMatrix();
    lamps.setMatrixAt(i, dummy.matrix);
  });
  poles.instanceMatrix.needsUpdate = true;
  heads.instanceMatrix.needsUpdate = true;
  lamps.instanceMatrix.needsUpdate = true;
  poles.computeBoundingSphere();
  heads.computeBoundingSphere();
  lamps.computeBoundingSphere();
  poles.name = "FloodlightPoles";
  heads.name = "FloodlightHeads";
  lamps.name = "FloodlightLamps";
  group.add(poles, heads, lamps);
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 4. Grandstands and the pit building
// ---------------------------------------------------------------------------------------------------------

interface StandSpec {
  name: string;
  sCentre: number;
  sFrom: number;
  sTo: number;
  side: -1 | 1;
  frontClear: number;
  length: number;
  depth: number;
  height: number;
  tiers: number;
  accent: THREE.MeshStandardMaterial;
}

/**
 * A tiered grandstand with a lit canopy: local +X runs away from the track (tiers rise with +X), the stand is
 * centred on the origin and extends ±length/2 along local Z.
 */
function buildGrandstand(spec: StandSpec, pose: { x: number; z: number; ax: number; az: number }, mats: Materials): THREE.Group {
  const g = new THREE.Group();
  g.name = spec.name;
  setFrame(g, pose.x, 0, pose.z, pose.ax, pose.az);
  const { depth, length, height, tiers } = spec;
  const tierDepth = depth / tiers;
  const stepH = height / tiers;
  for (let k = 0; k < tiers; k++) {
    const tier = new THREE.Mesh(new THREE.BoxGeometry(tierDepth, stepH * (k + 1), length), mats.crowd);
    tier.position.set(tierDepth * (k + 0.5), (stepH * (k + 1)) * 0.5, 0);
    g.add(tier);
  }
  // Back wall
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.8, height + 1.2, length), mats.concrete);
  back.position.set(depth + 0.4, (height + 1.2) * 0.5, 0);
  g.add(back);
  // Canopy roof, tilted down toward the track, and its glowing front fascia
  const roof = new THREE.Mesh(new THREE.BoxGeometry(depth + 3.0, 0.34, length + 1.6), mats.canopy);
  roof.position.set(depth * 0.5 - 0.3, height + 3.0, 0);
  roof.rotation.z = 0.085;
  g.add(roof);
  const fascia = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.42, length + 1.6), spec.accent);
  fascia.position.set(-1.6, height + 2.35, 0);
  g.add(fascia);
  for (const side of [-1, 1]) {
    const edge = new THREE.Mesh(new THREE.BoxGeometry(depth + 3.0, 0.14, 0.22), spec.accent);
    edge.position.set(depth * 0.5 - 0.3, height + 3.0 - depth * 0.5 * 0.085 + 0.12, side * (length * 0.5 + 0.82));
    edge.rotation.z = 0.085;
    g.add(edge);
  }
  // Canopy support columns along the back and front edge
  const colCount = Math.max(3, Math.round(length / 16));
  const colGeo = new THREE.BoxGeometry(0.5, height + 2.9, 0.5);
  for (let i = 0; i < colCount; i++) {
    const z = ((i + 0.5) / colCount - 0.5) * length;
    const backCol = new THREE.Mesh(colGeo, mats.darkSteel);
    backCol.position.set(depth - 0.6, (height + 2.9) * 0.5, z);
    g.add(backCol);
    const frontCol = new THREE.Mesh(new THREE.BoxGeometry(0.36, height + 1.7, 0.36), mats.steel);
    frontCol.position.set(0.25, (height + 1.7) * 0.5, z);
    g.add(frontCol);
  }
  // One draw call per material for the whole stand (tiers, columns, roof, accent strips)
  mergeGroup(g, `${spec.name}_merged`);
  return g;
}

/** Long building along the straight between two samples on one side (pit building / main grandstand) */
function straightSidePose(track: BuiltTrackData, sFrom: number, sTo: number, side: -1 | 1, frontClear: number) {
  const fa = sideFrame(track, sFrom, side, frontClear);
  const fb = sideFrame(track, sTo, side, frontClear);
  const dx = fb.x - fa.x;
  const dz = fb.z - fa.z;
  const length = Math.hypot(dx, dz);
  const pose = sideFrame(track, (sFrom + sTo) * 0.5, side, frontClear);
  return { x: (fa.x + fb.x) * 0.5, z: (fa.z + fb.z) * 0.5, ax: pose.ax, az: pose.az, length, pose };
}

function buildPitBuilding(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group | null {
  const span = straightSidePose(track, 78, 318, 1, 9.5);
  const depth = 15;
  const halfAcross = depth * 0.5;
  const centreX = span.x + span.ax * halfAcross;
  const centreZ = span.z + span.az * halfAcross;
  // Footprint: front at the pose line, building extends `depth` away from the track
  const clear = footprintClearance(pts, centreX, centreZ, span.ax, span.az, halfAcross, span.length * 0.5);
  if (clear < YAS_SAFETY_CLEARANCE_M) return null;
  const g = new THREE.Group();
  g.name = "YasMarina_PitBuilding";
  setFrame(g, span.x, 0, span.z, span.ax, span.az);
  // Lower garage block (front face carries the garages fasciated texture)
  const lower = new THREE.Mesh(new THREE.BoxGeometry(depth, 7.2, span.length), mats.pitFascia);
  lower.position.set(depth * 0.5, 3.6, 0);
  g.add(lower);
  // Upper hospitality block with dark glass and a lit fascia
  const upper = new THREE.Mesh(new THREE.BoxGeometry(depth - 1.6, 4.8, span.length - 8), mats.glassDark);
  upper.position.set(depth * 0.5, 9.2, 0);
  g.add(upper);
  const glassBand = new THREE.Mesh(new THREE.BoxGeometry(0.25, 2.0, span.length - 14), mats.warmGlow);
  glassBand.position.set(0.15, 9.3, 0);
  g.add(glassBand);
  const roofSlab = new THREE.Mesh(new THREE.BoxGeometry(depth + 1.2, 0.5, span.length + 2), mats.canopy);
  roofSlab.position.set(depth * 0.5, 12.05, 0);
  g.add(roofSlab);
  const roofEdge = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.3, span.length + 2), mats.cyanGlow);
  roofEdge.position.set(-0.4, 12.25, 0);
  g.add(roofEdge);
  // Roof solar / shading ribs
  for (let z = -span.length * 0.5 + 10; z < span.length * 0.5 - 6; z += 18) {
    const rib = new THREE.Mesh(new THREE.BoxGeometry(depth + 1.0, 0.6, 1.4), mats.darkSteel);
    rib.position.set(depth * 0.5, 12.5, z);
    g.add(rib);
  }
  // A small control tower at the south end
  const tower = new THREE.Mesh(new THREE.BoxGeometry(6, 17, 6), mats.darkSteel);
  tower.position.set(depth * 0.55, 8.5, span.length * 0.5 - 4);
  g.add(tower);
  const towerGlass = new THREE.Mesh(new THREE.BoxGeometry(6.4, 2.4, 6.4), mats.cyanGlow);
  towerGlass.position.set(depth * 0.55, 16.4, span.length * 0.5 - 4);
  g.add(towerGlass);
  mergeGroup(g, "YasMarina_PitBuilding_merged");
  return g;
}

function buildGrandstands(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "YasMarina_Grandstands";

  // Main Grandstand: opposite the pits along the Start/Finish straight (left side of the straight)
  {
    const span = straightSidePose(track, 84, 312, -1, 9.5);
    const spec: StandSpec = {
      name: "YasMarina_MainGrandstand",
      sCentre: 198,
      sFrom: 84,
      sTo: 312,
      side: -1,
      frontClear: 9.5,
      length: span.length,
      depth: 17,
      height: 15,
      tiers: 6,
      accent: mats.cyanGlow,
    };
    const centreX = span.x + span.ax * (spec.depth * 0.5);
    const centreZ = span.z + span.az * (spec.depth * 0.5);
    if (footprintClearance(pts, centreX, centreZ, span.ax, span.az, spec.depth * 0.5, span.length * 0.5) >= YAS_SAFETY_CLEARANCE_M) {
      group.add(buildGrandstand(spec, { x: span.x, z: span.z, ax: span.ax, az: span.az }, mats));
    }
  }

  // North Grandstand at the Turn 5 hairpin (outside of the left-hander = right side)
  {
    const spec: StandSpec = {
      name: "YasMarina_NorthGrandstand",
      sCentre: 1452,
      sFrom: 1408,
      sTo: 1496,
      side: 1,
      frontClear: 8.5,
      length: 62,
      depth: 19,
      height: 14,
      tiers: 5,
      accent: mats.magentaGlow,
    };
    const pose = sideFrame(track, spec.sCentre, spec.side, spec.frontClear);
    const centreX = pose.x + pose.ax * (spec.depth * 0.5);
    const centreZ = pose.z + pose.az * (spec.depth * 0.5);
    if (footprintClearance(pts, centreX, centreZ, pose.ax, pose.az, spec.depth * 0.5, spec.length * 0.5) >= YAS_SAFETY_CLEARANCE_M) {
      group.add(buildGrandstand(spec, { x: pose.x, z: pose.z, ax: pose.ax, az: pose.az }, mats));
    }
  }

  // West Grandstand at the Turn 6–8 chicane: try the outside of Turn 8 first, then either side at the chicane
  {
    const candidates: { s: number; side: -1 | 1; accent: THREE.MeshStandardMaterial }[] = [
      { s: 2830, side: -1, accent: mats.blueGlow },
      { s: 2860, side: 1, accent: mats.blueGlow },
      { s: 2705, side: -1, accent: mats.blueGlow },
      { s: 2705, side: 1, accent: mats.blueGlow },
    ];
    for (const c of candidates) {
      const spec: StandSpec = {
        name: "YasMarina_WestGrandstand",
        sCentre: c.s,
        sFrom: c.s - 30,
        sTo: c.s + 30,
        side: c.side,
        frontClear: 8.5,
        length: 52,
        depth: 17,
        height: 12.5,
        tiers: 5,
        accent: c.accent,
      };
      const pose = sideFrame(track, spec.sCentre, spec.side, spec.frontClear);
      const centreX = pose.x + pose.ax * (spec.depth * 0.5);
      const centreZ = pose.z + pose.az * (spec.depth * 0.5);
      if (footprintClearance(pts, centreX, centreZ, pose.ax, pose.az, spec.depth * 0.5, spec.length * 0.5) >= YAS_SAFETY_CLEARANCE_M) {
        group.add(buildGrandstand(spec, { x: pose.x, z: pose.z, ax: pose.ax, az: pose.az }, mats));
        break;
      }
    }
  }
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 5. Date palms (instanced)
// ---------------------------------------------------------------------------------------------------------

function buildPalms(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "YasMarina_Palms";
  const positions: { x: number; z: number; scale: number; rot: number }[] = [];
  const clearance = minPointDistance(pts, YAS_BASIN.x, YAS_BASIN.z);
  const basinR = Math.max(18, Math.min(YAS_BASIN.radius, clearance - 5));
  const add = (x: number, z: number, scale = 1) => {
    if (minPointDistance(pts, x, z) < 2.6) return;
    // keep out of the water basin itself
    if (Math.hypot(x - YAS_BASIN.x, z - YAS_BASIN.z) < basinR + 2.2) return;
    if (positions.some((p) => Math.hypot(p.x - x, p.z - z) < 3.4)) return;
    positions.push({ x, z, scale, rot: (x * 7.13 + z * 3.71) % (Math.PI * 2) });
  };
  // Promenade around the marina basin (just outside the stone rim)
  for (let k = 0; k < 20; k++) {
    const a = (k / 20) * Math.PI * 2 + 0.11;
    const r = basinR + 4.6;
    add(YAS_BASIN.x + Math.cos(a) * r, YAS_BASIN.z + Math.sin(a) * r, 0.9 + ((k * 37) % 10) * 0.03);
  }
  // Paddock / main straight promenade: between the barrier and the stands on both sides
  for (let s = 44; s <= 352; s += 22) {
    for (const side of [-1, 1] as const) {
      const pose = sideFrame(track, s, side, 4.6);
      add(pose.x, pose.z, 0.95 + ((Math.round(s) * 13) % 7) * 0.03);
    }
  }
  // Hotel section promenade (both sides of the straight between Turns 13 and 14)
  for (let s = 4400; s <= 4940; s += 28) {
    for (const side of [-1, 1] as const) {
      const pose = sideFrame(track, s, side, 4.4);
      add(pose.x, pose.z, 0.9 + ((Math.round(s) * 7) % 9) * 0.03);
    }
  }
  // Scattered along the run to Marsa Corner and the back straight
  for (let s = 1800; s <= 3540; s += 70) {
    const side: -1 | 1 = Math.round(s / 70) % 2 === 0 ? -1 : 1;
    const pose = sideFrame(track, s, side, 5.2);
    add(pose.x, pose.z, 1.0);
  }
  if (!positions.length) return group;

  const trunkGeo = new THREE.CylinderGeometry(0.16, 0.3, 4.4, 6);
  const crownGeo = new THREE.IcosahedronGeometry(1.55, 0);
  const trunks = new THREE.InstancedMesh(trunkGeo, mats.trunk, positions.length);
  const crowns = new THREE.InstancedMesh(crownGeo, mats.frond, positions.length);
  const dummy = new THREE.Object3D();
  positions.forEach((p, i) => {
    dummy.position.set(p.x, 2.2 * p.scale, p.z);
    dummy.rotation.set(0, p.rot, 0);
    dummy.scale.setScalar(p.scale);
    dummy.updateMatrix();
    trunks.setMatrixAt(i, dummy.matrix);
    dummy.position.set(p.x, 4.9 * p.scale, p.z);
    dummy.rotation.set(0, p.rot, 0);
    dummy.scale.set(p.scale, p.scale * 0.62, p.scale);
    dummy.updateMatrix();
    crowns.setMatrixAt(i, dummy.matrix);
  });
  trunks.instanceMatrix.needsUpdate = true;
  crowns.instanceMatrix.needsUpdate = true;
  trunks.computeBoundingSphere();
  crowns.computeBoundingSphere();
  trunks.name = "PalmTrunks";
  crowns.name = "PalmCrowns";
  group.add(trunks, crowns);
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 6. Distant lit skyline / Abu Dhabi towers
// ---------------------------------------------------------------------------------------------------------

function buildSkyline(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "YasMarina_Skyline";
  // Deterministic scatter far outside the lap (well away from the corridor), built as 3 instanced styles
  const styles = [
    { palette: ["#fde68a", "#fef3c7", "#e0f2fe"], lit: 0.5, seed: 101, scale: 1.0 },
    { palette: ["#7dd3fc", "#bae6fd", "#fef9c3"], lit: 0.45, seed: 202, scale: 1.25 },
    { palette: ["#f9a8d4", "#c4b5fd", "#fde68a"], lit: 0.4, seed: 303, scale: 0.85 },
  ] as const;
  const dummy = new THREE.Object3D();
  // Clusters: (centre x, centre z, radius, count) in the far mid-distance around Abu Dhabi's Yas Island
  const clusters: readonly [number, number, number, number][] = [
    [430, 260, 190, 7],
    [160, 880, 180, 6],
    [-620, 520, 190, 5],
    [180, -420, 170, 5],
    [-520, -300, 170, 4],
  ];
  let s = 987654321;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const towerGeo = new THREE.BoxGeometry(1, 1, 1);
  styles.forEach((style, si) => {
    const tex = towerWindowTexture(style.palette, style.lit, style.seed);
    const mat = new THREE.MeshStandardMaterial({
      color: tex ? 0xffffff : 0x2a3a55,
      map: tex ?? null,
      emissive: new THREE.Color(0xffffff),
      emissiveMap: tex ?? null,
      emissiveIntensity: tex ? 0.8 : 0.2,
      roughness: 0.45,
      metalness: 0.3,
    });
    const per = clusters.reduce((n, c) => n + Math.ceil(c[3] / 3), 0);
    const inst = new THREE.InstancedMesh(towerGeo, mat, per);
    inst.name = `SkylineTowers_${si}`;
    let k = 0;
    for (const [cx, cz, cr, count] of clusters) {
      const n = Math.ceil(count / 3);
      for (let j = 0; j < n; j++) {
        let x = cx;
        let z = cz;
        // a handful of tries to stay far from the barrier corridor
        for (let attempt = 0; attempt < 8; attempt++) {
          const a = rnd() * Math.PI * 2;
          const r = cr * (0.3 + rnd() * 0.7);
          x = cx + Math.cos(a) * r;
          z = cz + Math.sin(a) * r;
          if (minPointDistance(pts, x, z) > 110) break;
        }
        const h = (48 + rnd() * 70) * style.scale;
        const w = (16 + rnd() * 14) * style.scale;
        const d = (15 + rnd() * 12) * style.scale;
        dummy.position.set(x, h * 0.5, z);
        dummy.rotation.set(0, rnd() * Math.PI, 0);
        dummy.scale.set(w, h, d);
        dummy.updateMatrix();
        inst.setMatrixAt(k++, dummy.matrix);
      }
    }
    inst.count = k;
    inst.instanceMatrix.needsUpdate = true;
    inst.computeBoundingSphere();
    group.add(inst);
  });
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 7. Ferrari World-inspired red tri-form canopy roof (far distance behind the North / West straights)
// ---------------------------------------------------------------------------------------------------------

/** Yas Marina's far landmark: a huge red tri-form canopy roof standing well away from the circuit (XZ, m) */
export const YAS_FERRARI_WORLD = { x: -520, z: -560 } as const;

function buildFerrariWorldCanopy(mats: Materials, pts: Float64Array): { group: THREE.Group; clearanceM: number } {
  const group = new THREE.Group();
  group.name = "YasMarina_FerrariWorldCanopy";
  const red = new THREE.MeshStandardMaterial({ color: 0xc8102e, emissive: 0x3a0509, emissiveIntensity: 0.55, roughness: 0.38, metalness: 0.35 });
  const redDark = new THREE.MeshStandardMaterial({ color: 0x8f0a1f, roughness: 0.5, metalness: 0.3 });
  const ribWhite = new THREE.MeshStandardMaterial({ color: 0xf2f5f8, roughness: 0.4, metalness: 0.25 });
  const g = new THREE.Group();
  // Central dome hub
  const hub = new THREE.Mesh(new THREE.SphereGeometry(34, 24, 12), red);
  hub.scale.set(1, 0.42, 1);
  hub.position.y = 22;
  g.add(hub);
  const hubRing = new THREE.Mesh(new THREE.CylinderGeometry(35, 36, 3.2, 24), ribWhite);
  hubRing.position.y = 15.2;
  g.add(hubRing);
  // Three radiating swooping roof petals (120 degrees apart)
  const petalGeo = new THREE.ConeGeometry(1, 1, 4, 1);
  for (let k = 0; k < 3; k++) {
    const a = (k / 3) * Math.PI * 2 + 0.35;
    const dirX = Math.cos(a);
    const dirZ = Math.sin(a);
    const petal = new THREE.Mesh(petalGeo, k === 1 ? redDark : red);
    petal.scale.set(52, 16, 78);
    petal.position.set(dirX * 92, 24, dirZ * 92);
    petal.rotation.y = -a + Math.PI / 4;
    g.add(petal);
    // White edge rib along the petal spine
    const rib = new THREE.Mesh(new THREE.BoxGeometry(3.2, 1.6, 132), ribWhite);
    rib.position.set(dirX * 74, 31.5, dirZ * 74);
    rib.rotation.y = Math.PI / 2 - a;
    rib.rotation.x = 0.05;
    g.add(rib);
  }
  g.position.set(YAS_FERRARI_WORLD.x, 0, YAS_FERRARI_WORLD.z);
  mergeGroup(g, "FerrariWorldCanopy_merged");
  g.name = "FerrariWorldCanopy";
  group.add(g);
  // Footprint clearance: the canopy's overall radius (~170 m) from any barrier wall point
  const clearanceM = minPointDistance(pts, YAS_FERRARI_WORLD.x, YAS_FERRARI_WORLD.z) - 170;
  return { group, clearanceM };
}

// ---------------------------------------------------------------------------------------------------------
// 8. Sun Tower: a glowing cylindrical beacon tower near the pit / hotel complex
// ---------------------------------------------------------------------------------------------------------

/** Yas Marina's Sun Tower landmark position (XZ, m) */
export const YAS_SUN_TOWER = { x: 250, z: 380 } as const;

function buildSunTower(mats: Materials, pts: Float64Array): { group: THREE.Group; clearanceM: number } {
  const group = new THREE.Group();
  group.name = "YasMarina_SunTower";
  const g = new THREE.Group();
  g.name = "SunTower";
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(6.4, 8.2, 52, 20), mats.steel);
  shaft.position.y = 26;
  g.add(shaft);
  // Glowing beacon rings up the shaft
  for (let k = 0; k < 5; k++) {
    const ring = new THREE.Mesh(new THREE.CylinderGeometry(7.0, 7.0, 1.6, 20), k % 2 === 0 ? mats.cyanGlow : mats.warmGlow);
    ring.position.y = 12 + k * 9;
    g.add(ring);
  }
  // Flared crown lantern and beacon
  const crown = new THREE.Mesh(new THREE.CylinderGeometry(10.5, 6.8, 6.5, 20), mats.whiteGlow);
  crown.position.y = 54.5;
  g.add(crown);
  const beacon = new THREE.Mesh(new THREE.SphereGeometry(4.2, 16, 12), mats.whiteGlow);
  beacon.position.y = 61.5;
  g.add(beacon);
  const base = new THREE.Mesh(new THREE.CylinderGeometry(13, 14.5, 4.2, 20), mats.darkSteel);
  base.position.y = 2.1;
  g.add(base);
  g.position.set(YAS_SUN_TOWER.x, 0, YAS_SUN_TOWER.z);
  mergeGroup(g, "SunTower_merged");
  g.name = "SunTower";
  group.add(g);
  const clearanceM = minPointDistance(pts, YAS_SUN_TOWER.x, YAS_SUN_TOWER.z) - 14.5;
  return { group, clearanceM };
}

// ---------------------------------------------------------------------------------------------------------
// 9. Overhead gantries / DRS lighting arches (>= 14 m clear over the track)
// ---------------------------------------------------------------------------------------------------------

export const YAS_GANTRY_MIN_CLEARANCE_M = 14;
const YAS_GANTRY_STATIONS: readonly number[] = [210, 1790, 2980, 4020];

function buildGantries(track: BuiltTrackData, mats: Materials, pts: Float64Array): { group: THREE.Group; minHeightOverTrack: number } {
  const group = new THREE.Group();
  group.name = "YasMarina_Gantries";
  let minHeightOverTrack = Infinity;
  for (const st of YAS_GANTRY_STATIONS) {
    const f = frameOf(track.getSampleAtDistance(st));
    const spanL = f.wl + 4.4;
    const spanR = f.wr + 4.4;
    const g = new THREE.Group();
    g.name = `YasMarinaGantry_${st}`;
    const leftAxis = new THREE.Vector3(-f.rx, 0, -f.rz);
    const zAxis = new THREE.Vector3(f.tx, 0, f.tz);
    g.position.set(f.x, f.y, f.z);
    g.setRotationFromMatrix(new THREE.Matrix4().makeBasis(leftAxis, UP, zAxis));
    const width = spanL + spanR + 3.2;
    const midX = (spanL - spanR) * 0.5;
    const deckY = 15.4; // deck 1.6 m thick: lowest point 14.6 m over the road
    const deck = new THREE.Mesh(new THREE.BoxGeometry(width, 1.6, 2.6), mats.darkSteel);
    deck.position.set(midX, deckY, 0);
    deck.name = "YasMarinaGantry_deck";
    g.add(deck);
    // DRS lighting bar: cyan / magenta light strips across the gantry
    for (let k = 0; k < 4; k++) {
      const strip = new THREE.Mesh(new THREE.BoxGeometry(width * 0.86, 0.34, 0.2), k % 2 === 0 ? mats.cyanGlow : mats.magentaGlow);
      strip.position.set(midX, deckY - 0.5, 1.32);
      strip.name = "YasMarinaGantry_bar";
      g.add(strip);
      break;
    }
    const legH = deckY + 1.2;
    for (const lx of [spanL + 1.2, -(spanR + 1.2)] as const) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(1.6, legH, 2.4), mats.concrete);
      leg.position.set(lx, legH * 0.5, 0);
      leg.name = "YasMarinaGantry_leg";
      g.add(leg);
    }
    group.add(g);
    minHeightOverTrack = Math.min(minHeightOverTrack, deckY - 0.8);
    const legClear = Math.min(
      footprintClearance(pts, f.x - f.rx * (spanL + 1.2), f.z - f.rz * (spanL + 1.2), f.rx, f.rz, 0.8, 1.2),
      footprintClearance(pts, f.x + f.rx * (spanR + 1.2), f.z + f.rz * (spanR + 1.2), f.rx, f.rz, 0.8, 1.2)
    );
    if (legClear < 1.0) console.warn("[yas-marina] gantry leg close to barriers at s=", st, legClear.toFixed(2));
  }
  return { group, minHeightOverTrack };
}

// ---------------------------------------------------------------------------------------------------------
// 10. Catch-fence poles & luminous barrier accent strips along the key straights
// ---------------------------------------------------------------------------------------------------------

function buildCatchFence(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "YasMarina_CatchFence";
  const L = track.totalLengthM;
  const ranges: [number, number][] = [
    [30, 320],
    [1770, 2620],
    [4420, 4930],
  ];
  const poles: { x: number; z: number }[] = [];
  for (const [a, b] of ranges) {
    for (let s = a; s <= b; s += 24) {
      for (const side of [-1, 1] as const) {
        const pose = sideFrame(track, s, side, 1.65);
        if (footprintClearance(pts, pose.x, pose.z, pose.ax, pose.az, 0.1, 0.1) < 1.15) continue;
        poles.push({ x: pose.x, z: pose.z });
      }
    }
  }
  if (poles.length) {
    const poleGeo = new THREE.BoxGeometry(0.12, 5.2, 0.12);
    const caps = new THREE.InstancedMesh(poleGeo, mats.lampPole, poles.length);
    const dummy = new THREE.Object3D();
    poles.forEach((p, i) => {
      dummy.position.set(p.x, 2.6, p.z);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      caps.setMatrixAt(i, dummy.matrix);
    });
    caps.instanceMatrix.needsUpdate = true;
    caps.computeBoundingSphere();
    caps.name = "CatchFencePoles";
    group.add(caps);
  }
  // Luminous LED accent strips low behind the barriers (instanced boxes following the straight)
  const strips: { x: number; z: number; yaw: number }[] = [];
  for (const [a, b] of ranges) {
    for (let s = a; s + 9 <= b; s += 10) {
      for (const side of [-1, 1] as const) {
        const pose = sideFrame(track, s + 4.3, side, 2.6);
        if (footprintClearance(pts, pose.x, pose.z, pose.ax, pose.az, 0.06, 4.25) < 1.85) continue;
        strips.push({ x: pose.x, z: pose.z, yaw: Math.atan2(pose.tx, pose.tz) });
      }
    }
  }
  if (strips.length) {
    const stripGeo = new THREE.BoxGeometry(0.1, 0.16, 8.4);
    const inst = new THREE.InstancedMesh(stripGeo, mats.cyanGlow, strips.length);
    const dummy = new THREE.Object3D();
    strips.forEach((p, i) => {
      dummy.position.set(p.x, 1.24, p.z);
      dummy.rotation.set(0, p.yaw, 0);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    });
    inst.instanceMatrix.needsUpdate = true;
    inst.computeBoundingSphere();
    inst.name = "LuminousBarrierStrips";
    group.add(inst);
  }
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 11. Richer hospitality villas & paddock pavilions
// ---------------------------------------------------------------------------------------------------------

function buildHospitality(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "YasMarina_Hospitality";
  const roofGlow = new THREE.MeshStandardMaterial({ color: 0x2a3748, emissive: 0x1b5c8a, emissiveIntensity: 0.8, roughness: 0.45, metalness: 0.3 });
  const villaWall = new THREE.MeshStandardMaterial({ color: 0xe6e2d8, roughness: 0.8, metalness: 0.05 });
  const addVilla = (name: string, s: number, side: -1 | 1, clearance: number) => {
    const pose = sideFrame(track, s, side, clearance);
    const halfAcross = 7;
    const halfAlong = 11;
    const cx = pose.x + pose.ax * halfAcross;
    const cz = pose.z + pose.az * halfAcross;
    if (footprintClearance(pts, cx, cz, pose.ax, pose.az, halfAcross, halfAlong) < YAS_SAFETY_CLEARANCE_M) return;
    const g = new THREE.Group();
    g.name = name;
    setFrame(g, pose.x, 0, pose.z, pose.ax, pose.az);
    const body = new THREE.Mesh(new THREE.BoxGeometry(14, 4.4, 22), villaWall);
    body.position.set(7, 2.2, 0);
    g.add(body);
    const roof = new THREE.Mesh(new THREE.BoxGeometry(16.4, 0.5, 24.4), roofGlow);
    roof.position.set(7, 4.9, 0);
    g.add(roof);
    const win = new THREE.Mesh(new THREE.BoxGeometry(0.25, 1.6, 18), mats.warmGlow);
    win.position.set(0.1, 2.5, 0);
    g.add(win);
    const terrace = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.3, 22), mats.promenade);
    terrace.position.set(-1.8, 0.6, 0);
    g.add(terrace);
    mergeGroup(g, `${name}_merged`);
    g.name = name;
    group.add(g);
  };
  // Paddock pavilions behind the pit building and main grandstand along the start/finish straight
  let idx = 0;
  for (let s = 70; s <= 330; s += 86) {
    addVilla(`YasMarina_Villa_${idx++}`, s, 1, 33);
    addVilla(`YasMarina_Villa_${idx++}`, s, -1, 35);
  }
  // Hospitality villas around the North hairpin and the hotel section
  for (const s of [1410, 1500, 4470, 4700, 4900]) {
    addVilla(`YasMarina_Villa_${idx++}`, s, 1, 30);
  }
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------------------------------------

export interface YasMarinaSceneryInfo {
  group: THREE.Group;
  /** Name → minimum barrier clearance (m) of every placed structure's footprint; the arch is listed with its span */
  clearances: Record<string, number>;
  /** Barrier clearance of the arch legs (m) and the arch crown height over the road (m) */
  archLegClearanceM: number;
  archCrownHeightM: number;
  /** Lowest DRS gantry deck point over the racing surface (m) */
  gantryMinClearanceM: number;
  /** Clearance of the Ferrari World canopy and Sun Tower footprints from the barrier corridor (m) */
  ferrariWorldClearanceM: number;
  sunTowerClearanceM: number;
}

/**
 * Builds the Yas Marina Circuit scenery group for the procedural stand-in scene. The group is positioned in the
 * circuit's world coordinates and is disposed with the scene (`disposeTree`).
 */
export function buildYasMarinaScenery(track: BuiltTrackData): THREE.Group {
  return buildYasMarinaSceneryDetailed(track).group;
}

export function buildYasMarinaSceneryDetailed(track: BuiltTrackData): YasMarinaSceneryInfo {
  const root = new THREE.Group();
  root.name = "YasMarinaScenery";
  const mats = createMaterials();
  const pts = barrierWallPoints(track);
  const clearances: Record<string, number> = {};

  const arch = buildWHotelBridge(track, mats, pts);
  root.add(arch.group);
  const archSample = frameOf(track.getSampleAtDistance(HOTEL_ARCH_S));
  const spanL = archSample.wl + 9;
  const spanR = archSample.wr + 9;
  const leftLeg = footprintClearance(
    pts,
    archSample.x - archSample.rx * spanL,
    archSample.z - archSample.rz * spanL,
    archSample.rx,
    archSample.rz,
    1.6,
    ARCH_DEPTH_M * 0.5 + 2
  );
  const rightLeg = footprintClearance(
    pts,
    archSample.x + archSample.rx * spanR,
    archSample.z + archSample.rz * spanR,
    archSample.rx,
    archSample.rz,
    1.6,
    ARCH_DEPTH_M * 0.5 + 2
  );
  const archLegClearanceM = Math.min(leftLeg, rightLeg);
  clearances["W hotel arch legs"] = archLegClearanceM;
  clearances["W hotel arch crown height"] = arch.topY;

  const basin = buildMarinaBasin(track, mats, pts);
  root.add(basin);
  const basinClearance = Math.min(
    ...Array.from({ length: 24 }, (_, i) => {
      const a = (i / 24) * Math.PI * 2;
      const radius = Math.max(18, Math.min(YAS_BASIN.radius, minPointDistance(pts, YAS_BASIN.x, YAS_BASIN.z) - 5)) + 3.4;
      return minPointDistance(pts, YAS_BASIN.x + Math.cos(a) * radius, YAS_BASIN.z + Math.sin(a) * radius);
    })
  );
  clearances["marina basin rim"] = basinClearance;

  root.add(buildFloodlightTowers(track, mats, pts));
  root.add(buildGrandstands(track, mats, pts));
  const pit = buildPitBuilding(track, mats, pts);
  if (pit) root.add(pit);
  root.add(buildPalms(track, mats, pts));
  root.add(buildSkyline(track, mats, pts));

  // Expanded landmark & trackside set: Ferrari World-inspired red tri-form canopy, Sun Tower beacon, overhead DRS gantries,
  // catch fences with luminous barrier strips and richer hospitality villas.
  const ferrari = buildFerrariWorldCanopy(mats, pts);
  root.add(ferrari.group);
  clearances["Ferrari World canopy footprint"] = ferrari.clearanceM;
  const sun = buildSunTower(mats, pts);
  root.add(sun.group);
  clearances["Sun Tower footprint"] = sun.clearanceM;
  const gantries = buildGantries(track, mats, pts);
  root.add(gantries.group);
  clearances["overhead gantries over the track"] = gantries.minHeightOverTrack;
  root.add(buildCatchFence(track, mats, pts));
  root.add(buildHospitality(track, mats, pts));

  return {
    group: root,
    clearances,
    archLegClearanceM,
    archCrownHeightM: arch.topY,
    gantryMinClearanceM: gantries.minHeightOverTrack,
    ferrariWorldClearanceM: ferrari.clearanceM,
    sunTowerClearanceM: sun.clearanceM,
  };
}
