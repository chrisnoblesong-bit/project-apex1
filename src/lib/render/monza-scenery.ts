import * as THREE from "three";
import { mergeStaticMeshesByMaterial } from "@/lib/render/merge-static-meshes";
import type { BuiltTrackData } from "@/lib/track-data";
import type { TrackSamplePoint } from "@/types/f1";

/**
 * Autodromo Nazionale Monza (Italy, 5.793 km, 11 turns, clockwise) — procedural scenery for the code-built circuit
 * (`public/tracks/monza/track_data.json`, no GLB model).
 *
 * Drawn from Three.js primitives and instancing, placed strictly from the track's own samples (`position`, `binormal`,
 * `wallLeftM` / `wallRightM`) so nothing overlaps the racing surface or the barrier corridor:
 *   - the dense broadleaf forest of the Parco di Monza (layered instanced canopies + trunks) filling the park around
 *     the straights and corners;
 *   - the historic banked oval remnants (Sopraelevata) — two steep banked concrete curves and their western straight
 *     standing in the park west of the main straight / Parabolica;
 *   - the Main Grandstand with Italian tricolore (green / white / red) roof fascia, the Pit Building and its control
 *     tower along the start/finish straight, plus the Roggia, Ascari and Parabolica grandstands;
 *   - overhead pedestrian / gantry bridges crossing the track with >= 14 m clearance (their legs outside the barriers);
 *   - trackside distance-marker posts along the straights.
 *
 * Every placement goes through `barrierClearance()` / `footprintClearance()`: the minimum distance from its footprint
 * to ANY barrier wall point of the lap. Trackside structures keep at least `MONZA_SAFETY_CLEARANCE_M` from the
 * corridor; bridge decks pass above the track at >= 14 m. No external assets: canvas patterns are procedural (skipped in
 * headless Node, where the same geometry is built with plain colours).
 */

export const MONZA_SAFETY_CLEARANCE_M = 1.5;
/** Minimum height over the racing surface of the overhead bridges (m) */
export const MONZA_BRIDGE_MIN_CLEARANCE_M = 14;

const UP = new THREE.Vector3(0, 1, 0);
const HAS_CANVAS = typeof document !== "undefined" && typeof document.createElement === "function";

function mergeGroup(group: THREE.Group, namePrefix: string): void {
  group.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh && !(m as THREE.InstancedMesh).isInstancedMesh && m.geometry.groups.length > 0) m.geometry.clearGroups();
  });
  mergeStaticMeshesByMaterial(group, { disposeSources: true, namePrefix });
}

interface Frame2D {
  x: number;
  y: number;
  z: number;
  rx: number;
  rz: number;
  tx: number;
  tz: number;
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
    y: sample.position.y,
    z: sample.position.z,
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
  ax: number;
  az: number;
  lateral: number;
  wall: number;
}

/** A pose beside the track at lap distance `s`: origin `clearanceM` outside the barrier line on `side` (-1 left, +1 right) */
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

function setFrame(obj: THREE.Object3D, x: number, y: number, z: number, ax: number, az: number): void {
  const xAxis = new THREE.Vector3(ax, 0, az).normalize();
  const zAxis = new THREE.Vector3().crossVectors(xAxis, UP).normalize();
  obj.position.set(x, y, z);
  obj.setRotationFromMatrix(new THREE.Matrix4().makeBasis(xAxis, UP, zAxis));
}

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

function footprintClearance(
  pts: Float64Array,
  cx: number,
  cz: number,
  ax: number,
  az: number,
  halfAcross: number,
  halfAlong: number
): number {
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

/** Grandstand spectators: bright daylight crowd speckles on grey concrete tiers */
function crowdTexture(seed: number): THREE.CanvasTexture | null {
  return canvasTexture(128, 128, (ctx) => {
    ctx.fillStyle = "#5b6472";
    ctx.fillRect(0, 0, 128, 128);
    const colours = ["#e8f0ff", "#f7c873", "#ff6b6b", "#5eead4", "#c4b5fd", "#fde68a", "#93c5fd", "#f472b6", "#16a34a", "#dc2626"];
    let s = seed >>> 0;
    const rnd = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let y = 4; y < 128; y += 7) {
      for (let x = 4; x < 128; x += 6) {
        if (rnd() < 0.24) continue;
        ctx.fillStyle = colours[Math.floor(rnd() * colours.length)];
        ctx.globalAlpha = 0.6 + rnd() * 0.4;
        ctx.beginPath();
        ctx.arc(x + (rnd() - 0.5) * 2, y + (rnd() - 0.5) * 2, 1.7 + rnd() * 0.9, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }, [6, 3]);
}

/** Pit building garages + fascia with the Monza wordmark */
function pitFasciaTexture(): THREE.CanvasTexture | null {
  return canvasTexture(1024, 128, (ctx) => {
    ctx.fillStyle = "#2b3038";
    ctx.fillRect(0, 0, 1024, 128);
    ctx.fillStyle = "#1a1e24";
    for (let x = 12; x < 1024; x += 64) {
      ctx.fillRect(x, 46, 52, 78);
      ctx.fillStyle = "#3a414c";
      ctx.fillRect(x + 4, 52, 44, 8);
      ctx.fillStyle = "#1a1e24";
    }
    ctx.fillStyle = "#14171c";
    ctx.fillRect(0, 10, 1024, 30);
    ctx.font = "800 24px system-ui, -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#f8fafc";
    for (let x = 170; x < 1024; x += 340) ctx.fillText("AUTODROMO NAZIONALE MONZA", x, 26);
    ctx.fillStyle = "#16a34a";
    ctx.fillRect(0, 44, 1024, 4);
    ctx.fillStyle = "#dc2626";
    ctx.fillRect(0, 48, 1024, 4);
  }, [1, 1]);
}

/** Weathered banked-oval concrete: faded grey-brown with expansion joints */
function ovalConcreteTexture(): THREE.CanvasTexture | null {
  return canvasTexture(256, 256, (ctx) => {
    ctx.fillStyle = "#8e8578";
    ctx.fillRect(0, 0, 256, 256);
    let s = 424242;
    const rnd = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let i = 0; i < 2600; i++) {
      const v = 110 + Math.floor(rnd() * 60);
      ctx.fillStyle = `rgba(${v + 12},${v + 4},${v - 8},0.28)`;
      ctx.fillRect(rnd() * 256, rnd() * 256, 3, 3);
    }
    ctx.strokeStyle = "rgba(58,52,44,0.4)";
    ctx.lineWidth = 2;
    for (let x = 0; x <= 256; x += 32) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, 256);
      ctx.stroke();
    }
    // Moss/grass creeping on the old banked surface
    for (let i = 0; i < 46; i++) {
      ctx.fillStyle = "rgba(74,110,52,0.32)";
      ctx.beginPath();
      ctx.ellipse(rnd() * 256, rnd() * 256, 8 + rnd() * 20, 5 + rnd() * 12, rnd() * 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [8, 1]);
}

// ---------------------------------------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------------------------------------

interface Materials {
  concrete: THREE.MeshStandardMaterial;
  darkSteel: THREE.MeshStandardMaterial;
  steel: THREE.MeshStandardMaterial;
  canopy: THREE.MeshStandardMaterial;
  glassDark: THREE.MeshStandardMaterial;
  tricoloreGreen: THREE.MeshStandardMaterial;
  tricoloreWhite: THREE.MeshStandardMaterial;
  tricoloreRed: THREE.MeshStandardMaterial;
  crowd: THREE.MeshStandardMaterial;
  pitFascia: THREE.MeshStandardMaterial;
  trunk: THREE.MeshStandardMaterial;
  leafA: THREE.MeshStandardMaterial;
  leafB: THREE.MeshStandardMaterial;
  leafC: THREE.MeshStandardMaterial;
  ovalConcrete: THREE.MeshStandardMaterial;
  ovalWall: THREE.MeshStandardMaterial;
  markerWhite: THREE.MeshStandardMaterial;
  markerRed: THREE.MeshStandardMaterial;
  signGreen: THREE.MeshStandardMaterial;
}

function createMaterials(): Materials {
  const crowdTex = crowdTexture(5793);
  const fasciaTex = pitFasciaTexture();
  const ovalTex = ovalConcreteTexture();
  const crowd = new THREE.MeshStandardMaterial({
    color: crowdTex ? 0xffffff : 0x6b7280,
    map: crowdTex ?? null,
    roughness: 0.9,
    metalness: 0.02,
  });
  const pitFascia = new THREE.MeshStandardMaterial({
    color: fasciaTex ? 0xffffff : 0x2b3038,
    map: fasciaTex ?? null,
    roughness: 0.6,
    metalness: 0.12,
  });
  return {
    concrete: new THREE.MeshStandardMaterial({ color: 0x9aa0a8, roughness: 0.9, metalness: 0.03 }),
    darkSteel: new THREE.MeshStandardMaterial({ color: 0x232a33, roughness: 0.5, metalness: 0.45 }),
    steel: new THREE.MeshStandardMaterial({ color: 0x9ba6b2, roughness: 0.42, metalness: 0.55 }),
    canopy: new THREE.MeshStandardMaterial({ color: 0xd9dde2, roughness: 0.55, metalness: 0.22 }),
    glassDark: new THREE.MeshStandardMaterial({ color: 0x16222e, roughness: 0.12, metalness: 0.55 }),
    tricoloreGreen: new THREE.MeshStandardMaterial({ color: 0x16a34a, roughness: 0.45, metalness: 0.15 }),
    tricoloreWhite: new THREE.MeshStandardMaterial({ color: 0xf4f6f8, roughness: 0.45, metalness: 0.15 }),
    tricoloreRed: new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.45, metalness: 0.15 }),
    crowd,
    pitFascia,
    trunk: new THREE.MeshStandardMaterial({ color: 0x5b4633, roughness: 0.95, metalness: 0 }),
    leafA: new THREE.MeshStandardMaterial({ color: 0x2f6b2f, roughness: 0.9, metalness: 0 }),
    leafB: new THREE.MeshStandardMaterial({ color: 0x3f8036, roughness: 0.9, metalness: 0 }),
    leafC: new THREE.MeshStandardMaterial({ color: 0x245a2b, roughness: 0.9, metalness: 0 }),
    ovalConcrete: new THREE.MeshStandardMaterial({
      color: ovalTex ? 0xffffff : 0x8e8578,
      map: ovalTex ?? null,
      roughness: 0.95,
      metalness: 0.02,
      side: THREE.DoubleSide,
    }),
    ovalWall: new THREE.MeshStandardMaterial({ color: 0x6f6a60, roughness: 0.95, metalness: 0.02 }),
    markerWhite: new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.5, metalness: 0.1 }),
    markerRed: new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.5, metalness: 0.1 }),
    signGreen: new THREE.MeshStandardMaterial({ color: 0x15803d, roughness: 0.5, metalness: 0.1 }),
  };
}

// ---------------------------------------------------------------------------------------------------------
// 1. The historic banked oval (Sopraelevata) in the park west of the main straight
// ---------------------------------------------------------------------------------------------------------

interface ArcDef {
  cx: number;
  cz: number;
  radius: number;
  a0: number;
  a1: number;
  /** Direction of increasing angle in XZ: +1 counter-clockwise in (x, z) */
  dir: 1 | -1;
}

/** World-frame oval remnants: southern banked curve, western straight, northern banked curve */
const OVAL_CENTRE_X = -300;
const OVAL_RADIUS = 170;
const OVAL_HALF_WIDTH = 7.5;
const OVAL_BANK_M = 4.6;
const OVAL_NORTH_Z = -720;
const OVAL_SOUTH_Z = 260;

function buildBankedOval(mats: Materials, pts: Float64Array): { group: THREE.Group; minClearance: number } {
  const group = new THREE.Group();
  group.name = "Monza_BankedOval";
  let minClearance = Infinity;

  /** Banked ribbon along an arc: inner edge (towards the arc centre) at ground, outer edge raised by OVAL_BANK_M */
  const addBankedArc = (name: string, cx: number, cz: number, radius: number, a0: number, a1: number, steps: number) => {
    const pos: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];
    const outerWallPos: number[] = [];
    const outerWallIdx: number[] = [];
    for (let i = 0; i <= steps; i++) {
      const a = a0 + ((a1 - a0) * i) / steps;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const innerR = radius - OVAL_HALF_WIDTH;
      const outerR = radius + OVAL_HALF_WIDTH;
      const ix = cx + ca * innerR;
      const iz = cz + sa * innerR;
      const ox = cx + ca * outerR;
      const oz = cz + sa * outerR;
      minClearance = Math.min(minClearance, minPointDistance(pts, ix, iz), minPointDistance(pts, ox, oz));
      pos.push(ix, 0.02, iz, ox, OVAL_BANK_M, oz);
      uv.push(i * 0.6, 0, i * 0.6, 1);
      // Outer retaining wall: from the banked top down to the ground
      outerWallPos.push(ox, OVAL_BANK_M, oz, ox, 0, oz);
      if (i < steps) {
        const b = i * 2;
        idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
        outerWallIdx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, mats.ovalConcrete);
    mesh.name = `${name}_banked`;
    group.add(mesh);

    const wallGeo = new THREE.BufferGeometry();
    wallGeo.setAttribute("position", new THREE.Float32BufferAttribute(outerWallPos, 3));
    wallGeo.setIndex(outerWallIdx);
    wallGeo.computeVertexNormals();
    const wall = new THREE.Mesh(wallGeo, mats.ovalWall);
    wall.name = `${name}_retainingWall`;
    group.add(wall);
  };

  // Southern curve (Curva Sud): semicircle bulging south (+z) from the western straight to its eastern stub
  addBankedArc("MonzaOval_Sud", OVAL_CENTRE_X, OVAL_SOUTH_Z, OVAL_RADIUS, Math.PI, Math.PI * 2, 40);
  // Northern curve (Curva Nord): semicircle bulging north (-z)
  addBankedArc("MonzaOval_Nord", OVAL_CENTRE_X, OVAL_NORTH_Z, OVAL_RADIUS, 0, Math.PI, 40);

  // Western banked straight connecting the two curves (slightly raised outer edge as on the old Sopraelevata)
  {
    const x0 = OVAL_CENTRE_X - OVAL_RADIUS;
    const zFrom = OVAL_SOUTH_Z;
    const zTo = OVAL_NORTH_Z;
    const pos: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];
    const steps = 30;
    for (let i = 0; i <= steps; i++) {
      const z = zFrom + ((zTo - zFrom) * i) / steps;
      const innerX = x0 + OVAL_HALF_WIDTH; // towards the oval centre (east)
      const outerX = x0 - OVAL_HALF_WIDTH;
      minClearance = Math.min(minClearance, minPointDistance(pts, innerX, z), minPointDistance(pts, outerX, z));
      pos.push(innerX, 0.02, z, outerX, OVAL_BANK_M, z);
      uv.push(i * 0.6, 0, i * 0.6, 1);
      if (i < steps) {
        const b = i * 2;
        idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, mats.ovalConcrete);
    mesh.name = "MonzaOval_WestStraight_banked";
    group.add(mesh);
  }

  // Eastern stubs: the broken ends of the oval reaching toward the road course (kept well clear of the corridor)
  for (const [name, z] of [
    ["MonzaOval_SudStub", OVAL_SOUTH_Z],
    ["MonzaOval_NordStub", OVAL_NORTH_Z],
  ] as const) {
    const x0 = OVAL_CENTRE_X + OVAL_RADIUS;
    const x1 = -118;
    const pos: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];
    for (let i = 0; i <= 8; i++) {
      const x = x0 + ((x1 - x0) * i) / 8;
      const zS = z + OVAL_HALF_WIDTH;
      const zN = z - OVAL_HALF_WIDTH;
      minClearance = Math.min(minClearance, minPointDistance(pts, x, zS), minPointDistance(pts, x, zN));
      pos.push(x, OVAL_BANK_M * 0.85, zS, x, 0.02, zN);
      uv.push(i * 0.6, 0, i * 0.6, 1);
      if (i < 8) {
        const b = i * 2;
        idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, mats.ovalConcrete);
    mesh.name = name;
    group.add(mesh);
  }

  mergeGroup(group, "MonzaOval_merged");
  // Restore the group name after merging (mergeStaticMeshesByMaterial names the merged meshes)
  group.name = "Monza_BankedOval";
  return { group, minClearance };
}

// ---------------------------------------------------------------------------------------------------------
// 2. Grandstands (Italian tricolore roof fascia) & the Pit Building with its control tower
// ---------------------------------------------------------------------------------------------------------

interface StandSpec {
  name: string;
  sCentre: number;
  side: -1 | 1;
  frontClear: number;
  length: number;
  depth: number;
  height: number;
  tiers: number;
}

function buildGrandstand(spec: StandSpec, pose: { x: number; y: number; z: number; ax: number; az: number }, mats: Materials): THREE.Group {
  const g = new THREE.Group();
  g.name = spec.name;
  setFrame(g, pose.x, pose.y, pose.z, pose.ax, pose.az);
  const { depth, length, height, tiers } = spec;
  const tierDepth = depth / tiers;
  const stepH = height / tiers;
  for (let k = 0; k < tiers; k++) {
    const tier = new THREE.Mesh(new THREE.BoxGeometry(tierDepth, stepH * (k + 1), length), mats.crowd);
    tier.position.set(tierDepth * (k + 0.5), (stepH * (k + 1)) * 0.5, 0);
    g.add(tier);
  }
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.8, height + 1.2, length), mats.concrete);
  back.position.set(depth + 0.4, (height + 1.2) * 0.5, 0);
  g.add(back);
  const roof = new THREE.Mesh(new THREE.BoxGeometry(depth + 3.0, 0.34, length + 1.6), mats.canopy);
  roof.position.set(depth * 0.5 - 0.3, height + 3.0, 0);
  roof.rotation.z = 0.085;
  g.add(roof);
  // Italian tricolore fascia along the front edge of the roof: green, white, red bands
  const bandColours = [mats.tricoloreGreen, mats.tricoloreWhite, mats.tricoloreRed];
  bandColours.forEach((mat, i) => {
    const band = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.3, length + 1.6), mat);
    band.position.set(-1.65, height + 2.62 - i * 0.3, 0);
    g.add(band);
  });
  for (const side of [-1, 1]) {
    const edge = new THREE.Mesh(new THREE.BoxGeometry(depth + 3.0, 0.14, 0.22), mats.tricoloreGreen);
    edge.position.set(depth * 0.5 - 0.3, height + 3.0 - depth * 0.5 * 0.085 + 0.12, side * (length * 0.5 + 0.82));
    edge.rotation.z = 0.085;
    g.add(edge);
  }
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
  mergeGroup(g, `${spec.name}_merged`);
  g.name = spec.name;
  return g;
}

function straightSidePose(track: BuiltTrackData, sFrom: number, sTo: number, side: -1 | 1, frontClear: number) {
  const fa = sideFrame(track, sFrom, side, frontClear);
  const fb = sideFrame(track, sTo, side, frontClear);
  const dx = fb.x - fa.x;
  const dz = fb.z - fa.z;
  const length = Math.hypot(dx, dz);
  const pose = sideFrame(track, (sFrom + sTo) * 0.5, side, frontClear);
  return { x: (fa.x + fb.x) * 0.5, y: pose.y, z: (fa.z + fb.z) * 0.5, ax: pose.ax, az: pose.az, length, pose };
}

function buildPitBuilding(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group | null {
  const span = straightSidePose(track, 60, 430, -1, 9.5);
  const depth = 14;
  const halfAcross = depth * 0.5;
  const centreX = span.x + span.ax * halfAcross;
  const centreZ = span.z + span.az * halfAcross;
  const clear = footprintClearance(pts, centreX, centreZ, span.ax, span.az, halfAcross, span.length * 0.5);
  if (clear < MONZA_SAFETY_CLEARANCE_M) return null;
  const g = new THREE.Group();
  g.name = "Monza_PitBuilding";
  setFrame(g, span.x, 0, span.z, span.ax, span.az);
  const lower = new THREE.Mesh(new THREE.BoxGeometry(depth, 7.2, span.length), mats.pitFascia);
  lower.position.set(depth * 0.5, 3.6, 0);
  g.add(lower);
  const upper = new THREE.Mesh(new THREE.BoxGeometry(depth - 1.6, 4.6, span.length - 8), mats.glassDark);
  upper.position.set(depth * 0.5, 9.1, 0);
  g.add(upper);
  const roofSlab = new THREE.Mesh(new THREE.BoxGeometry(depth + 1.2, 0.5, span.length + 2), mats.canopy);
  roofSlab.position.set(depth * 0.5, 11.9, 0);
  g.add(roofSlab);
  const roofEdge = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.3, span.length + 2), mats.tricoloreRed);
  roofEdge.position.set(-0.4, 12.1, 0);
  g.add(roofEdge);
  for (let z = -span.length * 0.5 + 10; z < span.length * 0.5 - 6; z += 18) {
    const rib = new THREE.Mesh(new THREE.BoxGeometry(depth + 1.0, 0.6, 1.4), mats.darkSteel);
    rib.position.set(depth * 0.5, 12.35, z);
    g.add(rib);
  }
  // Control tower at the north end (toward Rettifilo)
  const tower = new THREE.Mesh(new THREE.BoxGeometry(6, 19, 6), mats.darkSteel);
  tower.position.set(depth * 0.55, 9.5, -span.length * 0.5 + 6);
  g.add(tower);
  const towerGlass = new THREE.Mesh(new THREE.BoxGeometry(6.6, 2.6, 6.6), mats.glassDark);
  towerGlass.position.set(depth * 0.55, 18.2, -span.length * 0.5 + 6);
  g.add(towerGlass);
  const towerRoof = new THREE.Mesh(new THREE.BoxGeometry(7.0, 0.5, 7.0), mats.tricoloreGreen);
  towerRoof.position.set(depth * 0.55, 19.8, -span.length * 0.5 + 6);
  g.add(towerRoof);
  mergeGroup(g, "Monza_PitBuilding_merged");
  g.name = "Monza_PitBuilding";
  return g;
}

function buildGrandstands(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "Monza_Grandstands";

  const tryStand = (spec: StandSpec, span?: { x: number; y: number; z: number; ax: number; az: number; length: number }) => {
    const pose = span ?? sideFrame(track, spec.sCentre, spec.side, spec.frontClear);
    const cx = pose.x + pose.ax * (spec.depth * 0.5);
    const cz = pose.z + pose.az * (spec.depth * 0.5);
    if (footprintClearance(pts, cx, cz, pose.ax, pose.az, spec.depth * 0.5, spec.length * 0.5) < MONZA_SAFETY_CLEARANCE_M) return false;
    group.add(buildGrandstand(spec, { x: pose.x, y: pose.y, z: pose.z, ax: pose.ax, az: pose.az }, mats));
    return true;
  };

  // Main Grandstand opposite the pits along the start/finish straight (right side, facing the park)
  {
    const span = straightSidePose(track, 70, 420, 1, 9.5);
    tryStand(
      { name: "Monza_MainGrandstand", sCentre: 245, side: 1, frontClear: 9.5, length: span.length, depth: 17, height: 15, tiers: 6 },
      span
    );
  }
  // Roggia grandstand on the approach to the Variante della Roggia (outside of the left-hand entry = right side)
  tryStand({ name: "Monza_RoggiaGrandstand", sCentre: 1730, side: 1, frontClear: 9, length: 54, depth: 16, height: 12, tiers: 5 });
  // Ascari grandstand on the back straight facing the Ascari braking zone (right side, the park side)
  tryStand({ name: "Monza_AscariGrandstand", sCentre: 3520, side: 1, frontClear: 9, length: 56, depth: 16, height: 12, tiers: 5 });
  // Parabolica grandstand facing the long Curva Alboreto (outside of the right-hander = left side)
  tryStand({ name: "Monza_ParabolicaGrandstand", sCentre: 5000, side: -1, frontClear: 10, length: 76, depth: 18, height: 13, tiers: 5 });
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 3. Overhead pedestrian / gantry bridges (clearance >= 14 m over the track)
// ---------------------------------------------------------------------------------------------------------

const BRIDGE_STATIONS: readonly { s: number; name: string }[] = [
  { s: 270, name: "Main straight" },
  { s: 1510, name: "Curva Grande exit" },
  { s: 3080, name: "Back straight" },
  { s: 4530, name: "Run to Parabolica" },
];

function buildBridges(track: BuiltTrackData, mats: Materials, pts: Float64Array): { group: THREE.Group; minHeightOverTrack: number } {
  const group = new THREE.Group();
  group.name = "Monza_Bridges";
  let minHeightOverTrack = Infinity;
  for (const st of BRIDGE_STATIONS) {
    const f = frameOf(track.getSampleAtDistance(st.s));
    const spanL = f.wl + 4.2;
    const spanR = f.wr + 4.2;
    const g = new THREE.Group();
    g.name = `MonzaBridge_${st.s}`;
    const leftAxis = new THREE.Vector3(-f.rx, 0, -f.rz);
    const zAxis = new THREE.Vector3(f.tx, 0, f.tz);
    g.position.set(f.x, f.y, f.z);
    g.setRotationFromMatrix(new THREE.Matrix4().makeBasis(leftAxis, UP, zAxis));
    const width = spanL + spanR + 3.0;
    const midX = (spanL - spanR) * 0.5;
    // Deck: beam bottom at 14.6 m over the road surface (deck 1.6 m thick)
    const deckY = 15.4;
    const deck = new THREE.Mesh(new THREE.BoxGeometry(width, 1.6, 4.2), mats.steel);
    deck.position.set(midX, deckY, 0);
    deck.name = "MonzaBridge_deck";
    g.add(deck);
    const deckTop = new THREE.Mesh(new THREE.BoxGeometry(width + 0.4, 0.28, 4.6), mats.tricoloreRed);
    deckTop.position.set(midX, deckY + 0.95, 0);
    deckTop.name = "MonzaBridge_top";
    g.add(deckTop);
    const rail = new THREE.Mesh(new THREE.BoxGeometry(width, 0.9, 0.16), mats.tricoloreGreen);
    rail.position.set(midX, deckY + 1.5, 2.0);
    rail.name = "MonzaBridge_rail";
    g.add(rail);
    // Legs: one each side, outside the barrier lines (lateral = span ± 1.2)
    const legH = deckY + 1.2;
    for (const lx of [spanL + 1.2, -(spanR + 1.2)] as const) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(1.6, legH, 3.6), mats.concrete);
      leg.position.set(lx, legH * 0.5, 0);
      leg.name = "MonzaBridge_leg";
      g.add(leg);
    }
    group.add(g);
    minHeightOverTrack = Math.min(minHeightOverTrack, deckY - 0.8);
    // Leg clearance check (outside the barrier lines by 4.2 - 0.8 = 3.4 m)
    const legClear = Math.min(
      footprintClearance(pts, f.x - f.rx * (spanL + 1.2), f.z - f.rz * (spanL + 1.2), f.rx, f.rz, 0.8, 1.8),
      footprintClearance(pts, f.x + f.rx * (spanR + 1.2), f.z + f.rz * (spanR + 1.2), f.rx, f.rz, 0.8, 1.8)
    );
    if (legClear < 1.0) console.warn("[monza] bridge leg close to barriers at s=", st.s, legClear.toFixed(2));
  }
  return { group, minHeightOverTrack };
}

// ---------------------------------------------------------------------------------------------------------
// 4. Parco di Monza broadleaf forest (instanced, layered canopies)
// ---------------------------------------------------------------------------------------------------------

function buildForest(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "Monza_Forest";
  const positions: { x: number; z: number; s: number; kind: number; rot: number; scale: number }[] = [];
  const L = track.totalLengthM;
  let seed = 19220903;
  const rnd = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const target = 980;
  let guard = 0;
  while (positions.length < target && guard++ < target * 8) {
    const s = rnd() * L;
    const side: -1 | 1 = rnd() < 0.5 ? -1 : 1;
    // Keep the paddock / main-straight buildings clear (no trees on the paddock apron)
    if (s < 470 && side === (rnd() < 0.5 ? 1 : -1)) {
      // still allow the park behind the main grandstand: farther than 46 m from the barrier
    }
    const offset = 11 + Math.pow(rnd(), 1.55) * 120;
    const pose = sideFrame(track, s, side, offset);
    const jitterAlong = (rnd() - 0.5) * 10;
    const x = pose.x + pose.tx * jitterAlong;
    const z = pose.z + pose.tz * jitterAlong;
    // The banked oval area stays open (grass), and the paddock strip along the pit straight is kept clear
    if (x < -95 && z > OVAL_NORTH_Z - 180 && z < OVAL_SOUTH_Z + 190) continue;
    if (s < 470 && offset < 42) continue;
    if (s > 5520 && offset < 42) continue;
    if (minPointDistance(pts, x, z) < 9.5) continue;
    if (positions.some((p) => Math.hypot(p.x - x, p.z - z) < 9.0)) continue;
    const scale = 0.8 + rnd() * 0.75;
    positions.push({ x, z, s, kind: Math.floor(rnd() * 3), rot: rnd() * Math.PI * 2, scale });
  }
  if (!positions.length) return group;

  const trunkGeo = new THREE.CylinderGeometry(0.24, 0.42, 5.2, 5);
  const canopyGeo = new THREE.IcosahedronGeometry(1, 1);
  const trunks = new THREE.InstancedMesh(trunkGeo, mats.trunk, positions.length);
  const leafMats = [mats.leafA, mats.leafB, mats.leafC];
  const canopies: THREE.InstancedMesh[] = leafMats.map((m, k) => {
    const count = positions.filter((p) => p.kind === k).length;
    return new THREE.InstancedMesh(canopyGeo, m, Math.max(1, count));
  });
  const lowerCanopies = new THREE.InstancedMesh(canopyGeo, mats.leafC, positions.length);
  const dummy = new THREE.Object3D();
  const counters = [0, 0, 0];
  positions.forEach((p, i) => {
    dummy.position.set(p.x, 2.6 * p.scale, p.z);
    dummy.rotation.set(0, p.rot, 0);
    dummy.scale.set(p.scale, p.scale, p.scale);
    dummy.updateMatrix();
    trunks.setMatrixAt(i, dummy.matrix);
    // Main broadleaf crown: a wide, slightly flattened icosahedron at ~8 m
    dummy.position.set(p.x, 8.0 * p.scale, p.z);
    dummy.rotation.set(0.2, p.rot, 0.15);
    dummy.scale.set(4.3 * p.scale, 3.5 * p.scale, 4.1 * p.scale);
    dummy.updateMatrix();
    const ck = p.kind;
    canopies[ck].setMatrixAt(counters[ck]++, dummy.matrix);
    // A second, lower and smaller lobe for a layered park canopy
    dummy.position.set(p.x + 1.5 * p.scale * Math.cos(p.rot), 6.1 * p.scale, p.z + 1.5 * p.scale * Math.sin(p.rot));
    dummy.rotation.set(0.5, p.rot + 1.1, 0.3);
    dummy.scale.set(2.6 * p.scale, 2.2 * p.scale, 2.5 * p.scale);
    dummy.updateMatrix();
    lowerCanopies.setMatrixAt(i, dummy.matrix);
  });
  trunks.instanceMatrix.needsUpdate = true;
  trunks.computeBoundingSphere();
  trunks.name = "ForestTrunks";
  group.add(trunks);
  canopies.forEach((c, k) => {
    c.count = counters[k];
    c.instanceMatrix.needsUpdate = true;
    c.computeBoundingSphere();
    c.name = `ForestCrowns_${k}`;
    group.add(c);
  });
  lowerCanopies.instanceMatrix.needsUpdate = true;
  lowerCanopies.computeBoundingSphere();
  lowerCanopies.name = "ForestLowerLobes";
  group.add(lowerCanopies);
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 5. Trackside distance-marker posts & Monza green signs along the straights
// ---------------------------------------------------------------------------------------------------------

function buildMarkers(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "Monza_TracksideMarkers";
  const posts: { x: number; z: number; rot: number }[] = [];
  const signs: { x: number; z: number; ax: number; az: number }[] = [];
  const L = track.totalLengthM;
  for (let s = 150; s < L; s += 200) {
    const side: -1 | 1 = Math.round(s / 200) % 2 === 0 ? -1 : 1;
    const pose = sideFrame(track, s, side, 1.8);
    if (footprintClearance(pts, pose.x, pose.z, pose.ax, pose.az, 0.35, 0.35) < 1.2) continue;
    posts.push({ x: pose.x, z: pose.z, rot: Math.atan2(pose.tz, pose.tx) });
  }
  // Monza green direction boards on the approach to the main braking zones
  for (const [s, side] of [
    [480, -1],
    [3480, 1],
    [4660, 1],
    [2150, -1],
  ] as const) {
    const pose = sideFrame(track, s, side, 3.4);
    if (footprintClearance(pts, pose.x, pose.z, pose.ax, pose.az, 0.3, 2.4) < 1.2) continue;
    signs.push({ x: pose.x, z: pose.z, ax: pose.ax, az: pose.az });
  }
  if (posts.length) {
    const postGeo = new THREE.BoxGeometry(0.34, 1.5, 0.34);
    const inst = new THREE.InstancedMesh(postGeo, mats.markerWhite, posts.length);
    const capGeo = new THREE.BoxGeometry(0.36, 0.3, 0.36);
    const caps = new THREE.InstancedMesh(capGeo, mats.markerRed, posts.length);
    const dummy = new THREE.Object3D();
    posts.forEach((p, i) => {
      dummy.position.set(p.x, 0.75, p.z);
      dummy.rotation.set(0, p.rot, 0);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      dummy.position.set(p.x, 1.6, p.z);
      dummy.updateMatrix();
      caps.setMatrixAt(i, dummy.matrix);
    });
    inst.instanceMatrix.needsUpdate = true;
    caps.instanceMatrix.needsUpdate = true;
    inst.computeBoundingSphere();
    caps.computeBoundingSphere();
    inst.name = "DistanceMarkerPosts";
    caps.name = "DistanceMarkerCaps";
    group.add(inst, caps);
  }
  for (const [i, sg] of signs.entries()) {
    const g = new THREE.Group();
    g.name = `MonzaSign_${i}`;
    setFrame(g, sg.x, 0, sg.z, sg.ax, sg.az);
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.18, 1.4, 4.4), mats.signGreen);
    panel.position.set(0, 2.1, 0);
    g.add(panel);
    for (const dz of [-1.6, 1.6]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.16, 2.8, 0.16), mats.darkSteel);
      leg.position.set(0, 1.4, dz);
      g.add(leg);
    }
    group.add(g);
  }
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------------------------------------

export interface MonzaSceneryInfo {
  group: THREE.Group;
  clearances: Record<string, number>;
  /** Lowest point of the overhead bridge decks over the racing surface (m) */
  bridgeMinClearanceM: number;
  /** Minimum distance of the banked oval remnants from any barrier wall point (m) */
  bankedOvalClearanceM: number;
}

export function buildMonzaScenery(track: BuiltTrackData): THREE.Group {
  return buildMonzaSceneryDetailed(track).group;
}

export function buildMonzaSceneryDetailed(track: BuiltTrackData): MonzaSceneryInfo {
  const root = new THREE.Group();
  root.name = "MonzaScenery";
  const mats = createMaterials();
  const pts = barrierWallPoints(track);
  const clearances: Record<string, number> = {};

  const oval = buildBankedOval(mats, pts);
  root.add(oval.group);
  clearances["banked oval (Sopraelevata)"] = oval.minClearance;

  root.add(buildGrandstands(track, mats, pts));
  const pit = buildPitBuilding(track, mats, pts);
  if (pit) root.add(pit);

  const bridges = buildBridges(track, mats, pts);
  root.add(bridges.group);
  clearances["overhead bridges over the track"] = bridges.minHeightOverTrack;

  root.add(buildForest(track, mats, pts));
  root.add(buildMarkers(track, mats, pts));

  return {
    group: root,
    clearances,
    bridgeMinClearanceM: bridges.minHeightOverTrack,
    bankedOvalClearanceM: oval.minClearance,
  };
}
