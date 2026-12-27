import * as THREE from "three";
import { mergeStaticMeshesByMaterial } from "@/lib/render/merge-static-meshes";
import type { BuiltTrackData } from "@/lib/track-data";
import type { TrackSamplePoint } from "@/types/f1";

/**
 * Circuit de Spa-Francorchamps (Belgium, 7.004 km, 19 turns, clockwise, with a synthetic elevation profile) —
 * procedural scenery for the code-built circuit (`public/tracks/spa/track_data.json`, no GLB model).
 *
 * Drawn from Three.js primitives and instancing, placed strictly from the track's own samples (`position`, `binormal`,
 * `wallLeftM` / `wallRightM`) so nothing overlaps the racing surface or the barrier corridor:
 *   - rolling Ardennes terrain following the real elevation: a ribbon of deep-green grass that follows every sample's
 *     height (y) outside the barrier corridor, descending from the Eau Rouge valley up to the Raidillon / Les Combes
 *     plateau and out to the surrounding hills;
 *   - the evergreen pine / spruce forest of the Ardennes (instanced layered conifers + trunks) covering the valley
 *     hills around the circuit;
 *   - distant rolling green hills ringing the horizon far outside the circuit;
 *   - the Pit Building along the start/finish straight, the Gold 1 Main Grandstand opposite, the La Source grandstand
 *     and the Eau Rouge / Raidillon grandstand facing the famous uphill sweep;
 *   - overhead footbridges with >= 14 m clearance over the racing surface (legs outside the barrier lines) and
 *     catch-fence poles along the Kemmel, main and Blanchimont straights.
 *
 * Every placement goes through `barrierClearance()` / `footprintClearance()`: the minimum distance from its footprint
 * to ANY barrier wall point of the lap. Trackside structures keep at least `SPA_SAFETY_CLEARANCE_M` from the corridor.
 * No external assets: canvas patterns are procedural (skipped in headless Node, where the same geometry is built with
 * plain colours).
 */

export const SPA_SAFETY_CLEARANCE_M = 1.5;
/** Minimum height over the racing surface of the overhead footbridges (m) */
export const SPA_BRIDGE_MIN_CLEARANCE_M = 14;
/** Terrain vertices sit this far outside the barrier lines (m) and this far below the road surface (m) */
export const SPA_TERRAIN_INSET_M = 1.3;
export const SPA_TERRAIN_BELOW_ROAD_M = 0.55;
/** Terrain rings extend this far from the barrier line into the Ardennes hills (m) */
export const SPA_TERRAIN_OUTER_M = 150;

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
    const dx = x - pts[i];
    const dz = z - pts[i + 1];
    const d2 = dx * dx + dz * dz;
    if (d2 < best) best = d2;
  }
  return Math.sqrt(best);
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
// Terrain model (shared by the terrain mesh, the forest and the hills)
// ---------------------------------------------------------------------------------------------------------

interface TerrainModel {
  samples: TrackSamplePoint[];
  groundY: number;
  /** Nearest sample index + horizontal distance (m) to the centreline */
  nearest(x: number, z: number): { i: number; dist: number };
  /** Ring offsets outside the barrier line and their 0..1 blend weights toward the outer ground level */
  offsets: number[];
  blend: number[];
}

function makeTerrainModel(track: BuiltTrackData): TerrainModel {
  const samples = track.samples;
  let minY = Infinity;
  for (const s of samples) minY = Math.min(minY, s.position.y);
  const groundY = minY - 0.14; // matches scene-builder's procedural ground plane height
  const offsets = [SPA_TERRAIN_INSET_M, 5, 12, 26, 50, 90, SPA_TERRAIN_OUTER_M];
  const blend = offsets.map((_, k) => Math.pow(k / (offsets.length - 1), 1.6));
  return {
    samples,
    groundY,
    offsets,
    blend,
    nearest(x: number, z: number) {
      let bi = 0;
      let bd = Infinity;
      for (let i = 0; i < samples.length; i++) {
        const p = samples[i].position;
        const dx = x - p.x;
        const dz = z - p.z;
        const d = dx * dx + dz * dz;
        if (d < bd) {
          bd = d;
          bi = i;
        }
      }
      return { i: bi, dist: Math.sqrt(bd) };
    },
  };
}

function terrainHeightForSample(tm: TerrainModel, sampleIndex: number, k: number): number {
  const y0 = tm.samples[sampleIndex].position.y;
  const inner = y0 - SPA_TERRAIN_BELOW_ROAD_M;
  const outer = tm.groundY - 0.3;
  return inner + (outer - inner) * tm.blend[k];
}

function terrainHeightAt(tm: TerrainModel, x: number, z: number): number {
  const { i, dist } = tm.nearest(x, z);
  const s = tm.samples[i];
  const wall = Math.max(s.wallLeftM ?? 17, s.wallRightM ?? 17);
  const off = Math.max(SPA_TERRAIN_INSET_M, dist - wall);
  const last = tm.offsets.length - 1;
  let k = 0;
  while (k < last - 1 && off > tm.offsets[k + 1]) k++;
  const span = tm.offsets[k + 1] - tm.offsets[k] || 1;
  const t = Math.min(1, Math.max(0, (off - tm.offsets[k]) / span));
  const b = tm.blend[k] + (tm.blend[k + 1] - tm.blend[k]) * t;
  const inner = s.position.y - SPA_TERRAIN_BELOW_ROAD_M;
  return inner + (tm.groundY - 0.3 - inner) * b;
}

// ---------------------------------------------------------------------------------------------------------
// Procedural textures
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

/** Deep-green Ardennes grass for the terrain ribbon */
function terrainTexture(): THREE.CanvasTexture | null {
  return canvasTexture(256, 256, (ctx) => {
    ctx.fillStyle = "#2f5a2e";
    ctx.fillRect(0, 0, 256, 256);
    let s = 7004001;
    const rnd = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let i = 0; i < 5200; i++) {
      const v = rnd();
      ctx.fillStyle = v < 0.5 ? "rgba(42,84,40,0.5)" : v < 0.82 ? "rgba(74,116,56,0.42)" : "rgba(30,62,34,0.5)";
      ctx.fillRect(rnd() * 256, rnd() * 256, 2 + rnd() * 2, 2 + rnd() * 2);
    }
  }, [1, 1]);
}

function crowdTexture(seed: number): THREE.CanvasTexture | null {
  return canvasTexture(128, 128, (ctx) => {
    ctx.fillStyle = "#586170";
    ctx.fillRect(0, 0, 128, 128);
    const colours = ["#e8f0ff", "#f7c873", "#ff6b6b", "#5eead4", "#c4b5fd", "#fde68a", "#93c5fd", "#f472b6", "#e11d48", "#facc15"];
    let s = seed >>> 0;
    const rnd = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let y = 4; y < 128; y += 7) {
      for (let x = 4; x < 128; x += 6) {
        if (rnd() < 0.28) continue;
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

function pitFasciaTexture(): THREE.CanvasTexture | null {
  return canvasTexture(1024, 128, (ctx) => {
    ctx.fillStyle = "#2c323b";
    ctx.fillRect(0, 0, 1024, 128);
    ctx.fillStyle = "#171b21";
    for (let x = 12; x < 1024; x += 64) {
      ctx.fillRect(x, 46, 52, 78);
      ctx.fillStyle = "#3b434f";
      ctx.fillRect(x + 4, 52, 44, 8);
      ctx.fillStyle = "#171b21";
    }
    ctx.fillStyle = "#13171c";
    ctx.fillRect(0, 10, 1024, 30);
    ctx.font = "800 23px system-ui, -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#f8fafc";
    for (let x = 170; x < 1024; x += 340) ctx.fillText("CIRCUIT DE SPA-FRANCORCHAMPS", x, 26);
    // Belgian black / yellow / red accent strip
    ctx.fillStyle = "#111111";
    ctx.fillRect(300, 44, 140, 4);
    ctx.fillStyle = "#facc15";
    ctx.fillRect(440, 44, 140, 4);
    ctx.fillStyle = "#dc2626";
    ctx.fillRect(580, 44, 140, 4);
  }, [1, 1]);
}

// ---------------------------------------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------------------------------------

interface Materials {
  terrain: THREE.MeshStandardMaterial;
  hill: THREE.MeshStandardMaterial;
  concrete: THREE.MeshStandardMaterial;
  darkSteel: THREE.MeshStandardMaterial;
  steel: THREE.MeshStandardMaterial;
  canopy: THREE.MeshStandardMaterial;
  glassDark: THREE.MeshStandardMaterial;
  accentYellow: THREE.MeshStandardMaterial;
  accentRed: THREE.MeshStandardMaterial;
  crowd: THREE.MeshStandardMaterial;
  pitFascia: THREE.MeshStandardMaterial;
  trunk: THREE.MeshStandardMaterial;
  pineA: THREE.MeshStandardMaterial;
  pineB: THREE.MeshStandardMaterial;
  pole: THREE.MeshStandardMaterial;
  signGreen: THREE.MeshStandardMaterial;
  signWhite: THREE.MeshStandardMaterial;
}

function createMaterials(): Materials {
  const crowdTex = crowdTexture(7004);
  const fasciaTex = pitFasciaTexture();
  const groundTex = terrainTexture();
  const crowd = new THREE.MeshStandardMaterial({
    color: crowdTex ? 0xffffff : 0x6b7280,
    map: crowdTex ?? null,
    roughness: 0.9,
    metalness: 0.02,
  });
  const pitFascia = new THREE.MeshStandardMaterial({
    color: fasciaTex ? 0xffffff : 0x2c323b,
    map: fasciaTex ?? null,
    roughness: 0.6,
    metalness: 0.12,
  });
  return {
    terrain: new THREE.MeshStandardMaterial({
      color: groundTex ? 0xffffff : 0x2f5a2e,
      map: groundTex ?? null,
      roughness: 0.96,
      metalness: 0,
      side: THREE.DoubleSide,
    }),
    hill: new THREE.MeshStandardMaterial({ color: 0x35633a, roughness: 0.98, metalness: 0 }),
    concrete: new THREE.MeshStandardMaterial({ color: 0x9aa0a8, roughness: 0.9, metalness: 0.03 }),
    darkSteel: new THREE.MeshStandardMaterial({ color: 0x222832, roughness: 0.5, metalness: 0.45 }),
    steel: new THREE.MeshStandardMaterial({ color: 0x9ba6b2, roughness: 0.42, metalness: 0.55 }),
    canopy: new THREE.MeshStandardMaterial({ color: 0xd9dde2, roughness: 0.55, metalness: 0.22 }),
    glassDark: new THREE.MeshStandardMaterial({ color: 0x16222e, roughness: 0.12, metalness: 0.55 }),
    accentYellow: new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.45, metalness: 0.15 }),
    accentRed: new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.45, metalness: 0.15 }),
    crowd,
    pitFascia,
    trunk: new THREE.MeshStandardMaterial({ color: 0x4b3a2c, roughness: 0.95, metalness: 0 }),
    pineA: new THREE.MeshStandardMaterial({ color: 0x1d4a2c, roughness: 0.92, metalness: 0 }),
    pineB: new THREE.MeshStandardMaterial({ color: 0x2a5d35, roughness: 0.92, metalness: 0 }),
    pole: new THREE.MeshStandardMaterial({ color: 0x4b5563, roughness: 0.5, metalness: 0.5 }),
    signGreen: new THREE.MeshStandardMaterial({ color: 0x15803d, roughness: 0.5, metalness: 0.1 }),
    signWhite: new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.5, metalness: 0.1 }),
  };
}

// ---------------------------------------------------------------------------------------------------------
// 1. Rolling Ardennes terrain ribbon that follows the real elevation
// ---------------------------------------------------------------------------------------------------------

function buildTerrain(track: BuiltTrackData, mats: Materials, tm: TerrainModel): { group: THREE.Group; belowRoadMin: number; minVertexToBarrierM: number } {
  const group = new THREE.Group();
  group.name = "Spa_Terrain";
  const samples = track.samples;
  const n = samples.length;
  const K = tm.offsets.length;
  const pos: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  const frames = samples.map(frameOf);
  const wallPts = barrierWallPoints(track);
  /** Inner-ring lateral on one side of sample i: barrier line + inset, pushed further out where a neighbouring stretch's barrier is closer */
  const innerLateral = (i: number, side: 1 | -1): number => {
    const f = frames[i];
    let lat = (side > 0 ? f.wr : f.wl) + SPA_TERRAIN_INSET_M;
    for (let it = 0; it < 14; it++) {
      const px = f.x + f.rx * side * lat;
      const pz = f.z + f.rz * side * lat;
      if (minPointDistance(wallPts, px, pz) >= SPA_TERRAIN_INSET_M + 0.05) break;
      lat += 0.5;
    }
    return lat;
  };
  // Vertex layout: [i][side][k] — right side (k 0..K-1) then left side (k 0..K-1)
  for (let i = 0; i < n; i++) {
    const f = frames[i];
    for (const side of [1, -1] as const) {
      const wall = side > 0 ? f.wr : f.wl;
      const inner = innerLateral(i, side);
      for (let k = 0; k < K; k++) {
        const extra = Math.max(0, inner - (wall + tm.offsets[0]));
        const lat = side * (wall + tm.offsets[k] + extra);
        let y = terrainHeightForSample(tm, i, k);
        // Never rise above the road surface of the nearest stretch of the lap
        const px = f.x + f.rx * lat;
        const pz = f.z + f.rz * lat;
        const near = tm.nearest(px, pz);
        const ceiling = samples[near.i].position.y - SPA_TERRAIN_BELOW_ROAD_M;
        if (y > ceiling) y = ceiling;
        pos.push(px, y, pz);
        uv.push((k * 10) / 12, (i * 4.9993) / 12);
      }
    }
  }
  const stride = 2 * K;
  for (let i = 0; i < n; i++) {
    const i1 = (i + 1) % n;
    for (let side = 0; side < 2; side++) {
      for (let k = 0; k < K - 1; k++) {
        const a = i * stride + side * K + k;
        const b = i * stride + side * K + k + 1;
        const c = i1 * stride + side * K + k;
        const d = i1 * stride + side * K + k + 1;
        if (side === 0) idx.push(a, b, c, b, d, c);
        else idx.push(a, c, b, b, c, d);
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, mats.terrain);
  mesh.name = "SpaTerrain_Surface";
  mesh.receiveShadow = true;
  group.add(mesh);

  // Checks: every inner-ring vertex is below its road (by SPA_TERRAIN_BELOW_ROAD_M) and outside the barrier line
  let belowRoadMin = Infinity;
  let minVertexToBarrierM = Infinity;
  const v = new THREE.Vector3();
  const attr = geo.getAttribute("position");
  for (let i = 0; i < n; i++) {
    for (const side of [1, -1] as const) {
      const vi = i * stride + (side > 0 ? 0 : K);
      v.fromBufferAttribute(attr, vi);
      belowRoadMin = Math.min(belowRoadMin, samples[i].position.y - v.y);
    }
  }
  // Nearest barrier-point distance of every inner ring vertex (both sides)
  for (let i = 0; i < n; i++) {
    for (let side = 0; side < 2; side++) {
      const vi = i * stride + side * K;
      v.fromBufferAttribute(attr, vi);
      minVertexToBarrierM = Math.min(minVertexToBarrierM, minPointDistance(wallPts, v.x, v.z));
    }
  }
  return { group, belowRoadMin, minVertexToBarrierM };
}

// ---------------------------------------------------------------------------------------------------------
// 2. Ardennes pine / spruce forest (instanced layered conifers)
// ---------------------------------------------------------------------------------------------------------

function buildForest(track: BuiltTrackData, mats: Materials, pts: Float64Array, tm: TerrainModel): THREE.Group {
  const group = new THREE.Group();
  group.name = "Spa_Forest";
  const L = track.totalLengthM;
  let seed = 19250430;
  const rnd = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const positions: { x: number; y: number; z: number; rot: number; scale: number; kind: number }[] = [];
  const target = 760;
  let guard = 0;
  while (positions.length < target && guard++ < target * 10) {
    const s = rnd() * L;
    const side: -1 | 1 = rnd() < 0.5 ? -1 : 1;
    const offset = 10.5 + Math.pow(rnd(), 1.5) * 125;
    const pose = sideFrame(track, s, side, offset);
    const jitter = (rnd() - 0.5) * 9;
    const x = pose.x + pose.tx * jitter;
    const z = pose.z + pose.tz * jitter;
    if (minPointDistance(pts, x, z) < 9.5) continue;
    // Keep the paddock strip along the pit straight clear
    if ((s < 210 || s > 6740) && offset < 44) continue;
    if (positions.some((p) => Math.hypot(p.x - x, p.z - z) < 8.5)) continue;
    const y = terrainHeightAt(tm, x, z);
    positions.push({ x, y, z, rot: rnd() * Math.PI * 2, scale: 0.85 + rnd() * 0.7, kind: rnd() < 0.5 ? 0 : 1 });
  }
  if (!positions.length) return group;

  const trunkGeo = new THREE.CylinderGeometry(0.22, 0.36, 3.2, 5);
  const coneLow = new THREE.ConeGeometry(2.9, 5.4, 7);
  const coneMid = new THREE.ConeGeometry(2.15, 4.6, 7);
  const coneTop = new THREE.ConeGeometry(1.35, 3.8, 7);
  const trunks = new THREE.InstancedMesh(trunkGeo, mats.trunk, positions.length);
  const lowA = new THREE.InstancedMesh(coneLow, mats.pineA, positions.length);
  const midA = new THREE.InstancedMesh(coneMid, mats.pineA, positions.length);
  const topA = new THREE.InstancedMesh(coneTop, mats.pineB, positions.length);
  const dummy = new THREE.Object3D();
  positions.forEach((p, i) => {
    const sc = p.scale;
    dummy.position.set(p.x, p.y + 1.5 * sc, p.z);
    dummy.rotation.set(0, p.rot, 0);
    dummy.scale.set(sc, sc, sc);
    dummy.updateMatrix();
    trunks.setMatrixAt(i, dummy.matrix);
    dummy.position.set(p.x, p.y + (3.0 + 2.7) * sc, p.z);
    dummy.updateMatrix();
    lowA.setMatrixAt(i, dummy.matrix);
    dummy.position.set(p.x, p.y + (3.0 + 5.4 + 2.3 - 1.0) * sc, p.z);
    dummy.rotation.set(0, p.rot + 0.6, 0);
    dummy.updateMatrix();
    midA.setMatrixAt(i, dummy.matrix);
    dummy.position.set(p.x, p.y + (3.0 + 5.4 + 4.6 + 1.9 - 2.2) * sc, p.z);
    dummy.rotation.set(0, p.rot + 1.2, 0);
    dummy.updateMatrix();
    topA.setMatrixAt(i, dummy.matrix);
  });
  const named: [THREE.InstancedMesh, string][] = [
    [trunks, "PineTrunks"],
    [lowA, "PineLow"],
    [midA, "PineMid"],
    [topA, "PineTop"],
  ];
  for (const [m, name] of named) {
    m.instanceMatrix.needsUpdate = true;
    m.computeBoundingSphere();
    m.name = name;
    group.add(m);
  }
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 3. Distant rolling green hills ringing the Ardennes horizon
// ---------------------------------------------------------------------------------------------------------

function buildHills(mats: Materials, pts: Float64Array, tm: TerrainModel): { group: THREE.Group; minClearance: number } {
  const group = new THREE.Group();
  group.name = "Spa_Hills";
  // Track centroid
  let cx = 0;
  let cz = 0;
  for (const s of tm.samples) {
    cx += s.position.x;
    cz += s.position.z;
  }
  cx /= tm.samples.length;
  cz /= tm.samples.length;
  const defs: { angDeg: number; radius: number; rx: number; ry: number; rz: number }[] = [
    { angDeg: 10, radius: 760, rx: 300, ry: 62, rz: 240 },
    { angDeg: 48, radius: 700, rx: 260, ry: 48, rz: 300 },
    { angDeg: 85, radius: 780, rx: 320, ry: 70, rz: 260 },
    { angDeg: 124, radius: 730, rx: 250, ry: 52, rz: 280 },
    { angDeg: 162, radius: 800, rx: 310, ry: 66, rz: 250 },
    { angDeg: 198, radius: 720, rx: 270, ry: 56, rz: 300 },
    { angDeg: 236, radius: 790, rx: 320, ry: 72, rz: 260 },
    { angDeg: 272, radius: 740, rx: 260, ry: 50, rz: 290 },
    { angDeg: 310, radius: 810, rx: 330, ry: 68, rz: 270 },
    { angDeg: 342, radius: 750, rx: 280, ry: 58, rz: 300 },
  ];
  const kept: typeof defs = [];
  let minClearance = Infinity;
  for (const d of defs) {
    const a = (d.angDeg * Math.PI) / 180;
    const foot = Math.max(d.rx, d.rz);
    // Push the hill outward from the circuit until its whole footprint stays >= 140 m outside any barrier point
    let placed = false;
    for (let r = d.radius; r <= d.radius + 900 && !placed; r += 30) {
      const x = cx + Math.cos(a) * r;
      const z = cz + Math.sin(a) * r;
      const clear = minPointDistance(pts, x, z) - foot;
      if (clear >= 140) {
        kept.push({ ...d, radius: r });
        minClearance = Math.min(minClearance, clear);
        placed = true;
      }
    }
  }
  if (kept.length) {
    const geo = new THREE.SphereGeometry(1, 18, 10);
    const inst = new THREE.InstancedMesh(geo, mats.hill, kept.length);
    const dummy = new THREE.Object3D();
    kept.forEach((d, i) => {
      const a = (d.angDeg * Math.PI) / 180;
      dummy.position.set(cx + Math.cos(a) * d.radius, tm.groundY - 0.4, cz + Math.sin(a) * d.radius);
      dummy.rotation.set(0, a, 0);
      dummy.scale.set(d.rx, d.ry, d.rz);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    });
    inst.count = kept.length;
    inst.instanceMatrix.needsUpdate = true;
    inst.computeBoundingSphere();
    inst.name = "RollingHills";
    group.add(inst);
  }
  return { group, minClearance };
}

// ---------------------------------------------------------------------------------------------------------
// 4. Grandstands & the Pit Building (sitting on the terrain)
// ---------------------------------------------------------------------------------------------------------

interface StandSpec {
  name: string;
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
    const tier = new THREE.Mesh(new THREE.BoxGeometry(tierDepth, stepH * (k + 1) + 1.2, length), mats.crowd);
    tier.position.set(tierDepth * (k + 0.5), (stepH * (k + 1)) * 0.5 - 0.6, 0);
    g.add(tier);
  }
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.8, height + 1.2, length), mats.concrete);
  back.position.set(depth + 0.4, (height + 1.2) * 0.5 - 0.6, 0);
  g.add(back);
  const roof = new THREE.Mesh(new THREE.BoxGeometry(depth + 3.0, 0.34, length + 1.6), mats.canopy);
  roof.position.set(depth * 0.5 - 0.3, height + 3.0, 0);
  roof.rotation.z = 0.085;
  g.add(roof);
  // Belgian yellow / red fascia
  const fascia = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.42, length + 1.6), mats.accentYellow);
  fascia.position.set(-1.6, height + 2.42, 0);
  g.add(fascia);
  const fascia2 = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.3, length + 1.6), mats.accentRed);
  fascia2.position.set(-1.62, height + 2.05, 0);
  g.add(fascia2);
  for (const side of [-1, 1]) {
    const edge = new THREE.Mesh(new THREE.BoxGeometry(depth + 3.0, 0.14, 0.22), mats.accentYellow);
    edge.position.set(depth * 0.5 - 0.3, height + 3.0 - depth * 0.5 * 0.085 + 0.12, side * (length * 0.5 + 0.82));
    edge.rotation.z = 0.085;
    g.add(edge);
  }
  const colCount = Math.max(3, Math.round(length / 16));
  const colGeo = new THREE.BoxGeometry(0.5, height + 3.5, 0.5);
  for (let i = 0; i < colCount; i++) {
    const z = ((i + 0.5) / colCount - 0.5) * length;
    const backCol = new THREE.Mesh(colGeo, mats.darkSteel);
    backCol.position.set(depth - 0.6, (height + 3.5) * 0.5 - 0.6, z);
    g.add(backCol);
    const frontCol = new THREE.Mesh(new THREE.BoxGeometry(0.36, height + 2.3, 0.36), mats.steel);
    frontCol.position.set(0.25, (height + 2.3) * 0.5 - 0.6, z);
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
  const span = straightSidePose(track, 6770, 6990, 1, 9.5);
  const depth = 14;
  const halfAcross = depth * 0.5;
  const centreX = span.x + span.ax * halfAcross;
  const centreZ = span.z + span.az * halfAcross;
  const clear = footprintClearance(pts, centreX, centreZ, span.ax, span.az, halfAcross, span.length * 0.5);
  if (clear < SPA_SAFETY_CLEARANCE_M) return null;
  const g = new THREE.Group();
  g.name = "Spa_PitBuilding";
  setFrame(g, span.x, span.y, span.z, span.ax, span.az);
  const lower = new THREE.Mesh(new THREE.BoxGeometry(depth, 7.2, span.length), mats.pitFascia);
  lower.position.set(depth * 0.5, 3.6, 0);
  g.add(lower);
  const upper = new THREE.Mesh(new THREE.BoxGeometry(depth - 1.6, 4.4, span.length - 8), mats.glassDark);
  upper.position.set(depth * 0.5, 9.0, 0);
  g.add(upper);
  const roofSlab = new THREE.Mesh(new THREE.BoxGeometry(depth + 1.2, 0.5, span.length + 2), mats.canopy);
  roofSlab.position.set(depth * 0.5, 11.6, 0);
  g.add(roofSlab);
  const roofEdge = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.3, span.length + 2), mats.accentYellow);
  roofEdge.position.set(-0.4, 11.8, 0);
  g.add(roofEdge);
  for (let z = -span.length * 0.5 + 10; z < span.length * 0.5 - 6; z += 18) {
    const rib = new THREE.Mesh(new THREE.BoxGeometry(depth + 1.0, 0.6, 1.4), mats.darkSteel);
    rib.position.set(depth * 0.5, 12.05, z);
    g.add(rib);
  }
  const tower = new THREE.Mesh(new THREE.BoxGeometry(6, 18, 6), mats.darkSteel);
  tower.position.set(depth * 0.55, 9.0, span.length * 0.5 - 5);
  g.add(tower);
  const towerGlass = new THREE.Mesh(new THREE.BoxGeometry(6.6, 2.6, 6.6), mats.glassDark);
  towerGlass.position.set(depth * 0.55, 17.2, span.length * 0.5 - 5);
  g.add(towerGlass);
  const towerRoof = new THREE.Mesh(new THREE.BoxGeometry(7.0, 0.5, 7.0), mats.accentRed);
  towerRoof.position.set(depth * 0.55, 18.7, span.length * 0.5 - 5);
  g.add(towerRoof);
  mergeGroup(g, "Spa_PitBuilding_merged");
  g.name = "Spa_PitBuilding";
  return g;
}

function buildGrandstands(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "Spa_Grandstands";

  const tryStand = (spec: StandSpec, span?: { x: number; y: number; z: number; ax: number; az: number; length: number }) => {
    if (!span) return false;
    const pose = span;
    const cx = pose.x + pose.ax * (spec.depth * 0.5);
    const cz = pose.z + pose.az * (spec.depth * 0.5);
    if (footprintClearance(pts, cx, cz, pose.ax, pose.az, spec.depth * 0.5, spec.length * 0.5) < SPA_SAFETY_CLEARANCE_M) return false;
    group.add(buildGrandstand(spec, { x: pose.x, y: pose.y - 0.35, z: pose.z, ax: pose.ax, az: pose.az }, mats));
    return true;
  };

  // Gold 1 Main Grandstand opposite the pits along the start/finish straight (left side)
  {
    const span = straightSidePose(track, 6780, 6980, -1, 9.5);
    tryStand(
      { name: "Spa_Gold1Grandstand", side: -1, frontClear: 9.5, length: span.length, depth: 17, height: 15, tiers: 6 },
      span
    );
  }
  // La Source grandstand on the outside (left) of the La Source hairpin
  for (const s of [120, 95, 150]) {
    const pose = sideFrame(track, s, -1, 10);
    if (
      tryStand(
        { name: "Spa_LaSourceGrandstand", side: -1, frontClear: 10, length: 44, depth: 15, height: 11, tiers: 4 },
        { x: pose.x, y: pose.y, z: pose.z, ax: pose.ax, az: pose.az, length: 44 }
      )
    )
      break;
  }
  // Eau Rouge / Raidillon grandstand facing the famous uphill sweep (outside = left side of Raidillon)
  for (const s of [1035, 1010, 1060, 980]) {
    const pose = sideFrame(track, s, -1, 10);
    const ok = tryStand(
      { name: "Spa_EauRougeGrandstand", side: -1, frontClear: 10, length: 54, depth: 16, height: 13, tiers: 5 },
      { x: pose.x, y: pose.y, z: pose.z, ax: pose.ax, az: pose.az, length: 54 }
    );
    if (ok) break;
  }
  // Pouhon grandstand on the outside (right side) of the double-apex left
  for (const s of [3750, 3800, 3700]) {
    const pose = sideFrame(track, s, 1, 10);
    if (
      tryStand(
        { name: "Spa_PouhonGrandstand", side: 1, frontClear: 10, length: 50, depth: 15, height: 12, tiers: 4 },
        { x: pose.x, y: pose.y, z: pose.z, ax: pose.ax, az: pose.az, length: 50 }
      )
    )
      break;
  }
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// 5. Overhead footbridges (>= 14 m clearance over the racing surface)
// ---------------------------------------------------------------------------------------------------------

const BRIDGE_STATIONS: readonly number[] = [1450, 2850, 5320, 6350];

function buildBridges(track: BuiltTrackData, mats: Materials, pts: Float64Array): { group: THREE.Group; minHeightOverTrack: number } {
  const group = new THREE.Group();
  group.name = "Spa_Bridges";
  let minHeightOverTrack = Infinity;
  for (const st of BRIDGE_STATIONS) {
    const f = frameOf(track.getSampleAtDistance(st));
    const spanL = f.wl + 4.2;
    const spanR = f.wr + 4.2;
    const g = new THREE.Group();
    g.name = `SpaBridge_${st}`;
    const leftAxis = new THREE.Vector3(-f.rx, 0, -f.rz);
    const zAxis = new THREE.Vector3(f.tx, 0, f.tz);
    g.position.set(f.x, f.y, f.z);
    g.setRotationFromMatrix(new THREE.Matrix4().makeBasis(leftAxis, UP, zAxis));
    const width = spanL + spanR + 3.0;
    const midX = (spanL - spanR) * 0.5;
    const deckY = 15.4; // deck 1.6 m thick: bottom 14.6 m over the road
    const deck = new THREE.Mesh(new THREE.BoxGeometry(width, 1.6, 4.0), mats.steel);
    deck.position.set(midX, deckY, 0);
    deck.name = "SpaBridge_deck";
    g.add(deck);
    const deckTop = new THREE.Mesh(new THREE.BoxGeometry(width + 0.4, 0.28, 4.4), mats.accentYellow);
    deckTop.position.set(midX, deckY + 0.95, 0);
    g.add(deckTop);
    const rail = new THREE.Mesh(new THREE.BoxGeometry(width, 0.9, 0.16), mats.accentRed);
    rail.position.set(midX, deckY + 1.5, 1.9);
    g.add(rail);
    const legH = deckY + 1.2;
    for (const lx of [spanL + 1.2, -(spanR + 1.2)] as const) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(1.6, legH + 2.0, 3.4), mats.concrete);
      // buried 2 m into the hillside so the leg meets the terrain on the slope
      leg.position.set(lx, legH * 0.5 - 1.0, 0);
      leg.name = "SpaBridge_leg";
      g.add(leg);
    }
    group.add(g);
    minHeightOverTrack = Math.min(minHeightOverTrack, deckY - 0.8);
    const legClear = Math.min(
      footprintClearance(pts, f.x - f.rx * (spanL + 1.2), f.z - f.rz * (spanL + 1.2), f.rx, f.rz, 0.8, 1.7),
      footprintClearance(pts, f.x + f.rx * (spanR + 1.2), f.z + f.rz * (spanR + 1.2), f.rx, f.rz, 0.8, 1.7)
    );
    if (legClear < 1.0) console.warn("[spa] footbridge leg close to barriers at s=", st, legClear.toFixed(2));
  }
  return { group, minHeightOverTrack };
}

// ---------------------------------------------------------------------------------------------------------
// 6. Catch-fence poles along the fast straights & trackside direction signs
// ---------------------------------------------------------------------------------------------------------

function buildTrackside(track: BuiltTrackData, mats: Materials, pts: Float64Array): THREE.Group {
  const group = new THREE.Group();
  group.name = "Spa_Trackside";
  const L = track.totalLengthM;
  const poleSpots: { x: number; y: number; z: number; rot: number }[] = [];
  // Kemmel straight (1250-2200), main straight (6740-7004 & 0-200), Blanchimont run (5150-6520)
  const ranges: [number, number][] = [
    [1250, 2200],
    [6740, L + 200],
    [5150, 6520],
  ];
  for (const [a, b] of ranges) {
    for (let s = a; s <= b; s += 26) {
      const w = ((s % L) + L) % L;
      for (const side of [-1, 1] as const) {
        const pose = sideFrame(track, w, side, 1.6);
        if (footprintClearance(pts, pose.x, pose.z, pose.ax, pose.az, 0.12, 0.12) < 1.1) continue;
        poleSpots.push({ x: pose.x, y: pose.y, z: pose.z, rot: Math.atan2(pose.tz, pose.tx) });
      }
    }
  }
  if (poleSpots.length) {
    const poleGeo = new THREE.BoxGeometry(0.14, 5.4, 0.14);
    const poles = new THREE.InstancedMesh(poleGeo, mats.pole, poleSpots.length);
    const topGeo = new THREE.BoxGeometry(0.22, 0.18, 0.22);
    const tops = new THREE.InstancedMesh(topGeo, mats.signWhite, poleSpots.length);
    const dummy = new THREE.Object3D();
    poleSpots.forEach((p, i) => {
      dummy.position.set(p.x, p.y + 2.7, p.z);
      dummy.rotation.set(0, p.rot, 0);
      dummy.updateMatrix();
      poles.setMatrixAt(i, dummy.matrix);
      dummy.position.set(p.x, p.y + 5.45, p.z);
      dummy.updateMatrix();
      tops.setMatrixAt(i, dummy.matrix);
    });
    poles.instanceMatrix.needsUpdate = true;
    tops.instanceMatrix.needsUpdate = true;
    poles.computeBoundingSphere();
    tops.computeBoundingSphere();
    poles.name = "CatchFencePoles";
    tops.name = "CatchFenceTops";
    group.add(poles, tops);
  }
  // Green direction boards before the main braking zones
  const signAt: [number, -1 | 1][] = [
    [2130, -1],
    [6350, -1],
    [110, 1],
    [4780, 1],
  ];
  signAt.forEach(([s, side], i) => {
    const pose = sideFrame(track, s, side, 3.6);
    if (footprintClearance(pts, pose.x, pose.z, pose.ax, pose.az, 0.2, 2.2) < 1.2) return;
    const g = new THREE.Group();
    g.name = `SpaSign_${i}`;
    setFrame(g, pose.x, pose.y, pose.z, pose.ax, pose.az);
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.18, 1.3, 4.0), mats.signGreen);
    panel.position.set(0, 2.2, 0);
    g.add(panel);
    for (const dz of [-1.5, 1.5]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.16, 3.0, 0.16), mats.darkSteel);
      leg.position.set(0, 1.2, dz);
      g.add(leg);
    }
    group.add(g);
  });
  return group;
}

// ---------------------------------------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------------------------------------

export interface SpaSceneryInfo {
  group: THREE.Group;
  clearances: Record<string, number>;
  /** Lowest point of the overhead footbridge decks over the racing surface (m) */
  bridgeMinClearanceM: number;
  /** Minimum distance of the terrain inner ring from the barrier lines (m) */
  terrainMinToBarrierM: number;
  /** How far the terrain inner ring sits below the road surface (m, minimum around the lap) */
  terrainBelowRoadM: number;
  /** Minimum clearance of the distant rolling hills' footprints from the barrier corridor (m) */
  hillsClearanceM: number;
  terrainModel: TerrainModel;
}

export function buildSpaScenery(track: BuiltTrackData): THREE.Group {
  return buildSpaSceneryDetailed(track).group;
}

export function buildSpaSceneryDetailed(track: BuiltTrackData): SpaSceneryInfo {
  const root = new THREE.Group();
  root.name = "SpaScenery";
  const mats = createMaterials();
  const pts = barrierWallPoints(track);
  const tm = makeTerrainModel(track);
  const clearances: Record<string, number> = {};

  const terrain = buildTerrain(track, mats, tm);
  root.add(terrain.group);
  clearances["terrain inner ring below road"] = terrain.belowRoadMin;
  clearances["terrain inner ring barrier inset"] = terrain.minVertexToBarrierM;

  const hills = buildHills(mats, pts, tm);
  root.add(hills.group);
  clearances["rolling hills footprint"] = hills.minClearance;

  root.add(buildForest(track, mats, pts, tm));
  root.add(buildGrandstands(track, mats, pts));
  const pit = buildPitBuilding(track, mats, pts);
  if (pit) root.add(pit);

  const bridges = buildBridges(track, mats, pts);
  root.add(bridges.group);
  clearances["overhead footbridges over the track"] = bridges.minHeightOverTrack;

  root.add(buildTrackside(track, mats, pts));

  return {
    group: root,
    clearances,
    bridgeMinClearanceM: bridges.minHeightOverTrack,
    terrainMinToBarrierM: terrain.minVertexToBarrierM,
    terrainBelowRoadM: terrain.belowRoadMin,
    hillsClearanceM: hills.minClearance,
    terrainModel: tm,
  };
}
