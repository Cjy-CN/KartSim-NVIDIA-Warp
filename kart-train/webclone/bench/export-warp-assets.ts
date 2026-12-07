// Authoritative asset exporter for the NVIDIA Warp GPU physics & RL engine.
// Runs from webclone/KartSim-src/client (bundled via esbuild-bench.mjs):
//   node export-warp-assets.mjs <outPrefix> <trackFile> <trackId> <laps> <kartItemId> <kartBuild> <speedVersion> <speedGrade> <booster> <shortcutWalls> <equalBranches> <virtualWalls> <dualBoost>
import { readFileSync, renameSync, writeFileSync } from "node:fs";
import { loadRailRegistry } from "./rail-config";
import { KartEnv } from "./kartenv";
import { buildTrackInfo } from "./kartrl";
import { admitMovingObstacle, type ObstacleTrackNode } from "./src/resources/moving-obstacle.ts";
import { isTrackPrs, type ParsedTrackPrs, type PrsKeyTrack } from "./src/resources/track-prs-animation.ts";

const f32 = Math.fround;
const CELL_FACTOR = 67108864;
const FLOOR_NORMAL_Y = f32(0.6499999761581421);

const SURFACE_CODES: Record<string, number> = {
  MR: 1, HW: 2, dirt: 3, slip: 4, bcharge: 5, "점프": 6, "리셋": 7,
};

function roadFactorFromTag(tag: string | null): number {
  if (!tag || tag.length !== 5 || tag.slice(0, 2) !== "DF" || tag[3] !== ".") return 1.0;
  const tens = tag.charCodeAt(2) - 48;
  const units = tag.charCodeAt(4) - 48;
  if (tens < 0 || tens > 9 || units < 0 || units > 9) return 1.0;
  const value = f32(f32(tens) + f32(f32(units) * f32(0.1)));
  return Number.isFinite(value) && value >= 0 ? value : 1.0;
}

function parseFloat32Safe(value: string): number {
  const parsed = Number.parseFloat(value);
  return Number.isFinite(parsed) ? f32(parsed) : 0;
}

function pairMagnitude(text: string, tensIndex: number, unitsIndex: number): number {
  const tens = f32(f32(text.charCodeAt(tensIndex) - 48) * f32(20));
  const units = f32(f32(text.charCodeAt(unitsIndex) - 48) * f32(2));
  return f32(tens + units);
}

// Road consumer command encoding:
// 0 = none
// 1 = BS: p0 = strength
// 2 = JM: p0 = vertical, p1 = directional
// 3 = DJ: p0 = vx, p1 = vy (from parts[2]), p2 = vz (from -parts[1])
// 4 = BH: p0 = strength, p1 = tx, p2 = ty, p3 = tz
// 5 = MZ: p0 = strength, p1 = tx, p2 = 0, p3 = tz
function parseRoadCommand(tag: string | null): [number, number, number, number, number] {
  if (!tag) return [0, 0, 0, 0, 0];
  if (tag.length === 5 && tag.slice(0, 2) === "BS" && tag[3] === ".") {
    const high = f32(f32(tag.charCodeAt(2) - 48) * f32(10000));
    const low = f32(f32(tag.charCodeAt(4) - 48) * f32(1000));
    return [1, f32(f32(high + low) * f32(3)), 0, 0, 0];
  }
  if (tag.length >= 5 && tag.slice(0, 2) === "JM") {
    if (tag.length === 9 && tag[3] === "." && tag[5] === "/" && tag[7] === ".") {
      return [2, pairMagnitude(tag, 2, 4), pairMagnitude(tag, 6, 8), 0, 0];
    }
    if (tag[3] === ".") {
      const m = pairMagnitude(tag, 2, 4);
      return [2, m, m, 0, 0];
    }
  }
  if (tag.slice(0, 2) === "DJ") {
    const parts = tag.slice(2).split("/");
    if (parts.length >= 3) {
      const vx = parseFloat32Safe(parts[0]!);
      const vy = parseFloat32Safe(parts[2]!);
      const vz = f32(-parseFloat32Safe(parts[1]!));
      return [3, vx, vy, vz, 0];
    }
  }
  if (tag.slice(0, 2) === "BH" && tag[4] === ".") {
    const strength = parseFloat32Safe(tag.slice(3, 6));
    const tx = parseFloat32Safe(tag.slice(7, 10));
    const ty = parseFloat32Safe(tag.slice(15, 18));
    const tz = f32(-parseFloat32Safe(tag.slice(11, 14)));
    return [4, strength, tx, ty, tz];
  }
  if (tag.slice(0, 2) === "MZ" && tag[4] === ".") {
    const strength = parseFloat32Safe(tag.slice(3, 6));
    const tx = parseFloat32Safe(tag.slice(7, 10));
    const tz = f32(-parseFloat32Safe(tag.slice(11, 14)));
    return [5, strength, tx, 0, tz];
  }
  return [0, 0, 0, 0, 0];
}

function getAttr(triangle: any, name: string): string | null {
  const list = triangle?.roadDescriptor?.road?.attributes;
  if (!Array.isArray(list)) return null;
  const found = list.find((entry: any) => entry.name === name);
  return typeof found?.value === "string" ? found.value : null;
}

class BinaryPacker {
  private chunks: Uint8Array[] = [];
  private byteLength = 0;
  readonly manifest: Record<string, { offset: number; dtype: string; shape: number[] }> = {};

  add(name: string, arr: ArrayBufferView, dtype: string, shape: number[]): void {
    // 8-byte alignment
    const pad = (8 - (this.byteLength % 8)) % 8;
    if (pad > 0) {
      this.chunks.push(new Uint8Array(pad));
      this.byteLength += pad;
    }
    const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    this.manifest[name] = { offset: this.byteLength, dtype, shape };
    this.chunks.push(bytes);
    this.byteLength += bytes.byteLength;
  }

  finish(): Buffer {
    return Buffer.concat(this.chunks, this.byteLength);
  }
}

function dotClientF32(a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number {
  const x = f32(a.x * b.x);
  const z = f32(f32(-a.z) * f32(-b.z));
  const y = f32(a.y * b.y);
  return f32(f32(x + z) + y);
}

function lenClientF32(a: { x: number; y: number; z: number }): number {
  return f32(Math.sqrt(dotClientF32(a, a)));
}

function parseKeyTime(record: Uint8Array): number {
  return new DataView(record.buffer, record.byteOffset, record.byteLength).getInt32(0, true);
}

function extractPrsJson(prs: ParsedTrackPrs) {
  const readVec3 = (track?: PrsKeyTrack) => {
    if (!track) return null;
    const times: number[] = [];
    const values: number[] = [];
    for (const rec of track.records) {
      const view = new DataView(rec.buffer, rec.byteOffset, rec.byteLength);
      times.push(view.getInt32(0, true));
      values.push(view.getFloat32(4, true), view.getFloat32(8, true), view.getFloat32(12, true));
    }
    return {
      type: track.type,
      times,
      values,
      range: times.length ? [Math.min(...times), Math.max(...times)] : [prs.firstLastCache[0]! | 0, prs.firstLastCache[1]! | 0],
    };
  };
  const readScalar = (track: PrsKeyTrack) => {
    const times: number[] = [];
    const values: number[] = [];
    const incoming: number[] = [];
    const outgoing: number[] = [];
    for (const rec of track.records) {
      const view = new DataView(rec.buffer, rec.byteOffset, rec.byteLength);
      times.push(view.getInt32(0, true));
      values.push(view.getFloat32(4, true));
      incoming.push(track.type === 0 ? view.getFloat32(8, true) : 0);
      outgoing.push(track.type === 0 ? view.getFloat32(12, true) : 0);
    }
    return { type: track.type, times, values, incoming, outgoing };
  };
  let rotation: any = null;
  if (prs.rotation) {
    if ("records" in prs.rotation) {
      const times: number[] = [];
      const values: number[] = [];
      for (const rec of prs.rotation.records) {
        const view = new DataView(rec.buffer, rec.byteOffset, rec.byteLength);
        times.push(view.getInt32(0, true));
        values.push(
          view.getFloat32(4, true), view.getFloat32(8, true),
          view.getFloat32(12, true), view.getFloat32(16, true),
        );
      }
      rotation = {
        kind: 2,
        type: prs.rotation.type,
        times,
        values,
        range: times.length ? [Math.min(...times), Math.max(...times)] : [prs.firstLastCache[2]! | 0, prs.firstLastCache[3]! | 0],
      };
    } else {
      const axes = (prs.rotation.axes ?? prs.rotation.components ?? []).map(readScalar);
      const allTimes = axes.flatMap(a => a.times);
      rotation = {
        kind: 3,
        type: prs.rotation.type,
        axes,
        range: allTimes.length ? [Math.min(...allTimes), Math.max(...allTimes)] : [prs.firstLastCache[2]! | 0, prs.firstLastCache[3]! | 0],
      };
    }
  }
  const pos = readVec3(prs.position);
  const scl = readVec3(prs.scale);
  if (scl && scl.times.length === 0) {
    scl.range = [prs.firstLastCache[4]! | 0, prs.firstLastCache[5]! | 0];
  }
  return {
    base: {
      phaseWord: prs.base.phaseWord >>> 0,
      frequency: f32(prs.base.frequency),
      cycleMode: prs.base.cycleMode >>> 0,
      startTimeWord: prs.base.startTimeWord ?? null,
      stopTimeWord: prs.base.stopTimeWord ?? null,
    },
    position: pos,
    rotation,
    scale: scl,
  };
}

const [
  outPrefix,
  trackFile,
  trackIdRaw,
  lapsArg,
  kartArg,
  kartBuildArg,
  speedVersionArg,
  speedGradeArg,
  boosterArg,
  shortcutWallsArg,
  equalBranchesArg,
  virtualWallsArg,
  dualBoostArg,
  flyingPetArg,
] = process.argv.slice(2);

if (!outPrefix || !trackFile) {
  console.error("usage: node export-warp-assets.mjs <outPrefix> <trackFile> [trackId] [laps] [kartItemId] [kartBuild] [speedVersion] [speedGrade] [booster] [shortcutWalls] [equalBranches] [virtualWalls] [dualBoost]");
  process.exit(2);
}

const trackId = (trackIdRaw || trackFile).replace(/^.*[\\/]/, "").replace(/-track\.1s$/i, "");
const laps = Number(lapsArg ?? 2);
const kartItemId = Number(kartArg ?? 0);
const kartBuild = kartBuildArg || undefined;
const speedVersion = speedVersionArg || "国服";
const speedGrade = Number(speedGradeArg ?? 7);
const booster = boosterArg === "1";
const shortcutWalls = shortcutWallsArg === "1";
const equalBranches = equalBranchesArg === "1";
const virtualWalls = virtualWallsArg || undefined;
const dualBoost = (dualBoostArg || "auto") as "auto" | "keys" | "assist";
const flyingPet = Math.max(0, Math.trunc(Number(flyingPetArg ?? 0) || 0));

const railConfig = await loadRailRegistry(trackFile);
const env = new KartEnv({
  track: trackFile,
  trackId,
  param: "practiceV1-param.xml",
  laps,
  kartItemId,
  kartBuild,
  flyingPet,
  shortcutWalls,
  booster,
  speedGrade,
  version: speedVersion,
  railConfig,
  virtualWalls,
  dualBoost,
});
const info = buildTrackInfo(env, equalBranches);
const surface: any = env.world.surface;
const triangles: any[] = surface.triangles;
const F = triangles.length;

// 1. Rail registry lookup table (index 0 = none, index 1 = defaultConfig, 2.. = named records)
const railNameToId = new Map<string, number>();
const railTable: { id: string; minVelocity: number; maxVelocity: number; accelFactor: number; resistFactor: number; gravityFactor: number }[] = [];
const defaultRail = railConfig?.defaultConfig ?? {
  minVelocity: f32(f32(50) / f32(3.6)),
  maxVelocity: f32(f32(300) / f32(3.6)),
  accelFactor: 1,
  resistFactor: 1,
  gravityFactor: 0.5,
};
railTable.push({ id: "", ...defaultRail }); // 0 = unused / none
railTable.push({ id: "__default__", ...defaultRail }); // 1 = fallback default
for (const rec of railConfig?.records ?? []) {
  const idStr = String((rec as any).id ?? "");
  if (idStr && !railNameToId.has(idStr)) {
    railNameToId.set(idStr, railTable.length);
    railTable.push({
      id: idStr,
      minVelocity: f32(rec.minVelocity),
      maxVelocity: f32(rec.maxVelocity),
      accelFactor: f32(rec.accelFactor),
      resistFactor: f32((rec as any).resistFactor ?? 1),
      gravityFactor: f32(rec.gravityFactor),
    });
  }
}

// 2. Pack static triangles + attributes
const packer = new BinaryPacker();
const triVerts = new Float32Array(F * 9); // [F, 3, 3] flat vertices for exact face-indexed wp.Mesh
const triIndices = new Int32Array(F * 3);
const triNormals = new Float32Array(F * 3);
const triAux = new Float32Array(F * 3);
const triSurfaceCode = new Int32Array(F);
const triRoadFactor = new Float32Array(F);
const triRoadCmdKind = new Int32Array(F);
const triRoadCmdParams = new Float32Array(F * 4);
const triRailId = new Int32Array(F);
const triObbIgnored = new Uint8Array(F);
const floorIndicesList: number[] = [];
const floorToOrigList: number[] = [];

let hasSpecial = false;
let hasRails = false;
let hasRoadCmds = false;
const surfaceCounts: Record<string, number> = {};

for (let i = 0; i < F; i++) {
  const t = triangles[i]!;
  const vBase = i * 9;
  triVerts[vBase + 0] = f32(t.a.x); triVerts[vBase + 1] = f32(t.a.y); triVerts[vBase + 2] = f32(t.a.z);
  triVerts[vBase + 3] = f32(t.b.x); triVerts[vBase + 4] = f32(t.b.y); triVerts[vBase + 5] = f32(t.b.z);
  triVerts[vBase + 6] = f32(t.c.x); triVerts[vBase + 7] = f32(t.c.y); triVerts[vBase + 8] = f32(t.c.z);
  triIndices[i * 3 + 0] = i * 3 + 0;
  triIndices[i * 3 + 1] = i * 3 + 1;
  triIndices[i * 3 + 2] = i * 3 + 2;

  const nx = f32(t.normal.x), ny = f32(t.normal.y), nz = f32(t.normal.z);
  triNormals[i * 3 + 0] = nx; triNormals[i * 3 + 1] = ny; triNormals[i * 3 + 2] = nz;
  triAux[i * 3 + 0] = f32(t.auxiliaryDirection?.x ?? 0);
  triAux[i * 3 + 1] = f32(t.auxiliaryDirection?.y ?? 1);
  triAux[i * 3 + 2] = f32(t.auxiliaryDirection?.z ?? 0);

  if (Math.abs(ny) >= FLOOR_NORMAL_Y) {
    floorIndicesList.push(i * 3 + 0, i * 3 + 1, i * 3 + 2);
    floorToOrigList.push(i);
  }

  const surf = getAttr(t, "surface");
  const rail = getAttr(t, "rail");
  surfaceCounts[surf ?? "<none>"] = (surfaceCounts[surf ?? "<none>"] ?? 0) + 1;

  const sc = surf ? (SURFACE_CODES[surf] ?? 0) : 0;
  triSurfaceCode[i] = sc;
  if (sc === 1 || sc === 2) hasSpecial = true;

  triRoadFactor[i] = roadFactorFromTag(surf);
  const [ck, p0, p1, p2, p3] = parseRoadCommand(surf);
  triRoadCmdKind[i] = ck;
  if (ck !== 0) hasRoadCmds = true;
  triRoadCmdParams[i * 4 + 0] = p0;
  triRoadCmdParams[i * 4 + 1] = p1;
  triRoadCmdParams[i * 4 + 2] = p2;
  triRoadCmdParams[i * 4 + 3] = p3;

  if (rail) {
    hasRails = true;
    triRailId[i] = railNameToId.get(rail) ?? 1;
  } else {
    triRailId[i] = 0;
  }
  triObbIgnored[i] = surface.obbIgnored?.[i] ? 1 : 0;
}

packer.add("tri_verts", triVerts, "float32", [F * 3, 3]);
packer.add("tri_indices", triIndices, "int32", [F * 3]);
packer.add("tri_normals", triNormals, "float32", [F, 3]);
packer.add("tri_aux", triAux, "float32", [F, 3]);
packer.add("tri_surface_code", triSurfaceCode, "int32", [F]);
packer.add("tri_road_factor", triRoadFactor, "float32", [F]);
packer.add("tri_road_cmd_kind", triRoadCmdKind, "int32", [F]);
packer.add("tri_road_cmd_params", triRoadCmdParams, "float32", [F, 4]);
packer.add("tri_rail_id", triRailId, "int32", [F]);
packer.add("tri_obb_ignored", triObbIgnored, "uint8", [F]);
packer.add("floor_indices", new Int32Array(floorIndicesList), "int32", [floorIndicesList.length]);
packer.add("floor_to_orig", new Int32Array(floorToOrigList), "int32", [floorToOrigList.length]);

// 3. Export CSR 4m XZ Cell Grid (exact StaticTrackSurface.cells membership for OBB contact ordering)
const decodedCells: [number, number, number[]][] = [];
let cellX0 = Infinity, cellY0 = Infinity, cellX1 = -Infinity, cellY1 = -Infinity;
let totalCellItems = 0;
for (const [key, occupants] of surface.cells.entries() as Iterable<[number, number[]]>) {
  const cx = Math.round(key / CELL_FACTOR);
  const cy = key - cx * CELL_FACTOR;
  if (cx * CELL_FACTOR + cy !== key) throw new Error(`Cannot decode cell key ${key}`);
  decodedCells.push([cx, cy, occupants]);
  if (cx < cellX0) cellX0 = cx;
  if (cy < cellY0) cellY0 = cy;
  if (cx > cellX1) cellX1 = cx;
  if (cy > cellY1) cellY1 = cy;
  totalCellItems += occupants.length;
}
const cellW = decodedCells.length ? (cellX1 - cellX0 + 1) : 0;
const cellH = decodedCells.length ? (cellY1 - cellY0 + 1) : 0;
const cellOffsets = new Int32Array(cellW * cellH + 1);
for (const [cx, cy, occ] of decodedCells) {
  cellOffsets[(cy - cellY0) * cellW + (cx - cellX0) + 1] = occ.length;
}
for (let i = 1; i < cellOffsets.length; i++) cellOffsets[i] = cellOffsets[i - 1]! + cellOffsets[i]!;
const cellTris = new Int32Array(totalCellItems);
const cellMinY = new Float32Array(cellW * cellH).fill(Infinity);
const cellMaxY = new Float32Array(cellW * cellH).fill(-Infinity);
for (const [cx, cy, occ] of decodedCells) {
  const cell = (cy - cellY0) * cellW + (cx - cellX0);
  const base = cellOffsets[cell]!;
  let lo = Infinity, hi = -Infinity;
  for (let k = 0; k < occ.length; k++) {
    const ti = occ[k]!;
    cellTris[base + k] = ti;
    const ay = triVerts[ti * 9 + 1]!, by = triVerts[ti * 9 + 4]!, cyv = triVerts[ti * 9 + 7]!;
    if (ay < lo) lo = ay;
    if (by < lo) lo = by;
    if (cyv < lo) lo = cyv;
    if (ay > hi) hi = ay;
    if (by > hi) hi = by;
    if (cyv > hi) hi = cyv;
  }
  cellMinY[cell] = lo;
  cellMaxY[cell] = hi;
}
packer.add("cell_offsets", cellOffsets, "int32", [cellOffsets.length]);
packer.add("cell_tris", cellTris, "int32", [cellTris.length]);
packer.add("cell_min_y", cellMinY, "float32", [cellMinY.length]);
packer.add("cell_max_y", cellMaxY, "float32", [cellMaxY.length]);

// 4. Route sections, frames, gates, RL TrackInfo
const sections: any[] = env.world.sections;
const S = sections.length;
const secLength = new Float32Array(S);
const secIsRail = new Uint8Array(S);
const frameOffsets = new Int32Array(S + 1);
const outOffsets = new Int32Array(S + 1);
const inOffsets = new Int32Array(S + 1);
let totalFrames = 0, totalOut = 0, totalIn = 0;
for (let s = 0; s < S; s++) {
  const sec = sections[s]!;
  secLength[s] = f32(sec.length);
  secIsRail[s] = String(sec.surface ?? "").includes("rail") ? 1 : 0;
  frameOffsets[s] = totalFrames; totalFrames += (sec.frames?.length ?? 0);
  outOffsets[s] = totalOut; totalOut += (sec.outgoing?.length ?? 0);
  inOffsets[s] = totalIn; totalIn += (sec.incoming?.length ?? 0);
}
frameOffsets[S] = totalFrames;
outOffsets[S] = totalOut;
inOffsets[S] = totalIn;

const framePos = new Float32Array(totalFrames * 3);
const frameFwd = new Float32Array(totalFrames * 3);
const frameUp = new Float32Array(totalFrames * 3);
const framePrefix = new Float32Array(totalFrames);

const outTarget = new Int32Array(totalOut);
const outGateTris = new Float32Array(totalOut * 18); // [E, 2, 3, 3]
const outGateNorm = new Float32Array(totalOut * 3);
const outGateFinal = new Uint8Array(totalOut);

const inTarget = new Int32Array(totalIn);
const inGateTris = new Float32Array(totalIn * 18);
const inGateNorm = new Float32Array(totalIn * 3);

let fi = 0, oi = 0, ii = 0;
for (let s = 0; s < S; s++) {
  const sec = sections[s]!;
  let dist = 0;
  const frames: any[] = sec.frames ?? [];
  for (let k = 0; k < frames.length; k++) {
    const fr = frames[k]!;
    if (k > 0) {
      const prev = frames[k - 1]!.position;
      const dx = f32(fr.position.x - prev.x);
      const dy = f32(fr.position.y - prev.y);
      const dz = f32(fr.position.z - prev.z);
      dist = f32(dist + lenClientF32({ x: dx, y: dy, z: dz }));
    }
    framePrefix[fi] = dist;
    framePos[fi * 3 + 0] = f32(fr.position.x); framePos[fi * 3 + 1] = f32(fr.position.y); framePos[fi * 3 + 2] = f32(fr.position.z);
    frameFwd[fi * 3 + 0] = f32(fr.forward.x); frameFwd[fi * 3 + 1] = f32(fr.forward.y); frameFwd[fi * 3 + 2] = f32(fr.forward.z);
    frameUp[fi * 3 + 0] = f32(fr.up.x); frameUp[fi * 3 + 1] = f32(fr.up.y); frameUp[fi * 3 + 2] = f32(fr.up.z);
    fi++;
  }
  for (const edge of sec.outgoing ?? []) {
    outTarget[oi] = edge.section;
    outGateFinal[oi] = edge.gate.final ? 1 : 0;
    outGateNorm[oi * 3 + 0] = f32(edge.gate.normal.x);
    outGateNorm[oi * 3 + 1] = f32(edge.gate.normal.y);
    outGateNorm[oi * 3 + 2] = f32(edge.gate.normal.z);
    for (let t = 0; t < 2; t++) {
      for (let v = 0; v < 3; v++) {
        const pt = edge.gate.triangles[t][v];
        const base = oi * 18 + t * 9 + v * 3;
        outGateTris[base + 0] = f32(pt.x); outGateTris[base + 1] = f32(pt.y); outGateTris[base + 2] = f32(pt.z);
      }
    }
    oi++;
  }
  for (const edge of sec.incoming ?? []) {
    inTarget[ii] = edge.section;
    inGateNorm[ii * 3 + 0] = f32(edge.gate.normal.x);
    inGateNorm[ii * 3 + 1] = f32(edge.gate.normal.y);
    inGateNorm[ii * 3 + 2] = f32(edge.gate.normal.z);
    for (let t = 0; t < 2; t++) {
      for (let v = 0; v < 3; v++) {
        const pt = edge.gate.triangles[t][v];
        const base = ii * 18 + t * 9 + v * 3;
        inGateTris[base + 0] = f32(pt.x); inGateTris[base + 1] = f32(pt.y); inGateTris[base + 2] = f32(pt.z);
      }
    }
    ii++;
  }
}

packer.add("sec_length", secLength, "float32", [S]);
packer.add("sec_is_rail", secIsRail, "uint8", [S]);
packer.add("frame_offsets", frameOffsets, "int32", [S + 1]);
packer.add("frame_pos", framePos, "float32", [totalFrames, 3]);
packer.add("frame_fwd", frameFwd, "float32", [totalFrames, 3]);
packer.add("frame_up", frameUp, "float32", [totalFrames, 3]);
packer.add("frame_prefix", framePrefix, "float32", [totalFrames]);
packer.add("out_offsets", outOffsets, "int32", [S + 1]);
packer.add("out_target", outTarget, "int32", [totalOut]);
packer.add("out_gate_tris", outGateTris, "float32", [totalOut, 2, 3, 3]);
packer.add("out_gate_norm", outGateNorm, "float32", [totalOut, 3]);
packer.add("out_gate_final", outGateFinal, "uint8", [totalOut]);
packer.add("in_offsets", inOffsets, "int32", [S + 1]);
packer.add("in_target", inTarget, "int32", [totalIn]);
packer.add("in_gate_tris", inGateTris, "float32", [totalIn, 2, 3, 3]);
packer.add("in_gate_norm", inGateNorm, "float32", [totalIn, 3]);

// RL gate_in/gate_out/next/chord/branch/starts/finish/shortcuts
const gateInC = new Float32Array(S * 3), gateInN = new Float32Array(S * 3);
const gateOutC = new Float32Array(S * 3), gateOutN = new Float32Array(S * 3);
const nextSec = new Int32Array(S);
const chord = new Float32Array(S);
const branchMetres = new Float32Array(S);
const secDist = new Float32Array(S);
const finishReg = new Float32Array(S);
const finishFin = new Float32Array(S);
const finishGuard = new Uint8Array(S);
const jumpHint = new Float32Array(S);
const shortcutPref = new Int32Array(S).fill(-1);
for (const fork of info.shortcutForks ?? []) shortcutPref[fork.section] = fork.preferred;

for (let s = 0; s < S; s++) {
  const gi = info.gateIn[s]!, go = info.gateOut[s]!;
  gateInC[s * 3] = gi.c.x; gateInC[s * 3 + 1] = gi.c.y; gateInC[s * 3 + 2] = gi.c.z;
  gateInN[s * 3] = gi.n.x; gateInN[s * 3 + 1] = gi.n.y; gateInN[s * 3 + 2] = gi.n.z;
  gateOutC[s * 3] = go.c.x; gateOutC[s * 3 + 1] = go.c.y; gateOutC[s * 3 + 2] = go.c.z;
  gateOutN[s * 3] = go.n.x; gateOutN[s * 3 + 1] = go.n.y; gateOutN[s * 3 + 2] = go.n.z;
  nextSec[s] = info.next[s]!;
  chord[s] = info.chord[s]!;
  branchMetres[s] = info.branchProgress ? info.branchProgress.metres[s]! : info.chord[s]!;
  secDist[s] = Number.isFinite(info.sectionDistance?.[s]) ? info.sectionDistance![s]! : Number.NaN;
  const fr = info.finish?.regular[s];
  const ff = info.finish?.final[s];
  finishReg[s] = Number.isFinite(fr) ? fr! : Number.POSITIVE_INFINITY;
  finishFin[s] = Number.isFinite(ff) ? ff! : Number.POSITIVE_INFINITY;
  finishGuard[s] = info.finishDriftGuard?.has(s) ? 1 : 0;
  jumpHint[s] = info.jumpHint?.[s] ?? 0;
}
packer.add("gate_in_c", gateInC, "float32", [S, 3]);
packer.add("gate_in_n", gateInN, "float32", [S, 3]);
packer.add("gate_out_c", gateOutC, "float32", [S, 3]);
packer.add("gate_out_n", gateOutN, "float32", [S, 3]);
packer.add("next_sec", nextSec, "int32", [S]);
packer.add("chord", chord, "float32", [S]);
packer.add("branch_metres", branchMetres, "float32", [S]);
packer.add("sec_dist", secDist, "float32", [S]);
packer.add("finish_reg", finishReg, "float32", [S]);
packer.add("finish_fin", finishFin, "float32", [S]);
packer.add("finish_guard", finishGuard, "uint8", [S]);
packer.add("jump_hint", jumpHint, "float32", [S]);
packer.add("shortcut_pref", shortcutPref, "int32", [S]);

// Branch exits CSR (when equalBranches enabled)
const branchExitOffsets = new Int32Array(S + 1);
const branchExitList: number[] = [];
if (info.branchProgress) {
  for (let s = 0; s < S; s++) {
    branchExitOffsets[s] = branchExitList.length;
    for (const ex of info.branchProgress.exits[s] ?? []) branchExitList.push(ex);
  }
  branchExitOffsets[S] = branchExitList.length;
}
packer.add("branch_exit_offsets", branchExitOffsets, "int32", [S + 1]);
packer.add("branch_exit_targets", new Int32Array(branchExitList), "int32", [branchExitList.length]);

// Starts & Shortcut Starts
function packStarts(prefix: string, list: typeof info.starts) {
  const n = list.length;
  const sec = new Int32Array(n);
  const pos = new Float32Array(n * 3);
  const fwd = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    sec[i] = list[i]!.section;
    pos[i * 3] = list[i]!.position.x; pos[i * 3 + 1] = list[i]!.position.y; pos[i * 3 + 2] = list[i]!.position.z;
    fwd[i * 3] = list[i]!.forward.x; fwd[i * 3 + 1] = list[i]!.forward.y; fwd[i * 3 + 2] = list[i]!.forward.z;
  }
  packer.add(`${prefix}_sec`, sec, "int32", [n]);
  packer.add(`${prefix}_pos`, pos, "float32", [n, 3]);
  packer.add(`${prefix}_fwd`, fwd, "float32", [n, 3]);
}
packStarts("starts", info.starts);
packStarts("sc_starts", info.shortcutStarts ?? []);

// 5. Moving Obstacles (node hierarchy + PRS channels + rigid-node local meshes)
const obstacleAnimators: any[] = [];
const obsLocalVertsAll: number[] = [];
const obsNodeMeshList: { animatorIdx: number; nodeIdx: number; triOffset: number; triCount: number }[] = [];

for (const obj of env.obstacleObjects) {
  if (obj.kind !== "ToMovableObject") continue;
  const admission = admitMovingObstacle(obj as any);
  if (admission.status !== "admit" || admission.collisionTriangleCount === 0) continue;

  const animIdx = obstacleAnimators.length;
  const nodes: any[] = [];
  const nodeToIdx = new Map<ObstacleTrackNode, number>();
  const walkNodes = (node: ObstacleTrackNode, parentIdx: number) => {
    const idx = nodes.length;
    nodeToIdx.set(node, idx);
    const prsRaw = node.slotOccurrences?.[1]?.value;
    const prs = prsRaw && isTrackPrs(prsRaw) ? extractPrsJson(prsRaw) : null;
    const pos = Array.from(((node as any).position ?? [0, 0, 0]) as ArrayLike<number>).map(f32);
    const scale = Array.from(((node as any).scale ?? [1, 1, 1]) as ArrayLike<number>).map(f32);
    const basisRaw = ((node as any).transform ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) as number[][];
    const basis = basisRaw.flatMap(row => Array.from(row).map(f32));
    const b0 = (node as any).bounds0;
    const hasBounds = !!(b0?.min && b0?.max);
    nodes.push({
      parent: parentIdx,
      basePosition: pos,
      baseScale: scale,
      baseBasis: basis,
      hasBounds,
      boundsMin: hasBounds ? Array.from(b0.min).map(f32) : [0, 0, 0],
      boundsMax: hasBounds ? Array.from(b0.max).map(f32) : [0, 0, 0],
      prs,
    });
    for (const child of node.children ?? []) walkNodes(child, idx);
  };
  walkNodes(obj.object, -1);

  // Group bindings by rigid nodeIdx (preserve source binding order inside each node)
  const byNode = new Map<number, any[]>();
  for (const b of admission.animator.bindings) {
    const nIdx = nodeToIdx.get(b.node);
    if (nIdx === undefined) throw new Error("Obstacle binding references unknown node");
    let list = byNode.get(nIdx);
    if (!list) { list = []; byNode.set(nIdx, list); }
    list.push(b);
  }
  const meshStart = obsNodeMeshList.length;
  for (const [nIdx, list] of byNode.entries()) {
    const triOffset = obsLocalVertsAll.length / 9;
    for (const b of list) {
      obsLocalVertsAll.push(
        f32(b.localA[0]), f32(b.localA[1]), f32(b.localA[2]),
        f32(b.localB[0]), f32(b.localB[1]), f32(b.localB[2]),
        f32(b.localC[0]), f32(b.localC[1]), f32(b.localC[2]),
      );
    }
    obsNodeMeshList.push({ animatorIdx: animIdx, nodeIdx: nIdx, triOffset, triCount: list.length });
  }
  obstacleAnimators.push({
    velFactor: f32(admission.animator.velFactor),
    pressMode: admission.pressMode === "hard-stop" ? 2 : admission.pressMode === "directional" ? 1 : 0,
    meshStart,
    meshCount: obsNodeMeshList.length - meshStart,
    nodes,
  });
}
packer.add("obs_local_verts", new Float32Array(obsLocalVertsAll), "float32", [obsLocalVertsAll.length / 3, 3]);

// 6. Capture settled Official Start Template via authoritative env.reset()
env.reset();
const v: any = env.v;
const route = env.world.getRouteState(v);
const w = v.wheels;
const r = v.runtime;
const b = v.body;
const vec3List = (u: any) => [f32(u?.x ?? 0), f32(u?.y ?? 0), f32(u?.z ?? 0)];
const nums = new Array<number>(90);
for (let i = 0; i < 90; i++) nums[i] = Number(r.numbers?.[i] ?? 0);
const flgs = new Array<number>(34);
for (let i = 0; i < 34; i++) flgs[i] = r.flags?.[i] ? 1 : 0;
const wSurfTag = getAttr({ roadDescriptor: w.roadDescriptor }, "surface");
const wRailTag = getAttr({ roadDescriptor: w.railContactDescriptor }, "rail");

const officialStartTemplate = {
  now: env.now,
  startAt: env.startAt,
  preStartTicks: env.preStartTicks,
  body: {
    pos: vec3List(b.position),
    vel: vec3List(b.linearVelocity),
    ang: vec3List(b.angularVelocity),
    right: vec3List(b.right),
    forward: vec3List(b.forward),
    up: vec3List(b.up),
  },
  wheels: {
    hit: [0, 1, 2, 3].map(i => (w.hit[i] ? 1 : 0)),
    compression: [0, 1, 2, 3].map(i => f32(w.compression[i] ?? 0)),
    compressionDelta: [0, 1, 2, 3].map(i => f32(w.compressionDelta[i] ?? 0)),
    normals: [0, 1, 2, 3].map(i => vec3List(w.normals[i])),
    averageNormal: vec3List(w.averageNormal),
    surfaceVelocity: vec3List(w.surfaceVelocity),
    auxiliaryDirection: vec3List(w.auxiliaryDirection),
    grounded: w.grounded ? 1 : 0,
    obstacleRayHit: w.obstacleRayHit ? 1 : 0,
    surfaceCode: wSurfTag ? (SURFACE_CODES[wSurfTag] ?? 0) : 0,
    roadFactor: roadFactorFromTag(wSurfTag),
    rail: w.railContactDescriptor ? 1 : 0,
    railId: wRailTag ? (railNameToId.get(wRailTag) ?? 1) : 0,
  },
  runtime: {
    numbers: nums,
    flags: flgs,
    gravity: vec3List(r.gravity),
    specialNormal: vec3List(r.specialNormal),
    stagedExternalForce: vec3List(r.stagedExternalForce),
    stagedExternalTorque: vec3List(r.stagedExternalTorque),
    integrationExtraForce: vec3List(r.integrationExtraForce),
    speedSlots: Array.from(r.speedSlots ?? [-1, -1]).map(Number),
    speedSlotDisabled: Array.from(r.speedSlotDisabled ?? [false, false]).map(x => (x ? 1 : 0)),
    suspensionSpring: r.suspensionSpring ?? null,
    suspensionPositiveDamping: r.suspensionPositiveDamping ?? null,
    suspensionNegativeDamping: r.suspensionNegativeDamping ?? null,
  },
  animation: {
    state: (env as any).animation?.state ?? 0,
    enteredAt: (env as any).animation?.enteredAt ?? 0,
    override: (env as any).animation?.override ?? 0,
    lastPhysicsState: (env as any).lastPhysicsState ?? 0,
  },
  route: {
    section: route.section,
    lap: route.lap,
    localDistance: f32(route.localDistance),
    completedDistance: f32(route.completedDistance),
    distance: f32(route.distance),
  },
};

// Also capture fresh resetAt baseline (exact initial 90 numbers & 34 flags for practice starts & rescues!)
let practiceBaseNumbers = nums.slice();
let practiceBaseFlags = flgs.slice();
let practiceBaseGravity = vec3List(r.gravity);
let practiceBaseSpeedSlots = Array.from(r.speedSlots ?? [-1, -1]).map(Number);
if (info.starts.length > 0) {
  const s0 = info.starts[0]!;
  env.resetAt(s0.section, { position: s0.position, forward: s0.forward, up: { x: 0, y: 1, z: 0 } });
  const pv: any = env.v;
  const pr = pv.runtime;
  practiceBaseNumbers = new Array<number>(90);
  for (let i = 0; i < 90; i++) practiceBaseNumbers[i] = Number(pr.numbers?.[i] ?? 0);
  practiceBaseFlags = new Array<number>(34);
  for (let i = 0; i < 34; i++) practiceBaseFlags[i] = pr.flags?.[i] ? 1 : 0;
  practiceBaseGravity = vec3List(pr.gravity);
  practiceBaseSpeedSlots = Array.from(pr.speedSlots ?? [-1, -1]).map(Number);
}
const practiceStartTemplate = {
  numbers: practiceBaseNumbers,
  flags: practiceBaseFlags,
  gravity: practiceBaseGravity,
  speedSlots: practiceBaseSpeedSlots,
};

// Also capture default fresh vehicle runtime baseline (for practice resetAt!)
const freshStart = env.world.getStart();
const clipMs = new Array<number>(7).fill(-1);
for (const [k, val] of Object.entries(env.profile.clipMs ?? {})) {
  const idx = Number(k);
  if (idx >= 0 && idx < 7) clipMs[idx] = Number(val);
}

// Convert tuning object into plain JSON numbers/booleans
const tuningPlain: Record<string, number | boolean> = {};
for (const [k, val] of Object.entries(v.tuning ?? {})) {
  if (typeof val === "number" || typeof val === "boolean") tuningPlain[k] = val;
}
const shapePlain: Record<string, number> = {};
for (const [k, val] of Object.entries(v.collisionShape ?? {})) {
  if (typeof val === "number") shapePlain[k] = f32(val);
}

const meta = {
  schemaVersion: 1,
  trackId,
  laps,
  kartItemId,
  kartBuild: kartBuild ?? "",
  flyingPet,
  speedVersion,
  speedGrade,
  booster,
  shortcutWalls,
  equalBranches,
  dualBoost,
  capabilities: {
    triangleCount: F,
    floorTriangleCount: floorToOrigList.length,
    sectionCount: S,
    startCount: info.starts.length,
    shortcutStartCount: info.shortcutStarts?.length ?? 0,
    hasSpecial,
    hasRails,
    hasRoadCmds,
    movingObstacleCount: obstacleAnimators.length,
    movingObstacleMeshCount: obsNodeMeshList.length,
    surfaceCounts,
  },
  grid: { x0: cellX0, y0: cellY0, w: cellW, h: cellH },
  routeMeta: {
    firstSection: env.road.firstSection,
    lastSection: env.road.lastSection,
    lapLength: info.lapLength,
    lapDistance: info.lapDistance ?? info.lapLength,
    finishFirst: info.finish?.first ?? env.road.firstSection,
    equalBranches: !!info.branchProgress,
    startFrame: {
      position: vec3List(freshStart.position),
      forward: vec3List(freshStart.forward),
      up: vec3List(freshStart.up),
    },
  },
  rails: {
    captureDistance: 4.0,
    records: railTable,
  },
  obstacles: {
    animators: obstacleAnimators,
    meshes: obsNodeMeshList,
  },
  vehicle: {
    tuning: tuningPlain,
    collisionShape: shapePlain,
    visual: { ...(env as any).visual },
    clipMs,
    itemMode: !!v.itemMode,
    teamBooster: !!v.teamBooster,
    dualBoostAuto: !!v.dualBoostAuto,
    dualBoostAutoArm: !!v.dualBoostAutoArm,
    speedSlotCount: (r.speedSlots ?? []).length,
  },
  officialStartTemplate,
  practiceStartTemplate,
  buffers: packer.manifest,
};

const binBuf = packer.finish();
const tmpBin = `${outPrefix}.bin.tmp`;
const tmpMeta = `${outPrefix}.meta.json.tmp`;
writeFileSync(tmpBin, binBuf);
writeFileSync(tmpMeta, JSON.stringify(meta));
renameSync(tmpBin, `${outPrefix}.bin`);
renameSync(tmpMeta, `${outPrefix}.meta.json`);
console.log(
  `EXPORT_OK track=${trackId} tris=${F} floor=${floorToOrigList.length} sections=${S} ` +
  `starts=${info.starts.length} special=${hasSpecial} rails=${hasRails} obstacles=${obstacleAnimators.length} ` +
  `binBytes=${binBuf.byteLength}`
);
