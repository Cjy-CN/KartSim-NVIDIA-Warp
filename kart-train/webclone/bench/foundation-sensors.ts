// Symmetrical Native Multimodal Sensors (`foundation_obs_v1`, 9464 floats) for Node V8.
// Matches `webclone/warp_env/foundation_sensors.py` and `webclone/rl/foundation_model.py` bit-for-bit:
//   - 0..63    (64):   Native 64-dim dynamics (53 Pro channels + 4-wheel compression + 4-wheel hit + committed/pending gauge + nitro budget)
//   - 64..85   (22):   11-ray RayGrid boundary LiDAR (distance / 80, cliff drop {0,1})
//   - 86..87   (2):    Finish context (last_lap, remaining_km)
//   - 88..119  (32):   Wheel-contact 32-channel surface semantics
//   - 120..122 (3):    Fork context (dist_to_fork / 100, saved_metres / 100, fork_known)
//   - 123..206 (84):   Unit-standardized 84-dim post-build, post-tier, post-flying-pet `VehicleTuning`
//   - 207      (1):    `veh_present` = 1.0
//   - 208..463 (256):  16 metric main-route lookahead gates x 16 floats (12 continuous + 3 flags + 1 valid)
//   - 464..655 (192):  12 alternate fork-branch gates x 16 floats
//   - 656..727 (72):   6 nearest dynamic moving obstacles x 12 floats (rel_pos3, rel_vel3, half_ext3, age1, vel_known1, valid1)
//   - 728..9463(8736): Dual-layer 24x13 BEV (Layer 0 connected support deck + Layer 1 cross-gap/drop landing surface) x 14 packed floats

import type { KartEnv } from "./kartenv";
import type { RayGrid } from "./ray-grid";
import type { TrackInfo } from "./kartrl";
import { finishContext } from "./finish-context";
import { obstacleTriangleCenter, transformObstaclePoint } from "./src/resources/moving-obstacle.ts";

export const FOUNDATION_NATIVE_OBS_DIM = 9464;

export const NATIVE_OFF_DYN = 0;
export const NATIVE_OFF_LIDAR = 64;
export const NATIVE_OFF_FINISH = 86;
export const NATIVE_OFF_WHEEL_SURF = 88;
export const NATIVE_OFF_FORK_CTX = 120;
export const NATIVE_OFF_VEH_PHYS = 123;
export const NATIVE_OFF_VEH_PRESENT = 207;
export const NATIVE_OFF_MAIN_ROUTE = 208;
export const NATIVE_OFF_ALT_ROUTE = 464;
export const NATIVE_OFF_OBSTACLES = 656;
export const NATIVE_OFF_BEV = 728;

export const MAIN_GATE_TARGETS_M = [
  4, 8, 13, 19, 26, 34, 44, 56,
  70, 86, 104, 125, 148, 174, 204, 240,
] as const;

export const BEV_ROWS = 24;
export const BEV_COLS = 13;
export const BEV_PACKED_STRIDE = 14;
export const BEV_X_START_M = -4.0;
export const BEV_X_STEP_M = 2.5;
export const BEV_Z_STEP_M = 2.0;
export const BEV_Z_CENTER_COL = 6;

const f32 = Math.fround;
const clamp = (x: number, lo: number, hi: number) => (x < lo ? lo : x > hi ? hi : x);

const SURFACE_CODES: Record<string, number> = {
  MR: 1, HW: 2, dirt: 3, slip: 4, bcharge: 5, "점프": 6, "리셋": 7,
};

function getAttr(holder: any, name: string): string | null {
  const list = holder?.roadDescriptor?.road?.attributes;
  if (!Array.isArray(list)) return null;
  const found = list.find((entry: any) => entry.name === name);
  return typeof found?.value === "string" ? found.value : null;
}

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

function writeCmdParams4(
  dst: Float32Array,
  offset: number,
  ck: number,
  p0: number,
  p1: number,
  p2: number,
  p3: number,
  qx: number,
  qy: number,
  qz: number,
  fx: number,
  fz: number,
  rx: number,
  rz: number,
): void {
  if (ck === 1) {
    dst[offset] = p0 / 100000.0;
    dst[offset + 1] = 0.0;
    dst[offset + 2] = 0.0;
    dst[offset + 3] = 0.0;
  } else if (ck === 2) {
    dst[offset] = p0 / 50.0;
    dst[offset + 1] = p1 / 50.0;
    dst[offset + 2] = 0.0;
    dst[offset + 3] = 0.0;
  } else if (ck === 3) {
    dst[offset] = (p0 * fx + p2 * fz) / 50.0;
    dst[offset + 1] = (p0 * rx + p2 * rz) / 50.0;
    dst[offset + 2] = p1 / 50.0;
    dst[offset + 3] = 0.0;
  } else if (ck === 4 || ck === 5) {
    const dx = p1 - qx;
    const dz = p3 - qz;
    dst[offset] = p0 / 50.0;
    dst[offset + 1] = clamp((dx * fx + dz * fz) / 50.0, -4.0, 4.0);
    dst[offset + 2] = clamp((dx * rx + dz * rz) / 50.0, -4.0, 4.0);
    dst[offset + 3] = ck === 4 ? clamp((p2 - qy) / 30.0, -2.0, 2.0) : 0.0;
  } else {
    dst[offset] = 0.0;
    dst[offset + 1] = 0.0;
    dst[offset + 2] = 0.0;
    dst[offset + 3] = 0.0;
  }
}

export function extractVehPhys84FromKartEnv(env: KartEnv): Float32Array {
  const v: any = env.v;
  const t: any = v.tuning ?? {};
  const sh: any = v.collisionShape ?? {};
  const vis: any = (env as any).visual ?? {};
  const r: any = v.runtime ?? {};
  const clipMap: Record<string, number> = (env as any).profile?.clipMs ?? {};

  const f = (val: unknown, dflt = 0): number => f32(Number(val ?? dflt));
  const msSec = (val: unknown, dflt = 0): number => Math.trunc(Number(val ?? dflt)) / 1000.0;
  const mass = f(t.mass, 100);
  let sp = r.suspensionSpring;
  if (sp === null || sp === undefined) {
    sp = f32(f32(mass) * f32(58.80000305175781) * f32(0.5));
  } else {
    sp = f(sp, 0);
  }
  const spd = sp === null ? 0 : f(r.suspensionPositiveDamping, 0);
  let snd = r.suspensionNegativeDamping;
  if (snd === null || snd === undefined) {
    snd = f32(f32(sp) * f32(0.20000000298023224));
  } else {
    snd = f(snd, 0);
  }

  const clipSec = (idx: number): number => {
    const raw = idx in clipMap ? Math.trunc(Number(clipMap[idx])) : -1;
    return raw < 0 ? 0.0 : raw / 1000.0;
  };
  const b01 = (flag: unknown): number => (flag ? 1.0 : 0.0);
  const preserveRaw = f(t.driftGaguePreservePercent, 0);
  const preserve = preserveRaw > 1.5 ? preserveRaw / 100.0 : preserveRaw;
  const slotCount = clamp(Math.trunc(Number((r.speedSlots ?? []).length || 2)), 1, 4);

  const out = new Float32Array(84);
  let i = 0;
  // CORE_64 (exact order of VEHICLE_TUNING_CORE_64 in foundation_model.py)
  // 0..7
  out[i++] = mass;
  out[i++] = f(t.forwardAccel);
  out[i++] = f(t.backwardAccel);
  out[i++] = f(t.startForwardAccelSpeed);
  out[i++] = f(t.airFriction);
  out[i++] = f(t.dragFactor);
  out[i++] = f(t.gripBrake);
  out[i++] = f(t.slipBrake);
  // 8..15
  out[i++] = f(t.maxSteerDeg) * (Math.PI / 180.0);
  out[i++] = f(t.steerConstraint);
  out[i++] = f(t.frontGripFactor);
  out[i++] = f(t.rearGripFactor);
  out[i++] = f(t.steerLeanFactor);
  out[i++] = f(t.driftLeanFactor);
  out[i++] = f(t.wheelPosition);
  out[i++] = b01(t.motorcycleType);
  // 16..23
  out[i++] = f(sh.rawHalfWidth, 1);
  out[i++] = f(sh.rawHalfLength, 1);
  out[i++] = f(sh.rawHeight, 1);
  out[i++] = f(sh.scaleX, 1);
  out[i++] = f(sh.scaleY, 1);
  out[i++] = Number(sp);
  out[i++] = spd;
  out[i++] = Number(snd);
  // 24..31
  out[i++] = f(t.driftTrigFactor);
  out[i++] = f(t.driftTrigTime);
  out[i++] = f(t.driftSlipFactor);
  out[i++] = f(t.driftEscapeForce);
  out[i++] = f(t.cornerDrawFactor);
  out[i++] = f(t.driftMaxGauge, 1);
  out[i++] = preserve;
  out[i++] = f(t.driftGaugeFactor);
  // 32..39
  out[i++] = f(t.chargeBoostBySpeed);
  out[i++] = f(t.chargeBoostBySpeedAdded);
  out[i++] = f(t.autoChargeLowSpeed);
  out[i++] = b01(t.driftGaugeReset);
  out[i++] = msSec(t.normalBoosterTime);
  out[i++] = msSec(t.startBoosterTimeSpeed);
  out[i++] = f(t.boostAccelFactor);
  out[i++] = f(t.transAccelFactor);
  // 40..47
  out[i++] = f(t.driftBoostMulAccelFactor);
  out[i++] = msSec(t.driftBoostTick);
  out[i++] = b01(t.useTransformBooster);
  out[i++] = msSec(vis.transformTime, 700);
  out[i++] = b01(vis.isTransformAutoCharge ?? true);
  out[i++] = b01(t.dualBoosterEnabled);
  out[i++] = Math.trunc(Number(t.dualBoosterTickMin ?? 0)) / 100.0;
  out[i++] = Math.trunc(Number(t.dualBoosterTickMax ?? 0)) / 100.0;
  // 48..55
  out[i++] = f(t.dualMulAccelFactor);
  out[i++] = f(t.dualTransLowSpeed);
  out[i++] = slotCount;
  out[i++] = b01(t.chargerEnabled);
  out[i++] = Math.trunc(Number(t.chargerSystemBoosterUseCount ?? 0));
  out[i++] = msSec(t.chargerSystemUseTime);
  out[i++] = f(t.instAccelFactor);
  out[i++] = msSec(t.instAccelGaugeCooldownTime);
  // 56..63
  out[i++] = f(t.instAccelGaugeLength);
  out[i++] = f(t.instAccelGaugeMinUsable);
  out[i++] = f(t.chargeInstAccelGaugeByBoost);
  out[i++] = f(t.chargeInstAccelGaugeByGrip);
  out[i++] = f(t.chargeInstAccelGaugeByWall);
  out[i++] = msSec(t.wallCollGaugeCooldownTime);
  out[i++] = f(t.wallCollGaugeMinVelLoss);
  out[i++] = f(t.wallCollGaugeMaxVelLoss);

  // EXTRA_20 (64..83)
  out[i++] = f(t.wallCollGaugeMinVelBound);
  out[i++] = f(t.chargeInstAccelGaugeByBoostAdded);
  out[i++] = f(t.chargeInstAccelGaugeByWallAdded);
  out[i++] = f(t.instAccelGaugeMinVelBound);
  out[i++] = f(t.instAccelGaugeMinVelLoss);
  out[i++] = msSec(t.teamBoosterTime);
  out[i++] = Math.trunc(Number(t.speedSlotCapacity ?? 2));
  for (let c = 0; c < 7; c++) out[i++] = clipSec(c);
  out[i++] = b01(v.teamBooster);
  out[i++] = b01(env.booster);
  out[i++] = b01(v.dualBoostAuto);
  out[i++] = b01(v.dualBoostAutoArm);
  out[i++] = env.dualBoost === "assist" ? 1.0 : 0.0;
  out[i++] = env.speedGrade === 4 ? 1.0 : 0.0;
  return out;
}

export class FoundationSensorContext {
  readonly triNormals: Float32Array;
  readonly triAux: Float32Array;
  readonly triSurfCode: Int32Array;
  readonly triRoadFactor: Float32Array;
  readonly triCmdKind: Int32Array;
  readonly triCmdParams: Float32Array;
  readonly triRailPresent: Uint8Array;

  readonly numSections: number;
  readonly finishFirst: number;
  readonly secLength: Float32Array;
  readonly secPrefNext: Int32Array;
  readonly secAltNext: Int32Array;
  readonly secOutDeg: Int32Array;
  readonly secIsRail: Uint8Array;
  readonly gateWLeft: Float32Array;
  readonly gateWRight: Float32Array;
  readonly gateBank: Float32Array;
  readonly gateCurv: Float32Array;
  readonly gateJumpHint: Float32Array;

  private vehPhysCache: Float32Array | null = null;
  private readonly rayOrigin = { x: 0, y: 0, z: 0 };
  private readonly rayDir = { x: 0, y: 0, z: 0 };

  constructor(shared: KartEnv, readonly info: TrackInfo) {
    const surface: any = shared.world.surface;
    const triangles: any[] = surface.triangles;
    const F = triangles.length;

    this.triNormals = new Float32Array(F * 3);
    this.triAux = new Float32Array(F * 3);
    this.triSurfCode = new Int32Array(F);
    this.triRoadFactor = new Float32Array(F);
    this.triCmdKind = new Int32Array(F);
    this.triCmdParams = new Float32Array(F * 4);
    this.triRailPresent = new Uint8Array(F);

    for (let i = 0; i < F; i++) {
      const t = triangles[i]!;
      this.triNormals[i * 3] = f32(t.normal.x);
      this.triNormals[i * 3 + 1] = f32(t.normal.y);
      this.triNormals[i * 3 + 2] = f32(t.normal.z);
      this.triAux[i * 3] = f32(t.auxiliaryDirection?.x ?? 0);
      this.triAux[i * 3 + 1] = f32(t.auxiliaryDirection?.y ?? 1);
      this.triAux[i * 3 + 2] = f32(t.auxiliaryDirection?.z ?? 0);

      const surf = getAttr(t, "surface");
      const rail = getAttr(t, "rail");
      this.triSurfCode[i] = surf ? (SURFACE_CODES[surf] ?? 0) : 0;
      this.triRoadFactor[i] = roadFactorFromTag(surf);
      const [ck, p0, p1, p2, p3] = parseRoadCommand(surf);
      this.triCmdKind[i] = ck;
      this.triCmdParams[i * 4] = p0;
      this.triCmdParams[i * 4 + 1] = p1;
      this.triCmdParams[i * 4 + 2] = p2;
      this.triCmdParams[i * 4 + 3] = p3;
      this.triRailPresent[i] = rail ? 1 : 0;
    }

    const sections: any[] = shared.road.sections;
    const S = sections.length;
    this.numSections = S;
    this.finishFirst = info.finish?.first ?? shared.road.firstSection;
    this.secLength = new Float32Array(S);
    this.secPrefNext = new Int32Array(S);
    this.secAltNext = new Int32Array(S).fill(-1);
    this.secOutDeg = new Int32Array(S);
    this.secIsRail = new Uint8Array(S);
    this.gateWLeft = new Float32Array(S);
    this.gateWRight = new Float32Array(S);
    this.gateBank = new Float32Array(S);
    this.gateCurv = new Float32Array(S);
    this.gateJumpHint = new Float32Array(S);

    const prefMap = new Map<number, number>();
    for (const fork of info.shortcutForks ?? []) prefMap.set(fork.section, fork.preferred);

    for (let s = 0; s < S; s++) {
      const sec = sections[s]!;
      this.secLength[s] = f32(sec.length);
      const outEdges: any[] = sec.outgoing ?? [];
      this.secOutDeg[s] = outEdges.length;
      const pref = prefMap.get(s) ?? info.next[s]!;
      this.secPrefNext[s] = pref;
      if (outEdges.length >= 2) {
        for (const edge of outEdges) {
          if (Number(edge.section) !== pref) {
            this.secAltNext[s] = Number(edge.section);
            break;
          }
        }
      }
      this.secIsRail[s] = String(sec.surface ?? "").includes("rail") ? 1 : 0;
      this.gateJumpHint[s] = Number(info.jumpHint?.[s] ?? 0);

      const gOut = info.gateOut[s]!;
      const goCx = f32(gOut.c.x), goCy = f32(gOut.c.y), goCz = f32(gOut.c.z);
      const goNx = f32(gOut.n.x), goNz = f32(gOut.n.z);
      const gh = Math.hypot(goNx, goNz);
      const grx = gh > 1e-4 ? -goNz / gh : 1.0;
      const grz = gh > 1e-4 ? goNx / gh : 0.0;

      const gateObj = (sec.outgoing?.[0] ?? sec.incoming?.[0])?.gate;
      const gTris: any[] = gateObj?.triangles ?? [];
      let minLat = 0.0, maxLat = 0.0;
      let yAtMin = goCy, yAtMax = goCy;
      let hasVerts = false;
      for (const tri of gTris) {
        if (!Array.isArray(tri)) continue;
        for (const pt of tri) {
          const lat = (f32(pt.x) - goCx) * grx + (f32(pt.z) - goCz) * grz;
          const py = f32(pt.y);
          if (!hasVerts) {
            minLat = maxLat = lat;
            yAtMin = yAtMax = py;
            hasVerts = true;
          } else {
            if (lat < minLat) { minLat = lat; yAtMin = py; }
            if (lat > maxLat) { maxLat = lat; yAtMax = py; }
          }
        }
      }
      this.gateWLeft[s] = clamp(-Math.min(0.0, minLat), 1.0, 50.0);
      this.gateWRight[s] = clamp(Math.max(0.0, maxLat), 1.0, 50.0);
      const span = Math.max(1.0, maxLat - minLat);
      this.gateBank[s] = hasVerts ? clamp((yAtMax - yAtMin) / span, -1.0, 1.0) : 0.0;
    }

    for (let s = 0; s < S; s++) {
      const sn = this.secPrefNext[s]!;
      const gi0 = info.gateIn[s]!, go0 = info.gateOut[s]!;
      const gi1 = info.gateIn[sn]!, go1 = info.gateOut[sn]!;
      const h0 = Math.atan2(f32(go0.c.z) - f32(gi0.c.z), f32(go0.c.x) - f32(gi0.c.x));
      const h1 = Math.atan2(f32(go1.c.z) - f32(gi1.c.z), f32(go1.c.x) - f32(gi1.c.x));
      const dh = Math.atan2(Math.sin(h1 - h0), Math.cos(h1 - h0));
      const ch = Math.max(2.0, f32(info.chord[s] ?? 2.0));
      this.gateCurv[s] = clamp((dh / ch) * 20.0, -2.0, 2.0);
    }
  }

  getVehPhys84(env: KartEnv): Float32Array {
    if (!this.vehPhysCache) {
      this.vehPhysCache = extractVehPhys84FromKartEnv(env);
    }
    return this.vehPhysCache;
  }

  private writeGate16(
    out: Float32Array,
    offset: number,
    sec: number,
    fwdArcM: number,
    remFinishM: number,
    px: number,
    py: number,
    pz: number,
    fx: number,
    fz: number,
    rx: number,
    rz: number,
  ): void {
    const g = this.info.gateOut[sec]!;
    const dx = g.c.x - px;
    const dz = g.c.z - pz;
    out[offset + 0] = clamp((dx * fx + dz * fz) / 100.0, -4.0, 4.0);
    out[offset + 1] = clamp((dx * rx + dz * rz) / 100.0, -4.0, 4.0);
    out[offset + 2] = clamp((g.c.y - py) / 30.0, -2.0, 2.0);
    out[offset + 3] = g.n.x * fx + g.n.z * fz;
    out[offset + 4] = g.n.x * rx + g.n.z * rz;
    out[offset + 5] = g.n.y;
    out[offset + 6] = this.gateWLeft[sec]! / 25.0;
    out[offset + 7] = this.gateWRight[sec]! / 25.0;
    out[offset + 8] = this.gateBank[sec]!;
    out[offset + 9] = this.gateCurv[sec]!;
    out[offset + 10] = clamp(fwdArcM / 250.0, 0.0, 2.0);
    out[offset + 11] = clamp(remFinishM / 1000.0, 0.0, 10.0);
    out[offset + 12] = this.secIsRail[sec]!;
    out[offset + 13] = this.gateJumpHint[sec]!;
    out[offset + 14] = this.secOutDeg[sec]! >= 2 ? 1.0 : 0.0;
    out[offset + 15] = 1.0;
  }

  private remFinishAtSection(sec: number, lap: number, localDist: number, laps: number): number {
    const fin = this.info.finish;
    if (!fin) return 0.0;
    const [, metres] = finishContext(fin, { section: sec, lap, localDistance: localDist } as any, laps);
    return Math.max(0.0, metres);
  }

  fillNativeObs(
    out: Float32Array,
    env: KartEnv,
    rays: RayGrid,
    rlSection: number,
    belowFrac: number,
    groundY: number,
    fx: number,
    fz: number,
    rx: number,
    rz: number,
    car33: Float32Array,
    pro20: Float32Array,
    lidar22: Float32Array,
    finish2: Float32Array,
  ): void {
    out.fill(0.0);
    const v: any = env.v;
    const st = v.state;
    const body = v.body;
    const p = body.position;
    const vel = body.linearVelocity;
    const w = v.wheels;
    const r = v.runtime;

    // 1. Native 64-dim dynamics (0..63)
    out.set(car33, NATIVE_OFF_DYN);
    out.set(pro20, NATIVE_OFF_DYN + 33);
    for (let k = 0; k < 4; k++) {
      out[NATIVE_OFF_DYN + 53 + k] = clamp(Number(w.compression?.[k] ?? 0), 0.0, 2.0);
      out[NATIVE_OFF_DYN + 57 + k] = w.hit?.[k] ? 1.0 : 0.0;
    }
    const gmax = Math.max(1.0, Number(v.tuning?.driftMaxGauge ?? 1.0));
    const committed = Number(r.numbers?.[3] ?? 0);
    const pending = Number(r.numbers?.[2] ?? 0);
    out[NATIVE_OFF_DYN + 61] = clamp(committed / gmax, 0.0, 1.5);
    out[NATIVE_OFF_DYN + 62] = clamp(pending / gmax, 0.0, 1.5);
    const phase = Number(r.physicsState ?? 0);
    const normalBoostMs = Math.max(1.0, Number(v.tuning?.normalBoosterTime ?? 3000));
    const actBoostRem = (phase === 3 || phase === 4 || phase === 10)
      ? clamp((Number(r.stateRemainingMs) || 0) / normalBoostMs, 0.0, 1.0)
      : 0.0;
    out[NATIVE_OFF_DYN + 63] = (Number(st.nitro ?? 0) + Math.min(1.0, Math.max(0.0, committed + pending) / gmax) + actBoostRem) / 4.0;

    // 2. LiDAR (64..85) & Finish (86..87)
    out.set(lidar22, NATIVE_OFF_LIDAR);
    out.set(finish2, NATIVE_OFF_FINISH);

    // 3. Wheel-contact 32-dim surface semantics (88..119)
    const ws = NATIVE_OFF_WHEEL_SURF;
    out[ws + 27] = 1.0; // query_known = 1
    if (w.grounded) {
      const surfTag = getAttr({ roadDescriptor: w.roadDescriptor }, "surface");
      const railTag = getAttr({ roadDescriptor: w.railContactDescriptor }, "rail");
      const sc = surfTag ? (SURFACE_CODES[surfTag] ?? 0) : 0;
      const rf = roadFactorFromTag(surfTag);
      const [ck, cp0, cp1, cp2, cp3] = parseRoadCommand(surfTag);
      const wn = w.averageNormal ?? { x: 0, y: 1, z: 0 };
      const wa = w.auxiliaryDirection ?? { x: 0, y: 1, z: 0 };

      out[ws + 0] = 0.0;
      out[ws + 1] = wn.x * fx + wn.z * fz;
      out[ws + 2] = wn.x * rx + wn.z * rz;
      out[ws + 3] = wn.y;
      out[ws + 4] = wa.x * fx + wa.z * fz;
      out[ws + 5] = wa.x * rx + wa.z * rz;
      out[ws + 6] = wa.y;
      out[ws + 7] = rf - 1.0;
      writeCmdParams4(out, ws + 8, ck, cp0, cp1, cp2, cp3, p.x, p.y, p.z, fx, fz, rx, rz);
      if (sc >= 0 && sc < 8) out[ws + 12 + sc] = 1.0;
      if (ck >= 0 && ck < 6) out[ws + 20 + ck] = 1.0;
      out[ws + 26] = railTag || w.railContactDescriptor ? 1.0 : 0.0;
      out[ws + 28] = 1.0; // face_valid = 1
      out[ws + 29] = 0.0;
      out[ws + 30] = 1.0; // reach_known = 1
      out[ws + 31] = 1.0; // reach_score = 1
    }

    // 4. Vehicle physics 84-dim + veh_present (123..207)
    out.set(this.getVehPhys84(env), NATIVE_OFF_VEH_PHYS);
    out[NATIVE_OFF_VEH_PRESENT] = 1.0;

    // 5. Main Route 16 metric lookahead gates (208..463) + Fork Context (120..122) + Alt Route 12 gates (464..655)
    const routeState = env.world.getRouteState(v);
    const curLap = Number(routeState?.lap ?? 1);
    const totalLaps = Number(env.laps ?? 2);
    const giCur = this.info.gateIn[rlSection]!;
    const goCur = this.info.gateOut[rlSection]!;
    const dIn = Math.max(0.0, (p.x - giCur.c.x) * giCur.n.x + (p.y - giCur.c.y) * giCur.n.y + (p.z - giCur.c.z) * giCur.n.z);
    const dOut = Math.max(0.0, (goCur.c.x - p.x) * goCur.n.x + (goCur.c.y - p.y) * goCur.n.y + (goCur.c.z - p.z) * goCur.n.z);
    const curChord = this.info.chord[rlSection] ?? 0.0;
    const localChordM = (dIn + dOut) > 1e-6 ? curChord * (dIn / (dIn + dOut)) : 0.0;
    const remInCur = Math.max(0.0, curChord - localChordM);

    let curS = rlSection;
    let curWalkLap = curLap;
    let accM = remInCur;
    for (let g = 0; g < MAIN_GATE_TARGETS_M.length; g++) {
      const targetM = MAIN_GATE_TARGETS_M[g]!;
      let guard = 0;
      while (accM < targetM && guard++ < 64) {
        const nxt = this.secPrefNext[curS]!;
        if (nxt === curS) break;
        if (nxt === this.finishFirst) curWalkLap++;
        curS = nxt;
        accM += Math.max(0.5, this.info.chord[curS] ?? 0.5);
      }
      const remM = this.remFinishAtSection(curS, curWalkLap, this.secLength[curS]!, totalLaps);
      this.writeGate16(out, NATIVE_OFF_MAIN_ROUTE + g * 16, curS, accM, remM, p.x, p.y, p.z, fx, fz, rx, rz);
    }

    // Search for upcoming multi-exit fork within 180 m
    let scanS = rlSection;
    let scanLap = curLap;
    let scanM = remInCur;
    let foundFork = -1;
    let forkLap = curLap;
    let forkDistM = 0.0;
    for (let step = 0; step < 64 && scanM <= 180.0; step++) {
      if (this.secOutDeg[scanS]! >= 2 && this.secAltNext[scanS]! >= 0) {
        foundFork = scanS;
        forkLap = scanLap;
        forkDistM = scanM;
        break;
      }
      const nxt = this.secPrefNext[scanS]!;
      if (nxt === scanS) break;
      if (nxt === this.finishFirst) scanLap++;
      scanS = nxt;
      scanM += Math.max(0.5, this.info.chord[scanS] ?? 0.5);
    }

    if (foundFork >= 0) {
      const prefBranch = this.secPrefNext[foundFork]!;
      const altBranch = this.secAltNext[foundFork]!;
      const prefLap = prefBranch === this.finishFirst ? forkLap + 1 : forkLap;
      const altLap = altBranch === this.finishFirst ? forkLap + 1 : forkLap;
      const remPref = this.remFinishAtSection(prefBranch, prefLap, 0.0, totalLaps);
      const remAlt = this.remFinishAtSection(altBranch, altLap, 0.0, totalLaps);
      out[NATIVE_OFF_FORK_CTX + 0] = clamp(forkDistM / 100.0, -0.5, 2.0);
      out[NATIVE_OFF_FORK_CTX + 1] = clamp((remAlt - remPref) / 100.0, -2.0, 2.0);
      out[NATIVE_OFF_FORK_CTX + 2] = 1.0;

      let altS = altBranch;
      let altWalkLap = altLap;
      let altArc = forkDistM + Math.max(0.5, this.info.chord[altS] ?? 0.5);
      for (let g = 0; g < 12; g++) {
        const remM = this.remFinishAtSection(altS, altWalkLap, this.secLength[altS]!, totalLaps);
        this.writeGate16(out, NATIVE_OFF_ALT_ROUTE + g * 16, altS, altArc, remM, p.x, p.y, p.z, fx, fz, rx, rz);
        const nxt = this.secPrefNext[altS]!;
        if (nxt === altS) break;
        if (nxt === this.finishFirst) altWalkLap++;
        altS = nxt;
        altArc += Math.max(0.5, this.info.chord[altS] ?? 0.5);
      }
    }

    // 6. Dynamic Moving Obstacles: top-6 nearest within 120 m (656..727)
    const obsMgr = (env as any).obstacles;
    if (obsMgr && obsMgr.count > 0 && typeof obsMgr.sensorStates === "function") {
      const states = obsMgr.sensorStates();
      const candidates: { idx: number; d2: number; cx: number; cy: number; cz: number; vx: number; vy: number; vz: number; hf: number; hr: number; hy: number; ageS: number; velKnown: number }[] = [];

      for (let a = 0; a < states.length; a++) {
        const item = states[a]!;
        const anim = item.animator;
        let cx = 0, cy = 0, cz = 0;
        let vx = 0, vy = 0, vz = 0;
        let minF = Infinity, maxF = -Infinity;
        let minR = Infinity, maxR = -Infinity;
        let minY = Infinity, maxY = -Infinity;

        const tris = anim.currentTriangles;
        if (tris && tris.length > 0) {
          cx = anim.center.x; cy = anim.center.y; cz = anim.center.z;
          const invN = 1.0 / tris.length;
          for (let ti = 0; ti < tris.length; ti++) {
            const tri = tris[ti]!;
            vx += tri.motion.x; vy += tri.motion.y; vz += tri.motion.z;
            for (const pt of [tri.a, tri.b, tri.c]) {
              const df = (pt.x - cx) * fx + (pt.z - cz) * fz;
              const dr = (pt.x - cx) * rx + (pt.z - cz) * rz;
              const dy = pt.y - cy;
              if (df < minF) minF = df; if (df > maxF) maxF = df;
              if (dr < minR) minR = dr; if (dr > maxR) maxR = dr;
              if (dy < minY) minY = dy; if (dy > maxY) maxY = dy;
            }
          }
          vx *= invN; vy *= invN; vz *= invN;
        } else if (anim.bindings.length > 0) {
          // Pre-first-step rendered matrices from `item.nodes`
          const pts: { x: number; y: number; z: number }[] = [];
          let sx = 0, sy = 0, sz = 0;
          for (const bind of anim.bindings) {
            const mat = item.nodes.get(bind.node);
            if (!mat) continue;
            const pa = transformObstaclePoint(bind.localA, mat);
            const pb = transformObstaclePoint(bind.localB, mat);
            const pc = transformObstaclePoint(bind.localC, mat);
            const ctr = obstacleTriangleCenter(pa, pb, pc);
            sx += ctr.x; sy += ctr.y; sz += ctr.z;
            pts.push(pa, pb, pc);
          }
          const nTri = pts.length / 3;
          if (nTri <= 0) continue;
          cx = sx / nTri; cy = sy / nTri; cz = sz / nTri;
          for (const pt of pts) {
            const df = (pt.x - cx) * fx + (pt.z - cz) * fz;
            const dr = (pt.x - cx) * rx + (pt.z - cz) * rz;
            const dy = pt.y - cy;
            if (df < minF) minF = df; if (df > maxF) maxF = df;
            if (dr < minR) minR = dr; if (dr > maxR) maxR = dr;
            if (dy < minY) minY = dy; if (dy > maxY) maxY = dy;
          }
        } else {
          continue;
        }

        const dx = cx - p.x, dy = cy - p.y, dz = cz - p.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 120.0 * 120.0) continue;

        const hf = Number.isFinite(minF) ? clamp((maxF - minF) * 0.5 / 10.0, 0.0, 4.0) : 0.0;
        const hr = Number.isFinite(minR) ? clamp((maxR - minR) * 0.5 / 10.0, 0.0, 4.0) : 0.0;
        const hy = Number.isFinite(minY) ? clamp((maxY - minY) * 0.5 / 10.0, 0.0, 4.0) : 0.0;
        const ageS = anim.lastUpdateMs > 0 ? clamp(Math.max(0, env.now - anim.lastUpdateMs) / 1000.0, 0.0, 2.0) : 0.0;
        const velKnown = item.hasMotion ? 1.0 : 0.0;
        candidates.push({ idx: a, d2, cx, cy, cz, vx, vy, vz, hf, hr, hy, ageS, velKnown });
      }

      candidates.sort((u, w2) => (u.d2 !== w2.d2 ? u.d2 - w2.d2 : u.idx - w2.idx));
      const take = Math.min(6, candidates.length);
      for (let slot = 0; slot < take; slot++) {
        const c = candidates[slot]!;
        const obOff = NATIVE_OFF_OBSTACLES + slot * 12;
        const dx = c.cx - p.x, dy = c.cy - p.y, dz = c.cz - p.z;
        out[obOff + 0] = clamp((dx * fx + dz * fz) / 50.0, -3.0, 3.0);
        out[obOff + 1] = clamp((dx * rx + dz * rz) / 50.0, -3.0, 3.0);
        out[obOff + 2] = clamp(dy / 20.0, -3.0, 3.0);
        if (c.velKnown > 0.5) {
          const rvx = c.vx - vel.x, rvy = c.vy - vel.y, rvz = c.vz - vel.z;
          out[obOff + 3] = clamp((rvx * fx + rvz * fz) / 30.0, -4.0, 4.0);
          out[obOff + 4] = clamp((rvx * rx + rvz * rz) / 30.0, -4.0, 4.0);
          out[obOff + 5] = clamp(rvy / 20.0, -4.0, 4.0);
        }
        out[obOff + 6] = c.hf;
        out[obOff + 7] = c.hr;
        out[obOff + 8] = c.hy;
        out[obOff + 9] = c.ageS;
        out[obOff + 10] = c.velKnown;
        out[obOff + 11] = 1.0;
      }
    }

    // 7. Dual-Layer 24x13 BEV (728..9463): Layer 0 connected deck + Layer 1 cross-gap/drop landing candidate
    const pitchSlope = belowFrac <= 1.0 ? clamp(body.forward.y, -0.35, 0.35) : 0.0;
    const vHoriz = Math.max(15.0, Math.hypot(vel.x, vel.z));
    const ro = this.rayOrigin;
    const rd = this.rayDir;
    const layer1Base = NATIVE_OFF_BEV + BEV_ROWS * BEV_COLS * BEV_PACKED_STRIDE;

    for (let row = 0; row < BEV_ROWS; row++) {
      const xFwd = BEV_X_START_M + row * BEV_X_STEP_M;
      const yRef = groundY + pitchSlope * Math.max(0.0, xFwd);
      const tFly = Math.max(0.0, xFwd) / vHoriz;
      const yBall = p.y + vel.y * tFly - 0.5 * 29.4 * tFly * tFly;

      for (let col = 0; col < BEV_COLS; col++) {
        const zRight = (col - BEV_Z_CENTER_COL) * BEV_Z_STEP_M;
        const qx = p.x + fx * xFwd + rx * zRight;
        const qz = p.z + fz * xFwd + rz * zRight;
        const cellIdx = row * BEV_COLS + col;

        // ---- Layer 0: low deck-following window [yRef + 3.2 -> yRef - 6.8] (prevents +7.8m overpass bleed!) ----
        const off0 = NATIVE_OFF_BEV + cellIdx * BEV_PACKED_STRIDE;
        ro.x = qx; ro.y = yRef + 3.2; ro.z = qz;
        rd.x = 0.0; rd.y = -10.0; rd.z = 0.0;
        const frac0 = rays.queryBest(ro, rd, false);
        const tri0 = rays.lastTri;
        let hit0 = false;
        let hitY0 = yRef;

        if (frac0 <= 1.0 && tri0 >= 0) {
          hit0 = true;
          hitY0 = (yRef + 3.2) - 10.0 * frac0;
          ro.x = qx; ro.y = hitY0 + 0.35; ro.z = qz;
          rd.x = 0.0; rd.y = 2.4; rd.z = 0.0;
          const clearBlocked0 = rays.queryBest(ro, rd, true) <= 1.0 ? 1 : 0;
          this.writeBevHitCell(out, off0, tri0, qx, hitY0, qz, p.y, fx, fz, rx, rz, clearBlocked0, 1, 1.0);
        } else {
          // Confirmed gap / abyss: query_known=1 (bit 1 -> 2), face_valid=0
          out[off0 + 13] = 2 * 64;
        }

        // ---- Layer 1: drop-down lower deck (if hit0) OR across-gap ballistic landing surface (if !hit0) ----
        const off1 = layer1Base + cellIdx * BEV_PACKED_STRIDE;
        const yTop1 = hit0 ? (hitY0 - 1.5) : Math.max(yRef + 6.0, yBall + 4.0);
        const depth1 = hit0 ? -24.0 : -32.0;
        ro.x = qx; ro.y = yTop1; ro.z = qz;
        rd.x = 0.0; rd.y = depth1; rd.z = 0.0;
        const frac1 = rays.queryBest(ro, rd, false);
        const tri1 = rays.lastTri;

        if (frac1 <= 1.0 && tri1 >= 0) {
          const hitY1 = yTop1 + depth1 * frac1;
          ro.x = qx; ro.y = hitY1 + 0.35; ro.z = qz;
          rd.x = 0.0; rd.y = 2.4; rd.z = 0.0;
          const clearBlocked1 = rays.queryBest(ro, rd, true) <= 1.0 ? 1 : 0;
          const reachScore1 = hitY1 <= yBall + 0.5
            ? 1.0
            : Math.exp(-Math.min(10.0, (hitY1 - (yBall + 0.5)) / 2.5));
          this.writeBevHitCell(out, off1, tri1, qx, hitY1, qz, p.y, fx, fz, rx, rz, clearBlocked1, 1, reachScore1);
        } else {
          // Miss on Layer 1: query_known=1 (bit 1 -> 2), reach_known = !hit0 (bit 4 -> 16)
          const status1 = 2 | (hit0 ? 0 : 16);
          out[off1 + 13] = status1 * 64;
        }
      }
    }
  }

  private writeBevHitCell(
    out: Float32Array,
    off: number,
    tri: number,
    qx: number,
    hitY: number,
    qz: number,
    kartY: number,
    fx: number,
    fz: number,
    rx: number,
    rz: number,
    clearanceBlocked: number,
    reachKnown: number,
    reachScore: number,
  ): void {
    const nx = this.triNormals[tri * 3]!, ny = this.triNormals[tri * 3 + 1]!, nz = this.triNormals[tri * 3 + 2]!;
    const ax = this.triAux[tri * 3]!, ay = this.triAux[tri * 3 + 1]!, az = this.triAux[tri * 3 + 2]!;
    const sc = this.triSurfCode[tri]! & 7;
    const rf = this.triRoadFactor[tri]!;
    const ck = this.triCmdKind[tri]!;
    const pBase = tri * 4;

    out[off + 0] = clamp((hitY - kartY) / 10.0, -3.0, 3.0);
    out[off + 1] = nx * fx + nz * fz;
    out[off + 2] = nx * rx + nz * rz;
    out[off + 3] = ny;
    out[off + 4] = ax * fx + az * fz;
    out[off + 5] = ax * rx + az * rz;
    out[off + 6] = ay;
    out[off + 7] = rf - 1.0;
    writeCmdParams4(
      out, off + 8, ck,
      this.triCmdParams[pBase]!, this.triCmdParams[pBase + 1]!,
      this.triCmdParams[pBase + 2]!, this.triCmdParams[pBase + 3]!,
      qx, hitY, qz, fx, fz, rx, rz,
    );
    out[off + 12] = reachScore;
    const railBit = this.triRailPresent[tri] ? 1 : 0;
    // status bits: rail(1) | query_known(2) | face_valid(4) | clearance_blocked(8) | reach_known(16)
    const status = railBit | 2 | 4 | (clearanceBlocked ? 8 : 0) | (reachKnown ? 16 : 0);
    out[off + 13] = sc + 8 * ck + 64 * status;
  }
}
