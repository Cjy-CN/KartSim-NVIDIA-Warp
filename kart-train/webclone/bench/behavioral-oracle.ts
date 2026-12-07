// Authoritative Node.js TypeScript behavioral oracle for dual-engine Warp parity tests.
// Runs batches of deterministic `physics` (KartEnv) and `rl` (RlEnv) scenarios and
// writes exact per-frame / per-decision traces as JSON.
//
// Usage (from KartSim-src/client):
//   node behavioral-oracle.mjs <scenarios.json> <output.json>
import { readFileSync, writeFileSync } from "node:fs";
import { KartEnv, type DualBoost, type Keys } from "./kartenv";
import { RlEnv, buildTrackInfo } from "./kartrl";
import { encodeAction } from "./action-space";
import { loadRailRegistry } from "./rail-config";
import { KsvReference } from "./ksv-reference";

const [inFile, outFile] = process.argv.slice(2);
if (!inFile || !outFile) {
  console.error("usage: node behavioral-oracle.mjs <scenarios.json> <output.json>");
  process.exit(2);
}

const f32 = (x: number) => Math.fround(Number(x) || 0);
const vec3 = (v: any) => (v ? [f32(v.x), f32(v.y), f32(v.z)] : [0, 0, 0]);
const SURFACE_CODES: Record<string, number> = {
  MR: 1, HW: 2, dirt: 3, slip: 4, bcharge: 5, "점프": 6, "리셋": 7,
};
function roadFactorFromTag(tag: string): number {
  const m = /^DF(-?\d+(?:\.\d+)?)$/.exec(tag);
  return m ? f32(Number(m[1])) : 1.0;
}
function surfaceTagFromDesc(desc: any): string {
  if (!desc) return "";
  const attrs = desc.road?.attributes;
  if (Array.isArray(attrs)) {
    const found = attrs.find((a: any) => a?.name === "surface");
    if (found && typeof found.value === "string") return found.value.trim();
  }
  const raw = desc.roadTag ?? desc.surfaceTag ?? desc.tag ?? desc.name ?? "";
  return typeof raw === "string" ? raw.trim() : "";
}

function maskToKeys(mask: number): Keys {
  const k: Keys = {};
  if (mask & 1) k.up = true;
  if (mask & 2) k.down = true;
  if (mask & 4) k.left = true;
  if (mask & 8) k.right = true;
  if (mask & 16) k.drift = true;
  if (mask & 32) k.boost = true;
  if (mask & 64) k.exceed = true;
  return k;
}

function applyOverrides(env: KartEnv, ov: any): void {
  if (!ov) return;
  const v: any = env.v;
  const r = v.runtime;
  if (ov.posOffset) {
    v.body.position.x = f32(v.body.position.x + ov.posOffset[0]);
    v.body.position.y = f32(v.body.position.y + ov.posOffset[1]);
    v.body.position.z = f32(v.body.position.z + ov.posOffset[2]);
  }
  if (ov.pos) {
    v.body.position.x = f32(ov.pos[0]);
    v.body.position.y = f32(ov.pos[1]);
    v.body.position.z = f32(ov.pos[2]);
  }
  if (ov.vel) {
    v.body.linearVelocity.x = f32(ov.vel[0]);
    v.body.linearVelocity.y = f32(ov.vel[1]);
    v.body.linearVelocity.z = f32(ov.vel[2]);
  }
  if (ov.ang) {
    v.body.angularVelocity.x = f32(ov.ang[0]);
    v.body.angularVelocity.y = f32(ov.ang[1]);
    v.body.angularVelocity.z = f32(ov.ang[2]);
  }
  if (ov.committedGauge !== undefined) {
    r.committedGauge = f32(ov.committedGauge);
    v.state.boostGauge = v.mainGaugeRatio();
  }
  if (ov.instantGauge !== undefined) {
    r.instantGauge = f32(ov.instantGauge);
  }
  if (ov.speedSlots) {
    for (let i = 0; i < r.speedSlots.length; i++) {
      r.speedSlots[i] = i < ov.speedSlots.length ? Number(ov.speedSlots[i]) : -1;
    }
    v.state.nitro = r.speedSlots.filter((s: number) => s === 6).length;
  }
  if (ov.physicsState !== undefined) r.physicsState = Number(ov.physicsState);
  if (ov.stateRemainingMs !== undefined) r.stateRemainingMs = Number(ov.stateRemainingMs);
  if (ov.dualBoosterState !== undefined) r.dualBoosterState = Number(ov.dualBoosterState);
  if (ov.dualReadyRemainingMs !== undefined) r.dualReadyRemainingMs = Number(ov.dualReadyRemainingMs);
  if (ov.chargerEnabled !== undefined) r.chargerEnabled = Boolean(ov.chargerEnabled);
  if (ov.chargerActive !== undefined) r.chargerActive = Boolean(ov.chargerActive);
  if (ov.chargerExpiryMs !== undefined) r.chargerExpiryMs = Number(ov.chargerExpiryMs);
  if (ov.chargerDurationScale !== undefined) r.chargerDurationScale = f32(ov.chargerDurationScale);
  if (ov.cachedDisplaySpeedKmh !== undefined) r.cachedDisplaySpeedKmh = f32(ov.cachedDisplaySpeedKmh);
  if (ov.lap !== undefined) {
    const rt = env.world.getRouteState(v);
    env.world.routeStates.set(v, { ...rt, lap: Number(ov.lap) });
    (env as any).lastLap = Number(ov.lap);
  }
  if (ov.section !== undefined) {
    env.world.warpRouteToSection(v, Number(ov.section));
    if (ov.lap !== undefined) {
      const rt = env.world.getRouteState(v);
      env.world.routeStates.set(v, { ...rt, lap: Number(ov.lap) });
    }
  }
}

function snapPhysicsFrame(env: KartEnv, tick: number, recordObstacles: boolean): any {
  const v: any = env.v;
  const r = v.runtime;
  const w = v.wheels;
  const rt = env.world.getRouteState(v);
  const nums = new Array<number>(90);
  for (let i = 0; i < 90; i++) nums[i] = Number(r.numbers?.[i] ?? 0);
  const flgs = new Array<number>(34);
  for (let i = 0; i < 34; i++) flgs[i] = r.flags?.[i] ? 1 : 0;
  const out: any = {
    tick,
    now: env.now,
    raceMs: env.raceMs,
    rescues: env.rescues,
    done: env.done || "",
    pos: vec3(v.body.position),
    vel: vec3(v.body.linearVelocity),
    ang: vec3(v.body.angularVelocity),
    right: vec3(v.body.right),
    fwd: vec3(v.body.forward),
    up: vec3(v.body.up),
    kmh: f32(v.displaySpeedKmh()),
    grounded: w.grounded ? 1 : 0,
    wheelHits: [0, 1, 2, 3].map((i) => (w.hit?.[i] ? 1 : 0)),
    wheelComp: [0, 1, 2, 3].map((i) => f32(w.compression?.[i] ?? 0)),
    surfaceCode: (() => {
      const tag = surfaceTagFromDesc(w.roadDescriptor);
      return tag ? (SURFACE_CODES[tag] ?? 0) : 0;
    })(),
    roadFactor: roadFactorFromTag(surfaceTagFromDesc(w.roadDescriptor)),
    railId: w.railContactDescriptor ? 1 : 0,
    surfaceVel: vec3(w.surfaceVelocity),
    physicsState: Number(r.physicsState ?? 0),
    motionMode: Number(r.motionMode ?? 1),
    dualBoosterState: Number(r.dualBoosterState ?? 0),
    stateRemainingMs: Number(r.stateRemainingMs ?? 0),
    speedSlots: Array.from(r.speedSlots ?? []).map(Number),
    nitro: Number(v.state.nitro ?? 0),
    boostGauge: f32(v.state.boostGauge ?? 0),
    boostTime: f32(v.state.boostTime ?? 0),
    drifting: v.state.drifting ? 1 : 0,
    driftTime: f32(v.state.driftTime ?? 0),
    driftDir: Number(v.state.driftDirection ?? 0),
    instantGauge: f32(r.instantGauge ?? 0),
    instantActive: r.instantAccelerationActive ? 1 : 0,
    animState: Number((env as any).animation?.state ?? 0),
    route: {
      section: Number(rt.section),
      lap: Number(rt.lap),
      localDistance: f32(rt.localDistance),
      completedDistance: f32(rt.completedDistance),
      distance: f32(rt.distance),
    },
    numbers: nums,
    flags: flgs,
  };
  if (recordObstacles && (env as any).obstacles) {
    const om = (env as any).obstacles;
    const activeCount = (env.world as any).movingObstacles?.length ?? 0;
    const anim0 = om.animators?.[0];
    const mat0 = anim0?.nodes?.[0]?.worldMatrix ? Array.from(anim0.nodes[0].worldMatrix).map(f32) : [];
    out.obstacles = {
      activeCount,
      anim0Pos: anim0?.nodes?.[0]?.worldMatrix
        ? [f32(anim0.nodes[0].worldMatrix[12]), f32(anim0.nodes[0].worldMatrix[13]), f32(anim0.nodes[0].worldMatrix[14])]
        : [0, 0, 0],
      anim0Mat: mat0,
    };
  }
  return out;
}

const sharedCache = new Map<string, { env: KartEnv; info: any }>();

async function getShared(sc: any): Promise<{ env: KartEnv; info: any }> {
  const trackId = String(sc.track);
  const trackFile = trackId.endsWith("-track.1s") ? trackId : `${trackId}-track.1s`;
  const cleanId = trackId.replace(/^.*[\\/]/, "").replace(/-track\.1s$/i, "");
  const key = JSON.stringify({
    trackFile,
    laps: sc.laps ?? 2,
    kart: sc.kartItemId ?? 0,
    build: sc.kartBuild ?? "",
    ver: sc.speedVersion ?? "国服",
    grade: sc.speedGrade ?? 7,
    booster: !!sc.booster,
    dualBoost: sc.dualBoost ?? "auto",
    scWalls: !!sc.shortcutWalls,
    eqBr: !!sc.equalBranches,
    vw: sc.virtualWalls ?? "",
  });
  const cached = sharedCache.get(key);
  if (cached) return cached;
  const railConfig = await loadRailRegistry(trackFile);
  const env = new KartEnv({
    track: trackFile,
    trackId: cleanId,
    param: "practiceV1-param.xml",
    laps: Number(sc.laps ?? 2),
    kartItemId: Number(sc.kartItemId ?? 0),
    kartBuild: sc.kartBuild || undefined,
    shortcutWalls: !!sc.shortcutWalls,
    booster: !!sc.booster,
    speedGrade: Number(sc.speedGrade ?? 7),
    version: sc.speedVersion || "国服",
    dualBoost: (sc.dualBoost || "auto") as DualBoost,
    railConfig,
    virtualWalls: sc.virtualWalls || undefined,
  });
  const info = buildTrackInfo(env, !!sc.equalBranches);
  const entry = { env, info };
  sharedCache.set(key, entry);
  return entry;
}

const batch = JSON.parse(readFileSync(inFile, "utf8"));
const results: Record<string, any> = {};

for (const sc of batch.scenarios) {
  const { env: shared, info } = await getShared(sc);
  const env = new KartEnv({ track: "", param: "", laps: shared.laps, share: shared });

  if (sc.mode === "physics") {
    if (sc.startType === "practice") {
      const sec = Number(sc.startSection ?? 0);
      const pose = sc.pose ?? (() => {
        const fr = shared.road.sections[sec]!.frames[0]!;
        return { position: fr.position, forward: fr.forward, up: fr.up };
      })();
      env.resetAt(sec, {
        position: Array.isArray(pose.position)
          ? { x: pose.position[0], y: pose.position[1], z: pose.position[2] }
          : pose.position,
        forward: Array.isArray(pose.forward)
          ? { x: pose.forward[0], y: pose.forward[1], z: pose.forward[2] }
          : pose.forward,
        up: pose.up
          ? (Array.isArray(pose.up) ? { x: pose.up[0], y: pose.up[1], z: pose.up[2] } : pose.up)
          : { x: 0, y: 1, z: 0 },
      });
    } else {
      env.reset();
    }
    applyOverrides(env, sc.initialOverrides);

    const recordEvery = Math.max(1, Number(sc.recordEvery ?? 1));
    const recObs = !!sc.recordObstacles;
    const frames: any[] = [snapPhysicsFrame(env, 0, recObs)];
    const keysList: number[] = sc.keys ?? [];
    for (let i = 0; i < keysList.length; i++) {
      env.step(maskToKeys(keysList[i]!));
      const tick = i + 1;
      if (tick % recordEvery === 0 || tick === keysList.length) {
        frames.push(snapPhysicsFrame(env, tick, recObs));
      }
    }
    results[sc.id] = { mode: "physics", track: sc.track, frames };
  } else if (sc.mode === "rl") {
    const opts = sc.rlOptions ?? {};
    let seed = ((Number(opts.seed ?? 1)) * 2654435761) >>> 0;
    const rng = () => {
      seed = (seed + 0x6D2B79F5) >>> 0;
      let t = seed;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const ksvRef = opts.ksvReference
      ? new KsvReference(JSON.parse(readFileSync(opts.ksvReference, "utf8")))
      : undefined;
    const rl = new RlEnv(shared, info, {
      repeat: Number(opts.repeat ?? 2),
      maxSteps: Number(opts.maxSteps ?? 1000),
      officialProb: Number(opts.officialProb ?? 1.0),
      rng,
      finishAware: opts.finishAware !== false,
      gaugeReward: Number(opts.gaugeReward ?? 0),
      flyingStart: !!opts.flyingStart,
      wallPenalty: opts.wallPenalty === undefined ? 0.4 : Number(opts.wallPenalty),
      startSection: opts.startSection !== undefined && opts.startSection >= 0 ? Number(opts.startSection) : undefined,
      localWallPenalty: Number(opts.localWallPenalty ?? 0),
      localSectionStart: Number(opts.localSectionStart ?? -1),
      localSectionEnd: Number(opts.localSectionEnd ?? -1),
      wallSpeedPenalty: Number(opts.wallSpeedPenalty ?? 0),
      finishDriftGuard: opts.finishDriftGuard !== false,
      miniBoostReward: Number(opts.miniBoostReward ?? 0),
      lowSpeedExceedReward: Number(opts.lowSpeedExceedReward ?? 0),
      reverseStart: !!opts.reverseStart,
      shortcutReward: Number(opts.shortcutReward ?? 0),
      shortcutPenalty: Number(opts.shortcutPenalty ?? 0),
      shortcutPractice: Number(opts.shortcutPractice ?? 0),
      ksvReference: ksvRef,
      ksvTimeReward: Number(opts.ksvTimeReward ?? 0),
      ksvRouteReward: Number(opts.ksvRouteReward ?? 0),
    });

    if (sc.startType === "practice" && sc.pose) {
      // First reset official to initialize wrapper, then place at exact deterministic pose
      rl.reset(true);
      const sec = Number(sc.startSection ?? 0);
      const p = sc.pose;
      rl.env.resetAt(sec, {
        position: Array.isArray(p.position) ? { x: p.position[0], y: p.position[1], z: p.position[2] } : p.position,
        forward: Array.isArray(p.forward) ? { x: p.forward[0], y: p.forward[1], z: p.forward[2] } : p.forward,
        up: p.up ? (Array.isArray(p.up) ? { x: p.up[0], y: p.up[1], z: p.up[2] } : p.up) : { x: 0, y: 1, z: 0 },
      });
      applyOverrides(rl.env, sc.initialOverrides);
      // Re-anchor RlEnv tracking fields after exact deterministic practice placement
      const anyRl: any = rl;
      const rt = rl.env.world.getRouteState(rl.env.v);
      anyRl.official = false;
      anyRl.section = rt.section;
      anyRl.base = 0; anyRl.steps = 0; anyRl.outcome = 0; anyRl.raceMs = 0; anyRl.wall = false;
      anyRl.missingGroundSteps = 0; anyRl.ksvReward = 0; anyRl.shortcutBonus = 0; anyRl.shortcutAwarded.clear();
      anyRl.ksvAnchorMs = NaN; anyRl.ksvAnchorRaceMs = NaN;
      anyRl.rescuesSeen = rl.env.rescues; anyRl.rescues = 0; anyRl.rescueGrace = 0;
      anyRl.creepStep = 0; anyRl.creepProgress = 0; anyRl.prev = [0, 0, 0, 0, 0];
      anyRl.gauge = Math.min(rl.env.v.state.boostGauge, 1);
      anyRl.boosters = rl.env.v.state.nitro;
      anyRl.miniBoostActive = rl.env.v.runtime.physicsState === 2;
      anyRl.exceeding = !!rl.env.v.runtime.instantAccelerationActive;
      anyRl.exceedReward.reset(anyRl.exceeding);
      anyRl.potential = anyRl.start = anyRl.best = anyRl.local();
      anyRl.bestStep = 0; anyRl.progress = 0;
      anyRl.lastRouteDistance = rt.distance;
      anyRl.bestDistance = rt.distance;
      anyRl.guardLap = rt.lap;
      anyRl.lastRaceMs = rl.env.now - rl.env.startAt;
      anyRl.observe();
    } else {
      rl.reset(true);
      applyOverrides(rl.env, sc.initialOverrides);
      const anyRl: any = rl;
      const rt = rl.env.world.getRouteState(rl.env.v);
      anyRl.section = rt.section;
      anyRl.gauge = Math.min(rl.env.v.state.boostGauge, 1);
      anyRl.boosters = rl.env.v.state.nitro;
      anyRl.miniBoostActive = rl.env.v.runtime.physicsState === 2;
      anyRl.exceeding = !!rl.env.v.runtime.instantAccelerationActive;
      anyRl.exceedReward.reset(anyRl.exceeding);
      anyRl.potential = anyRl.start = anyRl.best = anyRl.local();
      anyRl.lastRouteDistance = rt.distance;
      anyRl.bestDistance = rt.distance;
      anyRl.guardLap = rt.lap;
      anyRl.observe();
    }

    const obs0 = Array.from(rl.obs).map(f32);
    const stepsOut: any[] = [];
    const actions: number[][] = sc.actions ?? [];
    for (let i = 0; i < actions.length; i++) {
      const a = actions[i]!;
      const code = encodeAction([a[0]!, a[1]!, a[2]!, a[3]!, a[4]!]);
      const [reward, done] = rl.step(code);
      const finalObs = Array.from(rl.obs).map(f32);
      const v: any = rl.env.v;
      const rt = rl.env.world.getRouteState(v);
      const entry: any = {
        step: i + 1,
        reward: Number(reward),
        done: Number(done),
        outcome: Number(rl.outcome),
        progress: Number(rl.progress),
        steps: Number(rl.steps),
        raceMs: Number(rl.raceMs),
        rescues: Number(rl.env.rescues),
        wall: (rl as any).wall ? 1 : 0,
        pos: vec3(v.body.position),
        vel: vec3(v.body.linearVelocity),
        kmh: f32(v.displaySpeedKmh()),
        physicsState: Number(v.runtime.physicsState ?? 0),
        nitro: Number(v.state.nitro ?? 0),
        boostGauge: f32(v.state.boostGauge ?? 0),
        instantGauge: f32(v.runtime.instantGauge ?? 0),
        section: Number(rt.section),
        lap: Number(rt.lap),
        finalObs,
      };
      if (done && sc.autoReset !== false) {
        rl.reset(true);
        entry.obsAfterReset = Array.from(rl.obs).map(f32);
      }
      stepsOut.push(entry);
      if (done && sc.autoReset === false) break;
    }
    results[sc.id] = { mode: "rl", track: sc.track, obs0, steps: stepsOut };
  }
}

writeFileSync(outFile, JSON.stringify({ results }));
console.log(`ORACLE_OK scenarios=${batch.scenarios.length}`);
