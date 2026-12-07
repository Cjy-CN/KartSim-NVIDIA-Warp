// Authoritative flying-pet (飞宠, category 52) loader and vehicle spec tuner.
// Matches client/src/timeattack/race-asset-builder.ts (applyFlyingPetSpec / LI) bit-for-bit.
import { readFileSync } from "node:fs";
import { LI as applyFlyingPetSpec } from "./src/generated/library.js";
import { decodeKartBuild, garageRecord } from "./kart-build";

export interface FlyingPetStats {
  dragFactor: number;
  forwardAccel: number;
  driftEscapeForce: number;
  cornerDrawFactor: number;
  normalBoosterTime: number;
  itemBoosterTime: number;
  teamBoosterTime: number;
  startForwardAccelItem: number;
  startForwardAccelSpeed: number;
}

export interface FlyingPetEntry {
  itemId: number;
  internalId: string;
  name: string;
  stats: FlyingPetStats;
  summary: string;
}

let loaded: { version: number; pets: Record<string, FlyingPetEntry>; errors: Record<string, string> } | undefined;

/** Read one flying pet's exported ability stats; itemId 0 means no flying pet and never reads the file. */
export function flyingPet(itemId: number): FlyingPetEntry {
  loaded ??= JSON.parse(readFileSync(new URL("./flying-pets.json", import.meta.url), "utf8"));
  if (loaded!.version !== 1) throw new Error("飞宠资源配置版本不正确，请重新打包训练环境");
  const entry = loaded!.pets[String(itemId)];
  if (!entry) throw new Error(`飞宠 ${itemId} 缺少可核对的物理属性配置：${loaded!.errors?.[String(itemId)] ?? "飞宠不在游戏目录中"}`);
  if (entry.itemId !== itemId || !entry.stats) throw new Error(`飞宠 ${itemId} 的属性配置无效`);
  return entry;
}

/** Apply garage build + flying pet stats + speed tier finalization using the game's exact `LI` helper. */
export function applyFlyingPetAndFinalize<T extends { defaultExceedType: number }>(
  rawSpec: T,
  engineGrade: number | undefined,
  kartBuildCode: string | undefined,
  speedGrade: number,
  body: Record<string, string>,
  flyingPetId: number,
  finalize: (spec: T) => T,
  kartItemId = 0,
): T {
  if (kartBuildCode && kartItemId === 0) throw new Error("练习车不能改装");
  const pet = flyingPet(flyingPetId);
  const garage = kartBuildCode ? garageRecord(decodeKartBuild(kartBuildCode), rawSpec, engineGrade) : {};
  const bodyDoc = {
    body: {
      attributes: Object.entries(body).map(([name, value]) => ({ name: String(name), value: String(value) })),
    },
  };
  return applyFlyingPetSpec(
    rawSpec,
    engineGrade ?? 0,
    garage,
    speedGrade,
    bodyDoc,
    { stats: pet.stats },
    finalize,
  ) as T;
}
