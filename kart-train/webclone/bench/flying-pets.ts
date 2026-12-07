// Export all real-physics flying pets (category 52, kind === "flyingPet") from the game's resource mirror.
// Runs next to webclone/KartSim-src/client via esbuild-bench.mjs; no browser or WebGL needed.
import { closeSync, existsSync, openSync, readFileSync, readSync, writeFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import path from "node:path";

(globalThis as any).document ??= { createElement: () => ({ relList: { supports: () => true } }) };
const { Sw, x4 } = await import("./src/generated/library.js") as any;

const mirror = fileURLToPath(new URL("../../site/", import.meta.url));
const apiCatalogPath = fileURLToPath(new URL("../../api/api_shop_catalog.json", import.meta.url));
const shopNames = new Map<number, string>();
if (existsSync(apiCatalogPath)) {
  try {
    const shop = JSON.parse(readFileSync(apiCatalogPath, "utf8"));
    for (const item of shop?.items ?? []) {
      if (item?.kind === "flyingPet" && Number.isInteger(item.itemId) && typeof item.name === "string") {
        shopNames.set(item.itemId, item.name);
      }
    }
  } catch { /* ignore fallback catalog read errors */ }
}

const index = JSON.parse(inflateSync(readFileSync(path.join(mirror, "__p3553/archive-index"))).toString("utf8"),
  (_key, value) => value?.$u8 ? Uint8Array.from(Buffer.from(value.$u8, "base64")) : value);
const manifest = JSON.parse(readFileSync(path.join(mirror, "__p3553/resources"), "utf8"));
function source(name: string, size: number) {
  const read = (start: number, end: number) => {
    const bytes = new Uint8Array(end - start), fd = openSync(path.join(mirror, "p3553", name), "r");
    try {
      for (let cursor = 0; cursor < bytes.length;) {
        const count = readSync(fd, bytes, cursor, bytes.length - cursor, start + cursor);
        if (!count) throw new Error(`${name}: incomplete read`);
        cursor += count;
      }
    } finally { closeSync(fd); }
    return bytes.buffer;
  };
  return { name, size, arrayBuffer: async () => read(0, size),
    slice: (start = 0, end = size) => ({ arrayBuffer: async () => read(start, end) }) };
}

const STAT_LABELS: [string, string][] = [
  ["forwardAccel", "前进加速"],
  ["dragFactor", "风阻系数"],
  ["driftEscapeForce", "漂移脱离力"],
  ["cornerDrawFactor", "弯道加速"],
  ["normalBoosterTime", "个人加速时长"],
  ["teamBoosterTime", "组队加速时长"],
  ["itemBoosterTime", "道具加速时长"],
  ["startForwardAccelSpeed", "竞速起步加速"],
  ["startForwardAccelItem", "道具起步加速"],
];

function formatNum(value: number): string {
  const rounded = Math.round(value * 10000) / 10000;
  return rounded > 0 ? `+${rounded}` : `${rounded}`;
}

function summarizeStats(stats: Record<string, number>): string {
  const parts: string[] = [];
  for (const [key, label] of STAT_LABELS) {
    const value = Number(stats[key] ?? 0);
    if (Number.isFinite(value) && Math.abs(value) > 1e-7) {
      parts.push(`${label} ${formatNum(value)}`);
    }
  }
  return parts.length ? parts.join(" · ") : "无额外竞速属性加成";
}

const library = await Sw.load(manifest.files.map((file: any) => source(file.name, file.size)), undefined, index);
if (library.errors.length) throw new Error(library.errors.join("\n"));

const definitions = (await library.itemTableGarageDefinitions())
  .filter((item: any) => item?.kind === "flyingPet" && Number.isInteger(item.itemId) && item.itemId > 0)
  .sort((a: any, b: any) => a.itemId - b.itemId);

const pets: Record<string, any> = {};
const errors: Record<string, string> = {};
for (const item of definitions) {
  const id = String(item.itemId);
  try {
    const ability = await x4.load(library, item.internalId);
    const stats = ability?.stats ?? {};
    const name = String(shopNames.get(item.itemId) || item.name || item.title || `飞宠 #${item.itemId}`);
    pets[id] = {
      itemId: item.itemId,
      internalId: String(item.internalId),
      name,
      stats,
      summary: summarizeStats(stats),
    };
  } catch (error) {
    errors[id] = error instanceof Error ? error.message : String(error);
  }
}

const output = process.argv[2] ?? "flying-pets.json";
writeFileSync(output, JSON.stringify({ version: 1, revision: manifest.revision, pets, errors }));
console.log(`RESULT flying pets: ${Object.keys(pets).length} loaded; ${Object.keys(errors).length} unavailable`);
if (!Object.keys(pets).length) process.exitCode = 1;
