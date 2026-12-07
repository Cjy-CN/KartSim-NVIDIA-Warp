// Three-mode training studios (Single / Base Model / LoRA), storage path hints,
// batch matrix picker (tracks / karts / build presets / 126 flying pets), and CLI generator.

const DEFAULT_BACKBONES = [
  { id: "mlp_82", label: "经典轻量 MLP (82维)", obsDim: 82, description: "原版 256×2 Tanh 网络，原生兼容离线 AI 司机。" },
  { id: "mlp_82_wide", label: "宽容量 MLP (82维 · 512×3)", obsDim: 82, description: "512×3 大容量 82 维策略网络，支持底模与 LoRA。" },
  { id: "pro_137", label: "Pro 时空滑窗架构 (137维)", obsDim: 137, description: "16 帧因果 Conv1d + 双 Gamma ResMLP，强泛化底模。" },
  { id: "pro_137_xl", label: "Pro XL 大容量底模 (137维)", obsDim: 137, description: "768/1024 超宽残差主干，适合批量联合预训练。" },
  { id: "foundation_base", label: "Foundation 多模态底模 (18.1M · 推荐)", obsDim: 9464, description: "原生双层 BEV + 64-Token 多模态 FiLM-SwiGLU + 32 帧因果历史 + PopArt 池化双头 Critic。" },
  { id: "foundation_xl", label: "Foundation XL 旗舰底模 (56.6M)", obsDim: 9464, description: "原生双层 BEV + 8×512 Actor (25.0M) + 1024 宽池化 Critic (31.6M)，大规模跨图跨车飞宠预训练。" },
];

const DEFAULT_BUILD_PRESETS = [
  { id: "stock", label: "原装车", description: "不做车库改装，保持商店原厂物理" },
  { id: "max_parts", label: "满级部件", description: "按代数自动装配最高数值引擎/方向盘/车轮/加速器" },
  { id: "max_strengthen", label: "满级强化", description: "1–9 代 10/10/10/5；迅车 15 点核心技能" },
  { id: "cube_speed", label: "竞速魔方", description: "最高速度3 + 加速度3 + 漂移最佳化3 (c132393)" },
  { id: "cube_boost", label: "集气魔方", description: "最高速度3 + 个人加速3 + 集气速度3 (c135383)" },
  { id: "full_max", label: "满改毕业套", description: "自动拉满部件 + 满级强化 + 竞速魔方" },
];

const LORA_SCOPES = [
  { id: "foundation_track", label: "Foundation 赛道冲榜预设 (foundation_track)", desc: "全层 QKVO + 后半层 SwiGLU + 动作头 (r=16)，专用于 Foundation 底模单图冲榜" },
  { id: "foundation_full_adapt", label: "Foundation 跨车/飞宠全适配 (foundation_full_adapt)", desc: "在赛道档基础上增挂全层 FiLM + 车辆物理编码末层 (r=8)，适合新世代车/飞宠" },
  { id: "actor_only", label: "通用仅策略网络 (actor_only · 推荐)", desc: "只微调动作与特征分支，兼容全部 MLP / Pro / Foundation 架构" },
  { id: "actor_and_heads", label: "通用策略 + 动作头 (actor_and_heads)", desc: "同时适配动作策略主干与动作输出头" },
  { id: "all", label: "通用全网络适配 (all)", desc: "注入全部 Linear / Conv1d 层，表达力最强" },
];

const backbonesCatalog = () => S.staticCatalog?.backbones?.length ? S.staticCatalog.backbones : DEFAULT_BACKBONES;
const buildPresetsCatalog = () => S.staticCatalog?.buildPresets?.length ? S.staticCatalog.buildPresets : DEFAULT_BUILD_PRESETS;
const baseModelsList = () => Array.isArray(S.o?.baseModels) ? S.o.baseModels : [];
const safeSlug = (raw, fallback = "model") => String(raw || "").trim()
  .replace(/[^A-Za-z0-9_.-]+/g, "-").replace(/-{2,}/g, "-").replace(/^[.-]+|[.-]+$/g, "").slice(0, 60) || fallback;

function ensureBaseDraft() {
  if (!S.baseDraft) {
    S.baseDraft = {
      name: "",
      arch: "pro_137",
      tracks: [S.track || "village_R01"],
      karts: [Number(S.kart || 0)],
      buildPresets: ["stock"],
      flyingPets: [0],
      customLoadouts: [],
      excludedKeys: [],
      mode: TASK_DEFAULTS.mode,
      speedVersion: TASK_DEFAULTS.speedVersion,
      speedTier: TASK_DEFAULTS.speedTier,
      freq: TASK_DEFAULTS.freq,
      hours: 4,
      maxActiveSlots: 4,
      rotateEvery: 5,
      lr: 0.0003,
      machine: null,
      customTrack: S.track || "village_R01",
      customKart: Number(S.kart || 0),
      customBuild: "",
      customPet: 0,
      customWeight: 1,
    };
  }
  return S.baseDraft;
}

function ensureLoraDraft() {
  if (!S.loraDraft) {
    const firstBase = baseModelsList()[0]?.name || "";
    S.loraDraft = {
      baseModel: firstBase,
      name: "",
      multiTarget: false,
      track: S.track || "village_R01",
      kart: Number(S.kart || 0),
      build: taskBuildNow() || "",
      pet: taskPetNow() || 0,
      tracks: [S.track || "village_R01"],
      karts: [Number(S.kart || 0)],
      buildPresets: ["stock"],
      flyingPets: [taskPetNow() || 0],
      mode: TASK_DEFAULTS.mode,
      speedVersion: TASK_DEFAULTS.speedVersion,
      speedTier: TASK_DEFAULTS.speedTier,
      freq: TASK_DEFAULTS.freq,
      loraRank: 16,
      loraAlpha: 32,
      loraScope: "actor_only",
      lr: 0.0005,
      hours: 1.5,
      machine: null,
    };
  }
  const bases = baseModelsList();
  if (bases.length && (!S.loraDraft.baseModel || !bases.some(b => b.name === S.loraDraft.baseModel))) {
    S.loraDraft.baseModel = bases[0].name;
  }
  return S.loraDraft;
}

function storagePathsPreview(mode = S.trainMode) {
  if (mode === "base") {
    const b = ensureBaseDraft();
    const slug = safeSlug(b.name || `base-${b.arch}-${Math.max(1, b.tracks.length)}m-${Math.max(1, b.karts.length)}k`, "base-model");
    return { kindLabel: "底模目录", modelDir: `models/${slug}`, outputDir: `models/${slug}/output` };
  }
  if (mode === "lora") {
    const l = ensureLoraDraft();
    const baseSlug = safeSlug(l.baseModel || "<base_model>", "base");
    const petTag = l.pet > 0 ? `-fp${l.pet}` : "";
    const loraSlug = safeSlug(l.name || `lora-${l.track}-k${l.kart}${petTag}-r${l.loraRank}`, "lora");
    return {
      kindLabel: "嵌套 LoRA 目录",
      modelDir: `models/${baseSlug}/loras/${loraSlug}`,
      outputDir: `models/${baseSlug}/loras/${loraSlug}/output`,
    };
  }
  const pet = taskPetNow();
  const build = taskBuildNow();
  const suffix = [
    S.singleArch && S.singleArch !== "mlp_82" ? S.singleArch : "",
    S.kart ? `k${S.kart}` : "k0",
    build ? "mod" : "",
    pet > 0 ? `fp${pet}` : "",
  ].filter(Boolean).join("-");
  const slug = safeSlug(`${S.track || "village_R01"}-${suffix}`, "single-model");
  return { kindLabel: "单图模型目录", modelDir: `models/${slug}`, outputDir: `models/${slug}/output` };
}

function renderStorageHint() {
  const host = $("#modelStorageHint");
  if (!host) return;
  const info = storagePathsPreview(S.trainMode);
  host.innerHTML = `<span class="storageTag">${esc(info.kindLabel)}</span><code>${esc(info.modelDir)}/</code><span class="dim">产出</span><code>${esc(info.outputDir)}/</code>`;
}

function buildCliCommand(mode = S.trainMode, extra = "") {
  const q = value => /\s/.test(String(value)) ? `"${value}"` : String(value);
  const parts = ["python", "kart_train.py"];
  if (mode === "base") {
    const b = ensureBaseDraft();
    const slug = safeSlug(b.name || `base-${b.arch}-${Math.max(1, b.tracks.length)}m-${Math.max(1, b.karts.length)}k`, "base-model");
    parts.push("base", "--name", q(slug), "--arch", q(b.arch));
    if (b.tracks.length) parts.push("--tracks", q(b.tracks.join(",")));
    if (b.karts.length) parts.push("--karts", q(b.karts.join(",")));
    if (b.buildPresets.length) parts.push("--build-presets", q(b.buildPresets.join(",")));
    if (b.flyingPets.length) parts.push("--pets", q(b.flyingPets.join(",")));
    for (const item of b.customLoadouts || []) {
      const spec = [`${item.track}`, `kart=${item.kart}`];
      if (item.build) spec.push(`build=${item.build}`);
      if (item.pet) spec.push(`pet=${item.pet}`);
      if (item.weight && Number(item.weight) !== 1) spec.push(`weight=${item.weight}`);
      parts.push("--add-target", q(spec.join(":")));
    }
    if (b.mode !== TASK_DEFAULTS.mode) parts.push("--mode", q(b.mode));
    if (b.speedVersion !== TASK_DEFAULTS.speedVersion) parts.push("--speed-version", q(b.speedVersion));
    if (b.speedTier !== TASK_DEFAULTS.speedTier) parts.push("--speed-tier", q(b.speedTier));
    const rep = taskRepeat(b.freq || TASK_DEFAULTS.freq);
    if (rep !== 2) parts.push("--repeat", String(rep));
    parts.push("--max-active-slots", String(b.maxActiveSlots || 4), "--rotate-every", String(b.rotateEvery || 5), "--hours", String(b.hours || 4));
  } else if (mode === "lora") {
    const l = ensureLoraDraft();
    const baseName = l.baseModel || "<base_model>";
    const petTag = l.pet > 0 ? `-fp${l.pet}` : "";
    const loraName = safeSlug(l.name || `lora-${l.track}-k${l.kart}${petTag}-r${l.loraRank}`, "lora");
    parts.push("lora", "--base", q(baseName), "--name", q(loraName));
    if (l.multiTarget) {
      if (l.tracks.length) parts.push("--tracks", q(l.tracks.join(",")));
      if (l.karts.length) parts.push("--karts", q(l.karts.join(",")));
      if (l.buildPresets.length) parts.push("--build-presets", q(l.buildPresets.join(",")));
      if (l.flyingPets.length) parts.push("--pets", q(l.flyingPets.join(",")));
    } else {
      parts.push("--track", q(l.track), "--kart", String(l.kart));
      if (l.build) parts.push("--build", q(l.build));
      if (l.pet > 0) parts.push("--pet", String(l.pet));
    }
    parts.push("--rank", String(l.loraRank || 16), "--alpha", String(l.loraAlpha || 32), "--scope", q(l.loraScope || "actor_only"), "--lr", String(l.lr || 0.0005), "--hours", String(l.hours || 1.5));
  } else {
    const race = taskRaceNow();
    const rep = taskRepeatNow();
    const hours = S.taskLevel === "advanced" ? (S.custom.hours || 1) : (S.hours.start || 1);
    parts.push("single", "--track", q(S.track), "--kart", String(S.kart));
    if (S.singleArch && S.singleArch !== "mlp_82") parts.push("--arch", q(S.singleArch));
    if (race.build) parts.push("--build", q(race.build));
    if (race.pet > 0) parts.push("--pet", String(race.pet));
    if (race.mode !== TASK_DEFAULTS.mode) parts.push("--mode", q(race.mode));
    if (race.speedVersion !== TASK_DEFAULTS.speedVersion) parts.push("--speed-version", q(race.speedVersion));
    if (race.speedTier !== TASK_DEFAULTS.speedTier) parts.push("--speed-tier", q(race.speedTier));
    if (rep !== 2) parts.push("--repeat", String(rep));
    parts.push("--hours", String(hours));
  }
  if (extra) parts.push(extra);
  return parts.join(" ");
}

function openCliPreview() {
  const cmd = buildCliCommand(S.trainMode);
  const dryCmd = buildCliCommand(S.trainMode, "--dry-run");
  const dispatchCmd = buildCliCommand(S.trainMode, "--dispatch");
  const info = storagePathsPreview(S.trainMode);
  put("cliPreviewBody", `
    <div class="cliBlock">
      <div class="cliBlockHead"><b>1. 终端直接运行（无需打开面板或 farm，独立落盘到 <code>${esc(info.modelDir)}/</code>）</b><button type="button" class="small primary" data-act="cli-copy-text" data-cli="${esc(cmd)}">复制命令</button></div>
      <pre class="cliCode">${esc(cmd)}</pre>
    </div>
    <div class="cliBlock">
      <div class="cliBlockHead"><b>2. 仅校验配置与目录（Dry-Run 预览，不启动训练）</b><button type="button" class="small" data-act="cli-copy-text" data-cli="${esc(dryCmd)}">复制命令</button></div>
      <pre class="cliCode">${esc(dryCmd)}</pre>
    </div>
    <div class="cliBlock">
      <div class="cliBlockHead"><b>3. 派发到本机后台 Farm（与网页任务列表同步）</b><button type="button" class="small" data-act="cli-copy-text" data-cli="${esc(dispatchCmd)}">复制命令</button></div>
      <pre class="cliCode">${esc(dispatchCmd)}</pre>
    </div>
    <p class="dim" style="margin-top:10px">在 <code>kart-train/</code> 目录执行；可运行 <code>python kart_train.py guide</code> 查看底模与 LoRA 选型策略速查手册，还支持 <code>python kart_train.py catalog backbones</code>、<code>python kart_train.py catalog lora-scopes</code>、<code>python kart_train.py models list</code>、<code>python kart_train.py merge-lora</code> 和 <code>python kart_train.py eval --ksv ... --fingering ...</code>。</p>
  `, true);
  const dialog = $("#cliPreviewDialog");
  if (dialog && !dialog.open) dialog.showModal();
}

function copyCliText(text) {
  if (!text) return;
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(text).then(
      () => note(true, "已复制命令行训练指令到剪贴板。"),
      () => note(true, "请直接选中上方代码块复制命令行训练指令。"),
    );
  } else {
    note(true, "已生成命令行训练指令。");
  }
}

function setTrainMode(mode, remember = false) {
  S.trainMode = ["single", "base", "lora"].includes(mode) ? mode : "single";
  if (remember) localStorage.setItem("panel.trainMode", S.trainMode);
  if (document.body) document.body.dataset.trainMode = S.trainMode;
  for (const button of document.querySelectorAll("button[data-train-mode]")) {
    const on = button.dataset.trainMode === S.trainMode;
    button.setAttribute("aria-pressed", String(on));
    button.classList.toggle("on", on);
  }
  const isSingle = S.trainMode === "single";
  const isBase = S.trainMode === "base";
  const isLora = S.trainMode === "lora";
  if ($("#baseModePanel")) $("#baseModePanel").hidden = !isBase;
  if ($("#loraModePanel")) $("#loraModePanel").hidden = !isLora;
  if ($("#importBaseModelButton")) $("#importBaseModelButton").hidden = !isLora;
  if ($("#importModelButton")) $("#importModelButton").hidden = !isSingle;
  if ($("#taskLevelBar")) $("#taskLevelBar").hidden = !isSingle;
  if ($("#newTaskTitle")) {
    $("#newTaskTitle").textContent = isBase ? "底模训练（批量多组合）" : isLora ? "LoRA 轻量微调" : "新建训练任务";
  }
  if ($("#newTaskLead")) {
    $("#newTaskLead").textContent = isBase
      ? "批量选择多张赛道、多辆车型、改装预设与 126 只飞宠，联合预训练通用底模并保存到 models/<底模名>/。"
      : isLora
        ? "从任意底模出发微调特定赛道/车型/改装/飞宠；同时保存轻量 *_lora.pt 与自动合并完整 best.pt。"
        : (S.taskLevel === "novice"
            ? "三步就能开练：选赛道 → 选车 → 点“开始训练”，剩下的电脑自己完成。"
            : "选好地图和车型后，直接在这里开始训练。");
  }
  renderStorageHint();
  renderModeStudio();
  if (isBase) void requestCohortPreview();
}

function localCohortSummary(draft) {
  const t = Math.max(0, (draft.tracks || []).length);
  const k = Math.max(0, (draft.karts || []).length);
  const b = Math.max(1, (draft.buildPresets || []).length);
  const p = Math.max(1, (draft.flyingPets || []).length);
  const custom = (draft.customLoadouts || []).length;
  const ex = (draft.excludedKeys || []).length;
  return {
    totalEntries: Math.max(0, t * k * b * p + custom - ex),
    tracksCount: t,
    kartsCount: k,
    buildsCount: b,
    petsCount: p,
    entries: [],
    warnings: [],
    localEstimate: true,
  };
}

async function requestCohortPreview() {
  const b = ensureBaseDraft();
  const payload = {
    mode: b.mode,
    speedVersion: b.speedVersion,
    speedTier: b.speedTier,
    tracks: b.tracks,
    karts: b.karts,
    buildPresets: b.buildPresets,
    flyingPets: b.flyingPets,
    customLoadouts: b.customLoadouts,
    excludedKeys: b.excludedKeys,
  };
  const key = JSON.stringify(payload);
  if (S.cohortPreviewKey === key && S.cohortPreview && !S.cohortPreview.localEstimate) return;
  S.cohortPreviewKey = key;
  S.cohortPreviewBusy = true;
  if (typeof fetch !== "function") {
    S.cohortPreview = localCohortSummary(b);
    S.cohortPreviewBusy = false;
    renderBaseStudio();
    return;
  }
  try {
    const resp = await fetch("/api/cohort-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await resp.json().catch(() => ({}));
    if (S.cohortPreviewKey !== key) return;
    S.cohortPreview = (resp.ok && result.ok && result.cohort) ? result.cohort : localCohortSummary(b);
  } catch {
    if (S.cohortPreviewKey === key) S.cohortPreview = localCohortSummary(b);
  } finally {
    if (S.cohortPreviewKey === key) {
      S.cohortPreviewBusy = false;
      renderBaseStudio();
    }
  }
}

function modeWorkerSelectHTML(id, currentMachine) {
  const machines = panelMachines(S.o || { machines: [] }).filter(m => m.approved && m.online);
  const picked = machines.some(m => m.name === currentMachine) ? currentMachine : (machines.find(m => freeSlots(m) > 0) || machines[0])?.name || "";
  const opts = machines.map(m => `<option value="${esc(m.name)}"${m.name === picked ? " selected" : ""}>${esc(workerAddress(m) || "本机")} · ${esc(m.name)}（${freeSlots(m) > 0 ? `${freeSlots(m)} 空位` : "排队"}）</option>`).join("")
    || '<option value="">本机 worker 未在线（可点右上角 CLI 直接在终端跑）</option>';
  return { picked, html: `<select id="${id}">${opts}</select>` };
}

function speedOptionsHTML(version, tier) {
  return Object.entries(SPEED_TIERS).map(([ver, groups]) =>
    `<optgroup label="${esc(ver)}">${groups.flatMap(g => g.tiers.map(([val, lbl]) =>
      `<option value="${esc(`${ver}:${val}`)}"${ver === version && val === tier ? " selected" : ""}>${esc(g.label)} · ${esc(lbl)}</option>`
    )).join("")}</optgroup>`).join("");
}

function baseStrategyAdviceHTML(b, preview) {
  const isFoundation = String(b.arch || "").startsWith("foundation_");
  const distinctVeh = Math.max(1, (b.karts || []).length) * Math.max(1, (b.buildPresets || []).length) * Math.max(1, (b.flyingPets || []).length) + (b.customLoadouts || []).length;
  const tips = [];
  let warn = false;
  if (b.arch === "mlp_82") {
    warn = true;
    tips.push("当前选择了轻量 <code>mlp_82</code>（0.18M），容量偏小，批量跨图容易欠拟合；建议换用 <b>foundation_base</b>（泛化最强）或 <b>mlp_82_wide</b>（需导出网页离线 AI 司机时）。");
  } else if (isFoundation && distinctVeh < 2) {
    warn = true;
    tips.push("当前 Foundation 底模仅包含 <b>1 种车/改/宠物理配置</b>；建议至少勾选 <code>原装车 + 满改毕业套</code> 或 ≥2 辆跨代车，以便开训时自动拟合 84 维车参归一化器（<code>VehPhysNormalizer</code>）。");
  } else if (isFoundation) {
    tips.push(`当前已选 <b>${esc(b.arch)}</b>（9464维双层 BEV + 84维车参条件 + PopArt 双头价值）：包含 ${preview.tracksCount} 图 × ${distinctVeh} 类车宠配置，开训将自动去重拟合车参分布。`);
  } else {
    tips.push(`当前已选 <b>${esc(b.arch)}</b>：吞吐高、显存省；若希望底模具备跨多层立交/断桥 BEV 感知与 84 维新车/飞宠零样本物理条件化能力，推荐切换为 <b>foundation_base</b>。`);
  }
  if (preview.totalEntries > 64) {
    tips.push(`当前展开共 <b>${preview.totalEntries} 组</b>，建议训练时长 ≥8–16 小时，并保持轮换周期 <code>4–6</code> 轮以充分覆盖全部组合。`);
  }
  const quickBtns = [
    !isFoundation ? '<button type="button" class="small primary" data-act="base-apply-recipe" data-recipe="foundation_recommended">一键套用 Foundation 推荐底模配方</button>' : '<button type="button" class="small" data-act="base-apply-recipe" data-recipe="foundation_recommended">重置为推荐跨图跨车配方</button>',
  ].join("");
  return `
    <details class="strategyGuide" open>
      <summary><span><b>底模选型与矩阵配比策略</b> · 骨干架构、赛道机制与车宠锚点怎么选？</span><small>点击折叠 / 展开</small></summary>
      <div class="strategyBody">
        <div class="strategyAdvice${warn ? " warn" : ""}">
          <span><b>当前配置诊断：</b>${tips.join(" ")}</span>
          <span class="strategyActions">${quickBtns}</span>
        </div>
        <div class="strategyGrid">
          <div class="strategyCard">
            <div class="strategyHead"><b>1. 骨干网络选型（按硬件与用途）</b></div>
            <ul>
              <li><b>foundation_base（18.1M · 9464维 · 主力推荐）</b>：双层 24×13 BEV（防立交穿透+断桥落点）+ 84 维车宠物理条件 + 32 帧因果历史，<b>8 GB 显存即可流畅训练</b>。</li>
              <li><b>foundation_xl（56.6M · 9464维旗舰）</b>：8×512 Actor + 1024 宽 Critic，适合 <b>≥16 GB 显存</b>、20+ 赛道 × 多代车宠长时（12–48h）大规模预训练。</li>
              <li><b>pro_137 / pro_137_xl（137维）</b>：无 BEV 射线开销、采样吞吐最高，适合常规平面竞速图快速预训练。</li>
              <li><b>mlp_82_wide（82维宽 MLP）</b>：需要把模型直接导出到网页端“离线游戏本体 AI 司机”实时接管时选用。</li>
            </ul>
          </div>
          <div class="strategyCard">
            <div class="strategyHead"><b>2. 组合矩阵黄金配比（少而精）</b></div>
            <ul>
              <li><b>赛道机制互补（建议 6–16 张）</b>：同时覆盖常规高速弯（如 <code>village_R01</code>）、分叉近道（<code>forest_I02</code>）、多层立交/导轨（<code>mine_R01</code>）与动态机关（<code>factory_I07</code>）。</li>
              <li><b>车型 + 改装双锚点</b>：车型点“代表跨代”（3–8 辆），改装勾选 <b>原装车 + 满改毕业套</b> 两端即可让物理编码器学会连续插值，无需全勾 6 档改装避免笛卡尔爆炸。</li>
              <li><b>飞宠代表采样</b>：选 <b>无飞宠 (#0) + 3–5 只热门飞宠</b> 即可撑开增益空间，具体冷门飞宠交给下游 LoRA 微调。</li>
              <li><b>槽位与轮换</b>：8 GB 显存建议 <code>活跃槽位 = 4 / 轮换 = 5 轮</code>；≥16 GB 显存可设 <code>6–8</code> 槽位。</li>
            </ul>
          </div>
        </div>
      </div>
    </details>
  `;
}

function loraStrategyAdviceHTML(l, chosenBase) {
  const baseArch = chosenBase?.arch || "";
  const isFoundationBase = baseArch.startsWith("foundation_");
  const isFoundationScope = String(l.loraScope || "").startsWith("foundation_");
  let warn = false;
  let msg = "";
  if (!chosenBase) {
    warn = true;
    msg = "请先在下方选择或导入一个底模；<b>底模与微调目标应保持相同的比赛模式（个人/组队）与速度档位</b>，避免速度物理域跳变。";
  } else if (!isFoundationBase && isFoundationScope) {
    warn = true;
    msg = `当前底模架构为 <b>${esc(baseArch)}</b>，不支持 Foundation 专属预设 <code>${esc(l.loraScope)}</code>；请切换为 <b>actor_only（推荐）</b>、<code>actor_and_heads</code> 或 <code>all</code>。`;
  } else if (isFoundationBase && !isFoundationScope) {
    msg = `当前底模为 <b>${esc(baseArch)}</b>：建议使用专属预设 <b>foundation_track</b>（单图冲榜）或 <b>foundation_full_adapt</b>（新车/新改装/新飞宠迁移），可自动启用前 2 轮 Critic PopArt 独立暖机。`;
  } else if (isFoundationBase && l.loraScope === "foundation_track") {
    msg = `当前为 <b>Foundation 赛道冲榜黄金档</b>（<code>foundation_track</code>, r=${l.loraRank}, α=${l.loraAlpha}）：前 2 轮自动冻结 Actor 校准目标图价值尺度，随后微调 ~50 万注意力/FFN 参数；若换了底模未见过的新车/新飞宠，可切到 <code>foundation_full_adapt</code>。`;
  } else if (isFoundationBase && l.loraScope === "foundation_full_adapt") {
    msg = `当前为 <b>Foundation 跨车/飞宠全适配档</b>（<code>foundation_full_adapt</code>, r=${l.loraRank}）：额外放开全层物理条件 FiLM 与车参编码末层（r=8），适合新世代车型、特殊魔方改装或未见过的飞宠迁移。`;
  } else {
    msg = `当前底模 <b>${esc(baseArch)}</b> + <code>${esc(l.loraScope)}</code>（r=${l.loraRank}, α=${l.loraAlpha}）：单图冲榜推荐 0.5–2 小时；若勾选“小批量多目标微调”，建议将秩调至 <code>r = 32</code>、学习率降至 <code>0.0003</code>。`;
  }
  const quickBtns = isFoundationBase
    ? `<button type="button" class="small${l.loraScope === "foundation_track" ? " primary" : ""}" data-act="lora-apply-preset" data-preset="fnd_track">单图冲榜档 (foundation_track)</button><button type="button" class="small${l.loraScope === "foundation_full_adapt" ? " primary" : ""}" data-act="lora-apply-preset" data-preset="fnd_full">新车/飞宠适配档 (foundation_full_adapt)</button>`
    : `<button type="button" class="small${l.loraScope === "actor_only" ? " primary" : ""}" data-act="lora-apply-preset" data-preset="pro_track">稳健冲榜档 (actor_only · r=16)</button><button type="button" class="small${l.loraScope === "all" ? " primary" : ""}" data-act="lora-apply-preset" data-preset="pro_full">大跨度迁移档 (all · r=16)</button>`;

  return `
    <details class="strategyGuide" open>
      <summary><span><b>LoRA 微调选型策略</b> · Scope 注入档位、秩 (Rank) 与学习率怎么选？</span><small>点击折叠 / 展开</small></summary>
      <div class="strategyBody">
        <div class="strategyAdvice${warn ? " warn" : ""}">
          <span><b>当前微调诊断：</b>${msg}</span>
          <span class="strategyActions">${quickBtns}</span>
        </div>
        <div class="strategyGrid">
          <div class="strategyCard">
            <div class="strategyHead"><b>1. 注入范围 (Scope) 决策表</b></div>
            <ul>
              <li><b>foundation_track（Foundation 单图冲榜首选）</b>：车/宠与底模相近时选它。仅微调全层 <code>QKVO</code> + 后半层 <code>SwiGLU</code> + 动作头（~1 MB FP16），自带 <b>2 轮 Critic PopArt 暖机</b>，防止新图回报尺度冲垮策略。</li>
              <li><b>foundation_full_adapt（新车 / 新改装 / 新飞宠迁移）</b>：换上底模未见过的新世代车或强力飞宠时选它，额外微调全层 <code>FiLM</code> 与物理编码末层（r=8）。</li>
              <li><b>actor_only（Pro / 宽 MLP 底模默认推荐）</b>：只改动作策略分支，抗遗忘与抗过拟合最稳；大跨度换车可选 <code>actor_and_heads</code> 或 <code>all</code>。</li>
            </ul>
          </div>
          <div class="strategyCard">
            <div class="strategyHead"><b>2. 秩 (Rank)、学习率与双产出用法</b></div>
            <ul>
              <li><b>单图单车冲榜</b>：<code>r = 16, α = 32, lr = 0.0005</code>，训练 <b>0.5–2 小时</b> 即可收敛。</li>
              <li><b>极近域精修 / 多目标专精</b>：底模已跑得很顺、仅压极限细节可降为 <code>r = 8, lr = 0.0003</code>；小批量多图（3–5 图）微调可升为 <code>r = 32, α = 64, lr = 0.0003</code>。</li>
              <li><b>规则对齐与双产出</b>：微调的速度版本与个人/组队模式应与底模一致；完成后自动产出轻量 <code>best_lora.pt</code>（归档/续训）与合并 <code>best.pt</code>（直出权威 KSV 录像与标准指法）。</li>
            </ul>
          </div>
        </div>
      </div>
    </details>
  `;
}

function renderBaseStudio() {
  const host = $("#baseModePanel");
  if (!host || S.trainMode !== "base") return;
  const b = ensureBaseDraft();
  const backbones = backbonesCatalog();
  const presets = buildPresetsCatalog();
  const preview = S.cohortPreview || localCohortSummary(b);
  const { picked, html: machineSelect } = modeWorkerSelectHTML("baseMachineSelect", b.machine);
  b.machine = picked || null;
  const storage = storagePathsPreview("base");

  const trackNameOf = tid => {
    const row = (S.o?.maps || S.staticCatalog?.maps || []).find(m => m.track === tid);
    return row ? trackDisplayName(row) : tid;
  };
  const kartNameOf = kid => {
    const row = (S.o?.karts || S.staticCatalog?.karts || []).find(k => k.id === Number(kid));
    return row ? `${row.name} (#${kid})` : `#${kid}`;
  };

  const trackChips = b.tracks.slice(0, 12).map(t => `<span class="matrixChip">${esc(trackNameOf(t))} <button type="button" data-act="base-remove-track" data-val="${esc(t)}" aria-label="移除 ${esc(t)}">×</button></span>`).join("")
    + (b.tracks.length > 12 ? `<span class="matrixChip dim">+${b.tracks.length - 12} 条赛道</span>` : "");
  const kartChips = b.karts.slice(0, 12).map(k => `<span class="matrixChip">${esc(kartNameOf(k))} <button type="button" data-act="base-remove-kart" data-val="${k}" aria-label="移除车型 ${k}">×</button></span>`).join("")
    + (b.karts.length > 12 ? `<span class="matrixChip dim">+${b.karts.length - 12} 辆车</span>` : "");
  const petChips = b.flyingPets.slice(0, 12).map(p => `<span class="matrixChip">${esc(p === 0 ? "无飞宠 (#0)" : `#${p} ${petShortName(p)}`)} <button type="button" data-act="base-remove-pet" data-val="${p}" aria-label="移除飞宠 ${p}">×</button></span>`).join("")
    + (b.flyingPets.length > 12 ? `<span class="matrixChip dim">+${b.flyingPets.length - 12} 只飞宠</span>` : "");

  const presetChecks = presets.map(p => `<label class="presetPill" title="${esc(p.description)}"><input type="checkbox" data-base-preset="${esc(p.id)}"${b.buildPresets.includes(p.id) ? " checked" : ""}><span><b>${esc(p.label)}</b><small>${esc(p.description)}</small></span></label>`).join("");

  const customRows = (b.customLoadouts || []).map((item, idx) =>
    `<div class="customLoadoutRow"><span><b>${esc(trackNameOf(item.track))}</b> · ${esc(kartNameOf(item.kart))} · 改装=${esc(item.build || "原装")} · 飞宠=${esc(item.pet ? petShortName(item.pet) : "无")} · 权重 ${item.weight || 1}</span><button type="button" class="small danger" data-act="base-custom-del" data-idx="${idx}">删除</button></div>`
  ).join("");

  const sampleRows = (preview.entries || []).slice(0, 16).map(e =>
    `<tr><td>${esc(e.trackName || e.track)}</td><td>${esc(e.kartName || `#${e.kart}`)}</td><td>${esc(e.buildLabel || "原装")}</td><td>${esc(e.petName || "无飞宠")}</td><td class="num">${(Number(e.prob || 0) * 100).toFixed(1)}%</td><td><button type="button" class="small" data-act="base-exclude-key" data-key="${esc(e.key)}">排除</button></td></tr>`
  ).join("");

  put("baseModePanel", `
    ${baseStrategyAdviceHTML(b, preview)}
    <div class="modeSection">
      <div class="modeSectionHead"><h3>1. 底模身份与骨干架构</h3><span class="dim">支持多底模并行扩展，LoRA 将自动嵌套在 <code>${esc(storage.modelDir)}/loras/</code> 下</span></div>
      <div class="modeFields">
        <label class="field"><b>底模名称（可留空自动生成）</b><input id="baseNameInput" maxlength="60" value="${esc(b.name)}" placeholder="如 pro_speed_v1"><span>存储目录：${esc(storage.modelDir)}/</span></label>
        <label class="field"><b>骨干网络架构</b><select id="baseArchSelect">${backbones.map(row => `<option value="${esc(row.id)}"${row.id === b.arch ? " selected" : ""}>${esc(row.label)} · ${row.obsDim}维</option>`).join("")}</select><span>${esc(backbones.find(r => r.id === b.arch)?.description || "")}</span></label>
        <label class="field"><b>训练时长（小时）</b><input type="number" id="baseHoursInput" min="0.05" max="72" step="0.5" value="${esc(b.hours)}"><span>建议 4–24 小时；支持随时断点续训</span></label>
        <label class="field"><b>本机执行位置</b>${machineSelect}<span>在线 worker 将自动打包并同步到 models/</span></label>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead"><h3>2. 批量组合矩阵（赛道 × 车型 × 改装预设 × 飞宠）</h3><span class="dim">多维笛卡尔展开，按车型代数自动适配改装部件与魔方</span></div>
      <div class="matrixGrid">
        <div class="matrixCard">
          <div class="matrixCardHead"><b>赛道（已选 ${b.tracks.length}）</b><div class="matrixQuick"><button type="button" class="small" data-act="base-quick-tracks" data-preset="popular">热门8图</button><button type="button" class="small" data-act="base-quick-tracks" data-preset="speed">全部竞速</button><button type="button" class="small primary" data-act="batch-open" data-target="base" data-kind="tracks">多选赛道…</button></div></div>
          <div class="matrixChips">${trackChips || '<span class="dim">尚未选择赛道</span>'}</div>
        </div>
        <div class="matrixCard">
          <div class="matrixCardHead"><b>车型（已选 ${b.karts.length}）</b><div class="matrixQuick"><button type="button" class="small" data-act="base-quick-karts" data-preset="stock0">练习车</button><button type="button" class="small" data-act="base-quick-karts" data-preset="generations">代表跨代</button><button type="button" class="small primary" data-act="batch-open" data-target="base" data-kind="karts">多选车型…</button></div></div>
          <div class="matrixChips">${kartChips || '<span class="dim">尚未选择车型</span>'}</div>
        </div>
        <div class="matrixCard wide">
          <div class="matrixCardHead"><b>车库改装预设（已选 ${b.buildPresets.length}）</b><span class="dim">自动跳过不支持该改装项的旧代车型</span></div>
          <div class="presetGrid">${presetChecks}</div>
        </div>
        <div class="matrixCard wide">
          <div class="matrixCardHead"><b>飞宠（已选 ${b.flyingPets.length} · 126 只实装物理飞宠）</b><div class="matrixQuick"><button type="button" class="small" data-act="base-quick-pets" data-preset="none">仅无飞宠</button><button type="button" class="small" data-act="base-quick-pets" data-preset="top">热门飞宠</button><button type="button" class="small primary" data-act="batch-open" data-target="base" data-kind="pets">多选飞宠…</button></div></div>
          <div class="matrixChips">${petChips || '<span class="dim">默认无飞宠</span>'}</div>
        </div>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead"><h3>3. 自定义微调组合 & 调度参数</h3><span class="dim">可在批量矩阵之外手动追加特定组合（含自定义改装码/采样权重），或在下方预览中排除单项</span></div>
      <div class="customAddBar">
        <input id="baseCustomTrack" value="${esc(b.customTrack)}" placeholder="赛道 ID（如 village_R01）" aria-label="自定义赛道">
        <input type="number" id="baseCustomKart" value="${esc(b.customKart)}" min="0" placeholder="车型 ID" aria-label="自定义车型">
        <input id="baseCustomBuild" value="${esc(b.customBuild)}" placeholder="改装码或留空原装" aria-label="自定义改装码">
        <input type="number" id="baseCustomPet" value="${esc(b.customPet)}" min="0" placeholder="飞宠 ID (0=无)" aria-label="自定义飞宠">
        <input type="number" id="baseCustomWeight" value="${esc(b.customWeight)}" min="0.1" max="10" step="0.5" placeholder="权重" aria-label="采样权重">
        <button type="button" class="small" data-act="base-custom-add">追加组合</button>
      </div>
      ${customRows ? `<div class="customLoadoutList">${customRows}</div>` : ""}
      <div class="modeFields compact" style="margin-top:10px">
        <label class="field"><b>比赛模式</b><select id="baseModeSelect"><option value="个人"${b.mode === "个人" ? " selected" : ""}>个人</option><option value="组队"${b.mode === "组队" ? " selected" : ""}>组队（组队加速）</option></select></label>
        <label class="field"><b>速度版本</b><select id="baseSpeedSelect">${speedOptionsHTML(b.speedVersion, b.speedTier)}</select></label>
        <label class="field"><b>操作频率</b><select id="baseFreqSelect">${TASK_FREQUENCIES.map(r => `<option value="${r.value}"${r.value === b.freq ? " selected" : ""}>${esc(taskFrequencyLabel(r))}</option>`).join("")}</select></label>
        <label class="field"><b>并行活跃槽位 / 轮换周期</b><div class="inlinePair"><input type="number" id="baseSlotsInput" min="1" max="16" value="${esc(b.maxActiveSlots)}" title="同时常驻的活跃物理环境槽位"><input type="number" id="baseRotateInput" min="1" max="100" value="${esc(b.rotateEvery)}" title="每隔多少轮轮换一组赛道/车型"></div></label>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead">
        <h3>4. 组合矩阵实时预览（共 ${preview.totalEntries} 组：${preview.tracksCount} 图 × ${preview.kartsCount} 车 × ${preview.buildsCount} 改装 × ${preview.petsCount} 飞宠）</h3>
        <div class="row">
          ${(b.excludedKeys || []).length ? `<button type="button" class="small" data-act="base-clear-excludes">恢复已排除（${b.excludedKeys.length}）</button>` : ""}
          <button type="button" class="small" data-act="base-preview-refresh" ${S.cohortPreviewBusy ? "disabled" : ""}>${S.cohortPreviewBusy ? "计算中…" : "刷新预览"}</button>
        </div>
      </div>
      ${(preview.warnings || []).length ? `<p class="warnText" style="margin:0 0 8px">${esc(preview.warnings.join("；"))}</p>` : ""}
      ${sampleRows ? `<div class="cohortTableWrap"><table class="cohortTable"><thead><tr><th>赛道</th><th>车型</th><th>改装</th><th>飞宠</th><th class="num">采样占比</th><th>操作</th></tr></thead><tbody>${sampleRows}</tbody></table></div>` : '<p class="dim">点击“刷新预览”或选择赛道/车型后查看完整展开列表。</p>'}
      <div class="modeSubmitBar">
        <div class="dim">输出位置：<code>${esc(storage.modelDir)}/</code>（权重） · <code>${esc(storage.outputDir)}/</code>（日志/曲线/矩阵）</div>
        <div class="row">
          <button type="button" data-act="cli-open">命令行 · CLI</button>
          <button type="button" class="primary modeSubmitBtn" id="baseStartButton" data-act="base-submit" ${!b.machine || preview.totalEntries <= 0 ? "disabled" : ""}>开始底模训练（${preview.totalEntries} 组）</button>
        </div>
      </div>
    </div>
  `);
}

function renderLoraStudio() {
  const host = $("#loraModePanel");
  if (!host || S.trainMode !== "lora") return;
  const l = ensureLoraDraft();
  const bases = baseModelsList();
  const chosenBase = bases.find(row => row.name === l.baseModel) || null;
  const { picked, html: machineSelect } = modeWorkerSelectHTML("loraMachineSelect", l.machine);
  l.machine = picked || null;
  const storage = storagePathsPreview("lora");
  const maps = (S.o?.maps || S.staticCatalog?.maps || []).filter(m => m.trainable);
  const karts = S.o?.karts || S.staticCatalog?.karts || [];
  const pets = flyingPetsCatalog().length ? flyingPetsCatalog() : [{ id: 0, name: "无飞宠（默认）", summary: "" }];

  const baseOptions = bases.map(row => {
    const tag = row.kind === "base" ? "底模" : "单图模型";
    const info = row.cohortSummary ? ` · ${row.cohortSummary.totalEntries}组` : "";
    return `<option value="${esc(row.name)}"${row.name === l.baseModel ? " selected" : ""}>[${tag}] ${esc(row.name)} · ${esc(row.arch)}${info}</option>`;
  }).join("") || '<option value="">暂无可用底模（请先训练底模，或点右上角“导入底模 · PT”）</option>';

  const targetSection = l.multiTarget ? `
    <div class="matrixGrid">
      <div class="matrixCard">
        <div class="matrixCardHead"><b>多目标赛道（已选 ${l.tracks.length}）</b><button type="button" class="small primary" data-act="batch-open" data-target="lora" data-kind="tracks">选择赛道…</button></div>
        <div class="matrixChips">${l.tracks.map(t => `<span class="matrixChip">${esc(t)}</span>`).join("") || '<span class="dim">未选</span>'}</div>
      </div>
      <div class="matrixCard">
        <div class="matrixCardHead"><b>多目标车型（已选 ${l.karts.length}）</b><button type="button" class="small primary" data-act="batch-open" data-target="lora" data-kind="karts">选择车型…</button></div>
        <div class="matrixChips">${l.karts.map(k => `<span class="matrixChip">#${k}</span>`).join("") || '<span class="dim">未选</span>'}</div>
      </div>
      <div class="matrixCard wide">
        <div class="matrixCardHead"><b>多目标飞宠（已选 ${l.flyingPets.length}）</b><button type="button" class="small primary" data-act="batch-open" data-target="lora" data-kind="pets">选择飞宠…</button></div>
        <div class="matrixChips">${l.flyingPets.map(p => `<span class="matrixChip">${esc(p ? `#${p} ${petShortName(p)}` : "无飞宠")}</span>`).join("")}</div>
      </div>
    </div>
  ` : `
    <div class="modeFields">
      <label class="field"><b>目标赛道</b><select id="loraTrackSelect">${maps.map(m => `<option value="${esc(m.track)}"${m.track === l.track ? " selected" : ""}>${esc(trackDisplayName(m))} (${esc(m.track)})</option>`).join("") || `<option value="${esc(l.track)}">${esc(l.track)}</option>`}</select></label>
      <label class="field"><b>目标车型</b><select id="loraKartSelect">${karts.slice(0, 400).map(k => `<option value="${k.id}"${k.id === Number(l.kart) ? " selected" : ""}>#${k.id} ${esc(k.name)}</option>`).join("") || `<option value="${l.kart}">#${l.kart}</option>`}</select></label>
      <label class="field"><b>目标改装码（或留空原装）</b><input id="loraBuildInput" value="${esc(l.build)}" placeholder="留空原装；可粘贴改装码或点下方同步单图改装"><span><button type="button" class="small" data-act="lora-sync-single" style="margin-top:4px">同步当前单图选中的赛道/车/改装/飞宠</button></span></label>
      <label class="field"><b>目标飞宠（126 只实装物理）</b><select id="loraPetSelect">${pets.map(p => `<option value="${p.id}"${p.id === Number(l.pet) ? " selected" : ""}>${p.id === 0 ? "无飞宠（默认）" : `#${p.id} ${esc(p.name)}${p.summary ? ` · ${esc(p.summary)}` : ""}`}</option>`).join("")}</select></label>
    </div>
  `;

  const isFoundationBase = Boolean(chosenBase?.arch?.startsWith("foundation_"));
  if (chosenBase && !isFoundationBase && String(l.loraScope || "").startsWith("foundation_")) {
    l.loraScope = "actor_only";
  }

  put("loraModePanel", `
    ${loraStrategyAdviceHTML(l, chosenBase)}
    <div class="modeSection">
      <div class="modeSectionHead">
        <h3>1. 选择底模（Base Model）</h3>
        <div class="row">
          <button type="button" class="small" data-act="lora-refresh-bases">刷新底模</button>
          <button type="button" class="small" data-act="import-base-model">导入外部底模 · PT</button>
        </div>
      </div>
      <div class="modeFields">
        <label class="field wide"><b>底模来源（自动识别架构，支持任意已注册底模）</b><select id="loraBaseSelect">${baseOptions}</select>
          <span>${chosenBase ? `架构：<b>${esc(chosenBase.arch)}</b> · 目录：<code>${esc(chosenBase.modelDir)}/</code> · 已挂 ${chosenBase.lorasCount || 0} 个 LoRA` : "尚未选择底模；任意训练完成的底模或单图模型均可作为 LoRA 起点。"}</span>
        </label>
        <label class="field"><b>LoRA 名称（可留空自动生成）</b><input id="loraNameInput" maxlength="60" value="${esc(l.name)}" placeholder="如 r01_pet1_r16"><span>嵌套存储：<code>${esc(storage.modelDir)}/</code></span></label>
        <label class="field"><b>本机执行位置</b>${machineSelect}</label>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead">
        <h3>2. 微调目标（默认单目标冲榜，可选小批量多目标）</h3>
        <label class="row" style="font-size:12.5px;cursor:pointer"><input type="checkbox" id="loraMultiToggle"${l.multiTarget ? " checked" : ""}><span>启用小批量多目标微调</span></label>
      </div>
      ${targetSection}
      <div class="modeFields compact" style="margin-top:10px">
        <label class="field"><b>比赛模式</b><select id="loraModeSelect"><option value="个人"${l.mode === "个人" ? " selected" : ""}>个人</option><option value="组队"${l.mode === "组队" ? " selected" : ""}>组队（组队加速）</option></select></label>
        <label class="field"><b>速度版本</b><select id="loraSpeedSelect">${speedOptionsHTML(l.speedVersion, l.speedTier)}</select></label>
        <label class="field"><b>操作频率</b><select id="loraFreqSelect">${TASK_FREQUENCIES.map(r => `<option value="${r.value}"${r.value === l.freq ? " selected" : ""}>${esc(taskFrequencyLabel(r))}</option>`).join("")}</select></label>
      </div>
    </div>

    <div class="modeSection">
      <div class="modeSectionHead"><h3>3. LoRA 秩、作用范围与双产出配置</h3><span class="dim">自动保存轻量 <code>best_lora.pt</code> + 自动合并完整 <code>best.pt</code>（直出 KSV / 指法 / AI 司机）</span></div>
      <div class="modeFields">
        <label class="field"><b>LoRA 秩 (Rank r)</b><select id="loraRankSelect">${[4, 8, 16, 32, 64].map(r => `<option value="${r}"${r === Number(l.loraRank) ? " selected" : ""}>r = ${r}${r === 16 ? "（推荐）" : ""}</option>`).join("")}</select></label>
        <label class="field"><b>缩放系数 (Alpha α)</b><input type="number" id="loraAlphaInput" min="1" max="256" step="1" value="${esc(l.loraAlpha)}"><span>默认 2 × rank</span></label>
        <label class="field"><b>注入范围 (Scope)</b><select id="loraScopeSelect">${LORA_SCOPES.map(s => {
          const incompatible = Boolean(chosenBase && !isFoundationBase && s.id.startsWith("foundation_"));
          return `<option value="${esc(s.id)}"${s.id === l.loraScope ? " selected" : ""}${incompatible ? " disabled" : ""}>${esc(s.label)}${incompatible ? "（仅限 Foundation 底模）" : ""}</option>`;
        }).join("")}</select><span>${esc(LORA_SCOPES.find(s => s.id === l.loraScope)?.desc || "")}</span></label>
        <label class="field"><b>学习率 / 时长（小时）</b><div class="inlinePair"><input type="number" id="loraLrInput" min="0.00001" max="0.01" step="0.0001" value="${esc(l.lr)}" title="LoRA 学习率"><input type="number" id="loraHoursInput" min="0.05" max="24" step="0.25" value="${esc(l.hours)}" title="训练时长（小时）"></div></label>
      </div>
      <div class="modeSubmitBar">
        <div class="dim">嵌套目录：<code>${esc(storage.modelDir)}/</code> · 产出：<code>${esc(storage.outputDir)}/</code></div>
        <div class="row">
          <button type="button" data-act="cli-open">命令行 · CLI</button>
          <button type="button" class="primary modeSubmitBtn" id="loraStartButton" data-act="lora-submit" ${!l.machine || !l.baseModel ? "disabled" : ""}>开始 LoRA 微调</button>
        </div>
      </div>
    </div>
  `);
}

function renderModeStudio() {
  renderStorageHint();
  if (S.trainMode === "base") renderBaseStudio();
  else if (S.trainMode === "lora") renderLoraStudio();
}

async function refreshBaseModels() {
  try {
    const data = await get("/api/base-models");
    if (S.o && Array.isArray(data.baseModels)) S.o.baseModels = data.baseModels;
    renderLoraStudio();
    note(true, `已刷新底模列表（共 ${(data.baseModels || []).length} 个可用底模）。`);
  } catch (error) {
    note(false, "刷新底模列表失败：" + (error.message || error));
  }
}

async function importBaseModel(file) {
  if (!file) return;
  const btn = $("#importBaseModelButton");
  if (btn) { btn.disabled = true; btn.textContent = "正在导入底模…"; }
  try {
    if (!file.size || file.size > 256 * 1024 * 1024) throw new Error("底模 PT 文件为空或超过 256 MB。");
    const response = await fetch("/api/model-import", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Model-Kind": "base",
        "X-Model-Filename": encodeURIComponent(file.name),
      },
      body: file,
    });
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || result.text || "导入底模失败");
    await refreshBaseModels();
    const l = ensureLoraDraft();
    l.baseModel = result.name || result.job || l.baseModel;
    setTrainMode("lora");
    note(true, result.text || `已导入底模 ${result.name || result.job}`);
  } catch (error) {
    note(false, error.message || String(error));
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "导入底模 · PT"; }
    if ($("#importBaseModelFile")) $("#importBaseModelFile").value = "";
  }
}

function openBatchPicker(target, kind) {
  const draft = target === "lora" ? ensureLoraDraft() : ensureBaseDraft();
  const source = kind === "tracks" ? draft.tracks : kind === "karts" ? draft.karts : draft.flyingPets;
  S.batchPicker = { target, kind, selected: new Set(source.map(v => String(v))) };
  if ($("#batchPickerSearch")) $("#batchPickerSearch").value = "";
  const titles = { tracks: "批量选择赛道", karts: "批量选择车型", pets: "批量选择飞宠（126 只实装物理）" };
  if ($("#batchPickerTitle")) $("#batchPickerTitle").textContent = titles[kind] || "批量选择";
  renderBatchPicker();
  const dialog = $("#batchPickerDialog");
  if (dialog && !dialog.open) dialog.showModal();
}

function batchPickerItems(kind, query) {
  const q = String(query || "").trim().toLowerCase();
  if (kind === "tracks") {
    return (S.o?.maps || S.staticCatalog?.maps || [])
      .filter(m => m.trainable && (!q || `${m.track} ${trackDisplayName(m)}`.toLowerCase().includes(q)))
      .map(m => ({ id: m.track, title: trackDisplayName(m), sub: `${m.track} · ${m.kind || "赛道"} · ${m.laps || 2}圈` }));
  }
  if (kind === "karts") {
    return (S.o?.karts || S.staticCatalog?.karts || [])
      .filter(k => !q || `${k.id} ${k.name || ""}`.toLowerCase().includes(q))
      .map(k => ({ id: String(k.id), title: `${k.name || `车型 ${k.id}`}`, sub: `#${k.id} · ${kartGeneration(k)}` }));
  }
  const pets = flyingPetsCatalog().length ? flyingPetsCatalog() : [{ id: 0, name: "无飞宠（默认）", summary: "不佩戴飞宠" }];
  return pets
    .filter(p => !q || `${p.id} ${p.name || ""} ${p.summary || ""}`.toLowerCase().includes(q))
    .map(p => ({ id: String(p.id), title: p.id === 0 ? "无飞宠（默认）" : `#${p.id} ${p.name}`, sub: p.summary || "" }));
}

function renderBatchPicker() {
  const state = S.batchPicker;
  if (!state) return;
  const query = $("#batchPickerSearch")?.value || "";
  const items = batchPickerItems(state.kind, query);
  if ($("#batchPickerCount")) $("#batchPickerCount").textContent = `已选 ${state.selected.size} 项 · 当前筛选 ${items.length} 项`;
  put("batchPickerList", items.slice(0, 300).map(item => {
    const on = state.selected.has(item.id);
    return `<label class="batchItem${on ? " on" : ""}"><input type="checkbox" data-batch-id="${esc(item.id)}"${on ? " checked" : ""}><span><b>${esc(item.title)}</b><small>${esc(item.sub)}</small></span></label>`;
  }).join("") || '<p class="dim">没有符合条件的项目。</p>', true);
}

function confirmBatchPicker() {
  const state = S.batchPicker;
  if (!state) return;
  const draft = state.target === "lora" ? ensureLoraDraft() : ensureBaseDraft();
  const vals = [...state.selected];
  if (state.kind === "tracks") draft.tracks = vals;
  else if (state.kind === "karts") draft.karts = vals.map(Number);
  else if (state.kind === "pets") draft.flyingPets = vals.map(Number);
  closeBatchPicker();
  renderModeStudio();
  if (state.target === "base") void requestCohortPreview();
}

function closeBatchPicker() {
  S.batchPicker = null;
  if ($("#batchPickerDialog")?.open) $("#batchPickerDialog").close();
}

function submitBaseTraining(button) {
  const b = ensureBaseDraft();
  if (!b.tracks.length && !(b.customLoadouts || []).length) return note(false, "请至少选择一条赛道或添加一个自定义组合。");
  if (!b.karts.length && !(b.customLoadouts || []).length) return note(false, "请至少选择一辆车型或添加一个自定义组合。");
  const payload = {
    action: "train-base",
    name: b.name,
    arch: b.arch,
    machine: b.machine,
    hours: Number(b.hours) || 4,
    repeat: taskRepeat(b.freq || TASK_DEFAULTS.freq),
    mode: b.mode,
    speedVersion: b.speedVersion,
    speedTier: b.speedTier,
    tracks: b.tracks,
    karts: b.karts,
    buildPresets: b.buildPresets,
    flyingPets: b.flyingPets,
    customLoadouts: b.customLoadouts,
    excludedKeys: b.excludedKeys,
    maxActiveSlots: Number(b.maxActiveSlots) || 4,
    rotateEvery: Number(b.rotateEvery) || 5,
    lr: Number(b.lr) || 0.0003,
  };
  const info = storagePathsPreview("base");
  act(button, payload, `开始底模训练？\n架构：${b.arch} · 时长：${payload.hours} 小时\n存储目录：${info.modelDir}/（产出：${info.outputDir}/）`);
}

function submitLoraTraining(button) {
  const l = ensureLoraDraft();
  if (!l.baseModel) return note(false, "请先选择一个可用的底模（Base Model）。");
  const payload = {
    action: "train-lora",
    baseModel: l.baseModel,
    name: l.name,
    machine: l.machine,
    hours: Number(l.hours) || 1.5,
    repeat: taskRepeat(l.freq || TASK_DEFAULTS.freq),
    mode: l.mode,
    speedVersion: l.speedVersion,
    speedTier: l.speedTier,
    loraRank: Number(l.loraRank) || 16,
    loraAlpha: Number(l.loraAlpha) || 32,
    loraScope: l.loraScope || "actor_only",
    lr: Number(l.lr) || 0.0005,
    multiTarget: Boolean(l.multiTarget),
    ...(l.multiTarget
      ? { tracks: l.tracks, karts: l.karts, buildPresets: l.buildPresets, flyingPets: l.flyingPets }
      : { track: l.track, kart: Number(l.kart || 0), build: l.build || "", pet: Number(l.pet || 0) }),
  };
  const info = storagePathsPreview("lora");
  act(button, payload, `开始 LoRA 微调？\n底模：${l.baseModel} · r=${payload.loraRank} (${payload.loraScope}) · ${payload.hours} 小时\n嵌套目录：${info.modelDir}/（双产出：轻量 LoRA + 合并完整 PT）`);
}

function handleModeClick(event) {
  const modeBtn = event.target.closest?.("button[data-train-mode]");
  if (modeBtn) { setTrainMode(modeBtn.dataset.trainMode, true); return true; }
  const btn = event.target.closest?.("button[data-act]");
  if (!btn) return false;
  const d = btn.dataset;
  const actName = d.act;
  if (actName === "cli-open") { openCliPreview(); return true; }
  if (actName === "cli-close") { $("#cliPreviewDialog")?.close(); return true; }
  if (actName === "cli-copy-text") { copyCliText(d.cli); return true; }
  if (actName === "import-base-model") { $("#importBaseModelFile")?.click(); return true; }
  if (actName === "batch-open") { openBatchPicker(d.target || "base", d.kind || "tracks"); return true; }
  if (actName === "batch-picker-close") { closeBatchPicker(); return true; }
  if (actName === "batch-picker-confirm") { confirmBatchPicker(); return true; }
  if (actName === "batch-picker-all" && S.batchPicker) {
    for (const item of batchPickerItems(S.batchPicker.kind, $("#batchPickerSearch")?.value || "")) S.batchPicker.selected.add(item.id);
    renderBatchPicker(); return true;
  }
  if (actName === "batch-picker-clear" && S.batchPicker) { S.batchPicker.selected.clear(); renderBatchPicker(); return true; }
  if (actName === "base-preview-refresh") { S.cohortPreviewKey = ""; void requestCohortPreview(); return true; }
  if (actName === "base-submit") { submitBaseTraining(btn); return true; }
  if (actName === "lora-submit") { submitLoraTraining(btn); return true; }
  if (actName === "lora-refresh-bases") { void refreshBaseModels(); return true; }
  if (actName === "lora-sync-single") {
    const l = ensureLoraDraft();
    l.track = S.track; l.kart = S.kart; l.build = taskBuildNow() || ""; l.pet = taskPetNow() || 0;
    renderLoraStudio(); renderStorageHint(); return true;
  }
  if (actName === "base-remove-track") {
    const b = ensureBaseDraft(); b.tracks = b.tracks.filter(t => t !== d.val); renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-remove-kart") {
    const b = ensureBaseDraft(); b.karts = b.karts.filter(k => String(k) !== String(d.val)); renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-remove-pet") {
    const b = ensureBaseDraft(); b.flyingPets = b.flyingPets.filter(p => String(p) !== String(d.val)); renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-quick-tracks") {
    const b = ensureBaseDraft();
    const trainable = (S.o?.maps || S.staticCatalog?.maps || []).filter(m => m.trainable);
    if (d.preset === "popular") {
      const wanted = ["village_R01", "village_R02", "forest_R01", "forest_I02", "desert_R01", "ice_R01", "mine_R01", "northeu_R01"];
      const matched = wanted.filter(t => trainable.some(m => m.track === t));
      b.tracks = matched.length ? matched : trainable.slice(0, 8).map(m => m.track);
    } else if (d.preset === "speed") {
      b.tracks = trainable.filter(m => m.kind === "竞速" || /_r\d/i.test(m.track)).slice(0, 24).map(m => m.track);
    }
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-quick-karts") {
    const b = ensureBaseDraft();
    const karts = S.o?.karts || S.staticCatalog?.karts || [];
    if (d.preset === "stock0") b.karts = [0];
    else if (d.preset === "generations") {
      const seen = new Set();
      const picks = [0];
      for (const k of karts) {
        if (k.id === 0) continue;
        const g = kartGeneration(k);
        if (!seen.has(g) && picks.length < 8) { seen.add(g); picks.push(k.id); }
      }
      b.karts = picks;
    }
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-quick-pets") {
    const b = ensureBaseDraft();
    const pets = flyingPetsCatalog();
    if (d.preset === "none") b.flyingPets = [0];
    else if (d.preset === "top") b.flyingPets = [0, ...pets.filter(p => p.id > 0).slice(0, 4).map(p => p.id)];
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-custom-add") {
    const b = ensureBaseDraft();
    const track = ($("#baseCustomTrack")?.value || "").trim();
    if (!track) return note(false, "请输入自定义赛道 ID。"), true;
    b.customLoadouts.push({
      track,
      kart: Number($("#baseCustomKart")?.value || 0),
      build: ($("#baseCustomBuild")?.value || "").trim(),
      pet: Number($("#baseCustomPet")?.value || 0),
      weight: Math.max(0.1, Number($("#baseCustomWeight")?.value || 1)),
    });
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-custom-del") {
    const b = ensureBaseDraft(); b.customLoadouts.splice(Number(d.idx), 1); renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-exclude-key") {
    const b = ensureBaseDraft();
    if (d.key && !b.excludedKeys.includes(d.key)) b.excludedKeys.push(d.key);
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-clear-excludes") {
    const b = ensureBaseDraft(); b.excludedKeys = []; renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (actName === "base-apply-recipe") {
    const b = ensureBaseDraft();
    b.arch = "foundation_base";
    const trainable = (S.o?.maps || S.staticCatalog?.maps || []).filter(m => m.trainable);
    const wanted = ["village_R01", "village_R02", "forest_R01", "forest_I02", "desert_R01", "ice_R01", "mine_R01", "factory_I07"];
    const matched = wanted.filter(t => trainable.some(m => m.track === t));
    b.tracks = matched.length >= 2 ? matched : (b.tracks.length ? b.tracks : ["village_R01", "forest_I02", "mine_R01"]);
    const karts = S.o?.karts || S.staticCatalog?.karts || [];
    const seen = new Set();
    const picks = [0];
    for (const k of karts) {
      if (k.id === 0) continue;
      const g = kartGeneration(k);
      if (!seen.has(g) && picks.length < 6) { seen.add(g); picks.push(k.id); }
    }
    b.karts = picks;
    b.buildPresets = ["stock", "full_max"];
    const pets = flyingPetsCatalog();
    b.flyingPets = [0, ...pets.filter(p => p.id > 0).slice(0, 3).map(p => p.id)];
    b.maxActiveSlots = 4;
    b.rotateEvery = 5;
    b.hours = 8;
    renderBaseStudio(); renderStorageHint(); void requestCohortPreview();
    note(true, "已套用 Foundation Base 推荐跨图跨代车宠底模配方。");
    return true;
  }
  if (actName === "lora-apply-preset") {
    const l = ensureLoraDraft();
    if (d.preset === "fnd_track") { l.loraScope = "foundation_track"; l.loraRank = 16; l.loraAlpha = 32; l.lr = 0.0005; }
    else if (d.preset === "fnd_full") { l.loraScope = "foundation_full_adapt"; l.loraRank = 16; l.loraAlpha = 32; l.lr = 0.0005; }
    else if (d.preset === "pro_track") { l.loraScope = "actor_only"; l.loraRank = 16; l.loraAlpha = 32; l.lr = 0.0005; }
    else if (d.preset === "pro_full") { l.loraScope = "all"; l.loraRank = 16; l.loraAlpha = 32; l.lr = 0.0004; }
    renderLoraStudio(); renderStorageHint();
    return true;
  }
  return false;
}

function handleModeInput(event) {
  const el = event.target;
  if (!el) return false;
  if (el.id === "batchPickerSearch") { renderBatchPicker(); return true; }
  if (el.id === "baseNameInput") { ensureBaseDraft().name = el.value.trim(); renderStorageHint(); return true; }
  if (el.id === "baseHoursInput") { ensureBaseDraft().hours = parseFloat(el.value) || 4; return true; }
  if (el.id === "baseSlotsInput") { ensureBaseDraft().maxActiveSlots = parseInt(el.value, 10) || 4; return true; }
  if (el.id === "baseRotateInput") { ensureBaseDraft().rotateEvery = parseInt(el.value, 10) || 5; return true; }
  if (el.id === "baseCustomTrack") { ensureBaseDraft().customTrack = el.value.trim(); return true; }
  if (el.id === "baseCustomKart") { ensureBaseDraft().customKart = parseInt(el.value, 10) || 0; return true; }
  if (el.id === "baseCustomBuild") { ensureBaseDraft().customBuild = el.value.trim(); return true; }
  if (el.id === "baseCustomPet") { ensureBaseDraft().customPet = parseInt(el.value, 10) || 0; return true; }
  if (el.id === "baseCustomWeight") { ensureBaseDraft().customWeight = parseFloat(el.value) || 1; return true; }
  if (el.id === "loraNameInput") { ensureLoraDraft().name = el.value.trim(); renderStorageHint(); return true; }
  if (el.id === "loraBuildInput") { ensureLoraDraft().build = el.value.trim(); return true; }
  if (el.id === "loraAlphaInput") { ensureLoraDraft().loraAlpha = parseFloat(el.value) || 32; return true; }
  if (el.id === "loraLrInput") { ensureLoraDraft().lr = parseFloat(el.value) || 0.0005; return true; }
  if (el.id === "loraHoursInput") { ensureLoraDraft().hours = parseFloat(el.value) || 1.5; return true; }
  return false;
}

function handleModeChange(event) {
  const el = event.target;
  if (!el) return false;
  if (el.dataset?.batchId != null && S.batchPicker) {
    if (el.checked) S.batchPicker.selected.add(el.dataset.batchId);
    else S.batchPicker.selected.delete(el.dataset.batchId);
    if ($("#batchPickerCount")) $("#batchPickerCount").textContent = `已选 ${S.batchPicker.selected.size} 项`;
    return true;
  }
  if (el.dataset?.basePreset) {
    const b = ensureBaseDraft();
    const pid = el.dataset.basePreset;
    if (el.checked && !b.buildPresets.includes(pid)) b.buildPresets.push(pid);
    else if (!el.checked) b.buildPresets = b.buildPresets.filter(x => x !== pid);
    if (!b.buildPresets.length) b.buildPresets = ["stock"];
    renderBaseStudio(); void requestCohortPreview(); return true;
  }
  if (el.id === "baseArchSelect") { ensureBaseDraft().arch = el.value; renderBaseStudio(); renderStorageHint(); return true; }
  if (el.id === "baseMachineSelect") { ensureBaseDraft().machine = el.value || null; renderBaseStudio(); return true; }
  if (el.id === "baseModeSelect") { ensureBaseDraft().mode = el.value; void requestCohortPreview(); return true; }
  if (el.id === "baseSpeedSelect") {
    const [ver, tier] = String(el.value).split(":");
    const b = ensureBaseDraft(); b.speedVersion = ver; b.speedTier = tier; void requestCohortPreview(); return true;
  }
  if (el.id === "baseFreqSelect") { ensureBaseDraft().freq = el.value; return true; }
  if (el.id === "loraBaseSelect") {
    const l = ensureLoraDraft();
    l.baseModel = el.value;
    const chosen = baseModelsList().find(r => r.name === l.baseModel);
    if (chosen?.arch?.startsWith("foundation_") && l.loraScope === "actor_only") {
      l.loraScope = "foundation_track";
    } else if (chosen && !chosen.arch?.startsWith("foundation_") && String(l.loraScope || "").startsWith("foundation_")) {
      l.loraScope = "actor_only";
    }
    renderLoraStudio(); renderStorageHint(); return true;
  }
  if (el.id === "loraMachineSelect") { ensureLoraDraft().machine = el.value || null; renderLoraStudio(); return true; }
  if (el.id === "loraMultiToggle") { ensureLoraDraft().multiTarget = el.checked; renderLoraStudio(); return true; }
  if (el.id === "loraTrackSelect") { ensureLoraDraft().track = el.value; renderStorageHint(); return true; }
  if (el.id === "loraKartSelect") { ensureLoraDraft().kart = Number(el.value || 0); renderStorageHint(); return true; }
  if (el.id === "loraPetSelect") { ensureLoraDraft().pet = Number(el.value || 0); renderStorageHint(); return true; }
  if (el.id === "loraModeSelect") { ensureLoraDraft().mode = el.value; return true; }
  if (el.id === "loraSpeedSelect") {
    const [ver, tier] = String(el.value).split(":");
    const l = ensureLoraDraft(); l.speedVersion = ver; l.speedTier = tier; return true;
  }
  if (el.id === "loraFreqSelect") { ensureLoraDraft().freq = el.value; return true; }
  if (el.id === "loraRankSelect") {
    const l = ensureLoraDraft();
    l.loraRank = Number(el.value || 16);
    l.loraAlpha = l.loraRank * 2;
    renderLoraStudio(); renderStorageHint(); return true;
  }
  if (el.id === "loraScopeSelect") { ensureLoraDraft().loraScope = el.value; renderLoraStudio(); return true; }
  if (el.id === "customArchSelect") {
    S.singleArch = el.value || "mlp_82";
    localStorage.setItem("panel.singleArch", S.singleArch);
    renderStorageHint();
    return true;
  }
  return false;
}
