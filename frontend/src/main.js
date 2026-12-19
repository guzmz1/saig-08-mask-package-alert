import "./styles.css";
import { api } from "./api.js";

const THEME_KEY = "saig08_theme";

const REVIEW_STATUS_LABELS = {
  pending: "待人工复核",
  confirmed: "已确认有效",
  false_positive: "误报已排除",
  handled: "已完成处置"
};

const ACTION_LABELS = {
  INIT_DEFAULT_OFF: "系统初始化（默认关闭）",
  ENABLE_MASTER_PROMPT: "手动开启总提示开关",
  DISABLE_MASTER_PROMPT: "手动关闭总提示开关",
  UPDATE_SCHEDULE: "调整生效时段策略",
  UPDATE_RULES: "调整规则与阈值",
  NOOP_SAVE: "确认保存配置"
};

const state = {
  theme: localStorage.getItem(THEME_KEY) || "light",
  activeTab: "control",
  config: null,
  promptActive: false,
  inactiveReason: "",
  effectiveTime: "",
  stats: null,
  auditLogs: [],
  alerts: [],
  records: [],
  staySessions: [],
  samples: [],
  alertStatusFilter: "all",
  alertTypeFilter: "all",
  detectMode: "single",
  detectLoading: false,
  lastDetectResult: null,
  operatorName: "值班民警-张工",
  changeReason: "夜间重点时段开启复核提示",
  cameraId: "老街主入口-01",
  simulatedStaySeconds: 150,
  frameIntervalSeconds: 60,
  simulateTime: "",
  toastMsg: ""
};

let toastTimer = null;

function applyTheme(theme) {
  state.theme = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem(THEME_KEY, state.theme);
}

function showToast(msg) {
  state.toastMsg = msg;
  const el = document.getElementById("global-toast");
  if (el) {
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
  }
}

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function refreshAll() {
  const [cfgRes, statsRes, logsRes, alertsRes, recordsRes, sessionsRes, samplesRes] =
    await Promise.all([
      api.getConfig(),
      api.getStats(),
      api.getAuditLogs(30),
      api.getAlerts(state.alertStatusFilter, state.alertTypeFilter),
      api.getRecords(30),
      api.getStaySessions(),
      api.getSamples().catch(() => ({ items: [] }))
    ]);
  state.config = cfgRes.config;
  state.promptActive = cfgRes.prompt_active;
  state.inactiveReason = cfgRes.inactive_reason || "";
  state.effectiveTime = cfgRes.effective_time || "";
  state.stats = statsRes.stats;
  state.auditLogs = logsRes.items || [];
  state.alerts = alertsRes.items || [];
  state.records = recordsRes.items || [];
  state.staySessions = sessionsRes.items || [];
  state.samples = samplesRes.items || [];
  render();
}

async function handleSaveConfig(formEl) {
  const fd = new FormData(formEl);
  const payload = {
    master_enabled: formEl.querySelector("#cfg-master").checked,
    full_face_stay_enabled: formEl.querySelector("#cfg-fullface").checked,
    oversized_package_enabled: formEl.querySelector("#cfg-package").checked,
    schedule_enabled: formEl.querySelector("#cfg-schedule").checked,
    schedule_start: fd.get("schedule_start"),
    schedule_end: fd.get("schedule_end"),
    stay_threshold_seconds: Number(fd.get("stay_threshold_seconds")),
    package_ratio_threshold: Number(fd.get("package_ratio_threshold")),
    confidence_threshold: Number(fd.get("confidence_threshold")),
    operator_name: String(fd.get("operator_name") || "值班员").trim(),
    reason: String(fd.get("reason") || "值班人员手动调整策略").trim()
  };
  state.operatorName = payload.operator_name;
  state.changeReason = payload.reason;
  try {
    const res = await api.updateConfig(payload);
    state.config = res.config;
    state.promptActive = res.prompt_active;
    state.inactiveReason = res.inactive_reason || "";
    state.effectiveTime = res.effective_time || "";
    showToast(payload.master_enabled ? "策略已保存：提示总开关已开启" : "策略已保存：提示总开关已关闭");
    await refreshAll();
  } catch (err) {
    showToast(`保存失败：${err.message}`);
  }
}

async function handleQuickToggleMaster(nextVal) {
  if (!state.config) return;
  try {
    await api.updateConfig({
      master_enabled: nextVal,
      operator_name: state.operatorName || "值班员",
      reason: nextVal ? "值班人员手动开启复核提示" : "值班人员手动关闭复核提示"
    });
    showToast(nextVal ? "已手动开启复核提示" : "已手动关闭复核提示（静默）");
    await refreshAll();
  } catch (err) {
    showToast(`切换失败：${err.message}`);
  }
}

async function handleRunDetection(formEl) {
  const fileInput = formEl.querySelector("#detect-files");
  const files = fileInput?.files;
  if (!files || files.length === 0) {
    showToast("请先选择至少一张图片，或点击下方本地样例一键测试");
    return;
  }
  const cameraId = formEl.querySelector("#detect-camera").value.trim() || "老街主入口-01";
  const simTime = formEl.querySelector("#detect-sim-time").value.trim();
  state.cameraId = cameraId;
  state.simulateTime = simTime;

  const fd = new FormData();
  fd.append("camera_id", cameraId);
  if (simTime) fd.append("simulate_time", simTime);

  state.detectLoading = true;
  render();
  try {
    let result;
    if (state.detectMode === "sequence" || files.length > 1) {
      const interval = Number(formEl.querySelector("#detect-interval")?.value || 60);
      state.frameIntervalSeconds = interval;
      fd.append("frame_interval_seconds", String(interval));
      for (const f of files) {
        fd.append("files", f);
      }
      result = await api.detectSequence(fd);
    } else {
      const simStay = Number(formEl.querySelector("#detect-stay")?.value || 0);
      state.simulatedStaySeconds = simStay;
      fd.append("simulated_stay_seconds", String(simStay));
      fd.append("file", files[0]);
      result = await api.detectSingle(fd);
    }
    state.lastDetectResult = result;
    showToast(
      result.prompt_active
        ? `分析完成：共 ${result.alert_count} 条待人工复核提示`
        : "当前提示未生效（静默状态），未产生提示"
    );
    await refreshAll();
  } catch (err) {
    showToast(`分析失败：${err.message}`);
  } finally {
    state.detectLoading = false;
    render();
  }
}

async function handleRunSample(sample) {
  state.detectLoading = true;
  render();
  try {
    const fd = new FormData();
    fd.append("camera_id", state.cameraId || "老街主入口-01");
    if (state.simulateTime) fd.append("simulate_time", state.simulateTime);

    let result;
    if (sample.mode === "sequence" && Array.isArray(sample.files) && sample.files.length > 1) {
      fd.append("frame_interval_seconds", String(sample.frame_interval_seconds || 60));
      for (const relPath of sample.files) {
        const resp = await fetch(`/api/samples/${relPath}`);
        const blob = await resp.blob();
        const fname = relPath.split("/").pop();
        fd.append("files", new File([blob], fname, { type: "image/jpeg" }));
      }
      result = await api.detectSequence(fd);
    } else {
      const relPath = Array.isArray(sample.files) ? sample.files[0] : sample.file;
      const resp = await fetch(`/api/samples/${relPath}`);
      const blob = await resp.blob();
      const fname = relPath.split("/").pop();
      fd.append("file", new File([blob], fname, { type: "image/jpeg" }));
      fd.append("simulated_stay_seconds", String(sample.simulated_stay_seconds || 0));
      result = await api.detectSingle(fd);
    }
    state.lastDetectResult = result;
    showToast(`样例「${sample.title}」分析完成`);
    await refreshAll();
  } catch (err) {
    showToast(`样例测试失败：${err.message}`);
  } finally {
    state.detectLoading = false;
    render();
  }
}

async function handleReview(alertId, nextStatus) {
  const noteInput = document.getElementById(`review-note-${alertId}`);
  const reviewerInput = document.getElementById(`reviewer-name-${alertId}`);
  const review_note = noteInput ? noteInput.value.trim() : "";
  const reviewer_name = (reviewerInput ? reviewerInput.value.trim() : "") || state.operatorName || "值班员";
  try {
    await api.reviewAlert(alertId, {
      review_status: nextStatus,
      reviewer_name,
      review_note
    });
    showToast(`提示 #${alertId} 已标记为「${REVIEW_STATUS_LABELS[nextStatus]}」`);
    await refreshAll();
  } catch (err) {
    showToast(`复核提交失败：${err.message}`);
  }
}

function renderControlTab() {
  const cfg = state.config;
  if (!cfg) return `<div class="empty-state">正在加载配置...</div>`;

  const logsHtml =
    state.auditLogs.length === 0
      ? `<div class="empty-state">暂无开关操作审计记录</div>`
      : `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>时间</th>
              <th>操作人</th>
              <th>变更动作</th>
              <th>总开关</th>
              <th>生效时段</th>
              <th>说明</th>
            </tr>
          </thead>
          <tbody>
            ${state.auditLogs
              .map((log) => {
                const ns = log.new_state || {};
                const sch = ns.schedule_enabled
                  ? `${ns.schedule_start} - ${ns.schedule_end}`
                  : "不限时段";
                return `
                  <tr>
                    <td>${escapeHtml(log.created_at)}</td>
                    <td>${escapeHtml(log.operator_name)}</td>
                    <td>${escapeHtml(ACTION_LABELS[log.action] || log.action)}</td>
                    <td><span class="badge ${ns.master_enabled ? "badge-handled" : "badge-pending"}">${
                  ns.master_enabled ? "已开启" : "已关闭"
                }</span></td>
                    <td>${escapeHtml(sch)}</td>
                    <td>${escapeHtml(log.reason)}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;

  return `
    <div class="panel-grid">
      <section class="card">
        <h2 class="card-title">
          <span>提示总开关与生效时段配置</span>
          <span class="badge ${cfg.master_enabled ? "badge-handled" : "badge-pending"}">
            ${cfg.master_enabled ? "总开关：开启" : "总开关：关闭（默认）"}
          </span>
        </h2>

        <div class="master-switch-box ${cfg.master_enabled ? "is-on" : "is-off"}">
          <div class="switch-desc">
            <strong>复核提示总开关（默认关闭 OFF）</strong>
            <small>仅在值班人员判断需要关注的重点时段手动开启；关闭后系统完全静默不提示。</small>
          </div>
          <label class="toggle" aria-label="复核提示总开关">
            <input type="checkbox" id="quick-master-toggle" ${cfg.master_enabled ? "checked" : ""} />
            <span class="slider"></span>
          </label>
        </div>

        ${
          !state.promptActive
            ? `<div class="notice-box notice-warning">当前状态：${escapeHtml(state.inactiveReason)}</div>`
            : `<div class="notice-box notice-success">当前状态：提示生效中（当前时间 ${escapeHtml(
                state.effectiveTime
              )}），仅针对以下已勾选的两类情况输出人工复核提示。</div>`
        }

        <form id="config-form">
          <input type="checkbox" id="cfg-master" hidden ${cfg.master_enabled ? "checked" : ""} />

          <div class="switch-row">
            <div class="switch-desc">
              <strong>全脸遮挡并持续停留提示</strong>
              <small>识别头套、全脸面具等全脸遮挡并结合停留时长触发；自动排除帽子、普通口罩、汉服与 cosplay。</small>
            </div>
            <label class="toggle">
              <input type="checkbox" id="cfg-fullface" ${cfg.full_face_stay_enabled ? "checked" : ""} />
              <span class="slider"></span>
            </label>
          </div>

          <div class="switch-row">
            <div class="switch-desc">
              <strong>携带超大件不明包裹提示</strong>
              <small>综合包裹与人体面积比例及语义特征识别超大件包裹；自动排除普通背包与手提袋。</small>
            </div>
            <label class="toggle">
              <input type="checkbox" id="cfg-package" ${cfg.oversized_package_enabled ? "checked" : ""} />
              <span class="slider"></span>
            </label>
          </div>

          <div class="switch-row">
            <div class="switch-desc">
              <strong>限定生效时段（如夜间/大型活动时段）</strong>
              <small>开启后仅在设定的起止时间内生效，时段外自动保持静默；支持跨午夜时段。</small>
            </div>
            <label class="toggle">
              <input type="checkbox" id="cfg-schedule" ${cfg.schedule_enabled ? "checked" : ""} />
              <span class="slider"></span>
            </label>
          </div>

          <div class="form-grid">
            <div class="field">
              <label for="schedule_start">生效开始时间 (HH:MM)</label>
              <input id="schedule_start" name="schedule_start" type="time" value="${escapeHtml(
                cfg.schedule_start
              )}" required />
            </div>
            <div class="field">
              <label for="schedule_end">生效结束时间 (HH:MM)</label>
              <input id="schedule_end" name="schedule_end" type="time" value="${escapeHtml(
                cfg.schedule_end
              )}" required />
            </div>
            <div class="field">
              <label for="stay_threshold_seconds">持续停留提示阈值（秒）</label>
              <input id="stay_threshold_seconds" name="stay_threshold_seconds" type="number" min="10" max="1800" value="${
                cfg.stay_threshold_seconds
              }" required />
            </div>
            <div class="field">
              <label for="package_ratio_threshold">超大件包裹面积比阈值</label>
              <input id="package_ratio_threshold" name="package_ratio_threshold" type="number" step="0.02" min="0.15" max="0.80" value="${
                cfg.package_ratio_threshold
              }" required />
            </div>
            <div class="field">
              <label for="confidence_threshold">复核提示置信度阈值</label>
              <input id="confidence_threshold" name="confidence_threshold" type="number" step="0.02" min="0.30" max="0.95" value="${
                cfg.confidence_threshold
              }" required />
            </div>
            <div class="field">
              <label for="operator_name">值班操作人</label>
              <input id="operator_name" name="operator_name" type="text" value="${escapeHtml(
                state.operatorName
              )}" required />
            </div>
            <div class="field full">
              <label for="reason">变更原因（记入审计日志）</label>
              <input id="reason" name="reason" type="text" value="${escapeHtml(state.changeReason)}" />
            </div>
          </div>

          <div class="actions-row">
            <button type="submit" class="btn btn-primary">保存配置并写入审计日志</button>
            <button type="button" id="btn-force-off" class="btn btn-outline">一键恢复默认关闭</button>
          </div>
        </form>
      </section>

      <section class="card">
        <h2 class="card-title">
          <span>开关与时段操作审计日志</span>
          <span class="badge badge-type">SQLite 持久化</span>
        </h2>
        ${logsHtml}
      </section>
    </div>
  `;
}

function renderDetectTab() {
  const r = state.lastDetectResult;

  const samplesHtml =
    state.samples.length === 0
      ? ""
      : `
      <div style="margin-top: 14px;">
        <div style="font-size: 0.82rem; font-weight: 600; color: var(--text-muted);">
          本地合规自测样例一键验证（离线加载 dataset/）：
        </div>
        <div class="sample-grid">
          ${state.samples
            .slice(0, 8)
            .map(
              (s, idx) =>
                `<button type="button" class="sample-chip" data-sample-idx="${idx}" ${
                  state.detectLoading ? "disabled" : ""
                }>${escapeHtml(s.title)}</button>`
            )
            .join("")}
        </div>
      </div>`;

  let resultHtml = `<div class="empty-state">上传单张或多张连续时间序列图片后，在此查看离线分析结果与人工复核提示。</div>`;
  if (r) {
    if (!r.prompt_active) {
      resultHtml = `
        <div class="notice-box notice-warning">
          <strong>提示未触发（静默保护生效）</strong><br/>
          ${escapeHtml(r.inactive_reason)}<br/>
          <small>检测时间：${escapeHtml(r.effective_time)} · 批次 #${r.record_id} · 耗时 ${r.processing_ms} ms</small>
        </div>
      `;
    } else {
      const alertsCards =
        r.alerts.length === 0
          ? `<div class="notice-box notice-success">本次分析未产生人工复核提示（正常游玩装束与常规随身包已自动排除，或全脸遮挡停留尚未超过阈值）。</div>`
          : `<div class="alert-list">
              ${r.alerts
                .map(
                  (a) => `
                  <div class="alert-card">
                    ${
                      a.crop_url
                        ? `<img class="alert-crop" src="${escapeHtml(a.crop_url)}" alt="局部复核截图" />`
                        : `<div class="alert-crop"></div>`
                    }
                    <div>
                      <div class="alert-meta">
                        <span class="badge badge-type">${escapeHtml(a.alert_label)}</span>
                        <span class="badge badge-pending">置信度 ${(a.confidence * 100).toFixed(1)}%</span>
                      </div>
                      <div class="alert-metrics">
                        <span>点位：${escapeHtml(a.camera_id)}</span>
                        ${a.stay_seconds > 0 ? `<span>持续停留：${a.stay_seconds} 秒</span>` : ""}
                        ${a.package_ratio > 0 ? `<span>包裹/人体面积比：${a.package_ratio.toFixed(2)}</span>` : ""}
                      </div>
                      <p class="alert-explain">${escapeHtml(a.explanation)}</p>
                      <small style="color: var(--text-muted);">已同步写入人工复核队列（提示 #${a.id}），请前往「人工复核工作台」处置。</small>
                    </div>
                  </div>
                `
                )
                .join("")}
            </div>`;

      resultHtml = `
        <div class="notice-box notice-info">
          批次 #${r.record_id} · 模式：${r.mode === "sequence" ? "时间序列多帧" : "单图分析"}（${
        r.image_count
      } 张）· 检出行人 ${r.total_persons} 人 · 正常游玩排除 ${r.excluded_normal_count} 人 · 停留观察中 ${
        r.observing_stay_count
      } 人 · 产生提示 ${r.alert_count} 条 · 耗时 ${r.processing_ms} ms
        </div>
        ${alertsCards}
      `;
    }
  }

  return `
    <div class="panel-grid">
      <section class="card">
        <h2 class="card-title">
          <span>离线图片分析与持续停留测试</span>
          <span class="badge ${state.promptActive ? "badge-handled" : "badge-pending"}">
            ${state.promptActive ? "提示生效中" : "当前静默"}
          </span>
        </h2>

        <div class="actions-row" style="margin-top: 0; margin-bottom: 12px;">
          <button type="button" class="btn btn-sm ${
            state.detectMode === "single" ? "btn-primary" : "btn-outline"
          }" data-mode="single">单张图片分析</button>
          <button type="button" class="btn btn-sm ${
            state.detectMode === "sequence" ? "btn-primary" : "btn-outline"
          }" data-mode="sequence">多帧时间序列（持续停留）</button>
        </div>

        <form id="detect-form">
          <div class="form-grid">
            <div class="field full">
              <label for="detect-files">${
                state.detectMode === "sequence"
                  ? "选择连续多张时间序列图片（按时间顺序，最多 20 张）"
                  : "选择待检测图片（JPG / PNG，全本地离线推理）"
              }</label>
              <input id="detect-files" type="file" accept="image/*" ${
                state.detectMode === "sequence" ? "multiple" : ""
              } />
            </div>
            <div class="field">
              <label for="detect-camera">点位名称</label>
              <input id="detect-camera" type="text" value="${escapeHtml(state.cameraId)}" />
            </div>
            <div class="field">
              <label for="detect-sim-time">可选：模拟检测时刻 (HH:MM)</label>
              <input id="detect-sim-time" type="text" placeholder="留空使用当前时间，如 20:30" value="${escapeHtml(
                state.simulateTime
              )}" />
            </div>
            ${
              state.detectMode === "sequence"
                ? `
              <div class="field full">
                <label for="detect-interval">相邻帧采样间隔（秒）</label>
                <input id="detect-interval" type="number" min="5" max="300" value="${state.frameIntervalSeconds}" />
              </div>`
                : `
              <div class="field full">
                <label for="detect-stay">单图模拟停留时长（秒，0 表示按真实连续会话累计）</label>
                <input id="detect-stay" type="number" min="0" max="1200" value="${state.simulatedStaySeconds}" />
              </div>`
            }
          </div>

          <div class="actions-row">
            <button type="submit" class="btn btn-primary" ${state.detectLoading ? "disabled" : ""}>
              ${state.detectLoading ? "正在本地推理..." : "开始离线分析"}
            </button>
          </div>
        </form>

        ${samplesHtml}
      </section>

      <section class="card">
        <h2 class="card-title">
          <span>本次分析结果</span>
          <small style="color: var(--text-muted); font-weight: 400;">仅作人工复核参考</small>
        </h2>
        ${resultHtml}
      </section>
    </div>
  `;
}

function renderReviewTab() {
  const listHtml =
    state.alerts.length === 0
      ? `<div class="empty-state">当前筛选条件下暂无待复核提示记录</div>`
      : `<div class="alert-list">
          ${state.alerts
            .map(
              (a) => `
              <div class="alert-card">
                ${
                  a.crop_url
                    ? `<img class="alert-crop" src="${escapeHtml(a.crop_url)}" alt="复核局部截图" />`
                    : `<div class="alert-crop"></div>`
                }
                <div>
                  <div class="alert-meta">
                    <span class="badge badge-type">#${a.id} · ${escapeHtml(a.alert_label)}</span>
                    <span class="badge badge-${escapeHtml(a.review_status)}">${escapeHtml(
                REVIEW_STATUS_LABELS[a.review_status] || a.review_status
              )}</span>
                    <span style="font-size: 0.78rem; color: var(--text-muted);">${escapeHtml(a.created_at)}</span>
                  </div>
                  <div class="alert-metrics">
                    <span>点位：${escapeHtml(a.camera_id)}</span>
                    <span>置信度：${(a.confidence * 100).toFixed(1)}%</span>
                    ${a.stay_seconds > 0 ? `<span>持续停留：${a.stay_seconds} 秒</span>` : ""}
                    ${a.package_ratio > 0 ? `<span>包裹面积比：${a.package_ratio.toFixed(2)}</span>` : ""}
                  </div>
                  <p class="alert-explain">${escapeHtml(a.explanation)}</p>
                  ${
                    a.reviewed_at
                      ? `<div style="font-size: 0.78rem; color: var(--text-muted); margin-bottom: 8px;">
                          复核记录：${escapeHtml(a.reviewer_name || "-")} 于 ${escapeHtml(a.reviewed_at)} 标记为「${escapeHtml(
                          REVIEW_STATUS_LABELS[a.review_status] || a.review_status
                        )}」${a.review_note ? ` · 备注：${escapeHtml(a.review_note)}` : ""}
                        </div>`
                      : ""
                  }
                  <div class="form-grid" style="margin-top: 6px;">
                    <div class="field">
                      <input id="reviewer-name-${a.id}" type="text" placeholder="复核人" value="${escapeHtml(
                a.reviewer_name || state.operatorName
              )}" />
                    </div>
                    <div class="field">
                      <input id="review-note-${a.id}" type="text" placeholder="人工复核备注（可选）" value="${escapeHtml(
                a.review_note || ""
              )}" />
                    </div>
                  </div>
                  <div class="actions-row" style="margin-top: 10px;">
                    <button type="button" class="btn btn-sm btn-danger" data-review-id="${a.id}" data-review-status="confirmed">确认有效</button>
                    <button type="button" class="btn btn-sm btn-outline" data-review-id="${a.id}" data-review-status="false_positive">标记误报</button>
                    <button type="button" class="btn btn-sm btn-success" data-review-id="${a.id}" data-review-status="handled">标记已处置</button>
                  </div>
                </div>
              </div>
            `
            )
            .join("")}
        </div>`;

  return `
    <div class="panel-single">
      <section class="card">
        <h2 class="card-title">
          <span>人工复核工作台</span>
          <small style="color: var(--text-muted); font-weight: 400;">系统不自动定性、不自动处置</small>
        </h2>
        <div class="form-grid" style="margin-top: 0; margin-bottom: 14px;">
          <div class="field">
            <label for="filter-status">按复核状态筛选</label>
            <select id="filter-status">
              <option value="all" ${state.alertStatusFilter === "all" ? "selected" : ""}>全部状态</option>
              <option value="pending" ${state.alertStatusFilter === "pending" ? "selected" : ""}>待人工复核</option>
              <option value="confirmed" ${state.alertStatusFilter === "confirmed" ? "selected" : ""}>已确认有效</option>
              <option value="false_positive" ${state.alertStatusFilter === "false_positive" ? "selected" : ""}>误报已排除</option>
              <option value="handled" ${state.alertStatusFilter === "handled" ? "selected" : ""}>已完成处置</option>
            </select>
          </div>
          <div class="field">
            <label for="filter-type">按提示类型筛选</label>
            <select id="filter-type">
              <option value="all" ${state.alertTypeFilter === "all" ? "selected" : ""}>全部类型</option>
              <option value="full_face_stay" ${state.alertTypeFilter === "full_face_stay" ? "selected" : ""}>全脸遮挡并持续停留</option>
              <option value="oversized_package" ${state.alertTypeFilter === "oversized_package" ? "selected" : ""}>携带超大件不明包裹</option>
            </select>
          </div>
        </div>
        ${listHtml}
      </section>
    </div>
  `;
}

function renderHistoryTab() {
  const recHtml =
    state.records.length === 0
      ? `<div class="empty-state">暂无检测历史记录</div>`
      : `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>批次</th>
              <th>时间</th>
              <th>点位</th>
              <th>模式</th>
              <th>提示状态</th>
              <th>检出人数</th>
              <th>正常排除</th>
              <th>产生提示</th>
              <th>耗时</th>
            </tr>
          </thead>
          <tbody>
            ${state.records
              .map(
                (rec) => `
                <tr>
                  <td>#${rec.id}</td>
                  <td>${escapeHtml(rec.created_at)}</td>
                  <td>${escapeHtml(rec.camera_id)}</td>
                  <td>${rec.mode === "sequence" ? `序列(${rec.image_count}帧)` : "单图"}</td>
                  <td><span class="badge ${rec.prompt_active ? "badge-handled" : "badge-pending"}">${
                  rec.prompt_active ? "已生效" : "静默未开启"
                }</span></td>
                  <td>${rec.total_persons}</td>
                  <td>${rec.excluded_normal_count}</td>
                  <td>${rec.alert_count}</td>
                  <td>${rec.processing_ms} ms</td>
                </tr>
              `
              )
              .join("")}
          </tbody>
        </table>
      </div>`;

  const sessHtml =
    state.staySessions.length === 0
      ? `<div class="empty-state">当前无持续停留追踪会话</div>`
      : `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>会话 ID</th>
              <th>点位</th>
              <th>累计停留</th>
              <th>连续帧数</th>
              <th>置信度</th>
              <th>状态</th>
              <th>更新时间</th>
            </tr>
          </thead>
          <tbody>
            ${state.staySessions
              .map(
                (s) => `
                <tr>
                  <td>${escapeHtml(s.session_id)}</td>
                  <td>${escapeHtml(s.camera_id)}</td>
                  <td>${s.duration_seconds} 秒</td>
                  <td>${s.frame_count} 帧</td>
                  <td>${(s.last_confidence * 100).toFixed(1)}%</td>
                  <td><span class="badge ${s.triggered ? "badge-confirmed" : "badge-pending"}">${
                  s.triggered ? "已达停留阈值" : "持续观察中"
                }</span></td>
                  <td>${escapeHtml(s.updated_at)}</td>
                </tr>
              `
              )
              .join("")}
          </tbody>
        </table>
      </div>`;

  return `
    <div class="panel-single">
      <section class="card">
        <h2 class="card-title">
          <span>全脸遮挡持续停留追踪会话（纯位置追踪，无人脸特征）</span>
          <button type="button" id="btn-clear-sessions" class="btn btn-sm btn-outline">清空会话</button>
        </h2>
        ${sessHtml}
      </section>
      <section class="card">
        <h2 class="card-title">
          <span>检测任务历史记录</span>
          <span class="badge badge-type">SQLite 持久化</span>
        </h2>
        ${recHtml}
      </section>
    </div>
  `;
}

function render() {
  const app = document.getElementById("app");
  const st = state.stats || {
    pending_alerts: 0,
    total_alerts: 0,
    excluded_normal_count: 0,
    total_records: 0
  };

  let tabBody = "";
  if (state.activeTab === "control") tabBody = renderControlTab();
  else if (state.activeTab === "detect") tabBody = renderDetectTab();
  else if (state.activeTab === "review") tabBody = renderReviewTab();
  else tabBody = renderHistoryTab();

  app.innerHTML = `
    <div class="app-shell">
      <header class="top-header">
        <div class="brand-block">
          <h1>特殊装束与遮面提示系统</h1>
          <p class="brand-subtitle">全脸遮挡持续停留与携带超大件不明包裹 · 本地离线人工复核平台</p>
        </div>
        <div class="header-actions">
          <span class="status-pill ${state.promptActive ? "active" : "inactive"}">
            <span class="dot"></span>
            ${state.promptActive ? "提示运行中" : "提示已关闭 / 静默"}
          </span>
          <button type="button" id="btn-theme-toggle" class="btn btn-outline btn-sm" aria-label="切换明暗主题">
            ${state.theme === "dark" ? "☀️ 切换浅色" : "🌙 切换深色"}
          </button>
        </div>
      </header>

      <div class="guardrail-bar">
        <span><strong>合规红线：</strong></span>
        <span>✓ 提示默认关闭、特定时段手动开启</span>
        <span>✓ 不做人脸识别与身份比对</span>
        <span>✓ 不按服装风格/民族/宗教打标签</span>
        <span>✓ 仅作人工复核提示，不自动处置</span>
        <span>✓ 100% 本地离线运行</span>
      </div>

      <section class="stats-grid">
        <div class="stat-card">
          <div class="stat-label">待人工复核提示</div>
          <div class="stat-value">${st.pending_alerts}</div>
          <div class="stat-sub">累计提示 ${st.total_alerts} 条</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">正常游玩自动排除</div>
          <div class="stat-value">${st.excluded_normal_count}</div>
          <div class="stat-sub">汉服/cosplay/帽子/普通口罩等</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">累计检测批次</div>
          <div class="stat-value">${st.total_records}</div>
          <div class="stat-sub">SQLite 本地持久化</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">总开关当前状态</div>
          <div class="stat-value">${state.config?.master_enabled ? "ON" : "OFF"}</div>
          <div class="stat-sub">${state.config?.schedule_enabled ? `${state.config.schedule_start}-${state.config.schedule_end}` : "默认关闭策略"}</div>
        </div>
      </section>

      <nav class="tab-nav" role="tablist">
        <button type="button" class="tab-btn ${state.activeTab === "control" ? "active" : ""}" data-tab="control">开关与时段控制</button>
        <button type="button" class="tab-btn ${state.activeTab === "detect" ? "active" : ""}" data-tab="detect">图片与序列分析</button>
        <button type="button" class="tab-btn ${state.activeTab === "review" ? "active" : ""}" data-tab="review">人工复核工作台 (${st.pending_alerts})</button>
        <button type="button" class="tab-btn ${state.activeTab === "history" ? "active" : ""}" data-tab="history">历史与停留会话</button>
      </nav>

      <main>${tabBody}</main>
    </div>
    <div id="global-toast" class="toast">${escapeHtml(state.toastMsg)}</div>
  `;

  bindEvents();
}

function bindEvents() {
  const themeBtn = document.getElementById("btn-theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
      render();
    });
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeTab = btn.dataset.tab;
      render();
    });
  });

  const quickToggle = document.getElementById("quick-master-toggle");
  if (quickToggle) {
    quickToggle.addEventListener("change", (e) => {
      handleQuickToggleMaster(e.target.checked);
    });
  }

  const configForm = document.getElementById("config-form");
  if (configForm) {
    configForm.addEventListener("submit", (e) => {
      e.preventDefault();
      handleSaveConfig(configForm);
    });
  }

  const forceOffBtn = document.getElementById("btn-force-off");
  if (forceOffBtn) {
    forceOffBtn.addEventListener("click", () => handleQuickToggleMaster(false));
  }

  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.detectMode = btn.dataset.mode;
      render();
    });
  });

  const detectForm = document.getElementById("detect-form");
  if (detectForm) {
    detectForm.addEventListener("submit", (e) => {
      e.preventDefault();
      handleRunDetection(detectForm);
    });
  }

  document.querySelectorAll("[data-sample-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.sampleIdx);
      const sample = state.samples[idx];
      if (sample) handleRunSample(sample);
    });
  });

  const statusFilter = document.getElementById("filter-status");
  if (statusFilter) {
    statusFilter.addEventListener("change", async (e) => {
      state.alertStatusFilter = e.target.value;
      const res = await api.getAlerts(state.alertStatusFilter, state.alertTypeFilter);
      state.alerts = res.items || [];
      render();
    });
  }

  const typeFilter = document.getElementById("filter-type");
  if (typeFilter) {
    typeFilter.addEventListener("change", async (e) => {
      state.alertTypeFilter = e.target.value;
      const res = await api.getAlerts(state.alertStatusFilter, state.alertTypeFilter);
      state.alerts = res.items || [];
      render();
    });
  }

  document.querySelectorAll("[data-review-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      handleReview(Number(btn.dataset.reviewId), btn.dataset.reviewStatus);
    });
  });

  const clearSessionsBtn = document.getElementById("btn-clear-sessions");
  if (clearSessionsBtn) {
    clearSessionsBtn.addEventListener("click", async () => {
      await api.clearStaySessions();
      showToast("已清空停留追踪会话");
      await refreshAll();
    });
  }
}

applyTheme(state.theme);
refreshAll().catch((err) => {
  document.getElementById("app").innerHTML = `<div class="app-shell"><div class="card">后端连接失败：${escapeHtml(
    err.message
  )}</div></div>`;
});
