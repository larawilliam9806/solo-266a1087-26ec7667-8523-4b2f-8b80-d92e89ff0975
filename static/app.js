async function api(path, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  let data = {};
  try { data = await res.json(); } catch (e) { /* ignore */ }
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const MODEL_LABELS = { primary: "主模型", backup: "备用模型" };
const modelLabel = (m) => MODEL_LABELS[m] || m;

function modelBadge(m, online) {
  const cls = online === false ? "badge off" : "badge";
  return `<span class="${cls}">${esc(modelLabel(m))}</span>`;
}

function renderModels(models) {
  const host = $("model-status");
  if (!models) { host.innerHTML = ""; return; }
  const order = [models.models.primary, models.models.backup];
  host.innerHTML = order.map((m) => {
    const state = m.online
      ? '<span class="ok">在线</span>'
      : '<span class="bad">已下线（退出在线调度）</span>';
    return `<div class="model-row">${modelBadge(m.name, m.online)}
      <span class="muted">种子 ${m.seed}</span> · ${state}</div>`;
  }).join("") +
    `<div class="model-row">当前承接新生成：<strong>${esc(modelLabel(models.active))}</strong>` +
    (models.armed
      ? ' <span class="bad">· 已设置：主模型下一次生成将报错</span>'
      : (models.failed_round !== null
        ? ` <span class="muted">· 主模型故障发生在第 ${models.failed_round} 轮</span>`
        : ' <span class="muted">· 未设置故障</span>')) +
    "</div>";

  const primaryOnline = models.models.primary.online;
  $("arm-fault").disabled = !primaryOnline;
  $("disarm-fault").disabled = !primaryOnline;
}

function render(state) {
  $("budget").value = state.budget;
  renderModels(state.models);

  // ---- plan ---------------------------------------------------------
  const plan = state.plan;
  const tbody = $("plan-table").querySelector("tbody");
  tbody.innerHTML = "";
  if (!plan || !plan.pending.length) {
    $("plan-summary").textContent =
      state.sessions.length ? "所有会话都已完成或中断。" : "（尚无会话）";
    $("plan-summary").className = "muted";
  } else {
    const verdict = plan.accepted
      ? `可执行：需要 ${plan.needed} / 预算 ${state.budget}`
      : `将被拒绝：需要 ${plan.needed} / 预算 ${state.budget}，尚缺 ${plan.shortfall}`;
    const armed = plan.primary_armed ? " · 主模型故障已设置" : "";
    $("plan-summary").textContent = `第 ${plan.round} 轮 · ${verdict}${armed}`;
    $("plan-summary").className = plan.accepted ? "ok" : "bad";
    for (const sid of plan.pending) {
      const w = plan.per_session[sid];
      const m = plan.per_session_model[sid];
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>#${sid}</td><td>${modelBadge(m)}</td>` +
        `<td>${w.read}</td><td>${w.gen}</td><td>${w.read + w.gen}</td>`;
      tbody.appendChild(tr);
    }
  }

  // ---- sessions -----------------------------------------------------
  const host = $("sessions");
  host.innerHTML = "";
  if (!state.sessions.length) {
    host.innerHTML = `<p class="muted">还没有会话。</p>`;
    return;
  }
  for (const s of state.sessions) {
    const usage = state.token_usage[s.sid] || {};
    let rows = "";
    let sumRead = 0, sumGen = 0;
    const rounds = Object.keys(usage).map(Number).sort((a, b) => a - b);
    for (const r of rounds) {
      const u = usage[r];
      sumRead += u.read; sumGen += u.gen;
      const attempts = (u.attempts || []).map((a) => {
        const tag = a.ok
          ? `<span class="ok">${esc(modelLabel(a.model))} 成功</span>`
          : `<span class="bad">${esc(modelLabel(a.model))} 失败</span>`;
        return tag;
      }).join("，") || '<span class="muted">—（本轮无生成）</span>';
      rows += `<tr><td>${r}</td><td>${u.read}</td><td>${u.gen}</td>` +
        `<td>${u.read + u.gen}</td><td class="attempts">${attempts}</td></tr>`;
    }
    const statusLabel = {
      waiting: "读提示中", active: "生成中", done: "完成",
      interrupted: "中断（主模型故障）",
    }[s.status] || s.status;
    const statusClass = s.status === "interrupted" ? "bad" : "ok";
    const first = s.first_output_round === null
      ? `<span class="bad">尚未输出</span>` : `<span class="ok">第 ${s.first_output_round} 轮</span>`;
    const failNote = s.failed_rounds.length
      ? `<dt>故障轮</dt><dd class="bad">第 ${s.failed_rounds.join("、")} 轮生成失败` +
        `（已计入当轮额度）</dd>` : "";
    host.insertAdjacentHTML("beforeend", `
      <div class="session${s.status === "interrupted" ? " interrupted" : ""}">
        <div class="session-head">
          <h3>会话 #${s.sid} · <span class="${statusClass}">${esc(statusLabel)}</span>
            ${modelBadge(s.model)}</h3>
          <button class="secondary small" data-remove="${s.sid}">移除</button>
        </div>
        <dl>
          <dt>提示</dt><dd><code>${s.prompt.join(" ")}</code>
            <span class="muted">(${esc(s.prompt_chars)})</span></dd>
          <dt>读提示进度</dt><dd>${s.read_pos} / ${s.prompt_len}
            （每轮上限 ${s.read_chunk}）</dd>
          <dt>续写长度</dt><dd>${s.n_new}，已生成 ${s.generated.length}</dd>
          <dt>续写结果</dt><dd><code>${s.generated.join(" ")}</code>
            <span class="muted">(${esc(s.generated_chars)})</span></dd>
          <dt>首个输出轮次</dt><dd>${first}</dt>
          ${failNote}
          <dt>本会话合计</dt><dd>读 ${sumRead} · 生成 ${sumGen}</dd>
        </dl>
        <table class="usage">
          <thead><tr><th>轮</th><th>读提示</th><th>生成</th><th>合计</th><th>生成尝试（模型 / 成败）</th></tr></thead>
          <tbody>${rows || `<tr><td colspan="5" class="muted">尚未运行</td></tr>`}</tbody>
          <tfoot><tr><th>合计</th><th>${sumRead}</th><th>${sumGen}</th>
            <th>${sumRead + sumGen}</th><th></th></tr></tfoot>
        </table>
        <p class="ref" id="ref-${s.sid}"></p>
      </div>`);
  }
}

function renderEvents(events) {
  $("events").textContent = events.map((e) =>
    JSON.stringify(e)).join("\n") || "（空）";
}

async function refresh() {
  const state = await api("/api/state");
  render(state);
  renderEvents(state.events);
}

function say(id, text, kind) {
  const el = $(id);
  el.textContent = text;
  el.className = "hint " + (kind || "");
}

$("session-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  try {
    const out = await api("/api/session", "POST", {
      prompt: $("prompt").value,
      n_new: $("n_new").value,
      read_chunk: $("read_chunk").value,
    });
    say("form-msg", `已添加会话 #${out.session.sid}（${modelLabel(out.session.model)}）`, "ok");
    $("prompt").value = "";
    render(out.state); renderEvents(out.state.events);
  } catch (e) { say("form-msg", e.message, "bad"); }
});

$("budget-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  try {
    const out = await api("/api/budget", "POST", { budget: $("budget").value });
    say("budget-msg", `每轮预算 = ${out.budget}`, "ok");
    render(out.state); renderEvents(out.state.events);
  } catch (e) { say("budget-msg", e.message, "bad"); }
});

$("arm-fault").addEventListener("click", async () => {
  try {
    const out = await api("/api/fault/arm", "POST");
    say("fault-msg", "已设置：主模型下一次生成将报错并退出在线调度，备用模型接手", "bad");
    render(out.state); renderEvents(out.state.events);
  } catch (e) { say("fault-msg", e.message, "bad"); }
});

$("disarm-fault").addEventListener("click", async () => {
  try {
    const out = await api("/api/fault/disarm", "POST");
    say("fault-msg", "已取消主模型故障设置", "ok");
    render(out.state); renderEvents(out.state.events);
  } catch (e) { say("fault-msg", e.message, "bad"); }
});

$("run-round").addEventListener("click", async () => {
  try {
    const out = await api("/api/round", "POST");
    const p = out.plan;
    if (p.ran) {
      let msg = `第 ${p.round} 轮已执行：共用 ${p.needed} token`;
      if (p.failover) {
        const f = p.failover;
        msg += `；主模型故障，备用接手会话 #${f.reassigned_to_backup.join("、") || "无"}` +
          `，中断会话 #${f.interrupted.join("、") || "无"}`;
      }
      say("round-msg", msg, p.failover ? "bad" : "ok");
    } else if (p.rejected) {
      say("round-msg", p.reason, "bad");
    } else {
      say("round-msg", p.reason, "");
    }
    render(out.state); renderEvents(out.state.events);
  } catch (e) { say("round-msg", e.message, "bad"); }
});

$("run-until").addEventListener("click", async () => {
  try {
    const out = await api("/api/run-until-blocked", "POST");
    const ran = out.rounds.filter((r) => r.ran).length;
    const failRounds = out.rounds.filter((r) => r.failover).map((r) => r.round);
    let msg = `连续执行 ${ran} 轮后停止：${out.reason}`;
    if (failRounds.length) msg += `；故障转接发生在第 ${failRounds.join("、")} 轮`;
    say("round-msg", msg, failRounds.length ? "bad" : "ok");
    render(out.state); renderEvents(out.state.events);
  } catch (e) { say("round-msg", e.message, "bad"); }
});

$("sessions").addEventListener("click", async (ev) => {
  const sid = ev.target.getAttribute("data-remove");
  if (!sid) return;
  try {
    const out = await api(`/api/session/${sid}`, "DELETE");
    render(out.state); renderEvents(out.state.events);
  } catch (e) { alert(e.message); }
});

$("verify").addEventListener("click", async () => {
  try {
    const out = await api("/api/verify");
    const lines = out.checks.map((c) => {
      const tag = c.complete
        ? (c.match ? "✅ 完全一致" : "❌ 不一致")
        : (c.interrupted
          ? (c.match ? "⏸ 中断：保留前缀与主模型参考一致" : "❌ 前缀不一致")
          : (c.match ? "⏳ 已完成前缀一致" : "❌ 前缀不一致"));
      return `#${c.sid}（${modelLabel(c.model)}）${tag}（比对 ${c.compared}/${c.n_new}）`;
    });
    const kind = out.all_complete_match ? "ok"
      : (out.all_prefix_match ? "" : "bad");
    say("verify-msg", lines.join("；"), kind);
    for (const c of out.checks) {
      const el = $("ref-" + c.sid);
      if (el) {
        el.innerHTML = `独立贪心解码（${esc(modelLabel(c.model))}）：` +
          `<code>${c.reference.join(" ")}</code> ` +
          `<span class="muted">(${esc(c.reference_chars)})</span>` +
          (c.complete && c.match ? ' <span class="ok">✔</span>' : "");
      }
    }
  } catch (e) { say("verify-msg", e.message, "bad"); }
});

$("reset").addEventListener("click", async () => {
  if (!confirm("重置全部会话、轮次和故障设置？")) return;
  const out = await api("/api/reset", "POST");
  render(out.state); renderEvents(out.state.events);
  say("form-msg", "已重置（主备模型均恢复在线）", "ok");
});

refresh();
