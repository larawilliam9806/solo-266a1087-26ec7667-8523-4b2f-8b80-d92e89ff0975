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

function render(state) {
  $("budget").value = state.budget;

  // ---- plan ---------------------------------------------------------
  const plan = state.plan;
  const tbody = $("plan-table").querySelector("tbody");
  tbody.innerHTML = "";
  if (!plan || !plan.pending.length) {
    $("plan-summary").textContent =
      state.sessions.length ? "所有会话都已完成。" : "（尚无会话）";
    $("plan-summary").className = "muted";
  } else {
    const verdict = plan.accepted
      ? `可执行：需要 ${plan.needed} / 预算 ${state.budget}`
      : `将被拒绝：需要 ${plan.needed} / 预算 ${state.budget}，尚缺 ${plan.shortfall}`;
    $("plan-summary").textContent = `第 ${plan.round} 轮 · ${verdict}`;
    $("plan-summary").className = plan.accepted ? "ok" : "bad";
    for (const sid of plan.pending) {
      const w = plan.per_session[sid];
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>#${sid}</td><td>${w.read}</td><td>${w.gen}</td>` +
        `<td>${w.read + w.gen}</td>`;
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
      rows += `<tr><td>${r}</td><td>${u.read}</td><td>${u.gen}</td>` +
        `<td>${u.read + u.gen}</td></tr>`;
    }
    const statusLabel = { waiting: "读提示中", active: "生成中", done: "完成" }[s.status];
    const first = s.first_output_round === null
      ? `<span class="bad">尚未输出</span>` : `<span class="ok">第 ${s.first_output_round} 轮</span>`;
    host.insertAdjacentHTML("beforeend", `
      <div class="session">
        <div class="session-head">
          <h3>会话 #${s.sid} · ${statusLabel}</h3>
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
          <dt>首个输出轮次</dt><dd>${first}</dd>
          <dt>本会话合计</dt><dd>读 ${sumRead} · 生成 ${sumGen}</dd>
        </dl>
        <table class="usage">
          <thead><tr><th>轮</th><th>读提示</th><th>生成</th><th>合计</th></tr></thead>
          <tbody>${rows || `<tr><td colspan="4" class="muted">尚未运行</td></tr>`}</tbody>
          <tfoot><tr><th>合计</th><th>${sumRead}</th><th>${sumGen}</th>
            <th>${sumRead + sumGen}</th></tr></tfoot>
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
    say("form-msg", `已添加会话 #${out.session.sid}`, "ok");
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

$("run-round").addEventListener("click", async () => {
  try {
    const out = await api("/api/round", "POST");
    const p = out.plan;
    if (p.ran) {
      say("round-msg", `第 ${p.round} 轮已执行：共用 ${p.needed} token`, "ok");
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
    say("round-msg",
      `连续执行 ${ran} 轮后停止：${out.reason}`, "ok");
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
        : (c.match ? "⏳ 已完成前缀一致" : "❌ 前缀不一致");
      return `#${c.sid} ${tag}（比对 ${c.compared}/${c.n_new}）`;
    });
    say("verify-msg", lines.join("；"), out.all_complete_match ? "ok" : "bad");
    for (const c of out.checks) {
      const el = $("ref-" + c.sid);
      if (el) {
        el.innerHTML = `独立贪心解码：<code>${c.reference.join(" ")}</code> ` +
          `<span class="muted">(${esc(c.reference_chars)})</span>` +
          (c.complete && c.match ? ' <span class="ok">✔</span>' : "");
      }
    }
  } catch (e) { say("verify-msg", e.message, "bad"); }
});

$("reset").addEventListener("click", async () => {
  if (!confirm("重置全部会话和轮次？")) return;
  const out = await api("/api/reset", "POST");
  render(out.state); renderEvents(out.state.events);
  say("form-msg", "已重置", "ok");
});

refresh();
