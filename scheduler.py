"""Session scheduler: prompt reading, generation, and per-round budget split.

Semantics implemented here (this is the contract the UI exposes):

* A *prompt* is a list of token IDs plus a *continuation length* (N).  Nothing
  is generated until the prompt has been fully read.
* Prompt reading is chunked: each round, every unfinished session reads at
  most ``read_chunk`` tokens of its prompt (configurable per session).
  Reading and generating share the same per-round budget.
* Starting with the round *after* the prompt is fully read, the session
  generates exactly one token per round, until N tokens exist and the session
  is complete.
* A round is all-or-nothing.  The *mandatory work* of each unfinished session
  is:
    - prompt: min(read_chunk, tokens left in prompt)
    - generation: 1 token, but only if the prompt was fully read *before*
      this round began (so the round that finishes reading never also
      generates; generation starts the next round).
  If the sum of mandatory work exceeds the per-round budget, the round is
  **rejected**: no session advances, no output is produced, the budget is
  not consumed.  Progress and prior output are preserved.
* Budget left over after the mandatory work is not carried over: the per-round
  budget is a hard cap, not a pool.  Sessions always use exactly their
  mandatory amount.
* At most MAX_SESSIONS *unfinished* sessions may exist at once; finished ones
  stay visible (and comparable) without blocking new submissions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from model import (BACKUP_NAME, MAX_CTX, MODEL_LABELS, PRIMARY_NAME,
                   TOKEN_CHARS, ModelError, ModelService)

MAX_SESSIONS = 3
MAX_BUDGET = 10_000
MAX_READ_CHUNK = 32

# Session lifecycle:
#   waiting      prompt still being read
#   active       prompt read, generating one token per round
#   done         full continuation produced
#   interrupted  primary produced some output, then failed mid-continuation;
#                the existing output is preserved and the session leaves the
#                online schedule (the standby does not take it over)
TERMINAL_STATUSES = ("done", "interrupted")


class SessionError(ValueError):
    """User-facing validation error (bad prompt / length / chunk / budget)."""


def fmt_tokens(tokens: list[int]) -> str:
    return "".join(TOKEN_CHARS.get(t, "?") for t in tokens)


def _as_int(value, label: str) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise SessionError(f"{label}必须是整数")
    if isinstance(value, bool):
        raise SessionError(f"{label}必须是整数")
    return out


@dataclass
class Session:
    sid: int
    prompt: list[int]
    n_new: int
    read_chunk: int
    read_pos: int = 0              # prompt tokens consumed so far
    generated: list[int] = field(default_factory=list)
    first_output_round: int | None = None
    status: str = "waiting"        # waiting -> active -> done / interrupted
    last_round: dict[str, Any] | None = None
    # Model that owns this session's generation.  Sessions created while the
    # primary is online start on it; zero-output sessions are reassigned to the
    # standby when the primary fails.  A session that already emitted primary
    # tokens is instead marked interrupted and keeps this value as "primary".
    model_name: str = PRIMARY_NAME
    # Rounds in which the primary failed while serving this session.
    failed_rounds: list[int] = field(default_factory=list)

    # ------------------------------------------------------------- derived
    @property
    def prompt_len(self) -> int:
        return len(self.prompt)

    @property
    def prompt_done(self) -> bool:
        return self.read_pos >= self.prompt_len

    @property
    def done(self) -> bool:
        return (self.status != "interrupted"
                and self.prompt_done and len(self.generated) >= self.n_new)

    @property
    def interrupted(self) -> bool:
        return self.status == "interrupted"

    @property
    def context(self) -> list[int]:
        """What the model sees: consumed prompt prefix + generated tokens."""
        return self.prompt[: self.read_pos] + self.generated

    @property
    def total_tokens(self) -> int:
        return self.read_pos + len(self.generated)

    def mandatory_work(self) -> dict[str, int]:
        """Tokens this session must spend in a round to keep the semantics."""
        if self.done or self.interrupted:
            return {"read": 0, "gen": 0}
        read = 0 if self.prompt_done else min(
            self.read_chunk, self.prompt_len - self.read_pos)
        gen = 1 if self.prompt_done else 0
        return {"read": read, "gen": gen}

    def to_dict(self) -> dict[str, Any]:
        return {
            "sid": self.sid,
            "prompt": self.prompt,
            "prompt_chars": fmt_tokens(self.prompt),
            "n_new": self.n_new,
            "read_chunk": self.read_chunk,
            "read_pos": self.read_pos,
            "prompt_len": self.prompt_len,
            "prompt_done": self.prompt_done,
            "generated": self.generated,
            "generated_chars": fmt_tokens(self.generated),
            "first_output_round": self.first_output_round,
            "status": self.status,
            "last_round": self.last_round,
            "context": self.context,
            "total_tokens": self.total_tokens,
            "model": self.model_name,
            "model_label": MODEL_LABELS.get(self.model_name, self.model_name),
            "failed_rounds": list(self.failed_rounds),
        }


class Engine:
    """Holds up to MAX_SESSIONS sessions and advances them round by round."""

    def __init__(self) -> None:
        self.sessions: list[Session] = []
        self.round = 0
        self.budget = 8                 # default per-round budget
        self.token_usage: dict[int, dict[int, dict[str, Any]]] = {}
        self.event_log: list[dict[str, Any]] = []
        self._next_sid = 1
        self.models = ModelService()

    # ------------------------------------------------------------ creation
    def add_session(self, prompt, n_new, read_chunk) -> Session:
        running = [s for s in self.sessions if not s.done and not s.interrupted]
        if len(running) >= MAX_SESSIONS:
            raise SessionError(
                f"最多同时 {MAX_SESSIONS} 条未完成会话（当前 {len(running)} 条；"
                f"可移除或等待已有会话完成）")
        raw = str(prompt).replace(",", " ").split() if isinstance(prompt, str) \
            else list(prompt)
        try:
            prompt_ids = [_as_int(t, "token ID") for t in raw]
        except TypeError:
            raise SessionError("提示必须是 token ID 列表")
        if not prompt_ids:
            raise SessionError("提示不能为空")
        bad = [t for t in prompt_ids if not 0 <= t < 62]
        if bad:
            raise SessionError(f"token ID 必须在 0..61 内（62/63 为控制符），"
                               f"非法值: {bad[:5]}")
        n_new_i = _as_int(n_new, "续写长度")
        if n_new_i < 1:
            raise SessionError("续写长度必须 ≥ 1")
        if len(prompt_ids) + n_new_i > MAX_CTX:
            raise SessionError(
                f"提示长度 + 续写长度不能超过上下文上限 {MAX_CTX}")
        chunk_i = _as_int(read_chunk, "每轮读提示 token 上限")
        if not 1 <= chunk_i <= MAX_READ_CHUNK:
            raise SessionError(f"每轮读提示 token 上限必须在 1..{MAX_READ_CHUNK}")

        sid = self._next_sid
        self._next_sid += 1
        # New sessions go straight to the standby once the primary is offline.
        model_name = (PRIMARY_NAME if self.models.online[PRIMARY_NAME]
                      else BACKUP_NAME)
        sess = Session(sid=sid, prompt=prompt_ids, n_new=n_new_i,
                       read_chunk=chunk_i,
                       status="waiting" if prompt_ids else "active",
                       model_name=model_name)
        self.sessions.append(sess)
        self._log("add", sid=sid, prompt_len=len(prompt_ids),
                  n_new=n_new_i, read_chunk=chunk_i, model=model_name)
        return sess

    def remove_session(self, sid: int) -> None:
        for s in self.sessions:
            if s.sid == sid:
                self.sessions.remove(s)
                self._log("remove", sid=s.sid)
                return
        raise SessionError(f"没有会话 {sid}")

    def reset(self) -> None:
        self.sessions.clear()
        self.round = 0
        self.token_usage.clear()
        self.event_log.clear()
        self._next_sid = 1
        self.models.reset()

    # -------------------------------------------------------- model fault
    def arm_primary_fault(self) -> None:
        """Arm the one-shot primary fault for its next generation."""
        if not self.models.online[PRIMARY_NAME]:
            raise SessionError("主模型已下线（故障已发生），无法再次设置")
        self.models.arm_fault()
        self._log("fault_arm")

    def disarm_primary_fault(self) -> None:
        if not self.models.online[PRIMARY_NAME]:
            raise SessionError("主模型已下线（故障已发生），无法取消设置")
        self.models.disarm_fault()
        self._log("fault_disarm")

    def set_budget(self, budget) -> int:
        budget_i = _as_int(budget, "每轮预算")
        if not 1 <= budget_i <= MAX_BUDGET:
            raise SessionError(f"每轮预算必须在 1..{MAX_BUDGET} 内")
        self.budget = budget_i
        return budget_i

    # --------------------------------------------------------------- round
    def pending_sessions(self) -> list[Session]:
        return [s for s in self.sessions if not s.done and not s.interrupted]

    def plan_round(self) -> dict[str, Any]:
        """Compute, without applying, what the next round would do."""
        pending = self.pending_sessions()
        per: dict[int, dict[str, int]] = {}
        models: dict[int, str] = {}
        for s in pending:
            per[s.sid] = s.mandatory_work()
            models[s.sid] = s.model_name
        needed = sum(w["read"] + w["gen"] for w in per.values())
        accepted = needed <= self.budget
        return {
            "round": self.round + 1,
            "budget": self.budget,
            "pending": [s.sid for s in pending],
            "per_session": per,
            "per_session_model": models,
            "needed": needed,
            "accepted": accepted,
            "shortfall": max(0, needed - self.budget),
            "next_round": self.round + 1 if accepted else self.round,
            "primary_armed": self.models.armed,
        }

    def run_round(self) -> dict[str, Any]:
        plan = self.plan_round()
        if not plan["pending"]:
            plan["rejected"] = False
            plan["ran"] = False
            plan["reason"] = "没有未完成的会话"
            return plan
        if not plan["accepted"]:
            plan["rejected"] = True
            plan["ran"] = False
            plan["reason"] = (
                f"预算不足：本轮需要 {plan['needed']} token，预算 "
                f"{self.budget}，尚缺 {plan['shortfall']}；本轮未执行，"
                f"进度与输出保留")
            self._log("reject", round=plan["round"], needed=plan["needed"],
                      budget=self.budget)
            return plan

        plan["rejected"] = False
        plan["ran"] = True
        plan["reason"] = "ok"
        self.round += 1
        r = self.round
        failover_happened = False
        failover_detail: dict[str, Any] = {}
        # Snapshot at round start: a session is "already emitting" if it has
        # produced output before this round began.  Failover routing is decided
        # from this snapshot (not from the in-round, possibly failed attempt):
        # emitting-but-unfinished sessions are interrupted, zero-output
        # sessions are handed to the standby.
        had_output = {s.sid: bool(s.generated) for s in self.sessions}

        for s in self.sessions:
            if s.done or s.interrupted:
                continue
            work = plan["per_session"].get(s.sid, {"read": 0, "gen": 0})
            read = work["read"]
            gen = work["gen"]
            attempts: list[dict[str, Any]] = []

            if read:
                # Reading only advances the prompt cursor; the prompt is fully
                # read before any token is generated, and never calls a model.
                s.read_pos += read
            if gen:
                if len(s.context) >= MAX_CTX:
                    gen = 0
                else:
                    # Each generation attempt spends one unit of the round
                    # budget, whether it succeeds or fails.
                    try:
                        tok = self.models.greedy_next(s.model_name, s.context, r)
                        s.generated.append(tok)
                        attempts.append({"model": s.model_name,
                                         "ok": True, "token": tok})
                        if s.first_output_round is None:
                            s.first_output_round = r
                    except ModelError as exc:
                        attempts.append({"model": s.model_name,
                                         "ok": False, "token": None,
                                         "error": str(exc)})
                        gen = 0
                        s.failed_rounds.append(r)
                        failover_happened = True
                        failover_detail.setdefault("errors", []).append(
                            {"sid": s.sid, "model": s.model_name,
                             "error": str(exc)})

            s.last_round = {
                "round": r, "read": read, "gen": gen, "model": s.model_name,
                "attempts": attempts,
            }
            self.token_usage.setdefault(s.sid, {})[r] = {
                "read": read, "gen": gen, "model": s.model_name,
                "attempts": attempts,
            }
            s.status = "done" if s.done else (
                "active" if s.prompt_done else "waiting")

        if failover_happened:
            self._apply_failover(r, failover_detail, had_output)
            plan["failover"] = failover_detail
            plan["reason"] = "failover"
        else:
            plan["failover"] = None

        self._log("run", round=r, budget=self.budget,
                  per_session=plan["per_session"], total=plan["needed"],
                  failover=failover_happened)
        return plan

    def _apply_failover(self, r: int, detail: dict[str, Any],
                        had_output: dict[int, bool]) -> None:
        """Reassign zero-output sessions to the standby; interrupt the rest.

        The primary is already offline.  Routing uses the round-start snapshot
        ``had_output``: a primary-owned session that had already produced output
        keeps that output and is marked ``interrupted`` (the standby never
        continues another model's partial output; this includes a session whose
        in-round primary attempt failed).  Every primary-owned session with no
        output at round start — including sessions still reading their prompt —
        is handed to the standby and keeps advancing; prompt reading continues
        normally and its first token is produced no later than the next
        accepted round.
        """
        reassigned, interrupted = [], []
        for s in self.sessions:
            if s.interrupted or s.done or s.model_name != PRIMARY_NAME:
                continue
            if had_output.get(s.sid, bool(s.generated)):
                s.status = "interrupted"
                interrupted.append(s.sid)
            else:
                s.model_name = BACKUP_NAME
                reassigned.append(s.sid)
        detail.update({
            "round": r,
            "failed_round": self.models.failed_round,
            "reassigned_to_backup": reassigned,
            "interrupted": interrupted,
        })
        self._log("failover", round=r, reassigned=reassigned,
                  interrupted=interrupted)

    # -------------------------------------------------------------- helpers
    def _log(self, event: str, **kw) -> None:
        self.event_log.append({"event": event, "round": self.round, **kw})
        if len(self.event_log) > 400:
            del self.event_log[:200]

    def state(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "budget": self.budget,
            "max_sessions": MAX_SESSIONS,
            "max_read_chunk": MAX_READ_CHUNK,
            "max_ctx": MAX_CTX,
            "pending": [s.sid for s in self.pending_sessions()],
            "sessions": [s.to_dict() for s in self.sessions],
            "token_usage": {str(k): v for k, v in self.token_usage.items()},
            "plan": self.plan_round() if self.sessions else None,
            "events": self.event_log[-40:],
            "models": self.models.state(),
        }
