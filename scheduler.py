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

from model import MAX_CTX, MODEL, TOKEN_CHARS

MAX_SESSIONS = 3
MAX_BUDGET = 10_000
MAX_READ_CHUNK = 32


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
    status: str = "waiting"        # waiting -> active -> done
    last_round: dict[str, Any] | None = None

    # ------------------------------------------------------------- derived
    @property
    def prompt_len(self) -> int:
        return len(self.prompt)

    @property
    def prompt_done(self) -> bool:
        return self.read_pos >= self.prompt_len

    @property
    def done(self) -> bool:
        return self.prompt_done and len(self.generated) >= self.n_new

    @property
    def context(self) -> list[int]:
        """What the model sees: consumed prompt prefix + generated tokens."""
        return self.prompt[: self.read_pos] + self.generated

    @property
    def total_tokens(self) -> int:
        return self.read_pos + len(self.generated)

    def mandatory_work(self) -> dict[str, int]:
        """Tokens this session must spend in a round to keep the semantics."""
        if self.done:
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
        }


class Engine:
    """Holds up to MAX_SESSIONS sessions and advances them round by round."""

    def __init__(self) -> None:
        self.sessions: list[Session] = []
        self.round = 0
        self.budget = 8                 # default per-round budget
        self.token_usage: dict[int, dict[int, dict[str, int]]] = {}
        self.event_log: list[dict[str, Any]] = []
        self._next_sid = 1

    # ------------------------------------------------------------ creation
    def add_session(self, prompt, n_new, read_chunk) -> Session:
        running = [s for s in self.sessions if not s.done]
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
        sess = Session(sid=sid, prompt=prompt_ids, n_new=n_new_i,
                       read_chunk=chunk_i,
                       status="waiting" if prompt_ids else "active")
        self.sessions.append(sess)
        self._log("add", sid=sid, prompt_len=len(prompt_ids),
                  n_new=n_new_i, read_chunk=chunk_i)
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

    def set_budget(self, budget) -> int:
        budget_i = _as_int(budget, "每轮预算")
        if not 1 <= budget_i <= MAX_BUDGET:
            raise SessionError(f"每轮预算必须在 1..{MAX_BUDGET} 内")
        self.budget = budget_i
        return budget_i

    # --------------------------------------------------------------- round
    def pending_sessions(self) -> list[Session]:
        return [s for s in self.sessions if not s.done]

    def plan_round(self) -> dict[str, Any]:
        """Compute, without applying, what the next round would do."""
        pending = self.pending_sessions()
        per = {s.sid: s.mandatory_work() for s in pending}
        needed = sum(w["read"] + w["gen"] for w in per.values())
        accepted = needed <= self.budget
        return {
            "round": self.round + 1,
            "budget": self.budget,
            "pending": [s.sid for s in pending],
            "per_session": per,
            "needed": needed,
            "accepted": accepted,
            "shortfall": max(0, needed - self.budget),
            "next_round": self.round + 1 if accepted else self.round,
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

        for s in self.sessions:
            if s.done:
                continue
            work = plan["per_session"].get(s.sid, {"read": 0, "gen": 0})
            read = work["read"]
            gen = work["gen"]

            if read:
                # Reading only advances the prompt cursor; the prompt is fully
                # read before any token is generated.
                s.read_pos += read
            if gen:
                if len(s.context) >= MAX_CTX:
                    gen = 0
                else:
                    tok = MODEL.greedy_next(s.context)
                    s.generated.append(tok)
                    if s.first_output_round is None:
                        s.first_output_round = r

            s.last_round = {"round": r, "read": read, "gen": gen}
            self.token_usage.setdefault(s.sid, {})[r] = {"read": read, "gen": gen}
            s.status = "done" if s.done else (
                "active" if s.prompt_done else "waiting")

        self._log("run", round=r, budget=self.budget,
                  per_session=plan["per_session"], total=plan["needed"])
        return plan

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
        }
