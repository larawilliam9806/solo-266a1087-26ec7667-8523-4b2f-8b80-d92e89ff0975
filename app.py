"""Flask app: local playground for per-round prompt-read / generation budget.

Run locally:
    python3 app.py            (http://127.0.0.1:5000)
Or with Docker Compose:
    docker compose up --build
"""

from __future__ import annotations

import threading

from flask import Flask, jsonify, render_template, request

from model import (BACKUP_MODEL, MAX_CTX, MODEL, TOKEN_CHARS, VOCAB,
                   ModelError)
from scheduler import (MAX_BUDGET, MAX_READ_CHUNK, MAX_SESSIONS, Engine,
                       SessionError)

# Standalone reference decoders, keyed by the model that actually emitted the
# session's tokens.  Verification recomputes with the *emitting* model, so a
# standby-continued session is compared against standalone standby decoding.
_REFERENCE_MODELS = {"primary": MODEL, "backup": BACKUP_MODEL}

app = Flask(__name__)
engine = Engine()
_lock = threading.Lock()


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


def _payload() -> dict:
    return request.get_json(silent=True) or {}


@app.get("/")
def index():
    return render_template(
        "index.html",
        vocab=VOCAB,
        max_sessions=MAX_SESSIONS,
        max_budget=MAX_BUDGET,
        max_read_chunk=MAX_READ_CHUNK,
        max_ctx=MAX_CTX,
    )


@app.get("/api/state")
def state():
    with _lock:
        return jsonify(engine.state())


@app.post("/api/session")
def add_session():
    data = _payload()
    with _lock:
        try:
            sess = engine.add_session(
                prompt=data.get("prompt", ""),
                n_new=data.get("n_new", ""),
                read_chunk=data.get("read_chunk", 4),
            )
        except SessionError as exc:
            return _error(str(exc))
        return jsonify({"ok": True, "session": sess.to_dict(),
                        "state": engine.state()})


@app.delete("/api/session/<int:sid>")
def remove_session(sid: int):
    with _lock:
        try:
            engine.remove_session(sid)
        except SessionError as exc:
            return _error(str(exc), 404)
        return jsonify({"ok": True, "state": engine.state()})


@app.post("/api/budget")
def set_budget():
    data = _payload()
    with _lock:
        try:
            budget = engine.set_budget(data.get("budget", ""))
        except SessionError as exc:
            return _error(str(exc))
        return jsonify({"ok": True, "budget": budget, "state": engine.state()})


@app.post("/api/fault/arm")
def arm_fault():
    """Arm the one-shot fault: the primary's next generation will error."""
    with _lock:
        try:
            engine.arm_primary_fault()
        except (SessionError, ModelError) as exc:
            return _error(str(exc))
        return jsonify({"ok": True, "state": engine.state()})


@app.post("/api/fault/disarm")
def disarm_fault():
    """Cancel a previously armed fault (only while the primary is online)."""
    with _lock:
        try:
            engine.disarm_primary_fault()
        except (SessionError, ModelError) as exc:
            return _error(str(exc))
        return jsonify({"ok": True, "state": engine.state()})


@app.post("/api/round")
def run_round():
    """Apply exactly one round (accepted or rejected) to all sessions."""
    with _lock:
        if not engine.sessions:
            return _error("请先添加至少一条会话")
        plan = engine.run_round()
        return jsonify({"ok": True, "plan": plan, "state": engine.state()})


@app.post("/api/run-until-blocked")
def run_until_blocked():
    """Repeatedly run rounds while the budget accepts them.

    Each round is a normal all-or-nothing round; the loop stops as soon as one
    round would be rejected (or all sessions finish).  Rounds applied before a
    rejection stay applied.
    """
    with _lock:
        if not engine.sessions:
            return _error("请先添加至少一条会话")
        rounds: list[dict] = []
        reason = "ok"
        for _ in range(1000):
            plan = engine.run_round()
            rounds.append(plan)
            if not plan["ran"] or plan["rejected"]:
                reason = plan["reason"]
                break
            if not engine.pending_sessions():
                reason = "all done"
                break
        return jsonify({"ok": True, "rounds": rounds, "reason": reason,
                        "state": engine.state()})


@app.post("/api/reset")
def reset():
    with _lock:
        engine.reset()
        return jsonify({"ok": True, "state": engine.state()})


def reference_check(sid: int) -> dict:
    """Compare a session's continuation with independent greedy decoding.

    Reference = standalone greedy decoding of the full prompt with the model
    that actually emitted the session's tokens: primary sessions use the
    primary weights, standby-takeover and standby-native sessions use the
    standby weights (fresh context, no scheduler involvement).  Partial
    sessions are compared prefix-wise; interrupted sessions keep their primary
    output and are compared against the primary on their emitted prefix.
    """
    for s in engine.sessions:
        if s.sid == sid:
            break
    else:
        raise SessionError(f"没有会话 {sid}")
    ref_model = _REFERENCE_MODELS[s.model_name]
    ref = ref_model.generate_greedy(list(s.prompt), s.n_new)
    got = s.generated
    n = min(len(got), len(ref))
    match = got[:n] == ref[:n]
    return {
        "sid": sid,
        "n_new": s.n_new,
        "model": s.model_name,
        "generated": got,
        "reference": ref,
        "compared": n,
        "complete": s.done,
        "interrupted": s.interrupted,
        "match": match,
        "reference_chars": "".join(TOKEN_CHARS[t] for t in ref),
        "generated_chars": "".join(TOKEN_CHARS[t] for t in got),
    }


@app.get("/api/reference/<int:sid>")
def reference(sid: int):
    with _lock:
        try:
            return jsonify(reference_check(sid))
        except SessionError as exc:
            return _error(str(exc), 404)


@app.get("/api/verify")
def verify():
    """Verify every finished session against standalone greedy decoding.

    The reference model per session is the model that actually emitted its
    tokens (primary or standby).  Interrupted sessions are reported separately:
    their preserved primary prefix is still checked against primary decoding.
    """
    with _lock:
        checks = [reference_check(s.sid) for s in engine.sessions]
        finished = [c for c in checks if c["complete"]]
        interrupted = [c for c in checks if c["interrupted"]]
        return jsonify({
            "checks": checks,
            "all_complete_match": (
                all(c["match"] for c in finished)
                and not interrupted
                and len(finished) == len(checks)),
            "all_prefix_match": all(c["match"] for c in checks),
            "interrupted_sids": [c["sid"] for c in interrupted],
        })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
