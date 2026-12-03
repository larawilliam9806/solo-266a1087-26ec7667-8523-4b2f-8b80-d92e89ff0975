"""Flask app: local playground for per-round prompt-read / generation budget.

Run locally:
    python3 app.py            (http://127.0.0.1:5000)
Or with Docker Compose:
    docker compose up --build
"""

from __future__ import annotations

import threading

from flask import Flask, jsonify, render_template, request

from model import MAX_CTX, MODEL, TOKEN_CHARS, VOCAB
from scheduler import (MAX_BUDGET, MAX_READ_CHUNK, MAX_SESSIONS, Engine,
                       SessionError)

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

    Reference = MODEL.generate_greedy(full prompt, n_new) with a fresh context
    and no scheduler involvement.  Partial sessions are compared prefix-wise.
    """
    for s in engine.sessions:
        if s.sid == sid:
            break
    else:
        raise SessionError(f"没有会话 {sid}")
    ref = MODEL.generate_greedy(list(s.prompt), s.n_new)
    got = s.generated
    n = min(len(got), len(ref))
    match = got[:n] == ref[:n]
    return {
        "sid": sid,
        "n_new": s.n_new,
        "generated": got,
        "reference": ref,
        "compared": n,
        "complete": s.done,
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
    """Verify every finished session against standalone greedy decoding."""
    with _lock:
        checks = [reference_check(s.sid) for s in engine.sessions]
        finished = [c for c in checks if c["complete"]]
        return jsonify({
            "checks": checks,
            "all_complete_match": all(c["match"] for c in finished)
            and len(finished) == len(checks),
            "all_prefix_match": all(c["match"] for c in checks),
        })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
