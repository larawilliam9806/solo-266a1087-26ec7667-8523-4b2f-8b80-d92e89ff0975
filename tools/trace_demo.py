"""Round-by-round trace dump, used for the README walkthrough.

Usage:  python3 tools/trace_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler import Engine  # noqa: E402


def trace(engine: Engine, limit: int = 100, final: bool = True) -> None:
    for _ in range(limit):
        if not engine.pending_sessions():
            break
        plan = engine.run_round()
        if not plan["ran"]:
            print(f"REJECTED at round {plan['round']}: needed "
                  f"{plan['needed']} / budget {plan['budget']} "
                  f"(shortfall {plan['shortfall']}) — nothing applied")
            return
        cells = []
        for s in engine.sessions:
            u = engine.token_usage[s.sid].get(engine.round, {"read": 0, "gen": 0})
            tag = " (done)" if s.done else ""
            cells.append(f"#{s.sid} r{u['read']}/g{u['gen']}{tag}")
        print(f"round {engine.round}: " + ", ".join(cells))
    if not final:
        return
    print(f"stopped at round {engine.round}")
    for s in engine.sessions:
        usage = engine.token_usage[s.sid]
        print(f"#{s.sid} prompt={s.prompt_len} out={s.generated} "
              f"first_round={s.first_output_round} "
              f"read_total={sum(u['read'] for u in usage.values())} "
              f"gen_total={sum(u['gen'] for u in usage.values())}")


if __name__ == "__main__":
    print("=== A. three sessions, mixed prompt lengths, budget 8 ===")
    a = Engine()
    a.set_budget(8)
    a.add_session([1, 2, 3, 4, 5, 6, 7, 8], 4, 2)   # long prompt
    a.add_session([9], 4, 1)                         # short prompt
    a.add_session([10, 11, 12], 4, 1)                # medium prompt
    trace(a)

    print("\n=== B. budget dropped mid-run, then raised ===")
    b = Engine()
    b.set_budget(8)
    b.add_session([1, 2, 3, 4], 5, 2)     # continuation of 5 tokens
    b.add_session([5, 6, 7], 5, 1)
    for _ in range(3):
        b.run_round()
    print(f"after round 3: #1 read {b.sessions[0].read_pos}/4 "
          f"out={b.sessions[0].generated}; "
          f"#2 read {b.sessions[1].read_pos}/3 out={b.sessions[1].generated}")
    print("budget lowered to 1 -> next round needs 1 generation per session "
          "(2 total):")
    b.set_budget(1)
    trace(b, limit=1, final=False)
    print("raising budget to 4 (still < 8, but enough for both generations):")
    b.set_budget(4)
    trace(b, limit=5, final=False)
    print("both original sessions are done; a new short session joins:")
    b.add_session([20], 2, 1)
    b.set_budget(3)
    trace(b)

    print("\n=== C. long + short prompts, budget too low, then raised ===")
    c = Engine()
    c.set_budget(2)                      # too small for the first round
    c.add_session(list(range(20, 60)), 5, 4)   # 40-token long prompt
    c.add_session([5, 12], 5, 2)               # 2-token short prompt
    c.add_session([33, 34, 35, 36, 37, 38], 5, 3)  # 6-token medium prompt
    print("budget 2: first round needs 4+2+3 = 9 ->")
    trace(c, limit=1)
    print("raise budget to 9, run until done:")
    c.set_budget(9)
    trace(c)
