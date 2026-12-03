"""Tests for the toy LM, scheduler semantics, and HTTP API.

Run:  python3 -m unittest discover -v
"""

from __future__ import annotations

import unittest

import numpy as np

import app as web
from model import (BACKUP_MODEL, BACKUP_NAME, BACKUP_SEED, MAX_CTX, MODEL,
                   PRIMARY_NAME, SPECIAL_TOKENS, ModelError, ToyLM)
from scheduler import MAX_READ_CHUNK, MAX_SESSIONS, Engine, SessionError


class TestToyLM(unittest.TestCase):
    def test_deterministic_weights(self):
        a, b = ToyLM(), ToyLM()
        for key in a.params:
            np.testing.assert_array_equal(a.params[key], b.params[key])
        self.assertEqual(MODEL.next_token_logits([3, 7]).tolist(),
                         a.next_token_logits([3, 7]).tolist())

    def test_greedy_is_argmax_with_specials_banned(self):
        ids = [5, 12, 33]
        logits = MODEL.next_token_logits(ids).copy()
        logits[list(SPECIAL_TOKENS)] = -np.inf
        self.assertEqual(MODEL.greedy_next(ids), int(np.argmax(logits)))
        self.assertNotIn(MODEL.greedy_next(ids), SPECIAL_TOKENS)

    def test_generate_greedy_is_stepwise_consistent(self):
        prompt = [5, 12, 33]
        full = MODEL.generate_greedy(prompt, 6)
        # Every step must equal greedy decoding from the prefix seen so far.
        for i in range(len(full)):
            self.assertEqual(full[i], MODEL.greedy_next(prompt + full[:i]))

    def test_context_limit_enforced(self):
        with self.assertRaises(ValueError):
            MODEL.forward_logits([0] * (MAX_CTX + 1))

    def test_backup_uses_same_arch_but_different_fixed_weights(self):
        # Same architecture/seed determinism, but a distinct fixed weight set.
        self.assertEqual(BACKUP_MODEL.seed, BACKUP_SEED)
        self.assertNotEqual(BACKUP_MODEL.seed, MODEL.seed)
        b1, b2 = ToyLM(BACKUP_SEED), ToyLM(BACKUP_SEED)
        for key in b1.params:
            np.testing.assert_array_equal(b1.params[key], b2.params[key])
        # The two weight sets genuinely decode differently for some prompt.
        prompt = [5, 12, 33]
        self.assertNotEqual(MODEL.generate_greedy(prompt, 6),
                            BACKUP_MODEL.generate_greedy(prompt, 6))
        # Both obey the same canonical greedy rule (specials banned).
        logits = BACKUP_MODEL.next_token_logits(prompt).copy()
        logits[list(SPECIAL_TOKENS)] = -np.inf
        self.assertEqual(BACKUP_MODEL.greedy_next(prompt), int(np.argmax(logits)))


class TestScheduler(unittest.TestCase):
    def make_engine(self, budget=8):
        e = Engine()
        e.set_budget(budget)
        return e

    def test_prompt_read_in_rounds_then_generate_next_round(self):
        e = self.make_engine(budget=4)
        s = e.add_session(prompt=[5, 12, 33, 1, 40], n_new=4, read_chunk=2)
        e.run_round()
        self.assertEqual(s.read_pos, 2)
        self.assertEqual(s.generated, [])
        self.assertEqual(e.round, 1)

        e.run_round()  # finishes reading (tokens 3 and 4), no generation
        self.assertEqual(s.read_pos, 4)
        self.assertEqual(s.generated, [])

        e.run_round()  # last prompt token; finishing read must not generate
        self.assertEqual(s.read_pos, 5)
        self.assertEqual(s.generated, [], "finishing read must not generate")

        e.run_round()  # first generation
        self.assertEqual(s.read_pos, 5)
        self.assertEqual(len(s.generated), 1)
        self.assertEqual(s.first_output_round, 4)

    def test_every_pending_session_advances_each_round(self):
        e = self.make_engine(budget=20)
        e.add_session([5, 12, 33], 3, 2)
        e.add_session([7, 8], 2, 1)
        e.add_session([9, 9, 9, 9], 2, 2)
        for _ in range(8):
            plan = e.run_round()
            if not plan["ran"]:
                break
            for s in e.sessions:
                if s.done:
                    continue
                u = e.token_usage[s.sid][e.round]
                self.assertGreaterEqual(u["read"] + u["gen"], 1,
                                        f"session {s.sid} did not advance")

    def test_budget_is_shared_between_read_and_generation(self):
        e = self.make_engine(budget=5)
        e.add_session([5, 12, 33, 1, 40, 41], 2, 3)   # 3 prompt tokens left
        e.add_session([7], 2, 1)                       # 1 prompt token left
        plan = e.run_round()
        self.assertTrue(plan["ran"])
        self.assertEqual(plan["needed"], 4)
        used = sum(e.token_usage[s.sid][1]["read"] + e.token_usage[s.sid][1]["gen"]
                   for s in e.sessions)
        self.assertEqual(used, 4)

    def test_rejection_is_atomic_and_state_preserved(self):
        e = self.make_engine(budget=3)
        s1 = e.add_session([5, 12, 33, 1, 2], 4, 3)    # read 3
        s2 = e.add_session([7, 8, 9, 10], 3, 2)        # read 2 -> total 5
        state_before = e.state()

        plan = e.run_round()
        self.assertTrue(plan["rejected"])
        self.assertFalse(plan["ran"])
        self.assertEqual(plan["needed"], 5)
        self.assertEqual(plan["shortfall"], 2)
        self.assertEqual(e.round, 0)
        self.assertEqual(e.token_usage, {})
        self.assertEqual(s1.read_pos, 0)
        self.assertEqual(s2.read_pos, 0)
        self.assertEqual(s1.generated, [])
        self.assertEqual(e.state()["sessions"], state_before["sessions"])

        # Raise the budget and run again: now the same round is accepted.
        e.set_budget(5)
        plan2 = e.run_round()
        self.assertTrue(plan2["ran"])
        self.assertEqual(e.round, 1)
        self.assertEqual(s1.read_pos, 3)
        self.assertEqual(s2.read_pos, 2)

    def test_rejection_after_partial_progress_keeps_output(self):
        e = self.make_engine(budget=10)
        s1 = e.add_session([5, 12, 33], 3, 3)
        s2 = e.add_session([7, 8], 3, 2)
        e.run_round()          # both finish reading
        e.run_round()          # both generate 1
        e.set_budget(1)        # now 2 sessions need 1 gen each -> insufficient
        plan = e.run_round()
        self.assertTrue(plan["rejected"])
        self.assertEqual(e.round, 2)
        self.assertEqual(s1.generated, [s1.generated[0]])
        self.assertEqual(s2.generated, [s2.generated[0]])
        e.set_budget(2)
        e.run_round()
        self.assertEqual(e.round, 3)
        self.assertEqual(len(s1.generated), 2)
        self.assertEqual(len(s2.generated), 2)

    def test_continuation_matches_independent_greedy_decoding(self):
        e = self.make_engine(budget=30)
        prompts = [[5], [5, 12, 33, 1, 40, 41, 42, 43], [7, 8]]
        lengths = [4, 3, 5]
        chunks = [1, 4, 2]
        for p, n, c in zip(prompts, lengths, chunks):
            e.add_session(p, n, c)
        for _ in range(40):
            if not e.pending_sessions():
                break
            self.assertTrue(e.run_round()["ran"])
        for s in e.sessions:
            self.assertTrue(s.done)
            self.assertEqual(s.generated, MODEL.generate_greedy(s.prompt, s.n_new),
                             f"session {s.sid} diverged from reference greedy")
            self.assertEqual(s.first_output_round,
                             self._first_gen_round(e, s))

    @staticmethod
    def _first_gen_round(e, s) -> int:
        for r, u in e.token_usage[s.sid].items():
            if u["gen"]:
                return r
        raise AssertionError("no generation round recorded")

    def test_one_token_per_round_after_read(self):
        e = self.make_engine(budget=3)
        s = e.add_session([5, 12], 4, 2)
        rounds = []
        for _ in range(8):
            if s.done:
                break
            e.run_round()
            rounds.append(e.token_usage[s.sid][e.round])
        gen_rounds = [r for r in rounds if r["gen"]]
        self.assertTrue(all(r["gen"] == 1 for r in gen_rounds))
        self.assertTrue(all(r["read"] == 0 for r in gen_rounds))
        self.assertEqual(len(s.generated), 4)

    def test_session_cap_and_validation(self):
        e = Engine()
        for i in range(MAX_SESSIONS):
            e.add_session([i], 2, 1)
        with self.assertRaises(SessionError):
            e.add_session([1], 2, 1)
        with self.assertRaises(SessionError):
            e.add_session([62], 2, 1)
        with self.assertRaises(SessionError):
            e.add_session([], 2, 1)
        with self.assertRaises(SessionError):
            e.add_session([1], 0, 1)
        with self.assertRaises(SessionError):
            e.add_session([1], 2, MAX_READ_CHUNK + 1)
        with self.assertRaises(SessionError):
            e.set_budget(0)
        with self.assertRaises(SessionError):
            Engine().add_session([2] * 95, 5, 1)

    def test_remove_and_reset(self):
        e = Engine()
        s = e.add_session([1, 2], 3, 1)
        e.remove_session(s.sid)
        self.assertEqual(e.sessions, [])
        e.add_session([3], 2, 1)
        e.reset()
        self.assertEqual(e.state()["sessions"], [])
        self.assertEqual(e.state()["round"], 0)


class TestFailover(unittest.TestCase):
    def make_engine(self, budget=10):
        e = Engine()
        e.set_budget(budget)
        return e

    def _run_until_done(self, e, limit=60):
        for _ in range(limit):
            if not e.pending_sessions():
                return
            plan = e.run_round()
            self.assertTrue(plan["ran"], plan.get("reason"))

    def test_armed_fault_fires_on_next_primary_generation_and_offlines_it(self):
        e = self.make_engine()
        s = e.add_session([5, 12], 3, 2)
        e.run_round()                 # read prompt
        e.arm_primary_fault()
        self.assertTrue(e.models.armed)
        plan = e.run_round()          # first generation -> primary errors
        self.assertTrue(plan["failover"])
        self.assertFalse(e.models.online[PRIMARY_NAME])
        self.assertFalse(e.models.armed)
        self.assertEqual(e.models.failed_round, 2)
        # zero-output session is reassigned to the standby, not interrupted
        self.assertEqual(s.model_name, BACKUP_NAME)
        self.assertNotEqual(s.status, "interrupted")

    def test_armed_fault_persists_through_read_only_and_rejected_rounds(self):
        e = self.make_engine()
        e.add_session([1, 2, 3, 4], 2, 2)
        e.arm_primary_fault()
        e.run_round()                 # only reading: no model call
        self.assertTrue(e.models.armed)
        self.assertTrue(e.models.online[PRIMARY_NAME])
        e.set_budget(1)               # mandatory read 2 > budget 1 -> rejected
        plan = e.run_round()
        self.assertTrue(plan["rejected"])
        self.assertTrue(e.models.armed)   # rejection must not consume the fault
        e.set_budget(10)
        e.run_round()                 # still reading (finishes prompt)
        self.assertTrue(e.models.armed)
        plan = e.run_round()          # generation now -> fault fires
        self.assertTrue(plan["failover"])
        self.assertFalse(e.models.online[PRIMARY_NAME])

    def test_disarm_cancels_armed_fault(self):
        e = self.make_engine()
        s = e.add_session([1, 2], 2, 2)
        e.arm_primary_fault()
        e.disarm_primary_fault()
        self.assertFalse(e.models.armed)
        e.run_round()                 # read
        plan = e.run_round()          # primary generation works normally
        self.assertIsNone(plan["failover"])
        self.assertTrue(e.models.online[PRIMARY_NAME])
        self.assertEqual(s.generated[0], MODEL.greedy_next([1, 2]))

    def test_arm_after_offline_is_rejected(self):
        e = self.make_engine()
        e.add_session([1], 1, 1)
        e.run_round()
        e.arm_primary_fault()
        e.run_round()                 # primary now offline
        with self.assertRaises(SessionError):
            e.arm_primary_fault()
        with self.assertRaises(SessionError):
            e.disarm_primary_fault()

    def test_emitting_session_is_interrupted_and_keeps_primary_output(self):
        e = self.make_engine()
        emitting = e.add_session([7], 5, 1)      # will have output before fault
        waiting = e.add_session([8, 9], 4, 2)    # zero output at fault round
        reading = e.add_session([1, 2, 3, 4, 5, 6], 4, 2)  # still reading
        e.run_round()                  # r1: reads (short sessions finish)
        e.run_round()                  # r2: emitting & waiting produce tokens
        self.assertEqual(emitting.generated, [MODEL.greedy_next([7])])
        self.assertEqual(waiting.generated, [MODEL.greedy_next([8, 9])])
        e.arm_primary_fault()
        plan = e.run_round()           # r3: primary fails
        f = plan["failover"]
        self.assertEqual(f["interrupted"], [emitting.sid, waiting.sid])
        self.assertEqual(f["reassigned_to_backup"], [reading.sid])
        self.assertEqual(emitting.status, "interrupted")
        self.assertEqual(waiting.status, "interrupted")
        # Preserved primary output is untouched; no standby continuation.
        self.assertEqual(emitting.generated, [MODEL.greedy_next([7])])
        self.assertEqual(emitting.model_name, PRIMARY_NAME)
        self.assertEqual(reading.model_name, BACKUP_NAME)
        # The plan snapshot is taken at round start; after routing, the next
        # round's plan and pending_sessions exclude the interrupted sessions.
        self.assertNotIn(emitting.sid, e.plan_round()["pending"])
        # interrupted sessions leave the schedule and free concurrency slots
        self.assertEqual(e.pending_sessions(), [reading])
        self.assertEqual(len([s for s in e.sessions
                              if not s.done and not s.interrupted]), 1)

    def test_failed_attempt_costs_quota_but_appends_no_token(self):
        e = self.make_engine()
        s = e.add_session([7], 5, 1)
        e.run_round()                  # r1 read
        e.run_round()                  # r2 primary first token
        e.arm_primary_fault()
        plan = e.run_round()           # r3 primary fails (session had output)
        self.assertEqual(plan["needed"], 1)   # the gen slot was still planned
        u = e.token_usage[s.sid][3]
        self.assertEqual(u["gen"], 0)         # no token appended
        self.assertEqual(len(u["attempts"]), 1)
        self.assertFalse(u["attempts"][0]["ok"])
        self.assertEqual(u["attempts"][0]["model"], PRIMARY_NAME)
        self.assertEqual(s.failed_rounds, [3])
        self.assertEqual(len(s.generated), 1)  # prior output preserved

    def test_first_token_guarantee_after_failover(self):
        # Sessions already waiting for their first token when the fault round
        # starts must emit on the standby no later than the next *accepted*
        # round, even if intervening rounds are rejected by the budget.
        e = self.make_engine()
        a = e.add_session([5, 12, 33], 3, 3)
        b = e.add_session([7, 8], 3, 2)
        e.run_round()                  # r1: both finish reading, zero output
        e.arm_primary_fault()
        e.set_budget(1)
        rej = e.run_round()            # r2 rejected: fault stays armed
        self.assertTrue(rej["rejected"])
        e.set_budget(10)
        e.run_round()                  # r2 (accepted): primary fails -> backup
        self.assertEqual(e.round, 2)
        e.run_round()                  # r3: next accepted round -> first tokens
        for s in (a, b):
            self.assertEqual(s.first_output_round, 3)
            self.assertEqual(e.token_usage[s.sid][3]["model"], BACKUP_NAME)
            self.assertTrue(e.token_usage[s.sid][3]["attempts"][0]["ok"])

    def test_retry_on_backup_matches_standalone_standby_greedy(self):
        e = self.make_engine()
        s = e.add_session([5, 12, 33], 4, 3)   # zero output at fault -> backup
        e.run_round()                  # read
        e.arm_primary_fault()
        e.run_round()                  # fault: reassigned to standby
        self._run_until_done(e)
        self.assertEqual(s.status, "done")
        self.assertEqual(s.model_name, BACKUP_NAME)
        # Independent check recomputed with the model that actually emitted.
        self.assertEqual(s.generated,
                         BACKUP_MODEL.generate_greedy([5, 12, 33], 4))

    def test_new_sessions_after_failover_go_directly_to_backup(self):
        e = self.make_engine()
        e.add_session([1], 1, 1)
        e.run_round()
        e.arm_primary_fault()
        e.run_round()                  # primary offline
        self.assertFalse(e.models.online[PRIMARY_NAME])
        new = e.add_session([2, 3], 2, 2)
        self.assertEqual(new.model_name, BACKUP_NAME)
        self._run_until_done(e)
        self.assertEqual(new.generated,
                         BACKUP_MODEL.generate_greedy([2, 3], 2))

    def test_reset_restores_both_models_online(self):
        e = self.make_engine()
        e.add_session([1], 1, 1)
        e.run_round()
        e.arm_primary_fault()
        e.run_round()
        self.assertFalse(e.models.online[PRIMARY_NAME])
        e.reset()
        self.assertTrue(e.models.online[PRIMARY_NAME])
        self.assertTrue(e.models.online[BACKUP_NAME])
        self.assertFalse(e.models.armed)
        self.assertIsNone(e.models.failed_round)

    def test_budget_rejection_still_atomic_after_failover(self):
        e = self.make_engine()
        e.add_session([1], 2, 1)
        e.run_round()
        e.arm_primary_fault()
        e.run_round()                  # primary offline, session on backup
        e.set_budget(1)
        # two pending sessions would each need 1 gen -> budget 1 rejects
        e.add_session([2], 2, 1)
        before = e.state()["sessions"]
        plan = e.run_round()
        self.assertTrue(plan["rejected"])
        self.assertEqual(e.state()["sessions"], before)

    def test_plan_annotates_model_per_session(self):
        e = self.make_engine()
        e.add_session([1], 2, 1)
        plan = e.plan_round()
        self.assertEqual(plan["per_session_model"], {1: PRIMARY_NAME})
        self.assertFalse(plan["primary_armed"])
        e.arm_primary_fault()
        self.assertTrue(e.plan_round()["primary_armed"])


class TestHttpApi(unittest.TestCase):
    def setUp(self):
        web.app.config.update(TESTING=True)
        web.engine.reset()
        self.client = web.app.test_client()

    def post(self, path, body=None):
        return self.client.post(path, json=body or {})

    def test_full_flow_via_api(self):
        self.post("/api/budget", {"budget": 6})
        sessions = [
            ("5, 12, 33, 40, 1", 2),   # reads in 3 rounds
            ("9 9", 2),                # reads in 1 round
            ("7 8 9 10 11", 2),        # reads in 3 rounds
        ]
        for prompt, chunk in sessions:
            r = self.post("/api/session",
                          {"prompt": prompt, "n_new": 4, "read_chunk": chunk})
            self.assertEqual(r.status_code, 200, r.get_json())
        r = self.post("/api/session",
                      {"prompt": "3", "n_new": 1, "read_chunk": 1})
        self.assertEqual(r.status_code, 400)   # fourth unfinished session
        self.assertIn("最多同时 3 条未完成会话", r.get_json()["error"])

        # Rounds 1-3 read; long prompts finish reading in round 3, and the
        # short session already started generating after its round-1 read.
        for _ in range(3):
            out = self.post("/api/round").get_json()
            self.assertTrue(out["plan"]["ran"], out["plan"]["reason"])
        state = out["state"]
        self.assertTrue(all(s["prompt_done"] for s in state["sessions"]))
        self.assertEqual([s["first_output_round"] for s in state["sessions"]],
                         [None, 2, None])
        self.assertEqual(out["plan"]["next_round"], 3)

        out = self.post("/api/run-until-blocked").get_json()
        self.assertEqual(out["reason"], "all done")
        state = out["state"]
        self.assertEqual([s["first_output_round"] for s in state["sessions"]],
                         [4, 2, 4])
        for s in state["sessions"]:
            self.assertEqual(len(s["generated"]), s["n_new"])
        check = self.client.get("/api/verify").get_json()
        self.assertTrue(check["all_complete_match"])

    def test_rejection_then_raise_via_api(self):
        self.post("/api/budget", {"budget": 4})
        self.post("/api/session",
                  {"prompt": "5 12 33 40", "n_new": 3, "read_chunk": 3})
        self.post("/api/session",
                  {"prompt": "8 9 10", "n_new": 2, "read_chunk": 2})
        out = self.post("/api/round").get_json()
        self.assertTrue(out["plan"]["rejected"])
        self.assertIn("预算不足", out["plan"]["reason"])
        self.assertEqual(out["state"]["round"], 0)
        self.assertEqual([s["read_pos"] for s in out["state"]["sessions"]],
                          [0, 0])
        self.post("/api/budget", {"budget": 5})
        out = self.post("/api/round").get_json()
        self.assertTrue(out["plan"]["ran"])
        self.assertEqual(out["state"]["round"], 1)
        self.assertEqual([s["read_pos"] for s in out["state"]["sessions"]],
                          [3, 2])

    def test_verify_endpoint_matches_reference(self):
        self.post("/api/budget", {"budget": 50})
        self.post("/api/session",
                  {"prompt": "5 12 33 1 40", "n_new": 4, "read_chunk": 2})
        out = self.post("/api/run-until-blocked").get_json()
        self.assertEqual(out["reason"], "all done")
        check = self.client.get("/api/verify").get_json()
        self.assertTrue(check["all_complete_match"])
        c = check["checks"][0]
        self.assertEqual(c["generated"], c["reference"])
        self.assertEqual(c["compared"], 4)

    def test_validation_errors_are_json(self):
        r = self.post("/api/session",
                      {"prompt": "1,2,64", "n_new": 2, "read_chunk": 1})
        self.assertEqual(r.status_code, 400)
        self.assertIn("token ID", r.get_json()["error"])
        r = self.post("/api/session",
                      {"prompt": "1", "n_new": 200, "read_chunk": 1})
        self.assertEqual(r.status_code, 400)
        r = self.post("/api/round")
        self.assertEqual(r.status_code, 400)

    def test_session_cap_via_api(self):
        for i in range(MAX_SESSIONS):
            r = self.post("/api/session",
                          {"prompt": str(i), "n_new": 2, "read_chunk": 1})
            self.assertEqual(r.status_code, 200, r.get_json())
        r = self.post("/api/session",
                      {"prompt": "1", "n_new": 2, "read_chunk": 1})
        self.assertEqual(r.status_code, 400)

    def test_fault_failover_flow_via_api(self):
        self.post("/api/budget", {"budget": 10})
        # emitting session: short prompt, produces before the fault
        self.post("/api/session",
                  {"prompt": "7", "n_new": 5, "read_chunk": 1})
        # zero-output-at-fault session: longer prompt, still reading
        self.post("/api/session",
                  {"prompt": "1 2 3 4 5 6", "n_new": 4, "read_chunk": 2})
        self.post("/api/round")          # r1 read
        self.post("/api/round")          # r2 session 1 emits, session 2 reads

        r = self.post("/api/fault/arm")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["state"]["models"]["armed"])

        out = self.post("/api/round").get_json()   # r3 failover
        plan = out["plan"]
        self.assertTrue(plan["failover"])
        self.assertEqual(plan["failover"]["interrupted"], [1])
        self.assertEqual(plan["failover"]["reassigned_to_backup"], [2])
        models = out["state"]["models"]
        self.assertFalse(models["models"]["primary"]["online"])
        self.assertEqual(models["active"], "backup")
        s1, s2 = out["state"]["sessions"]
        self.assertEqual(s1["status"], "interrupted")
        self.assertEqual(s1["model"], "primary")
        self.assertEqual(s2["model"], "backup")
        # per-round attempts are exposed for the UI
        self.assertFalse(
            out["state"]["token_usage"]["1"]["3"]["attempts"][0]["ok"])

        # arming again while offline is a JSON 400
        r = self.post("/api/fault/arm")
        self.assertEqual(r.status_code, 400)
        self.assertIn("主模型", r.get_json()["error"])

        # continue on the standby; verification uses the emitting model
        out = self.post("/api/run-until-blocked").get_json()
        self.assertEqual(out["reason"], "all done")
        check = self.client.get("/api/verify").get_json()
        self.assertTrue(check["all_prefix_match"])
        self.assertEqual(check["interrupted_sids"], [1])
        by_sid = {c["sid"]: c for c in check["checks"]}
        self.assertEqual(by_sid[2]["model"], "backup")
        self.assertTrue(by_sid[2]["complete"] and by_sid[2]["match"])
        self.assertEqual(by_sid[1]["model"], "primary")
        self.assertTrue(by_sid[1]["interrupted"] and by_sid[1]["match"])

        # reset brings both models back online
        out = self.post("/api/reset").get_json()
        self.assertTrue(out["state"]["models"]["models"]["primary"]["online"])
        self.assertFalse(out["state"]["models"]["armed"])

    def test_disarm_via_api(self):
        r = self.post("/api/fault/arm")
        self.assertEqual(r.status_code, 200)
        r = self.post("/api/fault/disarm")
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.get_json()["state"]["models"]["armed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
