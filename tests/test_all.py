"""Tests for the toy LM, scheduler semantics, and HTTP API.

Run:  python3 -m unittest discover -v
"""

from __future__ import annotations

import unittest

import numpy as np

import app as web
from model import MAX_CTX, MODEL, SPECIAL_TOKENS, ToyLM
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
