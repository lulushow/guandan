"""Exercise the independent service cutoff even if inference ignores its budget."""
from threading import Event, Lock
from time import monotonic, perf_counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from server import bounded_act


REQ = dict(stage="DEBUG",round=0,game_no=10,seq=33,seat="S")
SAFE = dict(action="play",cards=["C3"])
LATE = dict(action="play",cards=["SA"])


def service(act):
    history = SimpleNamespace(key=(0,"DEBUG",10,"S"),last_seq=33)
    agent = SimpleNamespace(history=history, budget=.85, act=act, _save=Mock())
    return SimpleNamespace(lock=Lock(),agent=agent)


class ServiceDeadlineTests(TestCase):
    def test_fast_path_keeps_trace_and_legal_choice(self):
        def act(req,trace):
            trace["reason"] = "model"
            return LATE
        host = service(act)
        self.assertEqual(bounded_act(host,REQ,SAFE,monotonic()), (LATE,{"reason":"model"},None))
        self.assertTrue(host.lock.acquire(timeout=1))
        host.lock.release()
        host.agent._save.assert_not_called()

    def test_expired_request_never_starts_a_worker(self):
        host = service(Mock())
        result = bounded_act(host,REQ,SAFE,monotonic()-2.)
        self.assertEqual(result,(SAFE,{},"decision_timeout"))
        host.agent.act.assert_not_called()
        self.assertFalse(host.lock.locked())

    def test_late_decision_is_isolated_and_cannot_overwrite_next_turn(self):
        release = Event()
        def act(req,trace):
            trace["pending"] = True
            release.wait(2.)
            trace["completed"] = True
            return LATE
        host = service(act)
        try:
            with patch("server.HTTP_DECISION_CAP",.08):
                start = perf_counter()
                result = bounded_act(host,REQ,SAFE,monotonic())
                self.assertLess(perf_counter()-start,.6)
            self.assertEqual(result,(SAFE,{},"decision_timeout"))
            self.assertEqual(bounded_act(host,REQ,SAFE,monotonic()),(SAFE,{},"agent_busy"))
        finally:
            release.set()
        self.assertTrue(host.lock.acquire(timeout=1))
        host.lock.release()
        host.agent._save.assert_called_once_with(SAFE)
        self.assertFalse(result[1])
        host.agent.act = Mock(return_value=LATE)
        self.assertEqual(bounded_act(host,dict(REQ,seq=37),SAFE,monotonic()),(LATE,{},None))

    def test_late_check_does_not_write_live_history(self):
        release = Event()
        host = service(lambda req,trace: release.wait(2.))
        try:
            with patch("server.HTTP_DECISION_CAP",.065):
                result = bounded_act(host,dict(REQ,stage="CHECK"),SAFE,monotonic())
                self.assertEqual(result,(SAFE,{},"decision_timeout"))
        finally:
            release.set()
        self.assertTrue(host.lock.acquire(timeout=1))
        host.lock.release()
        host.agent._save.assert_not_called()
