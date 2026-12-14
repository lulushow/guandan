"""The worker, deadlines and tail-model switch belong to one HTTP instance."""
from contextlib import redirect_stderr
from io import StringIO
import json
from threading import Event, Lock, Thread, get_ident
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import server


REQ = dict(stage="DEBUG", round=0, game_no=10, seq=33, seat="S")
SAFE = dict(action="play", cards=["C3"])
PLAY = dict(action="play", cards=["SA"])


class ActWorkerTests(TestCase):
    def service(self, act):
        history = SimpleNamespace(key=(0,"DEBUG",10,"S"),last_seq=33)
        agent = SimpleNamespace(history=history,budget=.85,act=act,_save=Mock())
        host = SimpleNamespace(lock=Lock(),agent=agent)
        self.addCleanup(lambda: host.worker.close() if getattr(host,"worker",None) else None)
        return host

    def test_all_decisions_share_one_thread(self):
        seen = []
        def act(req,trace):
            seen.append(get_ident())
            return PLAY
        host = self.service(act)
        for seq in range(1,41):
            self.assertEqual(server.bounded_act(host,dict(REQ,seq=seq),SAFE,monotonic()),(PLAY,{},None))
        self.assertEqual(len(seen),40)
        self.assertEqual(len(set(seen)),1)
        self.assertNotEqual(seen[0],get_ident())
        self.assertIsInstance(host.worker,server.ActWorker)
        self.assertIs(server.worker_of(host),host.worker)

    def test_worker_survives_a_failed_decision(self):
        seen = []
        def act(req,trace):
            seen.append(get_ident())
            if req["seq"]==1:
                raise RuntimeError("boom")
            return PLAY
        host = self.service(act)
        with self.assertLogs(level="ERROR"):
            response = server.bounded_act(host,dict(REQ,seq=1),SAFE,monotonic())
        self.assertEqual(response,(SAFE,{},"server_error:RuntimeError"))
        self.assertEqual(server.bounded_act(host,dict(REQ,seq=5),SAFE,monotonic()),(PLAY,{},None))
        self.assertEqual(len(set(seen)),1)
        self.assertTrue(host.lock.acquire(timeout=1))
        host.lock.release()

    def test_worker_survives_unexpected_job_failure(self):
        worker = server.ActWorker()
        self.addCleanup(worker.close)
        done = Event()
        def bad():
            raise SystemExit(3)
        with self.assertLogs(level="ERROR"):
            worker.submit(bad)
            worker.submit(done.set)
            self.assertTrue(done.wait(2))

    def test_one_slow_instance_does_not_queue_or_block_the_other(self):
        started,release = Event(),Event()
        def slow(req,trace):
            trace["thread"] = get_ident()
            started.set()
            release.wait(3)
            return PLAY
        def fast(req,trace):
            trace["thread"] = get_ident()
            return PLAY
        first,second = self.service(slow),self.service(fast)
        result = []
        caller = Thread(target=lambda: result.append(server.bounded_act(first,REQ,SAFE,monotonic())))
        caller.start()
        try:
            self.assertTrue(started.wait(2))
            self.assertEqual(server.bounded_act(first,REQ,SAFE,monotonic()),(SAFE,{},"agent_busy"))
            other = server.bounded_act(second,REQ,SAFE,monotonic())
            self.assertEqual(other[0],PLAY)
            self.assertIsNot(first.worker,second.worker)
        finally:
            release.set()
            caller.join(2)
        self.assertEqual(len(result),1)
        self.assertNotEqual(result[0][1]["thread"],other[1]["thread"])
        first.agent._save.assert_not_called()
        second.agent._save.assert_not_called()

    def test_submission_error_releases_the_instance(self):
        host = self.service(Mock(return_value=PLAY))
        with patch.object(server.ActWorker,"submit",side_effect=RuntimeError("submit")):
            with self.assertRaises(RuntimeError):
                server.bounded_act(host,REQ,SAFE,monotonic())
        self.assertFalse(host.lock.locked())
        host.agent.act.assert_not_called()
        self.assertEqual(server.bounded_act(host,REQ,SAFE,monotonic()),(PLAY,{},None))

    def test_no_decision_starts_if_deadline_passed_acquiring_lock(self):
        host = self.service(Mock(return_value=PLAY))
        with patch("server.time.monotonic",side_effect=[0.,0.,0.,2.]):
            self.assertEqual(server.bounded_act(host,REQ,SAFE,0.),(SAFE,{},"decision_timeout"))
        self.assertFalse(host.lock.locked())
        self.assertFalse(hasattr(host,"worker"))
        host.agent.act.assert_not_called()

    def test_late_result_repairs_only_the_matching_duplicate_cache(self):
        for seq,stage,expected in [(33,"DEBUG",1),(34,"DEBUG",0),(33,"CHECK",0)]:
            with self.subTest(seq=seq, stage=stage):
                release = Event()
                def late(req,trace):
                    trace["model"] = True
                    release.wait(3)
                    return PLAY
                host = self.service(late)
                host.agent.history.last_seq = seq
                try:
                    with patch.object(server,"HTTP_DECISION_CAP",.08):
                        result = server.bounded_act(host,dict(REQ,stage=stage),SAFE,monotonic())
                    self.assertEqual(result,(SAFE,{},"decision_timeout"))
                finally:
                    release.set()
                self.assertTrue(host.lock.acquire(timeout=2))
                host.lock.release()
                self.assertEqual(host.agent._save.call_count,expected)
                if expected:
                    host.agent._save.assert_called_once_with(SAFE)
                self.assertEqual(result[1],{})


class TailBeliefSwitchTests(TestCase):
    def test_configuration_is_logged_without_changing_health(self):
        for profile,switch,expected in (("danlm",None,True),("danlm","on",True),
                                        ("danlm","off",False),("greedy","on",False),
                                        ("balanced",None,False)):
            with self.subTest(profile=profile,switch=switch):
                argv = ["server.py","--port","8001","--instance","A","--profile",profile]
                if switch:
                    argv.extend(["--tail-belief",switch])
                model = SimpleNamespace(opponents=SimpleNamespace()) if profile=="danlm" else None
                agent = SimpleNamespace(profile=profile,budget=.85,model=model)
                with patch("sys.argv",argv),patch.object(server,"Agent",return_value=agent), \
                        patch.object(server,"ThreadingHTTPServer") as factory, \
                        patch("server.logging.basicConfig"),self.assertLogs(level="INFO") as logs:
                    server.main()
                    service = factory.return_value
                    self.assertIs(service.tail_belief,expected)
                    if model:
                        self.assertIs(model.optimize_tail,expected)
                        self.assertTrue(model.opponents.carry_debug)
                    handler = server.Handler.__new__(server.Handler)
                    handler.server,handler.path,handler.headers = service,"/health",{}
                    handler.reply = Mock()
                    handler.do_GET()
                    handler.reply.assert_called_once_with(200,dict(status="ok",instance="A",profile=profile))
                    handler.trace_event("act",REQ)
                self.assertIn("tail_belief="+str(expected),logs.output[0])
                trace = next(r.getMessage() for r in logs.records if r.name=="guandan.trace")
                self.assertIs(json.loads(trace.removeprefix("GUANDAN_TRACE "))["tail_belief"],expected)

    def test_unknown_switch_fails_before_binding(self):
        argv = ["server.py","--port","8001","--tail-belief","maybe"]
        with patch("sys.argv",argv),patch.object(server,"Agent") as agent,redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                server.main()
        agent.assert_not_called()
