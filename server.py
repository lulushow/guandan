"""Run one independent HTTP process: python server.py --port 8001."""
import argparse, json, logging, os, queue, threading, time
from concurrent.futures import Future, InvalidStateError, TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from agent import Agent
from rules import CODESET, SEATS, validate, table_target, fallback, card_key
from collections import Counter


# The platform's 2 s includes transport. Leave room for both network legs
# even if a native inference call fails to observe the cooperative deadline.
HTTP_DECISION_CAP = 1.30


class ActWorker:
    """Reuse a single native inference thread per HTTP service."""

    def __init__(self):
        self.jobs = queue.SimpleQueue()
        threading.Thread(target=self._run, daemon=True, name="guandan-act").start()

    def _run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                job()
            except BaseException:
                logging.exception("decision worker job failed")
            finally:
                # Do not retain the previous request and trace while idle.
                del job

    def submit(self, job):
        self.jobs.put(job)

    def close(self):
        self.jobs.put(None)


def worker_of(service):
    """Called while holding the service lock, so only one worker can start."""
    worker = getattr(service, "worker", None)
    if worker is None:
        worker = service.worker = ActWorker()
    return worker


def bounded_act(service, req, safe, start):
    """Wait for one decision, never queue behind a late model call.

    The worker alone owns the agent until it finishes. On expiry the HTTP
    thread returns a legal response with a separate trace. A late result
    cannot be delivered to the next hand or mutate the returned trace.
    """
    stop = min(start + HTTP_DECISION_CAP, time.monotonic() + service.agent.budget + .10)
    if stop <= time.monotonic():
        return safe, {}, "decision_timeout"
    if not service.lock.acquire(timeout=min(.03, max(0., stop - time.monotonic()))):
        return safe, {}, "agent_busy"
    if time.monotonic() >= stop:
        service.lock.release()
        return safe, {}, "decision_timeout"
    pending = Future()

    def compute():
        try:
            trace = {}
            try:
                response = service.agent.act(req, trace=trace)
                reason = None
            except Exception as exc:
                logging.exception("act failed")
                response, reason = safe, "server_error:" + type(exc).__name__
            if time.monotonic() < stop:
                try:
                    pending.set_result((response, trace, reason))
                    return
                except InvalidStateError:
                    pass  # HTTP already sent the fallback.
            # Reconcile the duplicate-request cache with the action actually sent.
            if req["stage"] != "CHECK":
                key = (req["round"], req["stage"], req["game_no"], req["seat"])
                history = service.agent.history
                if history.key == key and history.last_seq == req["seq"]:
                    service.agent._save(safe)
            if not pending.cancelled():
                try:
                    pending.set_result((safe, {}, "decision_timeout"))
                except InvalidStateError:
                    pass
        finally:
            service.lock.release()

    try:
        worker_of(service).submit(compute)
    except BaseException:
        service.lock.release()
        raise
    try:
        return pending.result(timeout=max(0., stop-time.monotonic()))
    except FutureTimeout:
        if not pending.cancel():  # It completed concurrently with the timeout.
            return pending.result()
        return safe, {}, "decision_timeout"


def check_request(req):
    if not isinstance(req,dict):raise ValueError('object required')
    for k in ('round','game_no','seq'):
        if type(req.get(k)) is not int:raise ValueError(k)
    if not isinstance(req.get('stage'),str) or req.get('seat') not in SEATS:raise ValueError('stage/seat')
    hand=req.get('hand'); trick=req.get('current_trick')
    if not isinstance(hand,list) or not 1<=len(hand)<=27 or any(not isinstance(c,str) or c not in CODESET for c in hand) or max(Counter(hand).values())>2:raise ValueError('hand')
    if not isinstance(trick,list) or len(trick)!=3 or any(not isinstance(x,dict) for x in trick):raise ValueError('current_trick')

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,fmt,*args):logging.debug(fmt,*args)
    def reply(self,status,data):
        payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).encode('utf-8')
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(payload)));self.send_header('Connection','close');self.end_headers();self.wfile.write(payload);self.close_connection=True
    def do_GET(self):
        if self.path=='/health':self.reply(200,{'status':'ok','instance':self.server.instance,'profile':self.server.agent.profile})
        else:self.reply(404,{'error':'not found'})
    def trace_event(self, event, req, **details):
        record = {key: req.get(key) for key in ('round', 'stage', 'game_no', 'seq', 'seat')}
        record.update(event=event, instance=self.server.instance, profile=self.server.agent.profile,
                      budget_s=self.server.agent.budget, tail_belief=self.server.tail_belief,
                      phase2=getattr(self.server, "phase2", False),
                      reserve_plan=getattr(self.server, "reserve_plan", False), **details)
        for header, field in (('X-Game-Id', 'game_id'), ('X-Trace-Id', 'trace_id')):
            if self.headers.get(header):
                record[field] = self.headers[header]
        logging.getLogger('guandan.trace').info('GUANDAN_TRACE %s', json.dumps(
            record, ensure_ascii=True, separators=(',', ':')))
    def do_POST(self):
        start=time.monotonic()
        if self.path not in ('/act','/callback'):self.reply(404,{'error':'not found'});return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=65536:raise ValueError('content length')
            self.connection.settimeout(.4)
            req=json.loads(self.rfile.read(size))
            if self.path=='/callback':
                if not isinstance(req,dict):raise ValueError('callback')
                try:
                    self.reply(200,{'ok':True})
                finally:
                    self.trace_event('callback', req, success=req.get('success'), reason=req.get('reason'))
                    if not req.get('success',False):
                        logging.warning('callback failure game=%s seq=%s reason=%s stage=%s seat=%s',req.get('game_no'),req.get('seq'),req.get('reason'),req.get('stage'),req.get('seat'))
                return
            check_request(req)
        except (ValueError,TypeError,KeyError,OSError) as e:
            logging.warning('bad request: %s',e);self.reply(400,{'error':'invalid request'});return
        hand=req['hand']; trick=req['current_trick']; has_play=any(x.get('action')=='play' for x in trick)
        safe={'action':'pass'} if has_play else {'action':'play','cards':[min(hand,key=card_key)]}
        decision = {}
        fallback_reason = None
        try:
            target,_=table_target(trick)
            response, decision, fallback_reason = bounded_act(self.server, req, safe, start)
            reason=validate(hand,response,target)
            if reason:
                logging.error('validator rejected %s; fallback',reason)
                if decision is not None:
                    decision['rejected_response'] = response
                fallback_reason, response = reason, safe
        except Exception as exc:
            fallback_reason = 'server_error:' + type(exc).__name__
            logging.exception('act failed; fallback');response=safe
        elapsed=(time.monotonic()-start)*1000
        logging.info('game=%s stage=%s seq=%s seat=%s hand=%s action=%s ms=%.1f',req['game_no'],req['stage'],req['seq'],req['seat'],len(hand),response['action'],elapsed)
        try:
            self.reply(200,response)
        finally:
            # Keep an auditable record even without full per-seat observation
            # tracing. Do not write our hand or hypothetical deals by default.
            extra = {}
            if self.server.trace_decisions:
                extra["request"] = {key: req[key] for key in ('hand','current_trick','finished','level') if key in req}
            else:
                decision.pop("top_candidates", None)
            self.trace_event('act', req, response=response, decision=decision, **extra,
                             elapsed_ms=round(elapsed, 2), fallback_reason=fallback_reason or decision.get('fallback_reason'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='0.0.0.0');p.add_argument('--port',type=int,required=True);p.add_argument('--instance',default='agent');p.add_argument('--budget',type=float,default=.85);p.add_argument('--profile',choices=['danlm','balanced','greedy'],default='danlm');p.add_argument('--log-level',default='INFO')
    p.add_argument('--trace-decisions', action='store_true', default=os.getenv('GUANDAN_TRACE') == '1',
                   help='log per-seat observations, candidate scores and referee callbacks')
    p.add_argument('--tail-belief', choices=('on','off'), default='on',
                   help='enable the DanLM opponent tail model where applicable (default: on)')
    p.add_argument('--phase2', choices=('on','off'), default='on',
                   help='enable exact endings, reserve protection and adaptive paired search (default: on)')
    p.add_argument('--reserve-plan', choices=('on','off'), default='on',
                   help='check high cards and follow-up plays before saving a bomb (requires phase2)')
    a=p.parse_args()
    if not .05<=a.budget<=1.15:p.error('budget must be .05..1.15 seconds')
    logging.basicConfig(level=getattr(logging,a.log_level.upper()),format='%(asctime)s %(levelname)s %(message)s')
    if a.trace_decisions:
        logging.getLogger('guandan.trace').setLevel(logging.INFO)
    agent=Agent(a.budget,a.profile)
    tail_belief = a.profile == 'danlm' and agent.model is not None and a.tail_belief == 'on'
    phase2 = a.profile == 'danlm' and agent.model is not None and a.phase2 == 'on'
    reserve_plan = phase2 and a.reserve_plan == 'on'
    if agent.model is not None:
        agent.model.opponents.carry_debug = True
        if a.profile == 'danlm':
            agent.model.optimize_tail = tail_belief
            agent.model.optimize_phase2 = phase2
            agent.model.optimize_reserve_plan = reserve_plan
    server=ThreadingHTTPServer((a.host,a.port),Handler);server.daemon_threads=True;server.agent=agent;server.lock=threading.Lock();server.instance=a.instance
    server.worker = ActWorker()
    server.trace_decisions = a.trace_decisions
    server.tail_belief = tail_belief
    server.phase2 = phase2
    server.reserve_plan = reserve_plan
    logging.info('instance=%s profile=%s trace=%s tail_belief=%s phase2=%s reserve_plan=%s listening on %s:%d',
                 a.instance,a.profile,a.trace_decisions,tail_belief,phase2,reserve_plan,a.host,a.port)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        server.server_close()
        server.worker.close()
        server.worker = None
if __name__=='__main__':main()
