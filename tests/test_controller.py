"""Decision-relevant causal tests for consensus counting and restart control."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from dualclock.controller import consensus_state,controller
from dualclock import claim_executor as ex

def test_only_real_arrivals_count_and_future_arrivals_cannot_change_prefix():
    tr=SimpleNamespace(observations=[SimpleNamespace(time_s=t,current_value='v') for t in [0.,.32,.64,.96,1.28]])
    arrivals=[(.1,'v'),(1.,'v')]
    gates,counts=consensus_state(tr,arrivals,2)
    assert gates==[False,False,False,False,True]
    assert counts==[0,1,1,1,2]
    assert consensus_state(tr,arrivals+[(1.4,'wrong')],2)==(gates,counts)

def test_same_value_restart_waits_for_fresh_evidence_but_eou_completes():
    old=ex.choose_action
    action=SimpleNamespace(c_stale=10.,c_cancel=.1,beta_delay=1.,tool_latency_s=4.)
    obs=SimpleNamespace(current_value='v',is_eou=False)
    pred=SimpleNamespace(ongoing=np.ones(4),future_cdf=np.zeros((4,1)),terminal=np.zeros(4),tail=np.zeros(4))
    active={'value':'v','deadline':1.,'pipeline_start':0.}
    with controller([True]*4,[2,2,3,3],0.,True):
        assert ex.choose_action(obs,0,pred,action,None,ex.ExecutionClock(),.8,active)=='CANCEL'
        assert ex.choose_action(obs,1,pred,action,None,ex.ExecutionClock(),1.12,None)=='WAIT'
        assert ex.choose_action(obs,2,pred,action,None,ex.ExecutionClock(),1.44,None)=='COMMIT'
        obs.is_eou=True
        assert ex.choose_action(obs,1,pred,action,None,ex.ExecutionClock(),1.12,None)=='COMMIT'
    assert ex.choose_action is old


def test_three_arrivals_cancel_before_irreversibility():
    from dualclock.schema import Trace, Observation, ActionProfile
    times = [0., .32, .64, .96]
    trace = Trace('example', 'new', .96, .96,
                  [Observation(t, v, .99, is_eou=i == 3)
                   for i, (t, v) in enumerate(zip(times, ['old', 'old', 'old', 'new']))],
                  trace_source='causal_asr')
    arrivals = [(.1, 'old'), (.2, 'old'), (.3, 'old'), (.9, 'new')]
    gates, counts = consensus_state(trace, arrivals, 3)
    assert gates == [False, True, True, False]
    assert consensus_state(trace, arrivals[:2] + [(.9, 'new')], 3)[0] == [False] * 4
    pred = SimpleNamespace(ongoing=np.array([0., 0., .99, 0.]),
                           future_cdf=np.zeros((4, 2)), terminal=np.zeros(4), tail=np.zeros(4))
    action = ActionProfile('example', 1., .5, .1, 5.)
    with controller(gates, counts, 0., False):
        row = ex.simulate_claim_trace(trace, action, ex.ControlConfig(), pred,
                                      clock=ex.ExecutionClock(processing_latency_s=.01))
    assert row['stale_count'] == 0 and row['active_cancel']
    assert next(e for e in row['events'] if e['event'] == 'COMMIT') == {
        'event': 'COMMIT', 'time_s': .33, 'value': 'old'}
