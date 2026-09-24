"""Causal consensus launch and deadline-risk cancellation with evidence-aware restart."""
from contextlib import contextmanager
from dualclock import claim_executor as executor


def consensus_state(trace, arrivals, n):
    cursor=0; history=[]; gates=[]; counts=[]
    for obs in trace.observations:
        while cursor < len(arrivals) and arrivals[cursor][0] <= obs.time_s:
            history.append(arrivals[cursor][1]); cursor+=1
        gates.append(bool(obs.current_value and len(history)>=n and all(v==obs.current_value for v in history[-n:])))
        counts.append(cursor)
    return gates,counts


@contextmanager
def controller(gates, counts, margin, fresh_restart):
    old=executor.choose_action
    rejected_count=-1; rejected_value=None
    def choose(obs,index,prediction,action,config,clock,now,active):
        nonlocal rejected_count,rejected_value
        if obs.current_value is None:return 'CONTINUE' if active is not None else 'WAIT'
        if obs.is_eou:return 'CONTINUE' if active is not None else 'COMMIT'
        if active is None:
            blocked=fresh_restart and obs.current_value==rejected_value and counts[index]<=rejected_count
            return 'COMMIT' if gates[index] and not blocked else 'WAIT'
        if obs.current_value!=active['value']:return 'CONTINUE'
        deadline=active['deadline']
        if now+clock.cancel_latency_s>deadline+1e-9:return 'CONTINUE'
        if now+clock.control_interval_s+clock.cancel_latency_s<=deadline+1e-9:return 'CONTINUE'
        bad=float(prediction.ongoing[index]+prediction.future_cdf[index,-1]+prediction.terminal[index])
        if getattr(prediction,'tail',None) is not None:bad+=float(prediction.tail[index])
        bad=min(1.,max(0.,bad))
        progress=min(action.tool_latency_s,max(0.,now-active['pipeline_start']))
        cancel=action.c_cancel+action.beta_delay*progress*(1-bad)+margin*action.c_stale
        if action.c_stale*bad>cancel:
            rejected_count=counts[index]; rejected_value=active['value'];return 'CANCEL'
        return 'CONTINUE'
    executor.choose_action=choose
    try:yield
    finally:executor.choose_action=old


def simulate(trace,action,prediction,settings,arrivals,clock,seed=0):
    gates,counts=consensus_state(trace,arrivals,settings['n'])
    with controller(gates,counts,settings['margin'],settings['fresh_restart']):
        return executor.simulate_claim_trace(trace,action,executor.ControlConfig(family='rassg_consensus'),prediction,clock=clock,seed=seed)
