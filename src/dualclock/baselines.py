"""Literature-guided plan controllers on frozen causal observations.

Policies never receive reference plans. Parallel fixed-interval calls and
reactive speculative replacement are explicit adaptations to atomic plans.
"""
from dataclasses import asdict
from dualclock.claim_executor import ControlConfig, simulate_claim_trace


def confidence(trace, action, clock, q_floor):
    return simulate_claim_trace(trace, action, ControlConfig(
        family='global_q', q_floor=q_floor, hold_s=0., allow_cancel=False), clock=clock)


def execute(observations, arrivals, action, clock, method):
    """Return label-free physical calls/events plus the policy-selected call.

The shared parser is the proposal generator. A changed nonempty plan overwrites
the single speculative slot; null means no proposal, never an inferred REMOVE.
Fixed interval retains every proposal, including duplicate plans, then reflects
by exact equality to the final observed plan. All stop requests obey the common
finite cancellation window, and acknowledgements serialize on the control path.
"""
    calls=[]; events=[]; active=None; cursor=0; available=0.; now=0.
    def launch(value, time):
        i=len(calls)
        calls.append(dict(id=i, value=value, start=time, completion=time+action.tool_latency_s,
                          deadline=time+min(action.tool_latency_s, action.cancel_window_s), end=float('inf')))
        events.append(dict(event='COMMIT',call_id=i,time_s=time,value=value))
        return i
    def remove(i, time):
        call=calls[i]
        if time <= call['deadline']+1e-9:
            call['end']=time
            events.append(dict(event='CANCEL',call_id=i,time_s=time,value=call['value']))
        else:
            events.append(dict(event='REMOVE_LATE',call_id=i,time_s=time,value=call['value']))
    for obs in observations:
        now=max(obs.time_s+clock.processing_latency_s,available)
        newly=[]
        while cursor<len(arrivals) and arrivals[cursor][0] <= obs.time_s:
            newly.append(arrivals[cursor][1]); cursor+=1
        if method=='fixed_interval':
            for value in newly:
                if value is not None:
                    launch(value,now+clock.dispatch_latency_s)
        elif method=='speculative_revision':
            # At the shared controller tick only the newest causal proposal is
            # actionable; this matches the existing controller observation clock.
            value=obs.current_value
            if value is not None and (active is None or calls[active]['value']!=value):
                if active is not None:
                    ack=now+clock.cancel_latency_s
                    remove(active,ack); available=ack
                    active=launch(value,ack+clock.dispatch_latency_s)
                else:
                    active=launch(value,now+clock.dispatch_latency_s)
        else:raise ValueError(method)
        if obs.is_eou:
            if method=='fixed_interval':
                candidates=[c['id'] for c in calls if c['value']==obs.current_value and obs.current_value is not None]
                active=min(candidates,key=lambda i:calls[i]['start']) if candidates else None
                # A nonempty terminal observation always has a matching proposal
                # in the frozen arrival stream. Retain an explicit EOU fallback.
                if active is None and obs.current_value is not None:
                    active=launch(obs.current_value,now+clock.dispatch_latency_s)
                for c in calls:
                    if c['id']!=active and c['completion']>now+1e-9:
                        ack=max(now,available)+clock.cancel_latency_s
                        remove(c['id'],ack);available=ack
                now=max(now,available)
            break
    selected=None if active is None else dict(calls[active])
    if selected is not None and method=='fixed_interval':
        selected['completion']=max(selected['completion'],now)
    return dict(calls=calls,events=events,selected=selected,processed_eou_s=max(now,available))


def score(physical, trace, action, clock, is_correct):
    """Labels used only after policy execution, for all-call stale accounting."""
    calls=physical['calls'];selected=physical['selected']
    success=selected is not None and is_correct(selected['value'])
    complete=selected['completion'] if success else None
    delay=max(0.,complete-trace.safe_time_s) if success else None
    surrogate=max(0.,physical['processed_eou_s']+action.tool_latency_s-trace.safe_time_s)
    stale=[dict(event='STALE',call_id=c['id'],time_s=c['deadline'],value=c['value'])
           for c in calls if not is_correct(c['value']) and c['end']>c['deadline']+1e-9]
    cancellations=[e for e in physical['events'] if e['event']=='CANCEL']
    dl=action.beta_delay*(delay if success else surrogate)
    cl=action.c_cancel*len(cancellations);sl=action.c_stale*len(stale)
    return dict(trace_id=trace.trace_id, pair_id=trace.metadata.get('pair_id',trace.trace_id),
                cluster_id=trace.metadata.get('source_group_id') or trace.metadata.get('pair_id') or trace.trace_id,
                seed=0,action_profile=action.name,success=success,no_action=selected is None,
                success_delay_s=delay,correct_completion_time_s=complete,stale_count=len(stale),
                active_cancel=bool(cancellations),active_cancel_count=len(cancellations),
                false_cancel=any(is_correct(e['value']) for e in cancellations),cancel_count=len(cancellations),
                total_loss=dl+cl+sl,delay_loss=dl,cancel_loss=cl,stale_loss=sl,
                safe_time_s=trace.safe_time_s,target_regime=trace.metadata.get('target_regime'),
                events=sorted(physical['events']+stale,key=lambda e:e['time_s']),clock=asdict(clock),
                launched_calls=len(calls),processed_eou_s=physical['processed_eou_s'],
                physical_calls=[dict(c,end=None if c['end']==float('inf') else c['end']) for c in calls],
                selected_call_id=None if selected is None else selected['id'])
