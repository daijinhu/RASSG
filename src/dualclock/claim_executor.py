"""Physical event-clock tool execution with progress-preserving updates."""

from __future__ import annotations

from dataclasses import dataclass, asdict

from .schema import Trace, ActionProfile

@dataclass(frozen=True)
class ControlConfig:
    family: str = "eou"
    q_floor: float = 0.95
    hold_s: float = 0.0
    allow_cancel: bool = False


def choose_action(obs, index, prediction, action, config, clock, now, active):
    if active is not None:
        return "CONTINUE"
    if obs.current_value is None:
        return "WAIT"
    if obs.is_eou:
        return "COMMIT"
    if config.family == "global_q" and obs.q >= config.q_floor and obs.stable_for_s >= config.hold_s:
        return "COMMIT"
    return "WAIT"


@dataclass(frozen=True)
class ExecutionClock:
    control_interval_s: float = 0.32
    processing_latency_s: float = 0.0
    cancel_latency_s: float = 0.02
    dispatch_latency_s: float = 0.0

    def __post_init__(self):
        if (
            self.control_interval_s <= 0
            or min(self.processing_latency_s, self.cancel_latency_s, self.dispatch_latency_s) < 0
        ):
            raise ValueError("invalid execution clock")
        if max(self.cancel_latency_s, self.dispatch_latency_s) >= self.control_interval_s:
            raise ValueError("ack/dispatch must finish before the next regular control tick")
        if self.dispatch_latency_s != 0:
            raise ValueError("nonzero asynchronous dispatch is not implemented")

def simulate_claim_trace(
    trace: Trace,
    action: ActionProfile,
    config: ControlConfig,
    prediction=None,
    *,
    clock=None,
    seed=0,
    commit_prediction=None,
    commit_config=None,
):
    """Keep launch versions and score every irreversible crossing exactly once.

    A regular update before the deadline retains reusable progress. CANCEL is
    effective at acknowledgement, clears progress, and does not recommit at the
    same observation. Completion always uses an actual final active call.
    """
    clock = ExecutionClock() if clock is None else clock
    if action.cancel_window_s > action.tool_latency_s:
        raise ValueError("cancellation window cannot outlive irreversible completion")
    active = None
    events = []
    launches = []
    cancelled = 0
    active_cancelled = 0
    false_cancel = 0
    now = 0.0
    available_at = 0.0

    def cross(call, until, inclusive=False):
        if call is None or call["stale_recorded"] or call["value"] == trace.final_value:
            return
        crossed = until >= call["deadline"] - 1e-9 if inclusive else until > call["deadline"] + 1e-9
        if crossed:
            call["stale_recorded"] = True
            events.append(dict(event="STALE", time_s=call["deadline"], value=call["value"]))

    def launch(value, start, pipeline=None):
        pipeline = start if pipeline is None else pipeline
        completion = max(start, pipeline + action.tool_latency_s)
        call = dict(
            value=value,
            launch=start,
            deadline=min(start + action.cancel_window_s, completion),
            pipeline_start=pipeline,
            ready=start,
            stale_recorded=False,
        )
        launches.append(call)
        return call

    for index, obs in enumerate(trace.observations):
        # Serialize acknowledgements, including irregular EOU frames that arrive
        # less than one ack duration after the preceding observation.
        now = max(obs.time_s + clock.processing_latency_s, available_at)
        cross(active, now)
        if active is not None and obs.current_value not in (None, active["value"]):
            update_at = now + clock.cancel_latency_s
            if update_at <= active["deadline"] + 1e-9:
                cancelled += 1
                pipeline = active["pipeline_start"]
                events.append(dict(event="UPDATE", time_s=update_at, value=obs.current_value))
            else:
                cross(active, update_at, inclusive=True)
                pipeline = None
                events.append(dict(event="COMPENSATE", time_s=update_at, value=obs.current_value))
            active = launch(obs.current_value, update_at, pipeline)
            available_at = update_at
            continue
        current_prediction = (
            commit_prediction if active is None and commit_prediction is not None else prediction
        )
        current_config = commit_config if active is None and commit_config is not None else config
        decision = choose_action(
            obs.policy_view(), index, current_prediction, action, current_config, clock, now, active
        )
        if decision == "CANCEL":
            ack = now + clock.cancel_latency_s
            if active is None or ack > active["deadline"] + 1e-9:
                raise AssertionError("policy issued infeasible cancellation")
            cancelled += 1
            active_cancelled += 1
            false_cancel += int(active["value"] == trace.final_value)
            events.append(dict(event="CANCEL", time_s=ack, value=active["value"]))
            active = None
            available_at = ack
        elif decision == "COMMIT":
            active = launch(obs.current_value, now + clock.dispatch_latency_s)
            events.append(dict(event="COMMIT", time_s=active["launch"], value=active["value"]))
    cross(active, float("inf"))
    success = active is not None and active["value"] == trace.final_value
    complete = (
        max(active["ready"], active["pipeline_start"] + action.tool_latency_s) if success else None
    )
    delay = max(0.0, complete - trace.safe_time_s) if success else None
    proxy = max(0.0, now + action.tool_latency_s - trace.safe_time_s)
    stale = sum(e["event"] == "STALE" for e in events)
    total = (
        action.beta_delay * (delay if success else proxy)
        + action.c_cancel * cancelled
        + action.c_stale * stale
    )
    return dict(
        trace_id=trace.trace_id,
        pair_id=trace.metadata.get("pair_id") or trace.trace_id,
        cluster_id=trace.metadata.get("source_group_id")
        or trace.metadata.get("prosody_group_id")
        or trace.metadata.get("pair_id")
        or trace.trace_id,
        seed=seed,
        action_profile=action.name,
        success=success,
        no_action=active is None,
        success_delay_s=delay,
        correct_completion_time_s=complete,
        stale_count=stale,
        active_cancel=active_cancelled > 0,
        active_cancel_count=active_cancelled,
        false_cancel=false_cancel > 0,
        cancel_count=cancelled,
        total_loss=total,
        delay_loss=action.beta_delay * (delay if success else proxy),
        cancel_loss=action.c_cancel * cancelled,
        stale_loss=action.c_stale * stale,
        corrected=bool(trace.metadata.get("has_correction", True)),
        safe_time_s=trace.safe_time_s,
        events=events,
        clock=asdict(clock),
        target_regime=trace.metadata.get("target_regime", "legacy"),
    )
