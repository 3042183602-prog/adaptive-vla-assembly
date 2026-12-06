"""T2.3 - the belief OUTPUT side of the contract, made executable.

A belief value and a measurement are two different objects, and this module refuses to let one wear the
other's clothes:

    predicted_belief_output(...)  ->  radial_clearance_um {mean, std, confidence, predicted=True,
                                                           measured=False, measurement_status=PREDICTED}
                                      contact_state {value: null, status: UNAVAILABLE}
    measured_belief_output(...)   ->  radial_clearance_um {... measured=True, predicted=False,
                                                           measurement_status=MEASURED}
                                      and it RAISES unless a real MEASURED clearance was supplied

A nominal configuration value (57 um from the frozen asset diameters) is NOT a measurement: passing
NOMINAL_ONLY / BLOCKED / UNAVAILABLE to measured_belief_output() raises, and the nominal number may only
travel as nominal_config_value_um with measurement_status UNAVAILABLE.

Nothing in this module trains or fits anything.
"""
from __future__ import annotations

import time

import numpy as np

from .contract import (CONTRACT_VERSION, MEASUREMENT_STATUSES, MODEL_VERSION, T2_1_STATUS_MAP,
                       PhysicalBeliefContract, measure_status_from_t2_1)


class BeliefOutputError(RuntimeError):
    pass


class MeasurementNotAvailable(BeliefOutputError):
    pass


def _confidence(std_um):
    """Documented, monotone transform of std - explicitly NOT a calibrated probability."""
    return 1.0 / (1.0 + np.asarray(std_um, dtype=np.float64))


def _contact_state_unavailable():
    return {"value": None, "status": "UNAVAILABLE", "predicted": False, "measured": False,
            "reason": "no force/torque channel exists in this acquisition (t2_1 record contract: "
                      "contact_mode = null)"}


def predicted_belief_output(mean_um, std_um, history_length: int, timestamp_s: float,
                            model_version: str = MODEL_VERSION, environment_id: str | None = None,
                            episode_index: int | None = None, timestep: int | None = None,
                            untrained: bool | None = None,
                            nominal_config_value_um: float | None = None,
                            notes: str | None = None) -> dict:
    """A belief. predicted=true, measured=false, measurement_status=PREDICTED. Never a measurement."""
    mean_um = float(np.asarray(mean_um).reshape(-1)[0])
    std_um = float(np.asarray(std_um).reshape(-1)[0])
    if not np.isfinite(mean_um) or not np.isfinite(std_um):
        raise BeliefOutputError("belief mean/std must be finite, got %r / %r" % (mean_um, std_um))
    if std_um < 0:
        raise BeliefOutputError("belief std must be >= 0, got %r" % (std_um,))
    out = {
        "radial_clearance_um": {
            "mean": mean_um,
            "std": std_um,
            "confidence": float(_confidence(std_um)),
            "predicted": True,
            "measured": False,
            "measurement_status": "PREDICTED",
        },
        "contact_state": _contact_state_unavailable(),
        "measurement_status": "PREDICTED",
        "predicted": True,
        "measured": False,
        "history_length": int(history_length),
        "timestamp": {"timestamp_s": float(timestamp_s), "wall_clock_unix": time.time()},
        "model_version": str(model_version),
        "contract_version": CONTRACT_VERSION,
        "belief_kind": "prediction",
    }
    if environment_id is not None:
        out["environment_id"] = str(environment_id)
    if episode_index is not None:
        out["episode_index"] = int(episode_index)
    if timestep is not None:
        out["timestep"] = int(timestep)
    if nominal_config_value_um is not None:
        out["nominal_config_value_um"] = float(nominal_config_value_um)
        out["notes"] = ("nominal_config_value_um is a configuration number, NOT a measurement; "
                        "measurement_status stays PREDICTED")
    if untrained is not None:
        out["belief_head_trained"] = (not untrained)
    if notes:
        out["notes"] = (out.get("notes", "") + " | " + notes).strip(" |")
    return out


def measured_belief_output(measured_clearance_um, measurement_status: str, history_length: int,
                           timestamp_s: float, model_version: str = MODEL_VERSION,
                           environment_id: str | None = None,
                           source: str | None = None) -> dict:
    """A measurement. Refuses anything that is not a real MEASURED clearance."""
    if measurement_status not in MEASUREMENT_STATUSES:
        # a t2_1 status is accepted only through the documented mapping (NOMINAL_ONLY -> UNAVAILABLE)
        if measurement_status in T2_1_STATUS_MAP:
            measurement_status = T2_1_STATUS_MAP[measurement_status]
        else:
            raise BeliefOutputError("measurement_status must be one of %s, got %r"
                                    % (list(MEASUREMENT_STATUSES), measurement_status))
    if measurement_status != "MEASURED":
        raise MeasurementNotAvailable(
            "measurement_status=%r cannot produce a measured value. A nominal config value is not a "
            "measurement (t2_1: NOMINAL_ONLY); a BLOCKED/UNAVAILABLE clearance has no reading at all."
            % measurement_status)
    if measured_clearance_um is None:
        raise MeasurementNotAvailable("measurement_status=MEASURED requires a real clearance reading")
    val = float(np.asarray(measured_clearance_um).reshape(-1)[0])
    if not np.isfinite(val):
        raise MeasurementNotAvailable("measured clearance must be finite, got %r" % measured_clearance_um)
    out = {
        "radial_clearance_um": {
            "mean": val,
            "std": 0.0,
            "confidence": 1.0,
            "predicted": False,
            "measured": True,
            "measurement_status": "MEASURED",
        },
        "contact_state": _contact_state_unavailable(),
        "measurement_status": "MEASURED",
        "predicted": False,
        "measured": True,
        "history_length": int(history_length),
        "timestamp": {"timestamp_s": float(timestamp_s), "wall_clock_unix": time.time()},
        "model_version": str(model_version),
        "belief_kind": "measurement",
    }
    if environment_id is not None:
        out["environment_id"] = str(environment_id)
    if source:
        out["source"] = source
    return out


def unavailable_belief_output(status: str, reason: str, history_length: int, timestamp_s: float,
                              model_version: str = MODEL_VERSION,
                              nominal_config_value_um: float | None = None) -> dict:
    """No belief, no measurement - and it says which of the two reasons applies."""
    if status not in ("BLOCKED", "UNAVAILABLE"):
        raise BeliefOutputError("unavailable_belief_output takes BLOCKED or UNAVAILABLE, got %r" % status)
    out = {
        "radial_clearance_um": {"mean": None, "std": None, "confidence": None,
                                "predicted": False, "measured": False,
                                "measurement_status": status},
        "contact_state": _contact_state_unavailable(),
        "measurement_status": status,
        "predicted": False,
        "measured": False,
        "history_length": int(history_length),
        "timestamp": {"timestamp_s": float(timestamp_s), "wall_clock_unix": time.time()},
        "model_version": str(model_version),
        "notes": reason,
    }
    if nominal_config_value_um is not None:
        out["nominal_config_value_um"] = float(nominal_config_value_um)
    return out


def belief_from_head(head_prediction: dict, attribute: str = "clearance_m", **kwargs) -> dict:
    """Wrap an (UNtrained) t2_2 BeliefHead prediction in the t2_3 output contract.

    The clearance label attribute is in metres; the contract reports micrometres. The conversion is
    stated instead of being hidden, and the head's own measurement_status is preserved in the output so
    a caller can see that the model never claims to have measured anything.
    """
    attrs = head_prediction.get("attributes", {})
    if attribute not in attrs:
        raise BeliefOutputError("head prediction has no attribute %r (has %s)"
                                % (attribute, sorted(attrs)))
    mean_m = float(np.asarray(attrs[attribute]["mean"]).reshape(-1)[0])
    std_m = float(np.asarray(attrs[attribute]["std"]).reshape(-1)[0])
    out = predicted_belief_output(mean_um=mean_m * 1e6, std_um=std_m * 1e6,
                                  untrained=not bool(head_prediction.get("fitted", False)), **kwargs)
    out["head"] = head_prediction.get("head")
    out["head_measurement_status"] = head_prediction.get("measurement_status")
    out["unit_conversion"] = "clearance_m * 1e6 -> radial_clearance_um"
    return out


def validate_belief_output(out: dict, contract: PhysicalBeliefContract | None = None) -> list:
    """Return a list of contract violations (empty = conforms). Never raises on shape problems."""
    c = contract or PhysicalBeliefContract()
    bad = []
    for f in c.required_output_fields:
        if "." in f:
            head, sub = f.split(".", 1)
            if head not in out or not isinstance(out[head], dict) or sub not in out[head]:
                bad.append("missing required field %r" % f)
        elif f not in out:
            bad.append("missing required field %r" % f)
    if "measurement_status" in out and out["measurement_status"] not in c.measurement_statuses:
        bad.append("measurement_status %r is not one of %s"
                   % (out["measurement_status"], list(c.measurement_statuses)))
    rc = out.get("radial_clearance_um") or {}
    for k in ("predicted", "measured"):
        if k in rc and not isinstance(rc[k], bool):
            bad.append("radial_clearance_um.%s must be a bool" % k)
    if rc.get("predicted") is True and rc.get("measured") is True:
        bad.append("radial_clearance_um.predicted and .measured are BOTH true - conflation")
    if rc.get("measurement_status") not in (None,) + tuple(c.measurement_statuses):
        bad.append("radial_clearance_um.measurement_status %r is not allowed"
                   % (rc.get("measurement_status"),))
    if out.get("predicted") is True and out.get("measured") is True:
        bad.append("top-level predicted and measured are BOTH true - conflation")
    if out.get("measurement_status") == "PREDICTED" and out.get("measured") is True:
        bad.append("measurement_status=PREDICTED but measured=true")
    if out.get("measurement_status") == "MEASURED" and out.get("predicted") is True:
        bad.append("measurement_status=MEASURED but predicted=true")
    if out.get("measurement_status") == "MEASURED" and rc.get("measured") is not True:
        bad.append("measurement_status=MEASURED but radial_clearance_um.measured is not true")
    if rc.get("std") is not None and float(rc["std"]) < 0:
        bad.append("std must be >= 0")
    if rc.get("confidence") is not None and not (0.0 <= float(rc["confidence"]) <= 1.0):
        bad.append("confidence must be in [0, 1]")
    if out.get("measurement_status") in ("BLOCKED", "UNAVAILABLE") and rc.get("mean") is not None:
        bad.append("a BLOCKED/UNAVAILABLE clearance must not carry a mean value")
    cs = out.get("contact_state")
    if isinstance(cs, dict):
        if cs.get("value") is not None and cs.get("status") != "MEASURED":
            bad.append("a non-null contact_state requires status MEASURED")
    elif cs not in (None,):
        bad.append("contact_state must be a mapping")
    if "history_length" in out and int(out["history_length"]) < 0:
        bad.append("history_length must be >= 0")
    if "model_version" in out and not isinstance(out["model_version"], str):
        bad.append("model_version must be a string")
    ts = out.get("timestamp")
    if not isinstance(ts, dict) or "timestamp_s" not in ts:
        bad.append("timestamp must be a mapping with timestamp_s")
    return bad


def clearance_status_probe(t2_1_status: str | None) -> dict:
    """What a t2_1 clearance status means for the t2_3 output contract."""
    return {"t2_1_status": t2_1_status,
            "t2_3_measurement_status": measure_status_from_t2_1(t2_1_status),
            "is_a_measurement": measure_status_from_t2_1(t2_1_status) == "MEASURED"}
