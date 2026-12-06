#!/usr/bin/env python3
"""Unit test for the exact T2.2.4 sequence construction.

Gate test: with L=4 and exactly three prior tokens,
  B must be [x_{t-3}, x_{t-2}, x_{t-1}, x_t]
  A must be [x_t, x_t, x_t, x_t]
Both read out at index L-1=3.  A second case checks left-padding with one prior
token.  The test also proves B's last hidden state depends on the history rows
while A's does not.

Run before training:
  /dev/shm/pi05_venv/bin/python test_sequence_construction.py
"""
from __future__ import annotations

import json
import os

import torch

from t2_2_4_common import MODEL_NAMES, build_pair, count_params, set_seed

HERE = os.path.dirname(os.path.abspath(__file__))
L = 4
H = L - 1


def close(x, y, atol=1e-6):
    return bool(torch.allclose(x, y, atol=atol, rtol=0.0))


def main() -> None:
    set_seed(0)
    torch.manual_seed(0)
    a, b = build_pair(0, seq_len=L)
    assert count_params(a) == count_params(b)
    keys_identical = list(a.state_dict().keys()) == list(b.state_dict().keys())
    init_diff = max(float((a.state_dict()[k] - b.state_dict()[k]).abs().max().item())
                    for k in a.state_dict())

    # Synthetic case: exactly three available prior tokens.
    hp = torch.randn(1, H, 30)
    ha = torch.randn(1, H, 6)
    hm = torch.ones(1, H, dtype=torch.float32)
    pt = torch.randn(1, 30)
    at = torch.randn(1, 6)

    with torch.no_grad():
        x_hist = [b.encode_tokens(hp[:, i], ha[:, i]) for i in range(H)]
        x_t = b.encode_tokens(pt, at)
        ta, ma, la = a.build_sequence(hp, ha, hm, pt, at)
        tb, mb, lb = b.build_sequence(hp, ha, hm, pt, at)

    checks = {}
    checks["B[0]_is_x_t_minus_3"] = close(tb[0, 0], x_hist[0][0])
    checks["B[1]_is_x_t_minus_2"] = close(tb[0, 1], x_hist[1][0])
    checks["B[2]_is_x_t_minus_1"] = close(tb[0, 2], x_hist[2][0])
    checks["B[3]_is_x_t"] = close(tb[0, 3], x_t[0])
    checks["A_all_positions_are_x_t"] = all(close(ta[0, i], x_t[0]) for i in range(L))
    checks["A[3]_is_x_t"] = close(ta[0, 3], x_t[0])
    checks["sequence_shapes_equal"] = tuple(ta.shape) == tuple(tb.shape) == (1, L, 96)
    checks["mask_shapes_equal"] = tuple(ma.shape) == tuple(mb.shape) == (1, L)
    checks["last_valid_index_A_is_L_minus_1"] = int(ma[0].nonzero()[-1]) == L - 1
    checks["last_valid_index_B_is_L_minus_1"] = int(mb[0].nonzero()[-1]) == L - 1
    checks["A_all_positions_valid"] = bool(ma[0].all())
    checks["B_all_positions_valid_when_three_prior"] = bool(mb[0].all())
    checks["state_dict_keys_identical"] = bool(keys_identical)
    checks["parameter_counts_exactly_equal"] = bool(count_params(a) == count_params(b))
    checks["initial_state_dict_max_abs_diff"] = init_diff

    # (e) Swap the three history rows. B's last hidden state must change; A's
    # hidden state and sequence must not, because A ignores history entirely.
    hp2 = hp.flip(1).clone()
    ha2 = ha.flip(1).clone()
    with torch.no_grad():
        ta2, ma2, _ = a.build_sequence(hp2, ha2, hm, pt, at)
        tb2, mb2, _ = b.build_sequence(hp2, ha2, hm, pt, at)
        h_before = b.encode_sequence(tb, mb)
        h_after = b.encode_sequence(tb2, mb2)
        ha_before = a.encode_sequence(ta, ma)
        ha_after = a.encode_sequence(ta2, ma2)
    b_delta = float((h_before - h_after).abs().max().item())
    a_delta = float((ha_before - ha_after).abs().max().item())
    checks["swapping_history_changes_B_last_hidden"] = b_delta > 1e-6
    checks["swapping_history_leaves_A_last_hidden_unchanged"] = close(ha_before, ha_after)
    checks["swapping_history_leaves_A_sequence_unchanged"] = close(ta, ta2)
    checks["B_last_hidden_max_abs_delta_after_swap"] = b_delta
    checks["A_last_hidden_max_abs_delta_after_swap"] = a_delta

    # Left-padding case: one real prior token, placed left-aligned at input index 0.
    hp1 = torch.zeros(1, H, 30)
    ha1 = torch.zeros(1, H, 6)
    hp1[0, 0] = torch.randn(30)
    ha1[0, 0] = torch.randn(6)
    hm1 = torch.tensor([[1.0, 0.0, 0.0]])
    with torch.no_grad():
        x_prev = b.encode_tokens(hp1[:, 0], ha1[:, 0])
        ta1, ma1, la1 = a.build_sequence(hp1, ha1, hm1, pt, at)
        tb1, mb1, lb1 = b.build_sequence(hp1, ha1, hm1, pt, at)
    pad_checks = {
        "B[0]_is_zero_pad": close(tb1[0, 0], torch.zeros_like(tb1[0, 0])),
        "B[1]_is_zero_pad": close(tb1[0, 1], torch.zeros_like(tb1[0, 1])),
        "B[2]_is_x_t_minus_1": close(tb1[0, 2], x_prev[0]),
        "B[3]_is_x_t": close(tb1[0, 3], x_t[0]),
        "B_mask_is_false_false_true_true": bool(
            torch.equal(mb1[0], torch.tensor([False, False, True, True]))
        ),
        "B_last_valid_index_is_L_minus_1": int(mb1[0].nonzero()[-1]) == L - 1,
        "A_all_positions_are_x_t_under_padding_case": all(close(ta1[0, i], x_t[0]) for i in range(L)),
        "A_all_positions_valid_under_padding_case": bool(ma1[0].all()),
        "A_last_valid_index_is_L_minus_1": int(ma1[0].nonzero()[-1]) == L - 1,
    }
    checks.update(pad_checks)

    required_checks = [k for k in checks if isinstance(checks[k], bool)]
    all_passed = all(checks[k] for k in required_checks) and init_diff == 0.0
    out = {
        "stage": "T2.2.4_sequence_construction_unit_test",
        "L": L,
        "history_window": H,
        "synthetic_prior_tokens_in_main_case": 3,
        "parameter_counts": {"A_no_history": count_params(a), "B_history": count_params(b)},
        "checks": checks,
        "all_passed": bool(all_passed),
        "interpretation": (
            "B receives real history then x_t at index L-1; A receives L copies of x_t. "
            "Both read out at L-1. Swapping history changes B's last hidden state but not A's, "
            "so the history channel is wired and A ignores it."
        ),
    }
    lines = [
        "T2.2.4 sequence-construction unit test",
        "L=%d, history_window=%d, prior tokens in main case=3" % (L, H),
        "parameters: A=%d B=%d" % (count_params(a), count_params(b)),
    ]
    for k, val in checks.items():
        if isinstance(val, bool):
            lines.append("  %-52s %s" % (k, "PASS" if val else "FAIL"))
        else:
            lines.append("  %-52s %.6g" % (k, val))
    lines.append("ALL_PASSED=%s" % all_passed)
    out["printed_output"] = "\n".join(lines)
    print(out["printed_output"])
    path = os.path.join(HERE, "sequence_unit_test.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("[write] %s" % path)
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
