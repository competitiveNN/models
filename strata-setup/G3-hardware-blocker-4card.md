# G3 Hardware Blocker Note — 4-Card Scaling (2026-12-19)

## Constraint
Only 2 Intel Arc Pro B580 GPUs are physically present in the test rig. The 4-card ≥1.6× scaling target cannot be tested.

## Evidence
- `ONEAPI_DEVICE_SELECTOR` enumerates 2 devices (level_zero:0, level_zero:1)
- `xmxmon --list` shows 2 devices (device 0, device 1)
- No 4-GPU configuration available for testing

## Impact on G3 gate
- "4-card prefill scales at least 1.6× over 2 cards" — UNTESTABLE on this hardware
- TP2 collective <10% exposure — measured on 2 GPUs, should extend to 4 but unverified
- Hybrid TP×PP for 4 cards — untestable

## Recommendation
Record as hardware constraint per plan G0 rule ("report the maximum and the required hardware/representation change instead of relaxing the metric"). The 2-GPU results (single 587, split20 587, TP2 untested at this scale) are the measured baseline. 4-card scaling requires 4× B580 hardware.

## Status
NOT PASSED — hardware limitation, not software defect.