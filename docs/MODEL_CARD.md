# Model card — ORION F18 — Causal Preference Scoring

## Intended use
Controlled synthetic world-dynamics research, reproduction, ablation and extensions. Not validated for real-world forecasts, production automation, robotics, financial or safety decisions.

## Design
Learned causal preference switching from observations and actions, scoring 16 preconstructed masks; pair-swap versus cross-entropy control.

## Evaluation
REJECT_NO_SYSTEM_GAIN; no fully exact H90 trajectories in the 16-world panel.

## Known limitations
Offline teacher selected informative pairs; runtime only scores supplied candidates.

## Data and weights
Pair-swap and cross-entropy checkpoints for both seeds are included.

The original protocols define split, features and seeds. See the [release validation](../validation/linux-cpu.md).

## Technical entry points
[code/orion_f18.py](../research/TWM_ORION_F18/code/orion_f18.py) | [code/repro_check.py](../research/TWM_ORION_F18/code/repro_check.py) | [checkpoints/](../research/TWM_ORION_F18/checkpoints/) | [configs/](../research/TWM_ORION_F18/configs/) | [results/](../research/TWM_ORION_F18/results/) | [upstream_F17.zip](../research/TWM_ORION_F18/upstream_F17.zip)

## Evidence status
Historical status: Negative diagnostic experiment. Fresh selected check: PASS. See `../validation/current_check.log`. Only the documented research environment is evaluated; there is no warranty of generalization.
