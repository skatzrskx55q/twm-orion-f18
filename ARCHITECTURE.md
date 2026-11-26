# Architecture

Learned causal preference switching from observations and actions, scoring 16 preconstructed masks; pair-swap versus cross-entropy control.

```mermaid
flowchart TD
    A["Observations, actions and 16 masks"]
    B["Pair-swap or cross-entropy scorer"]
    C["Selected candidate mask"]
    D["Typed trajectory"]
    A --> B --> C --> D
```

## Data and model state

Pair-swap and cross-entropy checkpoints for both seeds are included.

## Implementation

[original guide](research/TWM_ORION_F18/README_START_HERE_RU.md) · [archived results](research/TWM_ORION_F18/results/SUMMARY.json) · [Model card](docs/MODEL_CARD.md)

`release.json` identifies the native directory and the exact commands executed by the launcher. The source tree contains the implementation, synthetic data or generators, historical protocols and experiment logs.
