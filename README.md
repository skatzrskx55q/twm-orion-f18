# ORION F18 — Causal Preference Scoring

[Русский](README_RU.md) · [Model card](MODEL_CARD.md) · [Releases](https://github.com/skatzrskx55q/twm-orion-f18/releases/tag/v0.1.0-research)

> Research prerelease · 0.1.0-research · **Negative diagnostic experiment**

## Overview

Learned causal preference switching from observations and actions, scoring 16 preconstructed masks; pair-swap versus cross-entropy control.

This release studies action-conditioned transitions in structured synthetic worlds. It predicts changes to the represented world state from the evidence specified by the native protocol. It can be used for controlled ablations and replication of transition or rollout experiments.

## Architecture

```mermaid
flowchart TD
    A["Observations, actions and 16 masks"]
    B["Pair-swap or cross-entropy scorer"]
    C["Selected candidate mask"]
    D["Typed trajectory"]
    A --> B --> C --> D
```

Full implementation and data flow are linked in [ARCHITECTURE.md](ARCHITECTURE.md).

## Historical benchmarks

Results come from the archived synthetic protocol. The [full benchmark record](BENCHMARKS.md) links the underlying artifacts.

| Experiment | Result | Reference |
|---|---:|---|
| Exact H90 trajectories | 0/16 | — |
| Promotion decision | `REJECT_NO_SYSTEM_GAIN` | — |

## Quick start

Linux x86-64 CPU, Python 3.13, and at least 1 GiB working space plus dependency space. [Installation and ZIP instructions](QUICKSTART.md).

```bash
git clone https://github.com/skatzrskx55q/twm-orion-f18.git
cd twm-orion-f18
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_integrity.py
python run.py check
python run.py --keep ../twm-orion-f18-demo demo
```

The native `tests` command exercises the candidate scorer and synthetic fixtures.

## Training and reproduction

Train the historical scorer using the frozen parent and the original paired data protocol.

```bash
python run.py --keep ../twm-orion-f18-training native -- code/orion_f18.py train --parent 821 --seed 1021
```

[Original guide](research/TWM_ORION_F18/README_START_HERE_RU.md) · [Reproduction guide](docs/REPRODUCTION.md)

## Data and repository layout

Pair-swap and cross-entropy checkpoints for both seeds are included.

Archived data, source, checkpoints and metrics are inside `research/`. The root launcher copies the native tree before execution. `research_manifest.json` lists original SHA-256 hashes and `validation/` contains archived and release-time checks.

## Validation and limitations

`check` **PASS** · `demo` **PASS**. Selected checks exercise the documented native entry points. [Logs and environment](validation/linux-cpu.md).

Offline teacher selected informative pairs; runtime only scores supplied candidates.

## TWM Research Series

[twm-hu1-f11](https://github.com/skatzrskx55q/twm-hu1-f11) · [twm-orion-f22-f23](https://github.com/skatzrskx55q/twm-orion-f22-f23) · [Series index](SERIES.md)

## License and citation

TWM-owned material uses [MIT](LICENSE). [Licensing and attribution](LICENSE_NOTICE.md) records source notices. Cite the research release with [CITATION.cff](CITATION.cff) and identify the archived benchmark and seed used.
