# Reproducibility

1. Install the pinned Python dependencies using [QUICKSTART.md](QUICKSTART.md).
2. Verify the source SHA-256 manifest with `python verify_integrity.py`.
3. Run the frozen native check. The historical command is `python code/repro_check.py`.
4. Run `python run.py --keep ../twm-orion-f18-repro demo` to retain outputs and compare them against [archived results](research/TWM_ORION_F18/results/SUMMARY.json). The direct native demo command is `python code/orion_f18.py tests`.

## Training or calibration

Train the historical scorer using the frozen parent and the original paired data protocol.

```bash
python run.py --keep ../twm-orion-f18-training native -- code/orion_f18.py train --parent 821 --seed 1021
```

[original guide](research/TWM_ORION_F18/README_START_HERE_RU.md) · [Original release guide](docs/REPRODUCTION.md) · [Release validation](validation/linux-cpu.md)
