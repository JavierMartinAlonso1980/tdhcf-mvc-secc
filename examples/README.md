# Example runs

Run commands from the repository root.

## Smoke test

```bash
python secc_cq.py --steps 80 --out results/smoke
```

## Grid refinement

```bash
python secc_cq.py --steps 400 --out results/refinement
```

Each invocation internally compares n, 2n and 4n steps at fixed duration.
Inspect `report.json`, especially the Ward and Raychaudhuri residuals,
the observed convergence orders and the maximum HL.

## Changing parameters

Edit the defaults in the `Params` dataclass in `secc_cq.py`, or import the
module from your own script:

```python
from dataclasses import replace
from secc_cq import Params, simulate

parameters = replace(Params(), g=0.2)
trajectory, diagnostics = simulate(parameters, 400)
print(diagnostics)
```

`simulate` returns arrays and diagnostics without writing files. Its
argument is a step count, not a tolerance. Check that the time interval
brackets a=1 before using the output-writing distance calculation.

Do not tune parameters solely to produce a desired phantom crossing.
Record parameter provenance and repeat convergence checks for every
physically interesting regime. Strong exchange, large bulk masses and
very long memory intervals require additional validation beyond the
included smoke tests.
