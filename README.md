# Yield Curve Bootstrapping & Swap Pricing

Bootstrap a zero curve from money-market deposits and par swap rates, then price vanilla interest rate swaps off it: NPV, par rate, and DV01 (parallel and bucketed by curve pillar).

Market quotes in the module are illustrative example inputs — swap in live quotes to reuse.

## Methodology

1. **Deposits** pin the short end: DF(T) = 1 / (1 + r·T).
2. **Par swaps** are bootstrapped pillar by pillar in maturity order. For an annual fixed leg, the par condition S·Σ DF(tᵢ) = 1 − DF(T) is solved for the last unknown discount factor, with intermediate annual DFs interpolated log-linearly (a small fixed-point iteration handles the interpolation dependency).
3. **Interpolation** is log-linear on discount factors — equivalent to piecewise-constant instantaneous forwards, the standard baseline — with flat-forward extrapolation beyond the last pillar.
4. **Swap pricing** off the curve: NPV = float leg − fixed leg, par rate = float leg / annuity, DV01 by bumping zero rates +1bp (all pillars for parallel, one at a time for bucketed).

## Results

Bootstrapped zero curve, 1y forward curve, and the input par swap quotes:

![Curves](figures/curves.png)

Discount factor curve with its pillars:

![Discount factors](figures/discount_factors.png)

Bucketed DV01 of a 10y payer swap ($10m notional) — the risk concentrates on the 10y pillar, with the annuity legs spreading exposure across intermediate pillars:

![Bucketed DV01](figures/bucketed_dv01.png)

Sample output:

```
10y payer swap, fixed 3.7200%, notional $10,000,000
NPV          : $-0.00          (at the par rate, as it must be)
Par rate     : 3.7200%
Parallel DV01: $8,530.82 per +1bp
Sum of bucketed DV01s: $8,530.93 (≈ parallel DV01)
```

## Validation

The curve reprices its own instruments exactly: every input deposit DF to 1e-12 and every input par swap rate to 1e-10. A swap struck at the par rate has zero NPV, and bucketed DV01s sum to the parallel DV01.

## Run it

```bash
pip install -r requirements.txt
python curve.py    # bootstraps, validates, prices the sample swap, saves figures
```
