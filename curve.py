"""Yield curve bootstrapping and interest rate swap pricing.

Builds a zero curve from money-market deposits and par swap rates, then
prices vanilla fixed-vs-float swaps off it: NPV, par rate, DV01 (parallel
and bucketed by pillar).

Market quotes below are illustrative example inputs (annual fixed leg,
continuous compounding for zeros) — replace with live quotes to use in
production. Run `python curve.py` to bootstrap, price a sample swap and
save all figures.
"""

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Example market quotes (illustrative)
# ----------------------------------------------------------------------
# Money-market deposits: simple interest, quoted rate to maturity (years)
DEPOSITS = [(0.25, 0.0430), (0.50, 0.0425), (1.00, 0.0415)]

# Par swap rates: annual fixed leg vs float, maturity in years
PAR_SWAPS = [(2, 0.0398), (3, 0.0385), (4, 0.0378), (5, 0.0374),
             (7, 0.0371), (10, 0.0372), (15, 0.0378), (20, 0.0381),
             (30, 0.0379)]


# ----------------------------------------------------------------------
# Zero curve
# ----------------------------------------------------------------------
@dataclass
class ZeroCurve:
    """Continuously compounded zero curve with log-linear DF interpolation.

    Log-linear interpolation on discount factors is equivalent to piecewise
    constant instantaneous forward rates — the standard baseline choice.
    """
    times: np.ndarray   # pillar maturities (years)
    zeros: np.ndarray   # continuously compounded zero rates

    def df(self, t):
        """Discount factor(s) at time t, log-linear in ln(DF)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        log_df_pillars = -self.zeros * self.times
        log_df = np.interp(t, self.times, log_df_pillars)
        # flat-forward extrapolation beyond the last pillar
        beyond = t > self.times[-1]
        if beyond.any():
            fwd_last = (log_df_pillars[-1] - log_df_pillars[-2]) / \
                       (self.times[-1] - self.times[-2])
            log_df[beyond] = log_df_pillars[-1] + fwd_last * (t[beyond] - self.times[-1])
        out = np.exp(log_df)
        return out if out.size > 1 else float(out[0])

    def zero(self, t):
        """Continuously compounded zero rate at time t."""
        t = np.asarray(t, dtype=float)
        return -np.log(self.df(t)) / t

    def fwd(self, t1, t2):
        """Simple forward rate between t1 and t2."""
        return (self.df(t1) / self.df(t2) - 1.0) / (t2 - t1)


def bootstrap(deposits=DEPOSITS, par_swaps=PAR_SWAPS):
    """Bootstrap the zero curve: deposits first, then par swaps in maturity order.

    Deposits: DF(T) = 1 / (1 + r_simple * T).
    Swaps (annual fixed leg): par condition
        S * sum_i DF(t_i) = 1 - DF(T)
    solved pillar by pillar for the last unknown DF, with intermediate
    annual DFs interpolated log-linearly between known pillars — a small
    fixed-point iteration handles the interpolation dependency.
    """
    times, zeros = [], []

    for T, r in sorted(deposits):
        df = 1.0 / (1.0 + r * T)
        times.append(T)
        zeros.append(-np.log(df) / T)

    for T, S in sorted(par_swaps):
        curve = ZeroCurve(np.array(times), np.array(zeros))
        pay_times = np.arange(1.0, T + 0.5)      # annual fixed leg: 1..T
        df_T = curve.df(T)                        # initial guess by extrapolation

        for _ in range(50):
            trial = ZeroCurve(np.append(curve.times, T),
                              np.append(curve.zeros, -np.log(df_T) / T))
            annuity = trial.df(pay_times).sum()
            df_new = (1.0 - S * (annuity - trial.df(T))) / (1.0 + S)
            if abs(df_new - df_T) < 1e-14:
                df_T = df_new
                break
            df_T = df_new

        times.append(T)
        zeros.append(-np.log(df_T) / T)

    return ZeroCurve(np.array(times), np.array(zeros))


# ----------------------------------------------------------------------
# Vanilla interest rate swap
# ----------------------------------------------------------------------
@dataclass
class Swap:
    """Payer swap (pay fixed, receive float), annual fixed leg, unit notional."""
    maturity: float
    fixed_rate: float
    notional: float = 1.0

    def _legs(self, curve):
        pay_times = np.arange(1.0, self.maturity + 0.5)
        dfs = curve.df(pay_times)
        annuity = dfs.sum()
        fixed_leg = self.fixed_rate * annuity
        float_leg = 1.0 - curve.df(self.maturity)
        return fixed_leg, float_leg, annuity

    def npv(self, curve):
        """NPV to the payer: float leg - fixed leg."""
        fixed_leg, float_leg, _ = self._legs(curve)
        return self.notional * (float_leg - fixed_leg)

    def par_rate(self, curve):
        """Fixed rate that sets NPV to zero."""
        _, float_leg, annuity = self._legs(curve)
        return float_leg / annuity

    def dv01(self, curve, bump=1e-4):
        """Parallel DV01: NPV change for a +1bp parallel shift of the zero curve."""
        bumped = ZeroCurve(curve.times, curve.zeros + bump)
        return self.npv(bumped) - self.npv(curve)

    def bucketed_dv01(self, curve, bump=1e-4):
        """Key-rate DV01s: bump one pillar zero rate at a time."""
        base = self.npv(curve)
        out = []
        for i in range(len(curve.times)):
            z = curve.zeros.copy()
            z[i] += bump
            out.append((curve.times[i], self.npv(ZeroCurve(curve.times, z)) - base))
        return out


# ----------------------------------------------------------------------
# Validation and figures
# ----------------------------------------------------------------------
def validate(curve):
    """The curve must reprice its own instruments exactly."""
    for T, r in DEPOSITS:
        df = curve.df(T)
        assert abs(df - 1.0 / (1.0 + r * T)) < 1e-12, f"deposit {T}y misfit"
    for T, S in PAR_SWAPS:
        par = Swap(T, S).par_rate(curve)
        assert abs(par - S) < 1e-10, f"swap {T}y misfit: {par:.8f} vs {S}"
    print("validation OK: all deposits and par swaps repriced exactly")


def make_figures(curve):
    grid = np.linspace(0.25, 30.0, 500)

    # 1) zero + par + forward curves
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(grid, 100 * curve.zero(grid), label="Zero curve (cont. comp.)")
    fwd_1y = [100 * curve.fwd(t, t + 1.0) for t in grid]
    ax.plot(grid, fwd_1y, label="1y forward curve", ls="--")
    swap_T = np.array([T for T, _ in PAR_SWAPS])
    swap_S = np.array([100 * S for _, S in PAR_SWAPS])
    ax.plot(swap_T, swap_S, "o", label="Par swap quotes (inputs)", c="tab:red")
    ax.set_title("Bootstrapped zero curve, 1y forwards and input par swaps")
    ax.set_xlabel("Maturity (years)"); ax.set_ylabel("Rate (%)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("figures/curves.png", dpi=150); plt.close(fig)

    # 2) discount factors
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(grid, curve.df(grid))
    ax.plot(curve.times, curve.df(curve.times), "o", ms=4, c="tab:red",
            label="Pillars")
    ax.set_title("Discount factor curve (log-linear interpolation)")
    ax.set_xlabel("Maturity (years)"); ax.set_ylabel("DF")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("figures/discount_factors.png", dpi=150)
    plt.close(fig)

    # 3) bucketed DV01 of a 10y payer swap
    swap = Swap(maturity=10.0, fixed_rate=0.0372, notional=10_000_000)
    buckets = swap.bucketed_dv01(curve)
    labels = [f"{t:g}y" for t, _ in buckets]
    vals = [v for _, v in buckets]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, vals, color=["tab:blue" if v <= 0 else "tab:orange" for v in vals])
    ax.set_title("Bucketed DV01 — 10y payer swap, $10m notional (+1bp per pillar)")
    ax.set_xlabel("Curve pillar"); ax.set_ylabel("NPV change ($)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig("figures/bucketed_dv01.png", dpi=150)
    plt.close(fig)

    return swap


if __name__ == "__main__":
    curve = bootstrap()
    validate(curve)

    swap = make_figures(curve)
    print(f"\n10y payer swap, fixed {swap.fixed_rate:.4%}, notional ${swap.notional:,.0f}")
    print(f"NPV          : ${swap.npv(curve):,.2f}")
    print(f"Par rate     : {swap.par_rate(curve):.4%}")
    print(f"Parallel DV01: ${swap.dv01(curve):,.2f} per +1bp")
    total_bucketed = sum(v for _, v in swap.bucketed_dv01(curve))
    print(f"Sum of bucketed DV01s: ${total_bucketed:,.2f} (≈ parallel DV01)")
    print("\nFigures saved to figures/")
