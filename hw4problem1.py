import sys
import numpy as np
from scipy.integrate import quad
from scypy.optimize import fsolve
from math import log, sqrt, exp, pi

def lognormal_pdf(D, mu, sigma):
    """Standard log-normal PDF over (0,infinity)."""
    if D<= 0:
        return 0.0
    return (1.0 / (D * sigma * sqrt(2.0 * pi))
            * np.exp(-(np.log(D) - mu) ** 2 / (2.0 * sigma ** 2)))


def truncated_lognormal_norm(mu, sigma, Dmin, Dmax) :
    """Normalizing constant Z = ∫_{Dmin}^{Dmax} f(D) dD using quad."""
    Z, _ = quad(lognormal_pdf, Dmin, Dmax, args=(mu, sigma))
    return Z

def truncated_lognormal_norm(mu, sigma, Dmin, Dmax, Z=None) :
    """Truncated log-normal PDF on [Dmin, Dmax]."""

    if D < Dmin or D > Dmax:
        return 0.0
    if Z is None:
        Z = truncated_lognormal_norm(mu, sigma, Dmin, Dmax)
    return lognormal_pdf(D, mu, sigma) / Z

def truncated_lognormal_mean(mu, sigma, Dmin, Dmax) :
    """Mean of truncated log-normal using quad. E[D | Dmin ≤ D ≤ Dmax] = ∫ D f_trunc(D) dD."""
    Z = truncated_lognormal_norm(mu, sigma, Dmin, Dmax)

    def integrand(D) :
        return D * lognormal_pdf(D, mu, sigma)

    num, _ = quad(integrand, Dmin, Dmax)
    return num/Z

def truncated_lognormal_variance(mu, sigma, Dmin, Dmax) :
    """Variance of truncated log-normal using quad. Var = E[D^2] - (E[D])^2."""
    Z = truncated_lognormal_norm(mu, sigma, Dmin, Dmax)
    m = truncated_lognormal_mean(mu, sigma, Dmin, Dmax)

    def integrand(D) :
        return D ** 2 * lognormal_pdf(D, mu, sigma)

    num2, _ = quad(integrand, Dmin, Dmax)
    e2 = num2 / Z
    return e2 - m**2

def solve_mu_for_trunc_mean(target_mean, sigma, Dmin, Dmax, mu_guess=0.0) :
    """Example: given target mean of truncated distribution, solve for mu using fsolve. This replaces a custom Secant root_finder."""

    def equation(mu_scalar) :
        mu=float(mu_scalar)
        m_trunc = truncated_lognormal_mean(mu, sigma, Dmin, Dmax)
        return m_trunc - target_mean

    mu_solution, = fsolve(equation, x0=mu_guess)
    return mu_solution

def sample_truncated_lognormal(mu, sigma, Dmin, Dmax, N, rng=None) :
    """Simple accept_reject sampler from truncated log-normal. Draw from log_normal and keep only values in [Dmin, Dmax]."""
    if rng is None:
        rng = np.random.default_rng()

    sample = []
    # The acceptance rate is P(Dmin ≤ D ≤ Dmax); for typical gravel parameters this is not extremely small.
    while len(sample) < N :
        # Draw in log-space N(μ, σ) and exponentiate.
        D_candidate = np.exp(rng.normal(loc=mu, scale=signal))
        if Dmin <= D_candidate <= Dmax :
            samples.append(D_candidate)
    return np.array(samples)

def get_float(prompt, default):
    """Prompt user for a float with a default."""
    txt = input(f"{prompt} (default: {default})").strip()
    if txt == "":
        return float(default)
    try:
        return float(txt)
    except ValueError:
        print("Invalid input; using default:", default)
        return float(default)

def main():
    print("Industrial-scale gravel sieving simulation (truncated log-normal)")
    print("Assume: ln(D) ~ N(mu, sigma^2); screens impose Dmin <= D <= Dmax.")
    print()

    mu = get_float("Enter μ = mean of ln(D)", 0.0)
    sigma = get_float("Enter σ = std. dev. of ln(D)", 0.5)
    Dmin = get_float("Enter Dmin (lower screen aperture)", 0.5)
    Dmax = get_float("Enter Dmax (upper screen aperture)", 5.0)

    if Dmin <= 0 or Dmax <= 0 or Dmin >= Dmax:
        print("Error: must have 0 < Dmin < Dmax.")
        sys.exit(1)

    t_mean = truncated_lognormal_mean(mu, sigma, Dmin, Dmax)
    t_var = truncated_lognormal_variance(mu, sigma, Dmin, Dmax)
    print("/nTheoretical truncated distribution properties (via quad):")
    print(f" E[D | {Dmin} ≤ D ≤ {Dmax}] ≈ {t_mean:.5f}")
    print(f" Var[D | {Dmin} ≤ D ≤ {Dmax}] ≈ {t_var:.5f}")
    print()

    #Simulation parameters
    num_samples = 11
    N = 100

    sample_means = np.zeros(num_samples)
    sample_vars = np.zeros(num_samples)

    rng = np.random.default_rng()

    print(f"Generating {num_samples} samples of N={N} rocks...")
    print("Sample\tMean(D̅)\t\tVariance(S²)")
    for i in range(num_samples) :
        sample = sample_truncated_lognormal(mu, sigma, Dmin, Dmax, N, rng=rng)
        D_bar = np.mean(sample)
        S2 = np.var(sample, ddof=1)
        sample_means[i] = D_bar
        sample_vars[i] = S2
        print(f"{i+1:2d}\t{D_bar:10.6f}\t{S2:10.6f}")

    mean_of_means = np.mean(sample_means)
    var_of_means = np.var(sample_means, ddof=1)

    print("\nSampling distribution of the sample mean (over 11 samples):")
    print(f" Mean of sample means ≈ {mean_of_means:.6f}")
    print(f" Variance of sample means ≈ {var_of_means:.6f}")

    use_fsolve_demo = input("\nDemo fsolve: solve for μ that gives this truncated mean? [y/N]: "
    ).strip().lower()

    if use_fsolve_demo == "y" :
        mu_solved = solve_mu_for_trunc_mean(target_mean=mean_of_means,
                                            sigma=sigma,
                                            Dmin=Dmin,
                                            Dmax=Dmax
                                            mu_guess=mu)
        print(f" Solved μ (using fsolve) ≈ {mu_solved:.6f}")

if __name__ == "__main__":
    main()