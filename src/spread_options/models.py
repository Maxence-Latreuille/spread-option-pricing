import numpy as np

# Two ways to simulate the same GBM:
# - terminal prices: S_T in one jump. Enough for European payoffs, much cheaper
# - paths: S_t at every date, step by step. Needed for hedging or path-dependent payoffs.
# Both give the same law for S_T (variances of independent steps add up to sigma^2 * T),
# but not the same numbers: compare them over many scenarios, not path by path.

def terminal_prices_from_shocks(S0, T, r, sigma, Z):
    """Build S_T under the risk-neutral GBM from given standard normal shocks Z."""
    WT = np.sqrt(T) * Z # one shock per scenario covers the whole life: W_T ~ N(0, T)
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * WT) # -sigma^2/2 so that E^Q[S_T] = S0 e^{rT}

def simulate_terminal_prices(S0, T, r, sigma, n_paths=100_000, seed=23):
    """Draw S_T under the risk-neutral Black-Scholes model."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths) # shape (n_paths,): one number per scenario
    return terminal_prices_from_shocks(S0, T, r, sigma, Z)


def gbm_paths_from_shocks(S0, mu, sigma, obs_times, Z):
    """Build GBM paths at the observation dates from given standard normal shocks."""
    obs_times = np.asarray(obs_times, dtype=float)
    dt = np.diff(obs_times, prepend=0) # length of each step; dt = 0 at t = 0, so column 0 is S0
    # one log-return per step and per scenario (dt is broadcast over the rows of Z)
    log_increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    # summing log-returns along time = multiplying returns, so S_t = S0 * exp(cumulative sum)
    return S0 * np.exp(np.cumsum(log_increments, axis=1))

def simulate_gbm_paths(S0, mu, sigma, obs_times, n_paths=100_000, seed=23):
    """Simulate GBM paths with drift mu (mu = r for risk-neutral paths): one row per scenario."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_paths, len(obs_times))) # one shock per scenario and per date
    return gbm_paths_from_shocks(S0, mu, sigma, obs_times, Z)

def simulate_bivariate_gbm_paths(S1_0, S2_0, mu, sigma1, sigma2, rho, obs_times, n_paths=100_000, seed=23):
    """Simulate two correlated GBM paths (same drift mu): returns (S1, S2), one row per scenario."""
    rng = np.random.default_rng(seed)
    shape = (n_paths, len(obs_times))
    Z1 = rng.standard_normal(shape) # shocks of asset 1
    Z_indep = rng.standard_normal(shape) # shocks independent of Z1
    # mix: keeps variance 1 (rho^2 + 1 - rho^2) and gives corr(Z1, Z2) = rho
    Z2 = rho * Z1 + np.sqrt(1 - rho**2) * Z_indep
    S1 = gbm_paths_from_shocks(S1_0, mu, sigma1, obs_times, Z1) # each leg is the usual GBM
    S2 = gbm_paths_from_shocks(S2_0, mu, sigma2, obs_times, Z2)
    return S1, S2


# Bachelier model

def bachelier_terminal_prices_from_shocks(S0, T, mu, sigma, Z):
    """Build terminal prices under the Bachelier model from given shocks."""
    St = S0 + mu*T + sigma*np.sqrt(T)*Z
    return St


def simulate_bachelier_terminal_prices(S0, T, mu, sigma, n_paths=100_000, seed=23):
    """Draw terminal prices under the Bachelier model."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    return bachelier_terminal_prices_from_shocks(S0, T, mu, sigma, Z)


def bachelier_paths_from_shocks(S0, mu, sigma, obs_times, Z):
    """Build Bachelier paths at the observation dates from given shocks."""
    dt = np.diff(obs_times, prepend=0) # length of each step, counted from t = 0 (as in the GBM)
    increments = mu * dt + sigma * np.sqrt(dt) * Z # moves in $, one per step and per scenario
    return S0 + np.cumsum(increments, axis=1) # add the moves along time


def simulate_bachelier_paths(S0, mu, sigma, obs_times, n_paths=100_000, seed=23):
    """Simulate Bachelier paths with drift mu: one row per scenario."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_paths, len(obs_times)))
    return bachelier_paths_from_shocks(S0, mu, sigma, obs_times, Z)


def simulate_bivariate_bachelier_paths(S1_0, S2_0, mu, sigma1, sigma2, rho, obs_times, n_paths=100_000, seed=23):
    """Simulate two correlated Bachelier paths."""
    rng = np.random.default_rng(seed)
    shape = (n_paths, len(obs_times))

    Z1 = rng.standard_normal(shape) # shocks of asset 1
    Z_indep = rng.standard_normal(shape) # shocks independent of Z1

    # mix: keeps variance 1 and gives corr(Z1, Z2) = rho
    Z2 = rho * Z1 + np.sqrt(1 - rho**2) * Z_indep

    S1 = bachelier_paths_from_shocks(S1_0, mu, sigma1, obs_times, Z1)
    S2 = bachelier_paths_from_shocks(S2_0, mu, sigma2, obs_times, Z2)

    return S1, S2


# Heston model

def heston_paths_from_shocks(S0, mu, v0, kappa, theta, xi, obs_times, Z_S, Z_v):
    """Build Heston paths from given correlated normal shocks (needs small steps: v is frozen during a step)."""
    dt = np.diff(obs_times, prepend=0) # length of each step, counted from t = 0 (as in the GBM)
    St = np.zeros(Z_S.shape)
    vt = np.zeros(Z_v.shape)
    S, v = S0, v0 # values at t = 0, before the first step

    for i in range(len(dt)):
        v_pos = np.maximum(v, 0) # the variance can go slightly below 0: use 0 instead
        S = S * np.exp((mu - v_pos / 2) * dt[i] + np.sqrt(v_pos * dt[i]) * Z_S[:, i])
        v = v + kappa * (theta - v_pos) * dt[i] + xi * np.sqrt(v_pos * dt[i]) * Z_v[:, i]
        St[:, i], vt[:, i] = S, v

    return St, vt


def simulate_heston_paths(S0, mu, v0, kappa, theta, xi, rho_sv, obs_times, n_paths=100_000, seed=23):
    """Simulate asset and variance paths under the Heston model."""
    rng = np.random.default_rng(seed)
    shape = (n_paths, len(obs_times))

    Z_S = rng.standard_normal(shape) # price shocks
    Z_indep = rng.standard_normal(shape) # shocks independent of Z_S

    # mix: keeps variance 1 and gives corr(Z_S, Z_v) = rho_sv
    Z_v = rho_sv * Z_S + np.sqrt(1 - rho_sv**2) * Z_indep

    return heston_paths_from_shocks(S0, mu, v0, kappa, theta, xi, obs_times, Z_S, Z_v)


def simulate_heston_terminal_prices(S0, T, mu, v0, kappa, theta, xi, rho_sv, n_steps=252, n_paths=100_000, seed=23):
    """Simulate terminal asset prices under the Heston model."""
    obs_times = np.linspace(0, T, n_steps + 1)
    St, vt = simulate_heston_paths(S0, mu, v0, kappa, theta, xi, rho_sv, obs_times, n_paths, seed)
    return St[:, -1]


def simulate_bivariate_heston_paths(S1_0, S2_0, mu, v01, kappa1, theta1, xi1, v02, kappa2, theta2, xi2, rho_s1s2, rho_s1v1, rho_s2v2, rho_s1v2, rho_s2v1, rho_v1v2, obs_times, n_paths=100_000, seed=23):
    """Simulate two correlated assets under the Heston model."""
    # Build the correlation matrix for the four Brownian motions
    R = np.array([
    [1, rho_s1s2, rho_s1v1, rho_s1v2],
    [rho_s1s2, 1, rho_s2v1, rho_s2v2],
    [rho_s1v1, rho_s2v1, 1, rho_v1v2],
    [rho_s1v2, rho_s2v2, rho_v1v2, 1]])

    # Cholesky decomposition: R = L @ L.T
    L = np.linalg.cholesky(R)

    # Generate independent standard normal shocks
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((4, n_paths, len(obs_times)))

    # Build correlated shocks
    Z_corr = np.einsum("ij,jkl->ikl", L, Z)
    Z_S1, Z_S2, Z_v1, Z_v2 = Z_corr

    # Simulate each asset and its variance
    S1, v1 = heston_paths_from_shocks(S1_0, mu, v01, kappa1, theta1, xi1, obs_times, Z_S1, Z_v1)
    S2, v2 = heston_paths_from_shocks(S2_0, mu, v02, kappa2, theta2, xi2, obs_times, Z_S2, Z_v2)
    return S1, S2, v1, v2


# Merton Model

def merton_terminal_prices_from_shocks(S0, T, mu, sigma, lambda_j, mu_j, sigma_j, Z, N, Z_j):
    """Build terminal prices under the Merton model from given shocks."""
    kappa = np.exp(mu_j+(1/2)*sigma_j**2)-1
    J = N*mu_j + sigma_j*np.sqrt(N)*Z_j
    return S0*np.exp((mu-lambda_j*kappa-(1/2)*sigma**2)*T+sigma*np.sqrt(T)*Z+J)
    

def simulate_merton_terminal_prices(S0, T, mu, sigma, lambda_j, mu_j, sigma_j, n_paths=100_000, seed=23):
    """Draw terminal prices under the Merton model."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    Z_j = rng.standard_normal(n_paths)
    N = rng.poisson(lambda_j * T, n_paths)
    return merton_terminal_prices_from_shocks(S0, T, mu, sigma, lambda_j, mu_j, sigma_j, Z, N, Z_j)


def merton_paths_from_shocks(S0, mu, sigma, lambda_j, mu_j, sigma_j, obs_times, Z, N, Z_j):
    """Build Merton paths at the observation dates from given shocks."""
    dt = np.diff(obs_times, prepend=0) # length of each step, counted from t = 0 (as in the GBM)
    St = np.zeros(Z.shape)
    S = S0 # value at t = 0, before the first step

    for i in range(len(dt)):
        S = merton_terminal_prices_from_shocks(S, dt[i], mu, sigma, lambda_j, mu_j, sigma_j, Z[:, i], N[:, i], Z_j[:, i])
        St[:, i] = S

    return St


def simulate_merton_paths(S0, mu, sigma, lambda_j, mu_j, sigma_j, obs_times, n_paths=100_000, seed=23):
    """Simulate Merton paths: one row per scenario."""
    rng = np.random.default_rng(seed)
    shape = (n_paths, len(obs_times))
    dt = np.diff(obs_times, prepend=0)
    
    Z = rng.standard_normal(shape) # Brownian shocks
    Z_j = rng.standard_normal(shape) # jump size shocks
    N = rng.poisson(lambda_j * dt, shape) # number of jumps per interval
    return merton_paths_from_shocks(S0, mu, sigma, lambda_j, mu_j, sigma_j, obs_times, Z, N, Z_j)


def simulate_bivariate_merton_paths(S1_0, S2_0, mu,sigma1, sigma2, lambda_j1, mu_j1, sigma_j1, lambda_j2, mu_j2, sigma_j2, rho, obs_times, n_paths=100_000, seed=23):
    """Simulate two correlated assets under the Merton model."""
    rng = np.random.default_rng(seed)
    shape = (n_paths, len(obs_times))
    dt = np.diff(obs_times, prepend=0)

    # Correlated Brownian shocks
    Z1 = rng.standard_normal(shape)
    Z_indep = rng.standard_normal(shape) 
    Z2 = rho * Z1 + np.sqrt(1 - rho**2) * Z_indep

    # Independent jump size shocks
    Z_j1 = rng.standard_normal(shape)
    Z_j2 = rng.standard_normal(shape)

    # Independent jump counts
    N_1 = rng.poisson(lambda_j1 * dt, shape)
    N_2 = rng.poisson(lambda_j2 * dt, shape) 

    # Simulate both assets
    S1 = merton_paths_from_shocks(S1_0, mu, sigma1, lambda_j1, mu_j1, sigma_j1, obs_times, Z1, N_1, Z_j1)
    S2 = merton_paths_from_shocks(S2_0, mu, sigma2, lambda_j2, mu_j2, sigma_j2, obs_times, Z2, N_2, Z_j2)
    return S1, S2