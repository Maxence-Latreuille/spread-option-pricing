import numpy as np

from spread_options.models import (
    terminal_prices_from_shocks, simulate_terminal_prices, gbm_paths_from_shocks,
    bachelier_terminal_prices_from_shocks, simulate_bachelier_terminal_prices,
    heston_paths_from_shocks, simulate_heston_terminal_prices, simulate_bivariate_heston_paths,
    merton_terminal_prices_from_shocks, simulate_merton_terminal_prices,
    merton_paths_from_shocks, simulate_merton_paths, simulate_bivariate_merton_paths
)


# GBM

def test_terminal_prices_match_hand_calculation():
    Z = np.array([-0.4, 0.0, 1.0])
    ST = terminal_prices_from_shocks(100, 1.0, 0.03, 0.2, Z)
    expected = np.array([93.24, 101.01, 123.37])
    assert np.allclose(ST, expected, atol=1e-2)


def test_discounted_mean_equals_spot():
    S0, T, r = 100, 1.0, 0.03
    ST = simulate_terminal_prices(S0, T, r, sigma=0.2)
    discounted = np.exp(-r * T) * ST
    std_error = discounted.std(ddof=1) / np.sqrt(len(ST))
    assert abs(discounted.mean() - S0) < 3 * std_error # E^Q[S_T] = S0 e^{rT}


def test_gbm_paths_match_hand_calculation():
    # 2 scenarios, 3 dates (0, 6 months, 1 year): same numbers as the hand example
    Z = np.array([[0.5, 1.0, -0.5], [-1.2, 0.3, 0.8]])
    paths = gbm_paths_from_shocks(100.0, 0.03, 0.2, [0, 0.5, 1], Z)
    expected = np.array([[100, 115.77, 108.41], [100, 104.86, 118.01]])
    assert np.allclose(paths, expected, atol=1e-2)


def test_one_step_path_equals_terminal_price():
    # with a single date T, the path method is exactly the one-jump method
    Z = np.array([-0.4, 0.0, 1.0])
    path_end = gbm_paths_from_shocks(100.0, 0.03, 0.2, [1.0], Z.reshape(-1, 1))[:, -1]
    ST = terminal_prices_from_shocks(100.0, 1.0, 0.03, 0.2, Z)
    assert np.allclose(path_end, ST)



# Bachelier

def test_bachelier_terminal_prices_match_hand_calculation():
    Z = np.array([-0.4, 0.0, 1.0])
    ST = bachelier_terminal_prices_from_shocks(100, 1.0, 0.0, 20.0, Z)
    expected = np.array([92.0, 100.0, 120.0])
    assert np.allclose(ST, expected, atol=1e-2)


def test_bachelier_mean_equals_expected_price():
    S0, T, mu = 100, 1.0, 0.0
    ST = simulate_bachelier_terminal_prices(S0, T, mu, sigma=20.0)
    std_error = ST.std(ddof=1) / np.sqrt(len(ST))
    assert abs(ST.mean() - (S0 + mu * T)) < 3 * std_error


# Heston

def test_heston_matches_gbm_with_constant_variance():
    S0, mu, sigma = 100, 0.03, 0.2
    obs_times = np.array([0.0, 0.5, 1.0])
    Z = np.array([[0.0, -0.4, 1.0]])

    # Constant variance: xi = 0 and v0 = theta = sigma**2
    St, vt = heston_paths_from_shocks(S0, mu, sigma**2, 2.0, sigma**2, 0.0, obs_times, Z, Z)
    expected = gbm_paths_from_shocks(S0, mu, sigma, obs_times, Z)

    assert np.allclose(St, expected)
    assert np.allclose(vt, sigma**2)


def test_heston_discounted_mean_equals_spot():
    S0, T, r = 100, 1.0, 0.03
    ST = simulate_heston_terminal_prices(S0, T, r, v0=0.04, kappa=2.0, theta=0.04,
                                        xi=0.3, rho_sv=-0.5, n_steps=64, n_paths=20_000)
    discounted = np.exp(-r * T) * ST
    std_error = discounted.std(ddof=1) / np.sqrt(len(ST))
    assert abs(discounted.mean() - S0) < 3 * std_error


def test_bivariate_heston_correlations():
    obs_times = np.array([0.0, 0.01])

    S1, S2, v1, v2 = simulate_bivariate_heston_paths(
        100, 100, 0.03,
        0.04, 2.0, 0.04, 0.3,
        0.04, 2.0, 0.04, 0.3,
        0.4, -0.3, -0.2, 0.1, -0.1, 0.2,
        obs_times, n_paths=20_000
    )

    actual = np.corrcoef([np.log(S1[:, -1] / 100), np.log(S2[:, -1] / 100),
                          v1[:, -1], v2[:, -1]])

    expected = np.array([
        [1.0, 0.4, -0.3, 0.1],
        [0.4, 1.0, -0.1, -0.2],
        [-0.3, -0.1, 1.0, 0.2],
        [0.1, -0.2, 0.2, 1.0]
    ])

    assert np.allclose(actual, expected, atol=0.03)


# Merton

def test_merton_terminal_prices_match_hand_calculation():
    Z = np.array([-0.4, 0.0, 1.0])
    N = np.array([0, 1, 2])
    Z_j = np.array([0.0, 0.5, -0.5])
    ST = merton_terminal_prices_from_shocks(100, 1.0, 0.03, 0.2, 2.0, -0.1, 0.15, Z, N, Z_j)
    expected = np.array([110.50, 116.75, 107.66])
    assert np.allclose(ST, expected, atol=1e-2)


def test_merton_matches_gbm_without_jumps():
    S0, mu, sigma = 100, 0.03, 0.2
    obs_times = np.array([0.0, 0.5, 1.0])
    Z = np.array([[0.0, -0.4, 1.0]])
    N = np.zeros_like(Z)
    Z_j = np.zeros_like(Z)

    # Without jumps, Merton reduces to GBM
    St = merton_paths_from_shocks(S0, mu, sigma, 0.0, -0.1, 0.15, obs_times, Z, N, Z_j)
    expected = gbm_paths_from_shocks(S0, mu, sigma, obs_times, Z)
    assert np.allclose(St, expected)


def test_merton_discounted_mean_equals_spot():
    S0, T, r = 100, 1.0, 0.03
    ST = simulate_merton_terminal_prices(S0, T, r, sigma=0.2, lambda_j=2.0,
                                        mu_j=-0.1, sigma_j=0.15, n_paths=20_000)
    discounted = np.exp(-r * T) * ST
    std_error = discounted.std(ddof=1) / np.sqrt(len(ST))
    assert abs(discounted.mean() - S0) < 3 * std_error


def test_merton_jump_counts_match_expected_mean():
    obs_times = np.array([0.0, 0.25, 0.5, 1.0])
    dt = np.diff(obs_times)
    lambda_j = 4.0
    mu_j = np.log(1.1)

    # No Brownian diffusion and constant jump size
    St = simulate_merton_paths(100, 0.0, 0.0, lambda_j, mu_j, 0.0, obs_times, n_paths=20_000)

    kappa = np.exp(mu_j) - 1
    log_returns = np.diff(np.log(St), axis=1)
    N = (log_returns + lambda_j * kappa * dt) / mu_j

    assert np.allclose(N.mean(axis=0), lambda_j * dt, atol=0.05)


def test_bivariate_merton_correlation():
    obs_times = np.array([0.0, 1.0])
    rho = 0.6
    sigma = 0.2
    lambda_j, mu_j, sigma_j = 2.0, -0.1, 0.1

    S1, S2 = simulate_bivariate_merton_paths(
        100, 100, 0.03, sigma, sigma,
        lambda_j, mu_j, sigma_j,
        lambda_j, mu_j, sigma_j,
        rho, obs_times, n_paths=20_000
    )

    actual = np.corrcoef(np.log(S1[:, -1] / 100), np.log(S2[:, -1] / 100))[0, 1]

    # Independent jumps reduce the correlation of log returns
    expected = rho * sigma**2 / (sigma**2 + lambda_j * (mu_j**2 + sigma_j**2))

    assert np.isclose(actual, expected, atol=0.03)