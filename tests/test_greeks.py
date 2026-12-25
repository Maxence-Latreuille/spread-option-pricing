from spread_options.greeks import first_derivative, second_derivative, cross_derivative


def test_finite_differences_match_hand_derivatives():
    # 1. one variable: f(x) = x^3, so f'(x) = 3x^2 and f''(x) = 6x, both equal to 12 at x = 2
    f = lambda x: x**3
    assert abs(first_derivative(f, 2) - 12) < 1e-3 # 12.0001
    assert abs(second_derivative(f, 2) - 12) < 1e-3 # 12.0000
    # 2. two variables: g(x, y) = x^2 y^3, so d2g/dxdy = 2x * 3y^2 = 4 * 27 = 108 at (2, 3)
    g = lambda x, y: x**2 * y**3
    assert abs(cross_derivative(g, 2, 3) - 108) < 1e-3 # 108.0004