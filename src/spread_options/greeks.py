def first_derivative(f, x, h=0.01):
    """Slope of f at x (delta if f is a price and x the spot)."""
    return (f(x + h) - f(x - h)) / (2 * h) # the two points are 2h apart


def second_derivative(f, x, h=0.01):
    """Curvature of f at x (gamma if f is a price and x the spot)."""
    return (f(x + h) - 2 * f(x) + f(x - h)) / h**2 # slope on the right minus slope on the left, over h


def cross_derivative(f, x, y, h=0.01):
    """How the slope in x changes when y moves (cross gamma if f is a spread price)."""
    slope_up = (f(x + h, y + h) - f(x - h, y + h)) / (2 * h) # slope in x, y bumped up
    slope_down = (f(x + h, y - h) - f(x - h, y - h)) / (2 * h) # slope in x, y bumped down
    return (slope_up - slope_down) / (2 * h)