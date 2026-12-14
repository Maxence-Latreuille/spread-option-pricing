from spread_options.greeks import first_derivative, second_derivative, cross_derivative

f = lambda x: x**3
g = lambda x, y: x**2 * y**3

print(first_derivative(f, 2))
print(second_derivative(f, 2))
print(cross_derivative(g, 2, 3))