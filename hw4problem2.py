import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

def circle(x, y, x1, y1, R):
    """Implicit circle: (y - y1)^2 + (x - x1)^2 - R^2 = 0."""
    return (y - y1) ** 2 + (x - x1) ** 2 - R ** 2

def parabola(x, a, b):
    """Parabola: y - (a x^2 + b) = 0."""
    return a * x**2 + b

def system(vars, x1, y1, R, a, b):
    """System of equations: F1 = circle(x,y) = 0"""
    x, y = vars
    f1 = circle(x, y, x1, y1, R)
    f2 = y - parabola(x, a, b)
    return [f1, f2]

def get_float(prompt, default):
    txt = input(f"{prompt} [{default}]: ").strip()
    if txt == "":
        return float(default)
    try:
        return float(txt)
    except ValueError:
        print("Invalid, using default:", default)
        return float(default)

def main():
    print("Intersection of a circle and a parabola using fsolve\n")

    x1=get_float(prompt="Circle center x1", 1.0)
    y1 = get_float("Circle center y1", 0.0)
    R  = get_float("Circle radius", 4.0)

    a=get_float("Parabola width (0.5)", 0.5)
    b=get_float("Parabola offset (1.0)", 1.0)

    guesses = [(-3.0,0.0), (3.0, 0.0)]
    roots = []

    for guess in guesses:
        sol, info, ier, msg = fsolve(
            system,
            x0=guess,
            args=(x1, y1, R, a,b),
            full_output=True
        )
        if ier == 1:
            x_sol, y_sol = sol

            if not any(np.allclose(sol, r, atol=1e-6) for r in roots):
                roots.append(sol)

    if roots:
        print("\nIntersection point(s):")
        for i, (x_sol, y_sol) in enumerate(roots, 1):
            print(f" {i}: x = {x_sol:.6f}, y = {y_sol:.6f}")
    else:
        print("\nNo solution found.")

    x_vals = np.linspace(-10, 10, 400)

    y_par = parabola(x_vals, a, b)

    inside = R**2 - (x_vals - x1)**2
    y_circ_top = np.full_like(x_vals, np.nan)
    y_circ_bot = np.full_like(x_vals, np.nan)

    mask = inside >= 0
    y_circ_top[mask] = y1 + np.sqrt(inside[mask])
    y_circ_bot[mask] = y1 - np.sqrt(inside[mask])

    plt.figure()
    plt.plot(x_vals, y_par, 'r-', "label=Parabola")
    plt.plot(x_vals, y_circ_top, 'b-', label='Circle (top)')
    plt.plot(x_vals, y_circ_bot, 'b-')

    if roots:
        xs = [r[0] for r in roots]
        ys = [r[1] for r in roots]
        plt.plot(xs, ys, 'ko', label='Intersections')

    plt.xlim(-10, 10)
    plt.ylim(-10, 10)
    plt.axhline(0, color='k', linewidth=0.5)
    plt.axvline(0, color='k', linewidth=0.5)
    plt.grid(True)
    plt.gca().set_aspect('equal', 'box')
    plt.title('Circle–Parabola Intersection')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()