import numpy as np
import pickle
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from truth_model_model import (
    HullSettings,
    design_bounds,
    baseline_design,
    hull_sections,
    unpack_design,
    section_shape,
)


class RBFWrapper:
    def __init__(self, resistance_model, volume_model):
        self.sm_R, self.yR_mu, self.yR_sig = resistance_model
        self.sm_V, self.yV_mu, self.yV_sig = volume_model

    def predict_resistance(self, x):
        x = np.asarray(x, dtype=float).reshape(1, -1)
        ys = self.sm_R.predict_values(x)
        y = ys[0, 0] * self.yR_sig[0] + self.yR_mu[0]
        return float(y)

    def predict_volume(self, x):
        x = np.asarray(x, dtype=float).reshape(1, -1)
        ys = self.sm_V.predict_values(x)
        y = ys[0, 0] * self.yV_sig[0] + self.yV_mu[0]
        return float(y)


def plot_hull_views(z, settings):
    xhat, half_beam, draft = hull_sections(z, settings)
    x = xhat * settings.L

    _, _, beta, lam, p = unpack_design(z, settings)

    deck = np.zeros_like(x)
    keel = -draft

    idx = np.argmax(half_beam)
    b_mid = half_beam[idx]
    t_mid = draft[idx]

    y_mid = np.linspace(-b_mid, b_mid, 400)
    zsec_mid = section_shape(y_mid, b_mid, t_mid, beta, lam, p)

    y_port = half_beam
    y_starboard = -half_beam

    fig, ax = plt.subplots(1, 2, figsize=(18, 5.5))

    ax[0].plot(x, deck, linewidth=2, label="Deck / Waterline")
    ax[0].plot(x, keel, linewidth=2, label="Keel")
    ax[0].fill_between(x, keel, deck, alpha=0.30)
    ax[0].set_title("Side View")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("z [m]")
    ax[0].axis("equal")
    ax[0].grid(True)
    ax[0].legend()


    ax[1].plot(y_mid, zsec_mid, linewidth=2, label="Section")
    ax[1].plot(y_mid, np.zeros_like(y_mid), "--", linewidth=1, label="Waterline")
    ax[1].fill_between(y_mid, zsec_mid, 0.0, alpha=0.30)
    ax[1].set_title(f"Front View (x = {x[idx]:.2f} m)")
    ax[1].set_xlabel("y [m]")
    ax[1].set_ylabel("z [m]")
    ax[1].axis("equal")
    ax[1].grid(True)
    ax[1].legend()

    plt.tight_layout()
    plt.show()


def print_results(x_best, wrapper, settings):
    print("\nOptimization complete")
    print("-" * 60)
    print("Best design vector:")
    print(x_best)

    resistance = wrapper.predict_resistance(x_best)
    volume = wrapper.predict_volume(x_best)
    vol_err = volume - settings.target_volume

    print(f"\nPredicted resistance: {resistance:.6f}")
    print(f"Predicted volume:     {volume:.6f}")
    print(f"Target volume:        {settings.target_volume:.6f}")
    print(f"Volume error:         {vol_err:.6f}")

    _, _, beta, lam, p = unpack_design(x_best, settings)
    print(f"Section beta:         {beta:.6f}")
    print(f"Section lam:          {lam:.6f}")
    print(f"Section p:            {p:.6f}")


def make_cobyla_constraints(lb, ub, settings, wrapper, volume_tol=1e-3):
    constraints = []

    # Bound constraints for COBYLA: g(x) >= 0
    for i in range(len(lb)):
        constraints.append({
            "type": "ineq",
            "fun": lambda x, i=i: x[i] - lb[i],
        })
        constraints.append({
            "type": "ineq",
            "fun": lambda x, i=i: ub[i] - x[i],
        })

    # Approximate equality constraint on volume using two inequalities
    constraints.append({
        "type": "ineq",
        "fun": lambda x: volume_tol - abs(wrapper.predict_volume(x) - settings.target_volume),
    })

    return constraints


def optimize_with_cobyla(wrapper, settings):
    lb, ub = design_bounds(settings)
    x0 = baseline_design(settings)

    constraints = make_cobyla_constraints(lb, ub, settings, wrapper, volume_tol=1e-3)

    iteration_data = {"k": 0}

    def callback(xk):
        iteration_data["k"] += 1
        if iteration_data["k"] % 10 == 0:
            r = wrapper.predict_resistance(xk)
            v = wrapper.predict_volume(xk)
            print(
                f"Iter {iteration_data['k']:4d} | "
                f"R = {r:12.6f} | "
                f"V = {v:10.6f} | "
                f"dV = {v - settings.target_volume:+.6f}"
            )

    result = minimize(
        fun=wrapper.predict_resistance,
        x0=x0,
        method="COBYLA",
        constraints=constraints,
        callback=callback,
        options={
            "maxiter": 1000,
            "rhobeg": 0.15,
            "tol": 1e-5,
            "disp": True,
            "catol": 1e-4,
        },
    )

    return result


def main():
    settings = HullSettings(
        n_beam_cp=4,
        n_draft_cp=4,
        L=30.0,
        V_ship=6.0,
        target_volume=280.0,
    )

    with open("rbf_resistance.pkl", "rb") as f:
        resistance_model = pickle.load(f)

    with open("rbf_volume.pkl", "rb") as f:
        volume_model = pickle.load(f)

    wrapper = RBFWrapper(resistance_model, volume_model)

    result = optimize_with_cobyla(wrapper, settings)

    print("\nSciPy COBYLA message:")
    print(result.message)
    print(f"Success: {result.success}")
    print(f"Function evaluations: {result.nfev}")

    x_best = np.asarray(result.x, dtype=float)
    print_results(x_best, wrapper, settings)
    plot_hull_views(x_best, settings)


if __name__ == "__main__":
    main()
