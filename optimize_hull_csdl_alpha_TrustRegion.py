import numpy as np
import pickle
import matplotlib.pyplot as plt
from scipy.optimize import minimize, Bounds, NonlinearConstraint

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

    def grad_fd(self, fun, x, h=1e-6):
        x = np.asarray(x, dtype=float).copy()
        g = np.zeros_like(x)
        f0 = fun(x)

        for i in range(len(x)):
            xp = x.copy()
            xp[i] += h
            g[i] = (fun(xp) - f0) / h

        return g


class OptimizationLogger:
    def __init__(self, wrapper, settings):
        self.wrapper = wrapper
        self.settings = settings
        self.it = 0

    def __call__(self, xk, state=None):
        self.it += 1
        obj = self.wrapper.predict_resistance(xk)
        vol_err = self.wrapper.predict_volume(xk) - self.settings.target_volume
        print(
            f"iter={self.it:03d} | Rt={obj:12.6f} | volume error={vol_err: .6e}"
        )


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


def print_results(x_best, wrapper, settings, result):
    print("\nOptimization complete")
    print("-" * 60)
    print(f"Success:              {result.success}")
    print(f"Message:              {result.message}")
    print(f"Iterations:           {result.nit}")
    print("Best design vector:")
    print(x_best)
    print(f"\nPredicted resistance: {wrapper.predict_resistance(x_best):.6f}")
    print(f"Predicted volume:     {wrapper.predict_volume(x_best):.6f}")
    print(f"Target volume:        {settings.target_volume:.6f}")

    _, _, beta, lam, p = unpack_design(x_best, settings)
    print(f"Section beta:         {beta:.6f}")
    print(f"Section lam:          {lam:.6f}")
    print(f"Section p:            {p:.6f}")


def optimize_with_trust_constr(wrapper, settings):
    lb, ub = design_bounds(settings)
    x0 = baseline_design(settings)

    bounds = Bounds(lb, ub)

    def obj(x):
        return wrapper.predict_resistance(x)

    def grad(x):
        return wrapper.grad_fd(wrapper.predict_resistance, x)

    def vol_fun(x):
        return wrapper.predict_volume(x) - settings.target_volume

    def vol_jac(x):
        return wrapper.grad_fd(wrapper.predict_volume, x).reshape(1, -1)

    vol_constraint = NonlinearConstraint(vol_fun, 0.0, 0.0, jac=vol_jac)

    logger = OptimizationLogger(wrapper, settings)

    result = minimize(
        fun=obj,
        x0=x0,
        method="trust-constr",
        jac=grad,
        bounds=bounds,
        constraints=[vol_constraint],
        callback=logger,
        options={
            "maxiter": 300,
            "verbose": 2,
            "gtol": 1e-8,
            "xtol": 1e-8,
            "barrier_tol": 1e-8,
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

    result = optimize_with_trust_constr(wrapper, settings)
    x_best = np.array(result.x, dtype=float)

    print_results(x_best, wrapper, settings, result)
    plot_hull_views(x_best, settings)


if __name__ == "__main__":
    main()
