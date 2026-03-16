import numpy as np
import pickle
import matplotlib.pyplot as plt
import modopt as mo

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


def make_problem(wrapper, settings):
    lb, ub = design_bounds(settings)
    x0 = baseline_design(settings)

    def obj(x):
        return wrapper.predict_resistance(x)

    def grad(x):
        return wrapper.grad_fd(wrapper.predict_resistance, x)

    def con(x):
        return np.array([wrapper.predict_volume(x) - settings.target_volume])

    def jac(x):
        return wrapper.grad_fd(wrapper.predict_volume, x).reshape(1, -1)

    prob = mo.ProblemLite(
        x0=x0,
        name="hull_rbf_problem",
        obj=obj,
        grad=grad,
        con=con,
        jac=jac,
        xl=lb,
        xu=ub,
        cl=np.array([0.0]),
        cu=np.array([0.0]),
    )

    return prob


def plot_hull_views(z, settings):
    xhat, half_beam, draft = hull_sections(z, settings)
    x = xhat * settings.L

    beam_cp, draft_cp, beta, lam, p = unpack_design(z, settings)

    # Side view
    deck = np.zeros_like(x)
    keel = -draft

    # Front section at max beam station
    idx = np.argmax(half_beam)
    b_mid = half_beam[idx]
    t_mid = draft[idx]

    y_mid = np.linspace(-b_mid, b_mid, 400)
    zsec_mid = section_shape(y_mid, b_mid, t_mid, beta, lam, p)

    # Top view outline
    y_port = half_beam
    y_star = -half_beam

    fig, ax = plt.subplots(1, 2, figsize=(18, 5.5))

    # -------------------------
    # Side view
    # -------------------------
    ax[0].plot(x, deck, linewidth=2, label="Deck / Waterline")
    ax[0].plot(x, keel, linewidth=2, label="Keel")
    ax[0].fill_between(x, keel, deck, alpha=0.30)
    ax[0].set_title("Side View")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("z [m]")
    ax[0].axis("equal")
    ax[0].grid(True)
    ax[0].legend()

    # -------------------------
    # Front view
    # -------------------------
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
    print("-" * 50)
    print("Best design vector:")
    print(x_best)
    print(f"\nPredicted resistance: {wrapper.predict_resistance(x_best):.6f}")
    print(f"Predicted volume:     {wrapper.predict_volume(x_best):.6f}")
    print(f"Target volume:        {settings.target_volume:.6f}")

    _, _, beta, lam, p = unpack_design(x_best, settings)
    print(f"Section beta:         {beta:.6f}")
    print(f"Section lam:          {lam:.6f}")
    print(f"Section p:            {p:.6f}")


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

    prob = make_problem(wrapper, settings)

    optimizer = mo.SLSQP(
        prob,
        solver_options={"maxiter": 200, "ftol": 1e-8},
        turn_off_outputs=True,
    )
    optimizer.solve()
    results = optimizer.results

    x_best = np.array(results.get("x", results.get("x_star")))
    print_results(x_best, wrapper, settings)

    plot_hull_views(x_best, settings)


if __name__ == "__main__":
    main()