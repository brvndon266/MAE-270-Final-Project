import numpy as np
from dataclasses import dataclass

RHO = 1025.0
NU = 1.19e-6
G = 9.81


@dataclass
class HullSettings:
    n_beam_cp: int = 4
    n_draft_cp: int = 4
    L: float = 30.0
    V_ship: float = 6.0
    target_volume: float = 280.0
    nx: int = 160


def bernstein(n, k, x):
    from math import comb
    return comb(n, k) * x**k * (1.0 - x)**(n - k)


def bernstein_matrix(n, x):
    B = np.zeros((len(x), n + 1))
    for k in range(n + 1):
        B[:, k] = bernstein(n, k, x)
    return B


def unpack_design(z, settings):
    nb = settings.n_beam_cp
    nd = settings.n_draft_cp

    beam_cp = np.asarray(z[:nb], dtype=float)
    draft_cp = np.asarray(z[nb:nb + nd], dtype=float)

    beta = float(z[nb + nd])       # keel sharpness / rounding control
    lam = float(z[nb + nd + 1])    # chine transition location
    p = float(z[nb + nd + 2])      # outer-side curvature exponent

    return beam_cp, draft_cp, beta, lam, p


def smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def hull_sections(z, settings):
    beam_cp, draft_cp, beta, lam, p = unpack_design(z, settings)

    xhat = np.linspace(0.0, 1.0, settings.nx)

    Bm = bernstein_matrix(settings.n_beam_cp - 1, xhat)
    Dm = bernstein_matrix(settings.n_draft_cp - 1, xhat)

    half_beam_base = Bm @ beam_cp
    draft_base = Dm @ draft_cp

    # -----------------------------------------
    # Longitudinal shaping:
    # bow meets deck at tip -> curved entrance
    # -> straight mid-body -> tapered stern
    # -----------------------------------------
    bow_len = 0.22
    stern_len = 0.18

    beam_scale = np.ones_like(xhat)
    draft_scale = np.ones_like(xhat)

    # Bow entrance
    bow_mask = xhat < bow_len
    if np.any(bow_mask):
        s = xhat[bow_mask] / bow_len
        f = smoothstep(s)

        # Start nearly at zero beam at the nose, then smoothly expand
        beam_scale[bow_mask] = 0.03 + 0.97 * f

        # Start at zero draft so keel connects to deck at x = 0
        draft_scale[bow_mask] = f

    # Parallel mid-body
    mid_mask = (xhat >= bow_len) & (xhat <= 1.0 - stern_len)
    if np.any(mid_mask):
        beam_scale[mid_mask] = 1.0
        draft_scale[mid_mask] = 1.0

    # Stern run
    stern_mask = xhat > 1.0 - stern_len
    if np.any(stern_mask):
        s = (xhat[stern_mask] - (1.0 - stern_len)) / stern_len
        f = 1.0 - smoothstep(s)
        beam_scale[stern_mask] = 0.18 + 0.82 * f
        draft_scale[stern_mask] = 0.70 + 0.30 * f

    half_beam = half_beam_base * beam_scale
    draft = draft_base * draft_scale

    return xhat, half_beam, draft


def section_shape(y, b, t, beta, lam, p):
    """
    Symmetric transverse section with a moderate V/U-style bottom.
    z = 0 at waterline, negative downward.
    """
    y = np.asarray(y, dtype=float)

    if b <= 1e-12 or t <= 1e-12:
        return np.zeros_like(y)

    eta = np.abs(y) / b
    eta = np.clip(eta, 0.0, 1.0)

    beta_min, beta_max = 0.05, 0.20
    beta_n = np.clip((beta - beta_min) / (beta_max - beta_min + 1e-12), 0.0, 1.0)

    chine_depth_frac = 0.24 + 0.16 * beta_n
    z_lam = -t * chine_depth_frac

    keel_frac = 0.08 + 0.10 * beta_n
    keel_frac = min(keel_frac, 0.85 * lam)

    z = np.zeros_like(eta)

    keel = eta <= keel_frac
    mid = (eta > keel_frac) & (eta <= lam)
    outer = eta > lam

    # 1) Rounded keel neighborhood
    if np.any(keel):
        s = eta[keel] / (keel_frac + 1e-12)
        z_keel_end = -t + (-t * 0.82 + t) * (s ** 1.7)
        z[keel] = z_keel_end

    # 2) Main V region
    if np.any(mid):
        z_start = -t * 0.82
        s = (eta[mid] - keel_frac) / (lam - keel_frac + 1e-12)
        z[mid] = z_start + (z_lam - z_start) * (s ** 0.9)

    # 3) Outer side wall up to waterline
    if np.any(outer):
        s = (eta[outer] - lam) / (1.0 - lam + 1e-12)
        z[outer] = z_lam * (1.0 - s ** p)

    return z


def sectional_area(b, t, beta, lam, p, ny=160):
    y = np.linspace(-b, b, ny)
    z = section_shape(y, b, t, beta, lam, p)
    return np.trapz(-z, y)


def hull_volume(z, settings):
    xhat, half_beam, draft = hull_sections(z, settings)
    _, _, beta, lam, p = unpack_design(z, settings)

    x = xhat * settings.L
    A = np.zeros_like(x)

    for i in range(len(x)):
        A[i] = sectional_area(half_beam[i], draft[i], beta, lam, p)

    return np.trapz(A, x)


def wetted_surface(z, settings):
    xhat, half_beam, draft = hull_sections(z, settings)
    _, _, beta, lam, p = unpack_design(z, settings)

    x = xhat * settings.L
    Sw = 0.0

    for i in range(len(x) - 1):
        b = half_beam[i]
        t = draft[i]

        y = np.linspace(-b, b, 120)
        zz = section_shape(y, b, t, beta, lam, p)

        dy = np.gradient(y)
        dzdy = np.gradient(zz, y)
        perimeter = np.sum(np.sqrt(1.0 + dzdy**2) * np.abs(dy))

        dx = x[i + 1] - x[i]
        Sw += perimeter * dx

    return Sw


def principal_dims(z, settings):
    _, half_beam, draft = hull_sections(z, settings)
    B = 2.0 * np.max(half_beam)
    T = np.max(draft)
    return B, T


def truth_total_resistance(z, settings):
    Vship = settings.V_ship
    L = settings.L

    Sw = wetted_surface(z, settings)
    B, T = principal_dims(z, settings)
    volume = hull_volume(z, settings)
    _, _, beta, lam, p = unpack_design(z, settings)

    Re = Vship * L / NU
    Cf = 0.075 / (np.log10(Re) - 2.0) ** 2
    Rf = 0.5 * RHO * Vship**2 * Sw * Cf

    Fn = Vship / np.sqrt(G * L)
    slenderness = L / (B + 1e-12)
    Cr = 0.004 + 0.08 * Fn**3 + 0.02 / (slenderness + 1e-12)
    Rr = 0.5 * RHO * Vship**2 * (volume ** (2.0 / 3.0)) * Cr

    penalty = 0.0

    # Volume consistency
    penalty += 5e4 * ((volume - settings.target_volume) / settings.target_volume) ** 2

    # Beam-to-draft ratio
    ratio = B / (T + 1e-12)
    penalty += 2e4 * max(0.0, 2.2 - ratio) ** 2
    penalty += 2e4 * max(0.0, ratio - 5.5) ** 2

    # Section-shape regularization
    penalty += 2e4 * max(0.0, 0.05 - beta) ** 2
    penalty += 2e4 * max(0.0, beta - 0.20) ** 2

    penalty += 2e4 * max(0.0, 0.32 - lam) ** 2
    penalty += 2e4 * max(0.0, lam - 0.58) ** 2

    penalty += 2e4 * max(0.0, 1.2 - p) ** 2
    penalty += 2e4 * max(0.0, p - 2.2) ** 2

    Rt = Rf + Rr + penalty

    return Rt, {
        "Rf": Rf,
        "Rr": Rr,
        "Sw": Sw,
        "volume": volume,
        "B": B,
        "T": T,
        "beta": beta,
        "lam": lam,
        "p": p,
        "Rt": Rt,
    }


def design_bounds(settings):
    lb_beam = np.full(settings.n_beam_cp, 0.4)
    ub_beam = np.full(settings.n_beam_cp, 4.0)

    lb_draft = np.full(settings.n_draft_cp, 0.6)
    ub_draft = np.full(settings.n_draft_cp, 3.0)

    lb_section = np.array([0.05, 0.32, 1.2])
    ub_section = np.array([0.20, 0.58, 2.2])

    lb = np.concatenate([lb_beam, lb_draft, lb_section])
    ub = np.concatenate([ub_beam, ub_draft, ub_section])

    return lb, ub


def baseline_design(settings):
    beam = np.linspace(2.0, 3.2, settings.n_beam_cp)
    draft = np.linspace(1.5, 2.2, settings.n_draft_cp)
    section = np.array([0.10, 0.42, 1.55])
    return np.concatenate([beam, draft, section])