import numpy as np
from dataclasses import dataclass
from typing import Callable, List, Tuple, Dict
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt

# ----------------------------
# Helpers: units + constants
# ----------------------------
c0 = 299792458.0
eps0 = 8.8541878128e-12
e = 1.602176634e-19
m0 = 9.1093837015e-31
pi = np.pi
ITO_GAMMA = 1.5e14
ITO_M_EFF_REL = 0.35

def nm_to_m(x_nm: np.ndarray) -> np.ndarray:
    return x_nm * 1e-9

def wl_to_omega(wl_nm: np.ndarray) -> np.ndarray:
    wl_m = nm_to_m(wl_nm)
    return 2 * pi * c0 / wl_m

# ----------------------------
# Material models
# ----------------------------
# A "material" returns complex refractive index n_complex(λ_nm)
MaterialFn = Callable[[np.ndarray], np.ndarray]

def const_nk(n: float, k: float = 0.0) -> MaterialFn:
    def f(wl_nm: np.ndarray) -> np.ndarray:
        return (n + 1j * k) * np.ones_like(wl_nm, dtype=np.complex128)
    return f

def tabulated_nk_from_csv(path: str, wl_unit: str = "nm") -> MaterialFn:
    """
    CSV format: wavelength, n, k  (no header OR header starting with #)
    wl_unit: "nm" or "um"

    NOTE: Source example: Green 2008 optical constants for Si (commonly used in PV).
    Verify dataset/temperature/wafer type if your report needs strict traceability.
    """
    data = np.loadtxt(path, delimiter=",", comments="#")
    wl = data[:, 0].astype(float)
    n = data[:, 1].astype(float)
    k = data[:, 2].astype(float)

    if wl_unit == "um":
        wl_nm = wl * 1000.0
    elif wl_unit == "nm":
        wl_nm = wl
    else:
        raise ValueError("wl_unit must be 'nm' or 'um'")

    def f(query_wl_nm: np.ndarray) -> np.ndarray:
        n_i = np.interp(query_wl_nm, wl_nm, n)
        k_i = np.interp(query_wl_nm, wl_nm, k)
        return n_i + 1j * k_i

    return f

def ito_base_placeholder(wl_nm: np.ndarray) -> np.ndarray:
    """
    Placeholder ITO (VERY rough).
    Replace with tabulated n,k(λ) for real results.
    """
    return (1.9 + 1j * 0.02) * np.ones_like(wl_nm, dtype=np.complex128)

def ito_doped(N_cm3: float, gamma: float = ITO_GAMMA, m_eff_rel: float = ITO_M_EFF_REL) -> MaterialFn:
    """
    ITO with free-carrier Drude term.
    N_cm3: carrier concentration in cm^-3 (typical ~1e19 .. 5e20)
    gamma: damping [1/s] (rough order)
    m_eff_rel: effective mass in units of m0
    """
    N = N_cm3 * 1e6  # cm^-3 -> m^-3
    drude = DrudeParams(N=N, gamma=gamma, m_eff=m_eff_rel * m0)

    def f(wl_nm: np.ndarray) -> np.ndarray:
        base = ito_base_placeholder(wl_nm)
        return apply_drude(base, wl_nm, drude)
    return f


@dataclass
class DrudeParams:
    # N in 1/m^3, gamma in 1/s, m_eff in kg
    N: float
    gamma: float
    m_eff: float

def apply_drude(base_nk: np.ndarray, wl_nm: np.ndarray, drude: DrudeParams) -> np.ndarray:
    """
    Adds free-carrier (Drude) contribution to permittivity:
      eps(ω) = eps_base - ωp^2 / (ω^2 + i γ ω)
      ωp^2 = N e^2 / (eps0 m_eff)
    Then returns n = sqrt(eps) (assuming mu=1).
    """
    omega = wl_to_omega(wl_nm)
    eps_base = base_nk**2
    wp2 = drude.N * e**2 / (eps0 * drude.m_eff)
    eps_drude = - wp2 / (omega**2 + 1j * drude.gamma * omega)
    eps = eps_base + eps_drude
    return np.sqrt(eps)

def sheet_resistance_ohm_per_sq(N_cm3: float, t_nm: float, gamma: float = ITO_GAMMA, m_eff_rel: float = ITO_M_EFF_REL) -> float:
    """
    Very simplified Drude-DC sheet resistance estimate:
      sigma ≈ N e^2 / (m_eff * gamma)
      R_sheet ≈ 1 / (sigma * t)

    NOTE: This is a placeholder engineering constraint.
    Real ITO uses mobility μ(N) -> sigma = N e μ, so calibrate if needed.
    """
    N = N_cm3 * 1e6          # cm^-3 -> m^-3
    t = t_nm * 1e-9          # nm -> m
    m_eff = m_eff_rel * m0

    sigma = (N * e**2) / (m_eff * gamma)  # S/m
    if sigma <= 0 or t <= 0:
        return np.inf
    return 1.0 / (sigma * t)

def sheet_resistance_from_mobility(N_cm3: float, t_nm: float, mu_cm2_Vs: float = 30.0) -> float:
    """
    Engineering model:
      sigma = N * e * mu
      R_sheet = 1 / (sigma * t)

    N_cm3 in cm^-3, t_nm in nm, mu in cm^2/(V s).
    Typical ITO mobility ballpark: ~10–50 cm^2/Vs (depends strongly on process & N).
    """
    N = N_cm3 * 1e6              # cm^-3 -> m^-3
    t = t_nm * 1e-9              # nm -> m
    mu = mu_cm2_Vs * 1e-4        # cm^2/Vs -> m^2/Vs

    sigma = N * e * mu           # S/m
    if sigma <= 0 or t <= 0:
        return np.inf
    return 1.0 / (sigma * t)

def sheet_resistance_from_mobility(N_cm3: float, t_nm: float, mu_cm2_Vs: float = 30.0) -> float:
    """
    Engineering model:
      sigma = N * e * mu
      R_sheet = 1 / (sigma * t)

    N_cm3 in cm^-3, t_nm in nm, mu in cm^2/(V s).
    Typical ITO mobility ballpark: ~10–50 cm^2/Vs (process-dependent).
    """
    N = N_cm3 * 1e6        # cm^-3 -> m^-3
    t = t_nm * 1e-9        # nm -> m
    mu = mu_cm2_Vs * 1e-4  # cm^2/Vs -> m^2/Vs

    sigma = N * e * mu     # S/m
    if sigma <= 0 or t <= 0:
        return np.inf
    return 1.0 / (sigma * t)


# ----------------------------
# TMM (multilayer) for TE/TM
# ----------------------------
def snell_cos_theta(n0: complex, n: complex, theta0_rad: float) -> complex:
    # n0 sin(theta0) = n sin(theta)
    s = (n0 * np.sin(theta0_rad)) / n
    # cos(theta) = sqrt(1 - sin^2)
    return np.sqrt(1 - s*s)

def admittance(n: complex, cos_t: complex, pol: str) -> complex:
    # Optical admittance for TE/TM (in relative units)
    if pol.upper() == "TE":
        return n * cos_t
    elif pol.upper() == "TM":
        return n / cos_t
    else:
        raise ValueError("pol must be 'TE' or 'TM'")

def layer_matrix(n: complex, d_m: float, wl_m: float, cos_t: complex, pol: str) -> np.ndarray:
    delta = 2 * pi * n * cos_t * d_m / wl_m
    Y = admittance(n, cos_t, pol)
    M = np.array([
        [np.cos(delta), 1j * np.sin(delta) / Y],
        [1j * Y * np.sin(delta), np.cos(delta)]
    ], dtype=np.complex128)
    return M

def reflectance_tmm(
    wl_nm: np.ndarray,
    theta_deg: float,
    pol: str,
    n_in: MaterialFn,
    layers: List[Tuple[MaterialFn, float]],  # (material, thickness_nm)
    n_sub: MaterialFn,
) -> np.ndarray:
    """
    Returns R(λ) for a stack:
      incident medium -> [layers...] -> substrate
    """
    theta0 = np.deg2rad(theta_deg)
    wl_m = nm_to_m(wl_nm)

    n0 = n_in(wl_nm)
    ns = n_sub(wl_nm)

    # characteristic matrix
    R = np.zeros_like(wl_nm, dtype=float)

    for i, lam_m in enumerate(wl_m):
        n0_i = n0[i]
        ns_i = ns[i]

        cos0 = np.cos(theta0)
        Y0 = admittance(n0_i, cos0, pol)

        # multiply matrices of layers
        Mtot = np.eye(2, dtype=np.complex128)

        # current angle in each layer via Snell
        for mat_fn, d_nm in layers:
            n_i = mat_fn(wl_nm[i:i+1])[0]
            cos_i = snell_cos_theta(n0_i, n_i, theta0)
            Mtot = Mtot @ layer_matrix(n_i, d_nm*1e-9, lam_m, cos_i, pol)

        cos_s = snell_cos_theta(n0_i, ns_i, theta0)
        Ys = admittance(ns_i, cos_s, pol)

        # input admittance of stack
        A, B = Mtot[0, 0], Mtot[0, 1]
        C, D = Mtot[1, 0], Mtot[1, 1]
        Yin = (C + D * Ys) / (A + B * Ys)

        r = (Y0 - Yin) / (Y0 + Yin)
        R[i] = np.abs(r)**2

    return R

# ----------------------------
# Spectrum weighting (placeholder)
# ----------------------------
def uniform_weight(wl_nm: np.ndarray) -> np.ndarray:
    w = np.ones_like(wl_nm, dtype=float)
    return w / np.trapezoid(w, wl_nm)

def am15g_weight(wl_nm: np.ndarray) -> np.ndarray:
    """
    AM1.5G weighting using ASTM G173-03 reference spectrum.

    NOTE: pvlib ships ASTM G173-03 data copied from an NREL-distributed Excel/CSV.
    For strict traceability in a report, cite ASTM G173-03 + NREL reference page.
    """
    from pvlib import spectrum  # needs pvlib + pandas

    am15 = spectrum.get_reference_spectra(wavelengths=wl_nm)  # W/(m^2 nm)
    G = am15["global"].to_numpy(dtype=float)

    # normalize to make it a PDF-like weight over wavelength
    area = np.trapezoid(G, wl_nm)
    if area <= 0:
        raise ValueError("AM1.5G spectrum integral is non-positive (check wl range).")
    return G / area

# If chcesz "real AM1.5G": podmienisz tę funkcję na tablicę z pliku (CSV)
# i zrobisz interpolację + normalizację.

# ----------------------------
# Cost model (simple)
# ----------------------------
def cost_simple(num_layers: int, thickness_nm: np.ndarray) -> float:
    # bardzo prosta kara: im więcej warstw i im grubsze, tym drożej
    return 0.2 * num_layers + 1e-4 * float(np.sum(thickness_nm))

# ----------------------------
# Optimization target
# ----------------------------
@dataclass
class DesignSpec:
    wl_nm: np.ndarray
    angles_deg: List[float]
    pols: List[str]
    weight_fn: Callable[[np.ndarray], np.ndarray]
    cost_lambda: float  # jak mocno karzemy koszt

def objective_factory(
    spec: DesignSpec,
    n_in: MaterialFn,
    n_sub: MaterialFn,
    layer_materials: List[MaterialFn],
    num_layers: int,
):
    """
    Parameter vector x:
      x[0:num_layers] = thicknesses (nm)
      optionally: extra params for doping etc. -> dołożysz w swoim wariancie
    """
    assert len(layer_materials) == num_layers

    w = spec.weight_fn(spec.wl_nm)

    def obj(x: np.ndarray) -> float:
        thickness_nm = np.array(x[:num_layers], dtype=float)

        layers = [(layer_materials[i], thickness_nm[i]) for i in range(num_layers)]

        # average reflectance over angles/pols/wavelength
        R_acc = 0.0
        count = 0
        for ang in spec.angles_deg:
            for pol in spec.pols:
                R = reflectance_tmm(spec.wl_nm, ang, pol, n_in, layers, n_sub)
                R_avg = float(np.trapezoid(R * w, spec.wl_nm))
                R_acc += R_avg
                count += 1

        R_mean = R_acc / max(count, 1)

        # add cost penalty
        cost = cost_simple(num_layers, thickness_nm)
        return R_mean + spec.cost_lambda * cost

    return obj


def objective_factory_with_ito_doping(
    spec: DesignSpec,
    n_in: MaterialFn,
    n_sub: MaterialFn,
    top_mat: MaterialFn,          # np. SiO2
    num_layers: int = 2,
):
    """
    Stack: [ top_mat, ITO_doped(N) ] on Si
    Parameters x:
      x[0] = thickness top (nm)
      x[1] = thickness ITO (nm)
      x[2] = log10(N_cm3)
    """
    assert num_layers == 2
    w = spec.weight_fn(spec.wl_nm)

    def obj(x: np.ndarray) -> float:
        t_top = float(x[0])
        t_ito = float(x[1])
        logN = float(x[2])
        N_cm3 = 10 ** logN

        mat_ito = ito_doped(N_cm3)

        layers = [(top_mat, t_top), (mat_ito, t_ito)]

        R_acc, count = 0.0, 0
        for ang in spec.angles_deg:
            for pol in spec.pols:
                R = reflectance_tmm(spec.wl_nm, ang, pol, n_in, layers, n_sub)
                R_acc += float(np.trapezoid(R * w, spec.wl_nm))
                count += 1
        R_mean = R_acc / max(count, 1)

        thickness_nm = np.array([t_top, t_ito], dtype=float)
        cost = cost_simple(num_layers, thickness_nm)

        return R_mean + spec.cost_lambda * cost

    return obj

def objective_factory_ar_plus_ito_doping(
    spec: DesignSpec,
    n_in: MaterialFn,
    n_sub: MaterialFn,
    mat1: MaterialFn,  # SiO2
    mat2: MaterialFn,  # TiO2
):
    """
    Stack: [mat1, mat2, ITO_doped(N)] on Si
    x = [t1_nm, t2_nm, tITO_nm, log10(N_cm3)]
    """
    w = spec.weight_fn(spec.wl_nm)

    def obj(x: np.ndarray) -> float:
        t1 = float(x[0])
        t2 = float(x[1])
        tito = float(x[2])
        logN = float(x[3])
        N_cm3 = 10 ** logN

        layers = [
            (mat1, t1),
            (mat2, t2),
            (ito_doped(N_cm3), tito),
        ]

        R_acc, count = 0.0, 0
        for ang in spec.angles_deg:
            for pol in spec.pols:
                R = reflectance_tmm(spec.wl_nm, ang, pol, n_in, layers, n_sub)
                R_acc += float(np.trapezoid(R * w, spec.wl_nm))
                count += 1
        R_mean = R_acc / max(count, 1)

        thickness_nm = np.array([t1, t2, tito], dtype=float)
        cost = cost_simple(3, thickness_nm)

        # Electrical constraint (sheet resistance) penalty
        Rsh = sheet_resistance_from_mobility(N_cm3, tito, mu_cm2_Vs=30.0)
        Rsh_target = 50.0
        #penalty_strength = 0.02
        penalty_strength  = 0.3

        penalty = 0.0
        if Rsh > Rsh_target:
            penalty = penalty_strength * (Rsh - Rsh_target) / Rsh_target

        return R_mean + spec.cost_lambda * cost + penalty


    return obj


# ----------------------------
# Example: 2-layer AR on Si 
# ----------------------------
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Wavelength grid (nm)
    wl = np.linspace(350, 1100, 401)

    # Incident medium = air
    n_air = const_nk(1.0)

    # Substrate = Si (tabulated placeholder)
    n_si = tabulated_nk_from_csv("si_placeholder_green2008.csv", wl_unit="nm")

    # Candidate coating materials (still placeholders as constants for now)
    mat_SiO2 = const_nk(1.45)
    mat_Si3N4 = const_nk(2.00)
    mat_TiO2 = const_nk(2.35)

    # --- AM1.5G weighted spec ---
    spec = DesignSpec(
        wl_nm=wl,
        angles_deg=[0.0, 30.0, 60.0],
        pols=["TE", "TM"],
        weight_fn=am15g_weight,
        cost_lambda=0.3,
    )

    # Try sensible stacks for 1/2/3 layers (from air -> ... -> Si)
    # NOTE: order matters (top layer first).
    candidates: Dict[int, List[List[MaterialFn]]] = {
        1: [
            [mat_Si3N4],   # typical single-layer AR on Si is ~SiNx
            [mat_SiO2],    # usually too low index, but let's compare
            [mat_TiO2],    # high index; may help broadband but could worsen at angles
        ],
        2: [
            [mat_SiO2, mat_Si3N4],
            [mat_SiO2, mat_TiO2],
            [mat_Si3N4, mat_TiO2],
        ],
        3: [
            [mat_SiO2, mat_Si3N4, mat_TiO2],
            [mat_SiO2, mat_TiO2, mat_Si3N4],
            [mat_Si3N4, mat_SiO2, mat_TiO2],
        ],
    }

    def evaluate_weighted_R(materials: List[MaterialFn], thickness_nm: np.ndarray) -> float:
        # Same metric as objective (without cost penalty) for reporting
        layers = [(materials[i], float(thickness_nm[i])) for i in range(len(materials))]
        w = spec.weight_fn(spec.wl_nm)
        acc, count = 0.0, 0
        for ang in spec.angles_deg:
            for pol in spec.pols:
                R = reflectance_tmm(spec.wl_nm, ang, pol, n_air, layers, n_si)
                acc += float(np.trapezoid(R * w, spec.wl_nm))
                count += 1
        return acc / max(count, 1)

    results = []  # (num_layers, stack_name, thicknesses, obj_val, R_weighted, cost)

    for num_layers in [1, 2, 3]:
        for stack in candidates[num_layers]:
            stack_name = "[" + ", ".join(
                "SiO2" if fn is mat_SiO2 else "Si3N4" if fn is mat_Si3N4 else "TiO2" for fn in stack
            ) + "]"

            obj = objective_factory(spec, n_air, n_si, stack, num_layers)

            # thickness bounds in nm
            bounds = [(20.0, 200.0)] * num_layers

            res = differential_evolution(
                obj, bounds=bounds, maxiter=80, popsize=18, tol=1e-4, polish=True
            )

            t = res.x[:num_layers]
            Rw = evaluate_weighted_R(stack, t)
            c = cost_simple(num_layers, t)

            results.append((num_layers, stack_name, t, float(res.fun), float(Rw), float(c)))

            print(f"{num_layers}L {stack_name}  t={t}  obj={res.fun:.6f}  Rw={Rw:.6f}  cost={c:.4f}")

    # Pick best per layer count by objective
    best_by_L = {}
    for L in [1, 2, 3]:
        best_by_L[L] = min([r for r in results if r[0] == L], key=lambda x: x[3])

    print("\n=== BEST PER LAYER COUNT (objective = R + lambda*cost) ===")
    for L in [1, 2, 3]:
        num_layers, stack_name, t, obj_val, Rw, c = best_by_L[L]
        print(f"{L} layers: {stack_name}  t={t}  obj={obj_val:.6f}  Rw={Rw:.6f}  cost={c:.4f}")

    # Plot R(λ) @0deg TE for best 1/2/3 layer designs
    plt.figure()
    for L in [1, 2, 3]:
        _, stack_name, t, _, _, _ = best_by_L[L]
        # rebuild materials list from name (quick mapping)
        # (we stored the original materials in candidates, so let's find it)
        # easiest: search in results list for exact best tuple
        for r in results:
            if r[0] == L and r[1] == stack_name and np.allclose(r[2], t):
                # recover stack by matching name in candidates
                pass

        # Actually just find the stack in candidates that matches stack_name:
        # (small helper)
        def stack_from_name(name: str) -> List[MaterialFn]:
            tokens = name.strip("[]").split(", ")
            out = []
            for tok in tokens:
                if tok == "SiO2":
                    out.append(mat_SiO2)
                elif tok == "Si3N4":
                    out.append(mat_Si3N4)
                elif tok == "TiO2":
                    out.append(mat_TiO2)
                else:
                    raise ValueError("Unknown material token: " + tok)
            return out

        stack = stack_from_name(stack_name)
        layers = [(stack[i], float(t[i])) for i in range(L)]
        R0 = reflectance_tmm(wl, 0.0, "TE", n_air, layers, n_si)
        plt.plot(wl, R0, label=f"{L}L {stack_name} t={np.round(t,1)}")

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance R")
    plt.title("Best designs per layer count (AM1.5G objective), R(λ) @0deg TE")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.show()


    # ---- Trade-off plot: weighted reflectance vs cost ----
    plt.figure()
    for (L, stack_name, t, obj_val, Rw, c) in results:
        plt.scatter(c, Rw)
        # lekki opis najlepszych (żeby nie zaśmiecać)
        if (L in [1,2,3]) and (stack_name == best_by_L[L][1]):
            plt.text(c, Rw, f" {L}L {stack_name}", fontsize=9)

    plt.xlabel("Cost (arb. units)")
    plt.ylabel("AM1.5G-weighted Reflectance Rw")
    plt.title("Trade-off: reflectance vs manufacturing cost (lower-left is better)")
    plt.grid(True)
    plt.show()

    Rw1 = best_by_L[1][4]
    Rw2 = best_by_L[2][4]
    Rw3 = best_by_L[3][4]
    print("\nRelative improvement vs 1 layer:")
    print("2 layers:", (Rw1 - Rw2) / Rw1)
    print("3 layers:", (Rw1 - Rw3) / Rw1)

    print("\n=== DOPING TEST: [SiO2, ITO(doped)] on Si ===")
    obj_ito = objective_factory_with_ito_doping(spec, n_air, n_si, top_mat=mat_SiO2)

    bounds_ito = [
        (20.0, 200.0),   # SiO2 thickness
        (10.0, 150.0),   # ITO thickness
        (19.0, 20.7),    # log10(N_cm3)  -> 1e19 .. 5e20 typical
    ]

    res_ito = differential_evolution(obj_ito, bounds=bounds_ito, maxiter=80, popsize=18, tol=1e-4, polish=True)

    t_top, t_ito, logN = res_ito.x
    N_cm3 = 10 ** logN
    print("Best: t_SiO2[nm]=", t_top, "t_ITO[nm]=", t_ito, "N[cm^-3]=", N_cm3, "obj=", res_ito.fun)


    print("\n=== DOPING TEST 2: [SiO2, TiO2, ITO(doped)] on Si ===")
    obj_ar_ito = objective_factory_ar_plus_ito_doping(spec, n_air, n_si, mat_SiO2, mat_TiO2)

    bounds_ar_ito = [
        (20.0, 200.0),   # SiO2
        (10.0, 150.0),   # TiO2
        #(5.0, 120.0),    # ITO (thin)
        (1.0, 120.0),    # ITO (allow ultrathin)
        (19.0, 20.7),    # log10(N_cm3)
    ]

    res_ar_ito = differential_evolution(
        obj_ar_ito, bounds=bounds_ar_ito, maxiter=90, popsize=18, tol=1e-4, polish=True
    )
    t1, t2, tito, logN = res_ar_ito.x
    N_cm3 = 10 ** logN
    print("Best: t_SiO2=", t1, "t_TiO2=", t2, "t_ITO=", tito, "N=", N_cm3, "obj=", res_ar_ito.fun)
    print("DEBUGGGER")
    print("R_sheet estimate [Ohm/sq] =", sheet_resistance_from_mobility(N_cm3, tito, mu_cm2_Vs=30.0))
    # report weighted reflectance for the constrained TCO design
    Rw_ar_ito = evaluate_weighted_R([mat_SiO2, mat_TiO2, ito_doped(N_cm3)], np.array([t1, t2, tito]))
    print("Rw (AM1.5G, avg over angles/pols) =", Rw_ar_ito)


    # --- Compare unconstrained vs constrained
    t1_u = 112.12627644152879
    t2_u = 57.80009988961256
    tito_u = 2.261648714838552
    N_u = 5.0118723362727146e20

    Rsh_u = sheet_resistance_from_mobility(N_u, tito_u, mu_cm2_Vs=30.0)

    # constrained: use current optimized values (t1,t2,tito,N_cm3) from res_ar_ito
    Rsh_c = sheet_resistance_from_mobility(N_cm3, tito, mu_cm2_Vs=30.0)

    print("\n=== SUMMARY: unconstrained vs constrained ===")
    print("Unconstrained: t=", [t1_u, t2_u, tito_u], "N=", N_u, "Rsh=", Rsh_u)
    print("Constrained  : t=", [t1, t2, tito], "N=", N_cm3, "Rsh=", Rsh_c)

    print("\n=== R_sheet sensitivity (unconstrained design) ===")
    for g in [5e13, 1e14, 1.5e14, 2e14, 5e14]:
        rsh = sheet_resistance_ohm_per_sq(N_u, tito_u, gamma=g, m_eff_rel=ITO_M_EFF_REL)
        print(f"gamma={g:.1e}  Rsh={rsh:.2f} ohm/sq")


    layers_u = [(mat_SiO2, float(t1_u)), (mat_TiO2, float(t2_u)), (ito_doped(N_u), float(tito_u))]
    layers_c = [(mat_SiO2, float(t1)),   (mat_TiO2, float(t2)),   (ito_doped(N_cm3), float(tito))]

    R_u = reflectance_tmm(wl, 0.0, "TE", n_air, layers_u, n_si)
    R_c = reflectance_tmm(wl, 0.0, "TE", n_air, layers_c, n_si)

    plt.figure()
    plt.plot(wl, R_u, label=f"Unconstrained (Rsh~{Rsh_u:.1f} Ω/sq)")
    plt.plot(wl, R_c, label=f"Constrained (Rsh~{Rsh_c:.1f} Ω/sq)")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance R")
    plt.title("Impact of electrical constraint on optical design (0° TE)")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.show()

    # Plot compare vs best 2-layer (non-doped) design
    best2 = best_by_L[2]
    stack2_name, t2 = best2[1], best2[2]



    def stack_from_name(name: str) -> List[MaterialFn]:
        tokens = name.strip("[]").split(", ")
        out = []
        for tok in tokens:
            if tok == "SiO2":
                out.append(mat_SiO2)
            elif tok == "Si3N4":
                out.append(mat_Si3N4)
            elif tok == "TiO2":
                out.append(mat_TiO2)
            else:
                raise ValueError("Unknown token: " + tok)
        return out

    stack2 = stack_from_name(stack2_name)
    layers2 = [(stack2[i], float(t2[i])) for i in range(2)]

    layers_ito = [(mat_SiO2, float(t_top)), (ito_doped(N_cm3), float(t_ito))]

    R2 = reflectance_tmm(wl, 0.0, "TE", n_air, layers2, n_si)
    Rito = reflectance_tmm(wl, 0.0, "TE", n_air, layers_ito, n_si)

    plt.figure()
    plt.plot(wl, R2, label=f"Best 2L {stack2_name}")
    plt.plot(wl, Rito, label="SiO2 + ITO(doped)")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance R")
    plt.title("Effect of doped ITO layer (Drude placeholder)")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.show()


