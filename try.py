import numpy as np
from dataclasses import dataclass
from typing import Callable, List, Tuple
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt

# ----------------------------
# Constants
# ----------------------------
c0 = 299792458.0
eps0 = 8.8541878128e-12
e = 1.602176634e-19
m0 = 9.1093837015e-31
h = 6.62607015e-34
pi = np.pi

ITO_GAMMA = 1.5e14
ITO_M_EFF_REL = 0.35

MaterialFn = Callable[[np.ndarray], np.ndarray]


def nm_to_m(x_nm: np.ndarray) -> np.ndarray:
    return x_nm * 1e-9


# ----------------------------
# Material models (all-in-code)
# ----------------------------
def const_nk(n: float, k: float = 0.0) -> MaterialFn:
    def f(wl_nm: np.ndarray) -> np.ndarray:
        return (n + 1j * k) * np.ones_like(wl_nm, dtype=np.complex128)
    return f


def tabulated_nk_from_string(data: str, wl_unit: str = "nm") -> MaterialFn:
    """
    data: whitespace-separated triples: wl n k wl n k ...
    wl_unit: "nm" or "um"
    """
    vals = np.fromstring(data, sep=" ")
    if vals.size % 3 != 0:
        raise ValueError("Tabulated nk string must contain triples: wl, n, k ...")

    wl = vals[0::3].astype(float)
    n = vals[1::3].astype(float)
    k = vals[2::3].astype(float)

    if wl_unit == "nm":
        wl_nm = wl
    elif wl_unit == "um":
        wl_nm = wl * 1e3
    else:
        raise ValueError("wl_unit must be 'nm' or 'um'")

    nk = n + 1j * k

    def f(wl_query_nm: np.ndarray) -> np.ndarray:
        wlq = np.asarray(wl_query_nm, dtype=float)
        n_re = np.interp(wlq, wl_nm, np.real(nk))
        n_im = np.interp(wlq, wl_nm, np.imag(nk))
        return n_re + 1j * n_im

    return f


def sellmeier_3term(B1: float, B2: float, B3: float, C1: float, C2: float, C3: float) -> MaterialFn:
    """
    Sellmeier 3-term:
        n^2 - 1 = sum_i (B_i * λ^2) / (λ^2 - C_i)
    λ in micrometers, C_i in µm^2
    """
    def f(wl_nm: np.ndarray) -> np.ndarray:
        lam_um = np.asarray(wl_nm, dtype=float) * 1e-3
        lam2 = lam_um**2
        n2 = 1.0 + (B1*lam2)/(lam2 - C1) + (B2*lam2)/(lam2 - C2) + (B3*lam2)/(lam2 - C3)
        n = np.sqrt(n2)
        return n.astype(np.complex128)
    return f


def siO2_fused_silica_malitson1965() -> MaterialFn:
    """
    Fused silica Sellmeier (Malitson 1965).
    (Commonly provided via refractiveindex.info; used here as in-code coefficients.)
    """
    B1, B2, B3 = 0.6961663, 0.4079426, 0.8974794
    l1, l2, l3 = 0.0684043, 0.1162414, 9.896161  # µm
    return sellmeier_3term(B1, B2, B3, l1**2, l2**2, l3**2)


def si3n4_luke2015() -> MaterialFn:
    """
    Si3N4 dispersion (Luke et al. 2015; Sellmeier-like).
    """
    def f(wl_nm: np.ndarray) -> np.ndarray:
        lam_um = np.asarray(wl_nm, dtype=float) * 1e-3
        lam2 = lam_um**2
        n2 = 1.0 + (3.0249*lam2)/(lam2 - 0.1353406**2) + (40314.0*lam2)/(lam2 - 1239.842**2)
        n = np.sqrt(n2)
        return n.astype(np.complex128)
    return f


def tio2_rutile_devore1951_o_ray() -> MaterialFn:
    """
    Rutile TiO2 ordinary ray (Devore 1951):
        n^2 = 5.913 + 0.2441/(λ^2 - 0.0803), λ in µm
    """
    def f(wl_nm: np.ndarray) -> np.ndarray:
        lam_um = np.asarray(wl_nm, dtype=float) * 1e-3
        lam2 = lam_um**2
        n2 = 5.913 + 0.2441/(lam2 - 0.0803)
        n = np.sqrt(n2)
        return n.astype(np.complex128)
    return f


# Si (Green 2008-inspired sparse table you had; keep for now; can later densify in-code)
SI_GREEN2008_NK_NM = """250 1.665 3.665 300 4.295 0.045 400 5.570 0.387 500 4.305 0.044 600 3.879 0.020 700 3.742 0.012 800 3.673 0.008 900 3.628 0.006 1000 3.595 0.004 1100 3.570 0.002"""

def si_green2008_300K_sparse() -> MaterialFn:
    return tabulated_nk_from_string(SI_GREEN2008_NK_NM, wl_unit="nm")


# ----------------------------
# AM1.5G spectrum (ASTM G173 abbreviated table, in-code)
# ----------------------------
def am15g_astm_g173_abbrev() -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      wl_nm: wavelengths (nm)
      E_W_m2_nm: AM1.5 Global spectral irradiance (W/m^2/nm)

    Data: abbreviated table reproduced from ASTM G173 in appendix PDF. :contentReference[oaicite:3]{index=3}
    We use ONLY the AM1.5 Global column (last column in each row).
    """
    # Format: wl_nm  AM15G(W/m2/nm)
    # NOTE: This is an abbreviated dataset (10 nm steps in this range), but sourced.
    data = """
    300 4.5631E-04
    310 2.7826E-02
    320 1.1277E-01
    330 2.6192E-01
    340 2.9659E-01
    350 3.2913E-01
    360 3.9240E-01
    370 5.1666E-01
    380 4.9751E-01
    390 5.8457E-01
    400 8.3989E-01
    410 8.0910E-01
    420 8.8467E-01
    430 7.0134E-01
    440 1.0993E+00
    450 1.2881E+00
    460 1.2791E+00
    470 1.2749E+00
    480 1.3825E+00
    490 1.3968E+00
    500 1.3391E+00
    510 1.3497E+00
    520 1.3349E+00
    530 1.3598E+00
    540 1.3096E+00
    550 1.3648E+00
    560 1.3118E+00
    570 1.3240E+00
    580 1.3455E+00
    590 1.2316E+00
    600 1.3278E+00
    610 1.3237E+00
    620 1.3299E+00
    630 1.2589E+00
    640 1.2962E+00
    650 1.2299E+00
    660 1.2668E+00
    670 1.2853E+00
    680 1.2650E+00
    690 1.0746E+00
    700 1.1636E+00
    710 1.1954E+00
    720 8.9940E-01
    730 1.0294E+00
    740 1.1119E+00
    750 1.1273E+00
    760 2.4716E-01
    770 1.0646E+00
    780 1.0687E+00
    790 1.0045E+00
    800 9.8859E-01
    810 9.7488E-01
    820 7.9899E-01
    830 8.4930E-01
    840 9.4124E-01
    850 8.2900E-01
    860 9.1764E-01
    870 8.9933E-01
    875 8.6204E-01
    880 8.7434E-01
    885 8.7913E-01
    890 8.6078E-01
    895 7.5956E-01
    900 6.9429E-01
    905 7.6337E-01
    910 5.8553E-01
    920 6.9657E-01
    930 4.0679E-01
    940 4.4411E-01
    950 1.3944E-01
    960 3.9685E-01
    970 5.9689E-01
    980 5.6941E-01
    990 6.8843E-01
    1000 6.9159E-01
    1010 6.7695E-01
    1020 6.5839E-01
    1030 6.5092E-01
    1040 6.3366E-01
    1050 6.1802E-01
    1060 6.0073E-01
    1070 5.7178E-01
    1080 5.6519E-01
    1090 5.2656E-01
    1100 4.6113E-01
    """
    arr = np.fromstring(data, sep=" ")
    wl = arr[0::2]
    E = arr[1::2]
    return wl.astype(float), E.astype(float)


def am15g_interpolated(wl_query_nm: np.ndarray) -> np.ndarray:
    wl_tab, E_tab = am15g_astm_g173_abbrev()
    wlq = np.asarray(wl_query_nm, dtype=float)
    # clamp interpolation to table range (abbrev table)
    E = np.interp(wlq, wl_tab, E_tab)
    return E


# ----------------------------
# PV metric: Jsc proxy
# ----------------------------
def compute_Jsc_proxy_Aeq1minusR(wl_nm: np.ndarray, R: np.ndarray, E_W_m2_nm: np.ndarray) -> float:
    """
    Jsc proxy (A≈1−R, thick Si so T≈0, ignore parasitic absorption in coatings):
      photons flux per nm: Phi(λ)=E(λ)*λ/(h*c)
      Jsc = q * ∫ Phi(λ) * (1-R(λ)) dλ
    Returns A/m^2. Convert to mA/cm^2 via *0.1.
    """
    wl_nm = np.asarray(wl_nm, dtype=float)
    R = np.asarray(R, dtype=float)
    E = np.asarray(E_W_m2_nm, dtype=float)

    wl_m = wl_nm * 1e-9
    Phi = E * wl_m / (h * c0)  # photons/(s*m^2*nm)
    A = np.clip(1.0 - R, 0.0, 1.0)

    J = e * np.trapezoid(Phi * A, wl_nm)  # A/m^2 (since integrate over nm)
    return float(J)


# ----------------------------
# Thin-film optics: characteristic matrix (coherent)
# ----------------------------
def snell_cos(n_inc: complex, n_layer: complex, theta_inc: float) -> complex:
    sin_inc = np.sin(theta_inc)
    sin_layer = n_inc * sin_inc / n_layer
    return np.sqrt(1 - sin_layer**2)


def layer_matrix(n: complex, d_nm: float, wl_nm: float, cos_t: complex, pol: str) -> np.ndarray:
    delta = 2 * pi * n * cos_t * (d_nm / wl_nm)
    c = np.cos(delta)
    s = 1j * np.sin(delta)

    if pol == "s":
        q = n * cos_t
    else:
        q = n / cos_t

    return np.array([[c, s / q],
                     [s * q, c]], dtype=np.complex128)


def stack_reflectance(
    wl_nm: np.ndarray,
    n_in: MaterialFn,
    layers: List[Tuple[MaterialFn, float]],
    n_out: MaterialFn,
    thetas_deg: List[float] = [0.0],
    pols: List[str] = ["s", "p"],
) -> np.ndarray:
    wl_nm = np.asarray(wl_nm, dtype=float)
    R_acc = np.zeros_like(wl_nm, dtype=float)
    count = 0

    for th_deg in thetas_deg:
        th = np.deg2rad(th_deg)
        for pol in pols:
            R = np.zeros_like(wl_nm, dtype=float)
            for i, wl in enumerate(wl_nm):
                n0 = n_in(np.array([wl]))[0]
                ns = n_out(np.array([wl]))[0]

                cos0 = np.cos(th)

                Mtot = np.eye(2, dtype=np.complex128)
                n_prev = n0
                cos_prev = cos0

                for (mat, d_nm) in layers:
                    nL = mat(np.array([wl]))[0]
                    cosL = snell_cos(n_prev, nL, np.arccos(cos_prev))
                    Mtot = Mtot @ layer_matrix(nL, d_nm, wl, cosL, pol)
                    n_prev = nL
                    cos_prev = cosL

                cosS = snell_cos(n_prev, ns, np.arccos(cos_prev))

                if pol == "s":
                    q0 = n0 * cos0
                    qs = ns * cosS
                else:
                    q0 = n0 / cos0
                    qs = ns / cosS

                A, B = Mtot[0, 0], Mtot[0, 1]
                C, D = Mtot[1, 0], Mtot[1, 1]

                r = (q0*(A + B*qs) - (C + D*qs)) / (q0*(A + B*qs) + (C + D*qs))
                R[i] = np.abs(r)**2

            R_acc += R
            count += 1

    return R_acc / max(count, 1)


# ----------------------------
# Cost + objective
# ----------------------------
def coating_cost(thicknesses_nm: np.ndarray, cost_per_nm: float = 0.0020) -> float:
    return float(cost_per_nm * np.sum(thicknesses_nm))


@dataclass
class StackDesign:
    name: str
    materials: List[str]
    thickness_nm: np.ndarray
    Rw: float
    Jsc_A_m2: float
    Jsc_mA_cm2: float
    cost: float
    obj: float


def optimize_stack(
    wl_nm: np.ndarray,
    substrate: MaterialFn,
    layer_mats: List[Tuple[str, MaterialFn]],
    n_in: MaterialFn = const_nk(1.0),
    thickness_bounds_nm: Tuple[float, float] = (20.0, 120.0),
    lam_cost: float = 0.25,
    cost_per_nm: float = 0.0020,
    thetas_deg: List[float] = [0.0, 15.0, 30.0, 45.0, 60.0],
    pols: List[str] = ["s", "p"],
    objective_mode: str = "Rw",  # "Rw", "Jsc", "Jsc_cost"
    seed: int = 1,
    maxiter: int = 200,
) -> StackDesign:
    mats_only = [m for _, m in layer_mats]
    mat_names = [n for n, _ in layer_mats]
    nL = len(mats_only)

    # AM1.5G irradiance sampled on wl grid
    E = am15g_interpolated(wl_nm)  # W/m^2/nm
    # for Rw weighting we keep the "energy weight" normalized
    w_R = E / np.sum(E)

    def eval_metrics(thicknesses: np.ndarray) -> Tuple[float, float, float]:
        layers = [(mats_only[i], float(thicknesses[i])) for i in range(nL)]
        R = stack_reflectance(wl_nm, n_in=n_in, layers=layers, n_out=substrate, thetas_deg=thetas_deg, pols=pols)
        Rw = float(np.sum(R * w_R))
        Jsc = compute_Jsc_proxy_Aeq1minusR(wl_nm, R, E_W_m2_nm=E)  # A/m^2
        cost = coating_cost(thicknesses, cost_per_nm=cost_per_nm)
        return Rw, Jsc, cost

    def f_obj(x: np.ndarray) -> float:
        Rw, Jsc, cost = eval_metrics(x)

        if objective_mode == "Rw":
            return float(Rw + lam_cost * cost)  # keep your original style but with real AM1.5G weighting
        elif objective_mode == "Jsc":
            return float(-Jsc)  # maximize Jsc
        elif objective_mode == "Jsc_cost":
            return float(-Jsc + lam_cost * cost)  # maximize Jsc but penalize production cost
        else:
            raise ValueError("objective_mode must be one of: 'Rw', 'Jsc', 'Jsc_cost'")

    bounds = [(thickness_bounds_nm[0], thickness_bounds_nm[1]) for _ in range(nL)]
    res = differential_evolution(f_obj, bounds=bounds, seed=seed, maxiter=maxiter, polish=True)

    xbest = res.x
    Rw, Jsc, cost = eval_metrics(xbest)
    obj = float(res.fun)

    return StackDesign(
        name=f"{nL}L [{', '.join(mat_names)}]",
        materials=mat_names,
        thickness_nm=xbest.copy(),
        Rw=Rw,
        Jsc_A_m2=Jsc,
        Jsc_mA_cm2=Jsc * 0.1,  # 1 A/m^2 = 0.1 mA/cm^2
        cost=cost,
        obj=obj,
    )


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    wl = np.linspace(300, 1100, 801)

    # Substrate (Si)
    n_si = si_green2008_300K_sparse()

    # Coatings (dispersion-based)
    mat_SiO2 = siO2_fused_silica_malitson1965()
    mat_Si3N4 = si3n4_luke2015()
    mat_TiO2 = tio2_rutile_devore1951_o_ray()

    candidates = [
        ("SiO2", mat_SiO2),
        ("Si3N4", mat_Si3N4),
        ("TiO2", mat_TiO2),
    ]

    lam_cost = 0.25
    cost_per_nm = 0.0020

    # Choose optimization target here:
    # objective_mode = "Rw"       -> minimize reflectance (energy-weighted by AM1.5G) + cost penalty
    # objective_mode = "Jsc"      -> maximize Jsc proxy (ignores cost)
    # objective_mode = "Jsc_cost" -> maximize Jsc proxy with cost penalty
    objective_mode = "Jsc_cost"

    designs: List[StackDesign] = []

    print(f"=== OPT MODE: {objective_mode} ===")

    # 1-layer
    for name, mat in candidates:
        d = optimize_stack(
            wl, substrate=n_si,
            layer_mats=[(name, mat)],
            thickness_bounds_nm=(20.0, 120.0),
            lam_cost=lam_cost, cost_per_nm=cost_per_nm,
            maxiter=160, seed=2,
            objective_mode=objective_mode,
        )
        designs.append(d)
        print(f"1L [{name}]  t={d.thickness_nm}  obj={d.obj:.6f}  Rw={d.Rw:.6f}  Jsc≈{d.Jsc_mA_cm2:.2f} mA/cm²  cost={d.cost:.4f}")

    # 2-layer (pairs)
    for i in range(len(candidates)):
        for j in range(i+1, len(candidates)):
            (n1, m1) = candidates[i]
            (n2, m2) = candidates[j]
            d = optimize_stack(
                wl, substrate=n_si,
                layer_mats=[(n1, m1), (n2, m2)],
                thickness_bounds_nm=(20.0, 120.0),
                lam_cost=lam_cost, cost_per_nm=cost_per_nm,
                maxiter=200, seed=3,
                objective_mode=objective_mode,
            )
            designs.append(d)
            print(f"2L [{n1}, {n2}]  t={d.thickness_nm}  obj={d.obj:.6f}  Rw={d.Rw:.6f}  Jsc≈{d.Jsc_mA_cm2:.2f} mA/cm²  cost={d.cost:.4f}")

    # 3-layer (few permutations)
    perms = [
        [("SiO2", mat_SiO2), ("Si3N4", mat_Si3N4), ("TiO2", mat_TiO2)],
        [("SiO2", mat_SiO2), ("TiO2", mat_TiO2), ("Si3N4", mat_Si3N4)],
        [("Si3N4", mat_Si3N4), ("SiO2", mat_SiO2), ("TiO2", mat_TiO2)],
    ]
    for layer_mats in perms:
        d = optimize_stack(
            wl, substrate=n_si,
            layer_mats=layer_mats,
            thickness_bounds_nm=(20.0, 120.0),
            lam_cost=lam_cost, cost_per_nm=cost_per_nm,
            maxiter=240, seed=4,
            objective_mode=objective_mode,
        )
        designs.append(d)
        names = [nm for nm, _ in layer_mats]
        print(f"3L [{', '.join(names)}]  t={d.thickness_nm}  obj={d.obj:.6f}  Rw={d.Rw:.6f}  Jsc≈{d.Jsc_mA_cm2:.2f} mA/cm²  cost={d.cost:.4f}")

    # Best per layer count
    print("\n=== BEST PER LAYER COUNT ===")
    for L in [1, 2, 3]:
        subset = [d for d in designs if len(d.materials) == L]
        best = min(subset, key=lambda x: x.obj)
        print(f"{L} layers: [{', '.join(best.materials)}]  t={best.thickness_nm}  obj={best.obj:.6f}  Rw={best.Rw:.6f}  Jsc≈{best.Jsc_mA_cm2:.2f} mA/cm²  cost={best.cost:.4f}")

    # Plot reflectance curves for best 1L and 2L (by objective)
    best1 = min([d for d in designs if len(d.materials) == 1], key=lambda x: x.obj)
    best2 = min([d for d in designs if len(d.materials) == 2], key=lambda x: x.obj)

    name2mat = {"SiO2": mat_SiO2, "Si3N4": mat_Si3N4, "TiO2": mat_TiO2}

    def design_to_layers(dsgn: StackDesign) -> List[Tuple[MaterialFn, float]]:
        return [(name2mat[dsgn.materials[i]], float(dsgn.thickness_nm[i])) for i in range(len(dsgn.materials))]

    R1 = stack_reflectance(wl, n_in=const_nk(1.0), layers=design_to_layers(best1), n_out=n_si)
    R2 = stack_reflectance(wl, n_in=const_nk(1.0), layers=design_to_layers(best2), n_out=n_si)

    plt.figure()
    plt.plot(wl, R1, label=f"Best 1L {best1.name}")
    plt.plot(wl, R2, label=f"Best 2L {best2.name}")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance R")
    plt.title(f"Optimized AR stacks on Si (objective_mode={objective_mode})")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.show()

    # Plot AM1.5G irradiance used (for sanity)
    E = am15g_interpolated(wl)
    plt.figure()
    plt.plot(wl, E)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("AM1.5G spectral irradiance (W/m²/nm)")
    plt.title("AM1.5G (ASTM G173 abbreviated, interpolated)")
    plt.grid(True)
    plt.show()
