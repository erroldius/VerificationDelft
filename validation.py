# validation.py
import numpy as np

import main  # this is your main.py module
from materials import read_materials

# Ensure plots are off when imported
main.PLOT = False


# -------------------------
# Experimental datasets
# -------------------------
EXP = {
    "beam_3pb": {
        "F_mean": 1000.0, "F_std": 0.5,
        "L_mean": 150.0,  "L_std": 0.5,
        "d_mean": 10.4,   "d_std": 0.1,
        "disp_mm": np.array([1.06266642, 1.03830831, 1.02639098, 1.00690618, 0.99543703]),
        "freq_hz": np.array([33.4883, 33.6830, 33.7804, 33.9426, 34.0400]),
    },
    "truss": {
        "F_mean": 1000.0, "F_std": 0.5,
        "L_mean": 200.0,  "L_std": 0.5,
        "disp_mm": np.array([0.0036992, 0.0033715, 0.0034925, 0.0035520, 0.0033632]),
        "freq_hz": np.array([86.84496159210512, 86.72899779527168, 86.6132058451006, 86.49758578140317, 86.38213763889856]),
    }
}


# -------------------------
# Helpers
# -------------------------
def exp_stats(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1))


def node_uy(output: dict, node: int, dofs_per_node: int) -> float:
    """Return Uy at a given node (node numbers are 1-based)."""
    u = output["U"].reshape(-1)
    return float(u[dofs_per_node * (node - 1) + 1])


def first_freq(output: dict) -> float:
    """Return first eigenfrequency in Hz."""
    f = output["eigenfrequencies"]
    return float(f[0]) if len(f) else float("nan")


def build_common_input(name: str, points: np.ndarray, parts: np.ndarray,
                       elem_type: np.ndarray, part_materials_1based: list[int],
                       part_sections_1based: list[int],
                       forces: list[dict], bcs: list[dict],
                       sections: list[dict],
                       nFreq: int = 5, plot_scale: float = 1.0,
                       seeds: int = 0, lump_mass: int = 0) -> dict:
    """
    Build an input dict compatible with your MechRes2D pipeline.

    NOTE: material/section numbering in the PDF is 1-based; your code uses 0-based indices.
          So we subtract 1 here.
    """
    materials = read_materials("materials.toml")  # reload each time (avoids E being scaled repeatedly)

    n_points = points.shape[1]
    n_parts  = parts.shape[1]

    # Convert 1-based IDs from the PDF to 0-based indices used in Mesh.assign_element_properties()
    mat_idx = np.array([m - 1 for m in part_materials_1based], dtype=int)
    sec_idx = np.array([s - 1 for s in part_sections_1based], dtype=int)

    # Boundary condition vector (3 dof per point initially)
    bc_vec = np.zeros((3 * n_points,), dtype=float)
    for c in bcs:
        p = c["point"]
        bc_vec[3*(p-1) + 0] = c["DOF"][0]
        bc_vec[3*(p-1) + 1] = c["DOF"][1]
        bc_vec[3*(p-1) + 2] = c["DOF"][2]

    # Force vector (3 dof per point initially)
    P = np.zeros((3 * n_points, 1), dtype=float)
    for f in forces:
        p = f["point"]
        axis = f["axis"]  # 0=x, 1=y
        P[3*(p-1) + axis, 0] += f["magnitude"]

    # Thermal vector (no thermal load for these mechanical validations)
    T = np.zeros((n_points, 1), dtype=float)

    # Seed array: keep zeros unless you want refinement per part
    seed_array = np.zeros((n_parts,), dtype=float)
    if seeds != 0 and np.all(elem_type == 1):
        seed_array[:] = seeds

    return {
        "name": name,
        "points": points,
        "parts": parts,
        "type": elem_type,
        "seed_array": seed_array,
        "material_indeces": mat_idx,
        "section_indeces": sec_idx,
        "bc": bc_vec,
        "P": P,
        "T": T,
        "mat": materials,
        "sec": sections,
        "seeds": seeds,
        "lump_mass": lump_mass,
        "nFreq": nFreq,
        "plot_scale": plot_scale,
    }


# -------------------------
# Case builders
# -------------------------
def build_beam_3pb(F: float, L: float, d: float) -> tuple[dict, int]:
    """
    Full 3-point bending beam:
      Node 1: left support
      Node 2: mid-span (load)
      Node 3: right support
    """
    # Geometry (straight beam on x-axis)
    points = np.array([
        [0.0, L/2.0, L],
        [0.0, 0.0,  0.0]
    ], dtype=float)

    parts = np.array([
        [1, 2],
        [2, 3]
    ], dtype=int)

    # Beam elements
    elem_type = np.ones((parts.shape[1],), dtype=int)

    # Section #1: A from d^2, I taken from code's section 1 (use your known constant)
    # If you want, you can also read I from your telescope.toml section list.
    I_section1 = 974.882  # [mm^4] matches your current section-1 value
    sections = [
        {"A": d**2, "I": I_section1},
        # keep a dummy second section if you want, not used here
        {"A": 1.0, "I": 1.0},
    ]

    # Simply supported:
    # left pin: ux=0, uy=0, theta free
    # right roller: uy=0, ux free, theta free
    bcs = [
        {"point": 1, "DOF": [1, 1, 0]},
        {"point": 3, "DOF": [0, 1, 0]},
    ]

    forces = [
        {"point": 2, "axis": 1, "magnitude": -F},
    ]

    inp = build_common_input(
        name="beam_3pb",
        points=points,
        parts=parts,
        elem_type=elem_type,
        part_materials_1based=[1, 1],   # material #1 on both parts (PDF numbering)
        part_sections_1based=[1, 1],    # section #1 on both parts (PDF numbering)
        forces=forces,
        bcs=bcs,
        sections=sections,
        nFreq=5,
        plot_scale=1.0,
        seeds=0,
        lump_mass=0,
    )
    center_node = 2
    return inp, center_node


def build_truss(F: float, L: float) -> tuple[dict, int]:
    """
    Truss from Fig. 9: 45° diagonals, mid-bottom loaded, simply supported ends.
    Nodes:
      1: left support (0,0)
      2: mid-bottom (L/2,0)  <-- load
      3: right support (L,0)
      4: top apex (L/2, L/2)  (45°)
    Members:
      1-2, 2-3 (bottom chord)
      1-4, 4-3 (diagonals)
      4-2 (vertical)
    """
    points = np.array([
        [0.0,  L/2.0, L,    L/2.0],
        [0.0,  0.0,   0.0,  L/2.0]
    ], dtype=float)

    parts = np.array([
        [1, 2, 1, 4, 4],
        [2, 3, 4, 3, 2]
    ], dtype=int)

    # Rod elements
    elem_type = np.zeros((parts.shape[1],), dtype=int)

    # Section #2: use code's section 2 area; I is irrelevant for rods here
    sections = [
        {"A": 1.0, "I": 1.0},         # dummy section 1
        {"A": 400.0, "I": 1.0},       # section 2 (matches your current section-2 area)
    ]

    bcs = [
        {"point": 1, "DOF": [1, 1, 0]},  # pin
        {"point": 3, "DOF": [0, 1, 0]},  # roller (uy fixed)
    ]

    forces = [
        {"point": 2, "axis": 1, "magnitude": -F},
    ]

    inp = build_common_input(
        name="truss",
        points=points,
        parts=parts,
        elem_type=elem_type,
        part_materials_1based=[2]*parts.shape[1],  # material #2 everywhere (PDF numbering)
        part_sections_1based=[2]*parts.shape[1],   # section #2 everywhere (PDF numbering)
        forces=forces,
        bcs=bcs,
        sections=sections,
        nFreq=5,
        plot_scale=1.0,
        seeds=0,
        lump_mass=0,  # consistent mass (set 1 if you want lumped)
    )
    center_node = 2
    return inp, center_node


# -------------------------
# Validation runner
# -------------------------
def run_single(case_name: str) -> None:
    if case_name == "beam_3pb":
        cfg = EXP["beam_3pb"]
        inp, center = build_beam_3pb(cfg["F_mean"], cfg["L_mean"], cfg["d_mean"])
        dofs = 3
        exp_disp_mu, exp_disp_s = exp_stats(cfg["disp_mm"])
        exp_f_mu, exp_f_s = exp_stats(cfg["freq_hz"])

    elif case_name == "truss":
        cfg = EXP["truss"]
        inp, center = build_truss(cfg["F_mean"], cfg["L_mean"])
        dofs = 2
        exp_disp_mu, exp_disp_s = exp_stats(cfg["disp_mm"])
        exp_f_mu, exp_f_s = exp_stats(cfg["freq_hz"])

    else:
        raise ValueError("Unknown case_name")

    out = main.MechRes2D(inp)

    uy = abs(node_uy(out, center, dofs))
    f1 = first_freq(out)

    disp_err = uy - exp_disp_mu
    freq_err = f1 - exp_f_mu

    print(f"\n=== {case_name} ===")
    print(f"Model |Uy(center)| [mm] = {uy:.6g}")
    print(f"Exp   mean±std    [mm] = {exp_disp_mu:.6g} ± {exp_disp_s:.6g}")
    print(f"Abs error [mm]          = {disp_err:.6g}")
    print(f"Rel error [%]           = {100*disp_err/exp_disp_mu:.3g}")
    print(f"z-score (vs exp std)    = {disp_err/exp_disp_s:.3g}")

    print(f"\nModel f1 [Hz]            = {f1:.6g}")
    print(f"Exp   mean±std [Hz]      = {exp_f_mu:.6g} ± {exp_f_s:.6g}")
    print(f"Abs error [Hz]           = {freq_err:.6g}")
    print(f"Rel error [%]            = {100*freq_err/exp_f_mu:.3g}")
    print(f"z-score (vs exp std)     = {freq_err/exp_f_s:.3g}")


def run_monte_carlo(case_name: str, n: int = 200) -> None:
    """
    Optional uncertainty propagation using the input standard deviations from the PDF.
    This is useful to compare distributions instead of single nominal values.
    """
    rng = np.random.default_rng(0)

    if case_name == "beam_3pb":
        cfg = EXP["beam_3pb"]
        F = rng.normal(cfg["F_mean"], cfg["F_std"], size=n)
        L = rng.normal(cfg["L_mean"], cfg["L_std"], size=n)
        d = rng.normal(cfg["d_mean"], cfg["d_std"], size=n)

        dofs = 3
        center = 2
        disp = np.zeros(n)
        freq = np.zeros(n)

        for i in range(n):
            inp, _ = build_beam_3pb(float(F[i]), float(L[i]), float(d[i]))
            out = main.MechRes2D(inp)
            disp[i] = abs(node_uy(out, center, dofs))
            freq[i] = first_freq(out)

    elif case_name == "truss":
        cfg = EXP["truss"]
        F = rng.normal(cfg["F_mean"], cfg["F_std"], size=n)
        L = rng.normal(cfg["L_mean"], cfg["L_std"], size=n)

        dofs = 2
        center = 2
        disp = np.zeros(n)
        freq = np.zeros(n)

        for i in range(n):
            inp, _ = build_truss(float(F[i]), float(L[i]))
            out = main.MechRes2D(inp)
            disp[i] = abs(node_uy(out, center, dofs))
            freq[i] = first_freq(out)

    else:
        raise ValueError("Unknown case_name")

    mu_d, s_d = float(disp.mean()), float(disp.std(ddof=1))
    mu_f, s_f = float(freq.mean()), float(freq.std(ddof=1))

    print(f"\n--- Monte Carlo ({case_name}, n={n}) ---")
    print(f"Predicted |Uy| mean±std [mm] = {mu_d:.6g} ± {s_d:.6g}")
    print(f"Predicted f1   mean±std [Hz] = {mu_f:.6g} ± {s_f:.6g}")


if __name__ == "__main__":
    run_single("beam_3pb")
    run_single("truss")

    # Optional:
    # run_monte_carlo("beam_3pb", n=200)
    # run_monte_carlo("truss", n=200)
