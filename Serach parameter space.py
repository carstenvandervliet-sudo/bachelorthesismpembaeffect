import itertools
import numpy as np
import matplotlib.pyplot as plt


class SmallIsingMpemba:
    def __init__(self, N, J, h, left_boundary=1, right_boundary=1):
        """
        N = number of free spins.
        Fixed endpoints are added outside the chain:
            s_0 = left_boundary
            s_{N+1} = right_boundary
        """
        self.N = N
        self.J = J
        self.h = h
        self.left_boundary = left_boundary
        self.right_boundary = right_boundary

        self.configs = list(itertools.product([-1, 1], repeat=N))
        self.num_states = len(self.configs)
        self.idx = {s: i for i, s in enumerate(self.configs)}

        self.energies = np.array([
            self.energy(s)
            for s in self.configs
        ])

    # --------------------------------------------------
    # Energy
    # --------------------------------------------------
    def energy(self, sigma):
        full = (self.left_boundary,) + sigma + (self.right_boundary,)

        interaction = sum(
            full[i] * full[i + 1]
            for i in range(len(full) - 1)
        )

        field = sum(sigma)

        return -self.J * interaction - self.h * field

    # --------------------------------------------------
    # Neighbor relation: one free spin flip
    # --------------------------------------------------
    def flip(self, sigma, k):
        s = list(sigma)
        s[k] *= -1
        return tuple(s)

    def neighbors(self, sigma):
        return [
            self.flip(sigma, k)
            for k in range(self.N)
        ]

    # --------------------------------------------------
    # Gibbs distribution
    # --------------------------------------------------
    def gibbs(self, T):
        weights = np.exp(-self.energies / T)
        return weights / np.sum(weights)

    # --------------------------------------------------
    # Generator R with column-sum-zero convention
    # --------------------------------------------------
    def generator(self, T_b):
        beta_b = 1.0 / T_b
        R = np.zeros((self.num_states, self.num_states))

        for sigma in self.configs:
            j = self.idx[sigma]
            Ej = self.energies[j]

            for eta in self.neighbors(sigma):
                i = self.idx[eta]
                Ei = self.energies[i]

                R[i, j] = np.exp(
                    -0.5 * beta_b * (Ei - Ej)
                )

        for j in range(self.num_states):
            R[j, j] = -(np.sum(R[:, j]) - R[j, j])

        return R

    # --------------------------------------------------
    # Symmetrized generator S = F^{1/2} R F^{-1/2}
    # F_ii = exp(beta_b E_i)
    # --------------------------------------------------
    def symmetrized_generator(self, T_b):
        R = self.generator(T_b)
        beta_b = 1.0 / T_b

        Fsqrt = np.diag(np.exp(0.5 * beta_b * self.energies))
        Finvsqrt = np.diag(np.exp(-0.5 * beta_b * self.energies))

        S = Fsqrt @ R @ Finvsqrt

        return R, S

    # --------------------------------------------------
    # Spectral decomposition
    # --------------------------------------------------
    def spectral_data(self, T_b):
        R, S = self.symmetrized_generator(T_b)

        eigvals, fvecs = np.linalg.eigh(S)

        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        fvecs = fvecs[:, order]

        diagnostics = {
            "max_column_sum_error": np.max(np.abs(R.sum(axis=0))),
            "symmetry_error": np.max(np.abs(S - S.T)),
            "eigvals": eigvals
        }

        return eigvals, fvecs, diagnostics

    # --------------------------------------------------
    # Coefficient a_k(T)
    # k=1 means equilibrium mode.
    # k=2 means slowest nonzero mode.
    # --------------------------------------------------
    def a_k(self, T, T_b, fvecs, k):
        beta_b = 1.0 / T_b
        p = self.gibbs(T)

        Fsqrt_p = np.exp(0.5 * beta_b * self.energies) * p

        f = fvecs[:, k - 1]

        return np.dot(f, Fsqrt_p) / np.dot(f, f)

    # --------------------------------------------------
    # Compute curve a_k(T)
    # --------------------------------------------------
    def coefficient_curve(self, T_b, T_values, k=2):
        eigvals, fvecs, diagnostics = self.spectral_data(T_b)

        values = np.array([
            self.a_k(T, T_b, fvecs, k)
            for T in T_values
        ])

        # eigenvector sign is arbitrary; flip for prettier plot
        if len(values) > 1 and values[1] < 0:
            values *= -1

        return values, eigvals, fvecs, diagnostics

    # --------------------------------------------------
    # Plot a2(T)
    # --------------------------------------------------
    def plot_a2(self, T_b, T_values, title_extra=""):
        a2_values, eigvals, fvecs, diagnostics = self.coefficient_curve(
            T_b,
            T_values,
            k=2
        )

        print("\nDiagnostics")
        print("-----------")
        print("Column-sum error:", diagnostics["max_column_sum_error"])
        print("Symmetry error:", diagnostics["symmetry_error"])
        print("Eigenvalues:", eigvals)
        print("a2(T_b):", self.a_k(T_b, T_b, fvecs, 2))

        plt.figure(figsize=(7, 4))
        plt.plot(T_values, a2_values, label=r"$a_2(T)$")
        plt.axhline(0, color="black", linewidth=1)
        plt.axvline(T_b, linestyle=":", label=r"$T_b$")
        plt.xlabel(r"Temperature $T$")
        plt.ylabel(r"$a_2(T)$")
        plt.title(r"$a_2(T)$ " + title_extra)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        return a2_values, eigvals, fvecs, diagnostics


# ======================================================
# Search for small Ising systems with nonmonotone a2(T)
# ======================================================

def is_nonmonotone(values, tolerance=1e-6):
    """
    Detects whether the curve first increases and later decreases,
    or first decreases and later increases.
    """
    diffs = np.diff(values)

    max_abs = max(1.0, np.max(np.abs(values)))
    tol = tolerance * max_abs

    signs = np.sign(diffs[np.abs(diffs) > tol])

    if len(signs) < 2:
        return False

    return np.any(signs[:-1] * signs[1:] < 0)


def search_parameters(
    N_values=(7, 8, 9),
    J_values=np.linspace(-5, 0, 13),
    h_values=np.linspace(0, 5, 20),
    Tb_values=np.linspace(0.2, 2, 9),
    T_max=20.0,
    steps=200
):
    """
    Searches small Ising chains for nonmonotone a2(T).
    """

    candidates = []

    for N in N_values:
        for J in J_values:
            if abs(J) < 1e-12:
                continue

            for h in h_values:
                for T_b in Tb_values:

                    model = SmallIsingMpemba(
                        N=N,
                        J=J,
                        h=h,
                        left_boundary=1,
                        right_boundary=1
                    )

                    T_values = np.linspace(T_b, T_max, steps)

                    try:
                        a2_values, eigvals, _, diagnostics = model.coefficient_curve(
                            T_b,
                            T_values,
                            k=2
                        )

                        # skip bad numerical cases
                        if diagnostics["max_column_sum_error"] > 1e-8:
                            continue
                        if diagnostics["symmetry_error"] > 1e-8:
                            continue
                        if abs(eigvals[0]) > 1e-8:
                            continue

                        if is_nonmonotone(a2_values):
                            score = np.max(a2_values) - np.min(a2_values)

                            candidates.append({
                                "N": N,
                                "J": J,
                                "h": h,
                                "T_b": T_b,
                                "score": score,
                                "lambda2": eigvals[1],
                                "lambda3": eigvals[2],
                            })

                            print(
                                "Found:",
                                candidates[-1]
                            )

                    except Exception:
                        pass

    candidates = sorted(
        candidates,
        key=lambda x: x["score"],
        reverse=True
    )

    return candidates


# ======================================================
# Example run
# ======================================================

if __name__ == "__main__":

    # --------------------------------------------------
    # 1. Search for a small reproducible example
    # --------------------------------------------------

    candidates = search_parameters(
        N_values=(7, 8, 9),
        J_values=np.linspace(-7, 0, 21),
        h_values=np.linspace(0, 5, 20),
        Tb_values=np.linspace(0.2, 2, 9),
        T_max=20.0,
        steps=200
    )

    print("\nTop candidates:")
    for c in candidates[:10]:
        print(c)

    # --------------------------------------------------
    # 2. Plot best candidate
    # --------------------------------------------------

    if candidates:
        best = candidates[0]

        model = SmallIsingMpemba(
            N=best["N"],
            J=best["J"],
            h=best["h"],
            left_boundary=1,
            right_boundary=1
        )

        T_b = best["T_b"]
        T_values = np.linspace(T_b, 10.0, 400)

        model.plot_a2(
            T_b,
            T_values,
            title_extra=(
                f"for N={best['N']}, "
                f"J={best['J']:.2f}, "
                f"h={best['h']:.2f}, "
                f"T_b={T_b:.2f}"
            )
        )

    else:
        print("No nonmonotone cases found. Try expanding the search grid.")