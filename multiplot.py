import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.special import logsumexp


class IsingMpembaChain:
    def __init__(self, N, J, h, left_boundary=1, right_boundary=1):
        self.N = N
        self.J = J
        self.h = h
        self.left_boundary = left_boundary
        self.right_boundary = right_boundary

        self.num_states = 2 ** N
        self.states = np.arange(self.num_states)

        # spins[state, k] in {-1,+1}
        self.spins = 2 * ((self.states[:, None] >> np.arange(N)) & 1) - 1

        self.energies = self.compute_energies()

    def compute_energies(self):
        s = self.spins

        interaction = self.left_boundary * s[:, 0]
        interaction += np.sum(s[:, :-1] * s[:, 1:], axis=1)
        interaction += s[:, -1] * self.right_boundary

        field = np.sum(s, axis=1)

        return -self.J * interaction - self.h * field

    def flip_state(self, state, k):
        return state ^ (1 << k)

    def build_symmetric_generator(self, T_b):
        beta_b = 1.0 / T_b

        rows = []
        cols = []
        data = []

        diagonal = np.zeros(self.num_states)

        for j in range(self.num_states):
            Ej = self.energies[j]

            for k in range(self.N):
                i = self.flip_state(j, k)
                Ei = self.energies[i]

                # original rate R_ij
                rate = np.exp(
                    -0.5 * beta_b * (Ei - Ej)
                )

                diagonal[j] -= rate

                # symmetrized off-diagonal entry is 1
                rows.append(i)
                cols.append(j)
                data.append(1.0)

        for j in range(self.num_states):
            rows.append(j)
            cols.append(j)
            data.append(diagonal[j])

        S = coo_matrix(
            (data, (rows, cols)),
            shape=(self.num_states, self.num_states)
        ).tocsr()

        print("Symmetry error:", np.max(np.abs(S - S.T)))

        return S

    def a_k(self, T, T_b, f_k):
        beta_b = 1.0 / T_b
        beta_T = 1.0 / T

        log_Z_T = logsumexp(-beta_T * self.energies)

        # F^{1/2} p_T
        log_vec = (
            0.5 * beta_b * self.energies
            - beta_T * self.energies
            - log_Z_T
        )

        vec = np.exp(log_vec)

        return np.dot(f_k, vec) / np.dot(f_k, f_k)

    def compute_slow_modes(self, S, k=6):
        eigvals, eigvecs = eigsh(
            S,
            k=k,
            sigma=1e-8,      # target eigenvalues closest to 0
            which="LM",
            tol=1e-10,
            maxiter=50000
        )

        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        return eigvals, eigvecs

    def plot_a2(self, T_b, T_c, T_h, T_max=10.0, steps=300):
        S = self.build_symmetric_generator(T_b)

        eigvals, eigvecs = self.compute_slow_modes(S, k=6)

        print("Eigenvalues closest to zero:")
        print(eigvals[:6])

        f2 = eigvecs[:, 1]

        T_vals = np.linspace(T_b, T_max, steps)

        a2_vals = np.array([
            self.a_k(T, T_b, f2)
            for T in T_vals
        ])

        # eigenvector sign is arbitrary
        if a2_vals[1] < 0:
            a2_vals *= -1
            f2 *= -1

        a2_c = self.a_k(T_c, T_b, f2)
        a2_h = self.a_k(T_h, T_b, f2)

        print("a2(T_b):", self.a_k(T_b, T_b, f2))
        print("a2(T_c):", a2_c)
        print("a2(T_h):", a2_h)
        print("Weak Mpemba condition:", abs(a2_h) < abs(a2_c))

        plt.figure(figsize=(7, 4))

        plt.plot(T_vals, a2_vals, label=r"$a_2(T)$")
        plt.axhline(0, color="black", linewidth=1)

        plt.axvline(T_b, linestyle=":", label=r"$T_b$")
        plt.axvline(T_c, linestyle="--", label=r"$T_c$")
        plt.axvline(T_h, linestyle="--", label=r"$T_h$")

        plt.xlabel(r"Temperature $T$")
        plt.ylabel(r"$a_2(T)$")
        plt.title(r"Markovian Mpemba coefficient $a_2(T)$")
        plt.legend()
        plt.tight_layout()
        plt.show()

        return T_vals, a2_vals, eigvals, eigvecs


if __name__ == "__main__":

    T_b = 1.55
    T_c = 4
    T_h = 5
    T_max = 10
    steps = 300

    # Reverse order: 1.40 -> 1.20
    h_values = np.linspace(1.35, 1.2, 6)

    fig, axes = plt.subplots(
        2, 3,
        figsize=(12, 7),
        sharex=True,
        sharey=True
    )
    axes = axes.ravel()

    for ax, h in zip(axes, h_values):

        model = IsingMpembaChain(
            N=7,
            J=-0.5,
            h=h,
            left_boundary=1,
            right_boundary=1
        )

        S = model.build_symmetric_generator(T_b)
        eigvals, eigvecs = model.compute_slow_modes(S, k=6)

        f2 = eigvecs[:, 1]

        T_vals = np.linspace(T_b, T_max, steps)

        a2_vals = np.array([
            model.a_k(T, T_b, f2)
            for T in T_vals
        ])

        # Fix arbitrary eigenvector sign
        if a2_vals[1] < 0:
            a2_vals *= -1

        ax.plot(T_vals, a2_vals)
        ax.axhline(0, color="black", linewidth=1)

        # Small label indicating h value
        ax.set_title(f"$h={h:.2f}$")

        # Remove axis labels
        ax.set_xlabel("")
        ax.set_ylabel("")

    plt.tight_layout()
    plt.show()