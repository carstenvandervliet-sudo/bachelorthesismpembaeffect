import numpy as np
import matplotlib.pyplot as plt
import heapq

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

        self.spins = 2 * ((self.states[:, None] >> np.arange(N)) & 1) - 1
        self.energies = self.compute_energies()

        self.neighbor_map = {
            s: [self.flip_state(s, k) for k in range(self.N)]
            for s in self.states
        }

    def compute_energies(self):
        s = self.spins

        interaction = self.left_boundary * s[:, 0]
        interaction += np.sum(s[:, :-1] * s[:, 1:], axis=1)
        interaction += s[:, -1] * self.right_boundary

        field = np.sum(s)

        return -self.J * interaction - self.h * np.sum(s, axis=1)

    def flip_state(self, state, k):
        return state ^ (1 << k)

    # ==================================================
    # Full generator R
    # ==================================================

    def build_symmetric_generator(self, T_b):
        beta_b = 1.0 / T_b

        rows, cols, data = [], [], []
        diagonal = np.zeros(self.num_states)

        for j in self.states:
            Ej = self.energies[j]

            for i in self.neighbor_map[j]:
                Ei = self.energies[i]

                rate = np.exp(-0.5 * beta_b * (Ei - Ej))
                diagonal[j] -= rate

                rows.append(i)
                cols.append(j)
                data.append(1.0)

        for j in self.states:
            rows.append(j)
            cols.append(j)
            data.append(diagonal[j])

        S = coo_matrix(
            (data, (rows, cols)),
            shape=(self.num_states, self.num_states)
        ).tocsr()

        print("Full S symmetry error:", np.max(np.abs(S - S.T)))

        return S

    def compute_slow_modes(self, S, k=6):
        eigvals, eigvecs = eigsh(
            S,
            k=k,
            sigma=1e-8,
            which="LM",
            tol=1e-10,
            maxiter=50000
        )

        order = np.argsort(eigvals)[::-1]
        return eigvals[order], eigvecs[:, order]

    def a_k_full(self, T, T_b, f_k):
        beta_b = 1.0 / T_b
        beta_T = 1.0 / T

        log_Z_T = logsumexp(-beta_T * self.energies)

        log_vec = (
            0.5 * beta_b * self.energies
            - beta_T * self.energies
            - log_Z_T
        )

        vec = np.exp(log_vec)

        return np.dot(f_k, vec) / np.dot(f_k, f_k)

    # ==================================================
    # Wells / basins
    # ==================================================

    def is_metastable(self, state):
        E = self.energies[state]
        return all(self.energies[n] >= E for n in self.neighbor_map[state])

    def metastable_states(self):
        return [s for s in self.states if self.is_metastable(s)]

    def steepest_descent(self, state):
        current = state

        while True:
            E = self.energies[current]

            lower = [
                n for n in self.neighbor_map[current]
                if self.energies[n] < E
            ]

            if not lower:
                return current

            current = min(lower, key=lambda x: self.energies[x])

    def wells(self):
        basins = {}

        for s in self.states:
            m = self.steepest_descent(s)

            if m not in basins:
                basins[m] = []

            basins[m].append(s)

        return basins

    # ==================================================
    # Communication height
    # ==================================================

    def communication_height(self, start, target):
        pq = [(self.energies[start], start)]
        best = {start: self.energies[start]}

        while pq:
            barrier, state = heapq.heappop(pq)

            if state == target:
                return barrier

            if barrier > best[state]:
                continue

            for nbr in self.neighbor_map[state]:
                new_barrier = max(barrier, self.energies[nbr])

                if nbr not in best or new_barrier < best[nbr]:
                    best[nbr] = new_barrier
                    heapq.heappush(pq, (new_barrier, nbr))

        return np.inf

    # ==================================================
    # Coarse-grained K matrix
    # ==================================================

    def build_K(self, T_b):
        beta_b = 1.0 / T_b

        basins = self.wells()
        minima = list(basins.keys())
        m = len(minima)

        K = np.zeros((m, m))

        for j, u in enumerate(minima):
            Eu = self.energies[u]

            for i, v in enumerate(minima):
                if i == j:
                    continue

                phi = self.communication_height(u, v)

                # column convention: rate from j to i
                K[i, j] = np.exp(-beta_b * (phi - Eu))

        for j in range(m):
            K[j, j] = -(np.sum(K[:, j]) - K[j, j])

        return K, minima, basins

    def symmetrise_K(self, K, minima, T_b):
        beta_b = 1.0 / T_b

        E_min = np.array([self.energies[m] for m in minima])

        Fsqrt = np.diag(np.exp(0.5 * beta_b * E_min))
        Finvsqrt = np.diag(np.exp(-0.5 * beta_b * E_min))

        S_K = Fsqrt @ K @ Finvsqrt

        print("K symmetry error:", np.max(np.abs(S_K - S_K.T)))

        return S_K

    def coarse_distribution(self, T, basins, minima):
        beta_T = 1.0 / T

        log_weights = -beta_T * self.energies
        log_Z = logsumexp(log_weights)

        p_full = np.exp(log_weights - log_Z)

        p_coarse = np.array([
            np.sum(p_full[basins[m]])
            for m in minima
        ])

        return p_coarse

    def a_k_K(self, T, T_b, f_k, basins, minima):
        beta_b = 1.0 / T_b

        E_min = np.array([self.energies[m] for m in minima])
        p_T = self.coarse_distribution(T, basins, minima)

        Fsqrt_p = np.exp(0.5 * beta_b * E_min) * p_T

        return np.dot(f_k, Fsqrt_p) / np.dot(f_k, f_k)

    # ==================================================
    # Plot comparison
    # ==================================================

    def plot_full_vs_K_a2(self, T_b, T_c, T_h, T_max=10.0, steps=300):
        T_vals = np.linspace(T_b, T_max, steps)

        # full R
        S = self.build_symmetric_generator(T_b)
        eigvals_R, eigvecs_R = self.compute_slow_modes(S, k=6)

        f2_R = eigvecs_R[:, 1]

        a2_R = np.array([
            self.a_k_full(T, T_b, f2_R)
            for T in T_vals
        ])

        if a2_R[1] < 0:
            a2_R *= -1
            f2_R *= -1

        # coarse K
        K, minima, basins = self.build_K(T_b)
        if len(minima) < 2:
            print("\nOnly one well found.")
            print("K has no nontrivial second eigenvector.")
            print("Skipping coarse-grained K comparison.")

            plt.figure(figsize=(7, 4))
            plt.plot(T_vals, a2_R / np.max(np.abs(a2_R)), label="Full R")
            plt.axhline(0, color="black", linewidth=1)
            plt.axvline(T_b, linestyle=":", label=r"$T_b$")
            plt.axvline(T_c, linestyle="--", label=r"$T_c$")
            plt.axvline(T_h, linestyle="--", label=r"$T_h$")
            plt.xlabel("Temperature T")
            plt.ylabel("normalized $a_2(T)$")
            plt.title(r"Full-state $a_2(T)$; no nontrivial $K$")
            plt.legend()
            plt.tight_layout()
            plt.show()

            return {
                "T_vals": T_vals,
                "a2_R": a2_R,
                "a2_K": None,
                "eigvals_R": eigvals_R,
                "eigvals_K": None,
                "K": K,
                "minima": minima,
                "basins": basins,
            }
        S_K = self.symmetrise_K(K, minima, T_b)

        eigvals_K, eigvecs_K = np.linalg.eigh(S_K)
        order = np.argsort(eigvals_K)[::-1]
        eigvals_K = eigvals_K[order]
        eigvecs_K = eigvecs_K[:, order]

        f2_K = eigvecs_K[:, 1]

        a2_K = np.array([
            self.a_k_K(T, T_b, f2_K, basins, minima)
            for T in T_vals
        ])

        if a2_K[1] < 0:
            a2_K *= -1
            f2_K *= -1

        print("\nFull R eigenvalues:")
        print(eigvals_R[:6])

        print("\nK eigenvalues:")
        print(eigvals_K)

        print("\ndifferenc in smallest nonzero eigenvalue:")
        print(eigvals_R[1]- eigvals_K[1])

        print("\nNumber of wells:", len(minima))
        print("Metastable minima and energies:")
        for i, m in enumerate(minima):
            print(i, m, "E =", self.energies[m], "basin size =", len(basins[m]))

        print("\nFull R:")
        print("a2(T_b):", self.a_k_full(T_b, T_b, f2_R))
        print("a2(T_c):", self.a_k_full(T_c, T_b, f2_R))
        print("a2(T_h):", self.a_k_full(T_h, T_b, f2_R))

        print("\nCoarse K:")
        print("a2_K(T_b):", self.a_k_K(T_b, T_b, f2_K, basins, minima))
        print("a2_K(T_c):", self.a_k_K(T_c, T_b, f2_K, basins, minima))
        print("a2_K(T_h):", self.a_k_K(T_h, T_b, f2_K, basins, minima))

        # normalize for shape comparison
        a2_R_plot = a2_R / np.max(np.abs(a2_R))
        a2_K_plot = a2_K / np.max(np.abs(a2_K))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(T_vals, a2_R_plot, label="Full R")
        axes[0].axhline(0, color="black", linewidth=1)
        axes[0].axvline(T_b, linestyle=":", label=r"$T_b$")
        axes[0].axvline(T_c, linestyle="--", label=r"$T_c$")
        axes[0].axvline(T_h, linestyle="--", label=r"$T_h$")
        axes[0].set_title(r"Full-state $a_2(T)$")
        axes[0].set_xlabel("Temperature T")
        axes[0].set_ylabel("normalized $a_2(T)$")
        axes[0].legend()

        axes[1].plot(T_vals, a2_K_plot, label="Coarse K")
        axes[1].axhline(0, color="black", linewidth=1)
        axes[1].axvline(T_b, linestyle=":", label=r"$T_b$")
        axes[1].axvline(T_c, linestyle="--", label=r"$T_c$")
        axes[1].axvline(T_h, linestyle="--", label=r"$T_h$")
        axes[1].set_title(r"Well-based $a_2(T)$ from $K$")
        axes[1].set_xlabel("Temperature T")
        axes[1].set_ylabel("normalized $a_2(T)$")
        axes[1].legend()

        plt.tight_layout()
        plt.show()

        return {
            "T_vals": T_vals,
            "a2_R": a2_R,
            "a2_K": a2_K,
            "eigvals_R": eigvals_R,
            "eigvals_K": eigvals_K,
            "K": K,
            "minima": minima,
            "basins": basins,
        }


if __name__ == "__main__":

    model = IsingMpembaChain(
        N=8,
        J=-5,
        h=4.5,
        left_boundary=1,
        right_boundary=1
    )

    T_b = 0.3
    T_c = 15
    T_h = 19
    T_max = 30

    results = model.plot_full_vs_K_a2(
        T_b=T_b,
        T_c=T_c,
        T_h=T_h,
        T_max=T_max,
        steps=400
    )