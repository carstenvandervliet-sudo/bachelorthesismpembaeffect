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

        return all(
            self.energies[n] >= E
            for n in self.neighbor_map[state]
        )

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
    # Communication heights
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
    # Coarse K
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

                K[i, j] = np.exp(-beta_b * (phi - Eu))

        for j in range(m):
            K[j, j] = -(np.sum(K[:, j]) - K[j, j])

        return K, minima, basins

    def symmetrise_K(self, K, minima, T_b):
        beta_b = 1.0 / T_b

        E_min = np.array([
            self.energies[m]
            for m in minima
        ])

        Fsqrt = np.diag(np.exp(0.5 * beta_b * E_min))
        Finvsqrt = np.diag(np.exp(-0.5 * beta_b * E_min))

        S_K = Fsqrt @ K @ Finvsqrt

        print("K symmetry error:", np.max(np.abs(S_K - S_K.T)))

        return S_K

    # ==================================================
    # Lift K eigenvector to full configuration space
    # ==================================================

    def lift_K_eigenvector(self, w, minima, basins):
        """
        Given an eigenvector w on wells, define

            v_tilde(sigma) = w_i

        whenever sigma belongs to basin i.
        """

        v_lifted = np.zeros(self.num_states)

        for i, m in enumerate(minima):
            for state in basins[m]:
                v_lifted[state] = w[i]

        return v_lifted

    def a_k_lifted_from_K(self, T, T_b, v_lifted):
        """
        Compute a_k(T) using a lifted approximation of the
        right eigenvector v_k of the full generator.

        First construct:

            f_tilde = F^{1/2} v_lifted

        Then compute:

            a_k(T) = <f_tilde, F^{1/2} p_T> / ||f_tilde||^2
        """

        beta_b = 1.0 / T_b
        beta_T = 1.0 / T

        log_Z_T = logsumexp(-beta_T * self.energies)

        Fsqrt = np.exp(0.5 * beta_b * self.energies)

        f_tilde = Fsqrt * v_lifted

        log_Fsqrt_pT = (
            0.5 * beta_b * self.energies
            - beta_T * self.energies
            - log_Z_T
        )

        Fsqrt_pT = np.exp(log_Fsqrt_pT)

        return np.dot(f_tilde, Fsqrt_pT) / np.dot(f_tilde, f_tilde)

    # ==================================================
    # Plot comparison
    # ==================================================

    def plot_full_vs_lifted_K_a2(self, T_b, T_c, T_h, T_max=10.0, steps=300):
        T_vals = np.linspace(T_b, T_max, steps)

        # -------------------------
        # Full R
        # -------------------------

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

        # -------------------------
        # K and lifted eigenvector
        # -------------------------

        K, minima, basins = self.build_K(T_b)

        if len(minima) < 2:
            print("\nOnly one well found. No nontrivial K eigenvector.")
            return None

        S_K = self.symmetrise_K(K, minima, T_b)

        eigvals_K, eigvecs_K = np.linalg.eigh(S_K)

        order = np.argsort(eigvals_K)[::-1]
        eigvals_K = eigvals_K[order]
        eigvecs_K = eigvecs_K[:, order]

        w2 = eigvecs_K[:, 1]

        v2_lifted = self.lift_K_eigenvector(w2, minima, basins)

        a2_lifted = np.array([
            self.a_k_lifted_from_K(T, T_b, v2_lifted)
            for T in T_vals
        ])

        if a2_lifted[1] < 0:
            a2_lifted *= -1
            v2_lifted *= -1

        # -------------------------
        # Prints
        # -------------------------

        print("\nFull R eigenvalues:")
        print(eigvals_R[:6])

        print("\nK eigenvalues:")
        print(eigvals_K)

        print("\nNumber of wells:", len(minima))
        print("Metastable minima and energies:")
        for i, m in enumerate(minima):
            print(
                i,
                "state =", m,
                "E =", self.energies[m],
                "basin size =", len(basins[m])
            )

        print("\nFull R:")
        print("a2(T_b):", self.a_k_full(T_b, T_b, f2_R))
        print("a2(T_c):", self.a_k_full(T_c, T_b, f2_R))
        print("a2(T_h):", self.a_k_full(T_h, T_b, f2_R))

        print("\nLifted K approximation:")
        print("a2_lifted(T_b):", self.a_k_lifted_from_K(T_b, T_b, v2_lifted))
        print("a2_lifted(T_c):", self.a_k_lifted_from_K(T_c, T_b, v2_lifted))
        print("a2_lifted(T_h):", self.a_k_lifted_from_K(T_h, T_b, v2_lifted))

        # -------------------------
        # Normalize for shape comparison
        # -------------------------

        a2_R_plot = a2_R / np.max(np.abs(a2_R))
        a2_lifted_plot = a2_lifted / np.max(np.abs(a2_lifted))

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

        axes[1].plot(T_vals, a2_lifted_plot, label="Lifted K approximation")
        axes[1].axhline(0, color="black", linewidth=1)
        axes[1].axvline(T_b, linestyle=":", label=r"$T_b$")
        axes[1].axvline(T_c, linestyle="--", label=r"$T_c$")
        axes[1].axvline(T_h, linestyle="--", label=r"$T_h$")
        axes[1].set_title(r"$a_2(T)$ using lifted $K$ eigenvector")
        axes[1].set_xlabel("Temperature T")
        axes[1].set_ylabel("normalized $a_2(T)$")
        axes[1].legend()

        plt.tight_layout()
        plt.show()

        return {
            "T_vals": T_vals,
            "a2_R": a2_R,
            "a2_lifted": a2_lifted,
            "eigvals_R": eigvals_R,
            "eigvals_K": eigvals_K,
            "K": K,
            "minima": minima,
            "basins": basins,
            "v2_lifted": v2_lifted,
        }


if __name__ == "__main__":

    model = IsingMpembaChain(
        N=7,
        J=-5,
        h=4.3,
        left_boundary=1,
        right_boundary=1
    )

    T_b = 0.5
    T_c = 15
    T_h = 19
    T_max = 40

    results = model.plot_full_vs_lifted_K_a2(
        T_b=T_b,
        T_c=T_c,
        T_h=T_h,
        T_max=T_max,
        steps=400
    )