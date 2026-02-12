import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass



# MATERIAL DEFINITION

@dataclass
class ModeICohesiveMaterial:
    Kn: float
    sigma_c: float
    Gc: float
    thickness: float = 1.0

    @property
    def delta0(self):
        return self.sigma_c / self.Kn

    @property
    def deltaf(self):
        return 2.0 * self.Gc / self.sigma_c



# MODE-I COHESIVE ELEMENT


class ModeICohesiveUEL:

    def __init__(self, coords, material: ModeICohesiveMaterial):
        self.coords = np.array(coords)
        self.mat = material

        self.damage = np.zeros(2)
        self.delta_max = np.zeros(2)


    # LOCAL COORDINATE TRANSFORMATION


    def rotation_matrix(self, U):

        coords_def = self.coords.copy()

        for i in range(4):
            coords_def[i, 0] += U[2*i]
            coords_def[i, 1] += U[2*i+1]

        mid1 = 0.5 * (coords_def[0] + coords_def[3])
        mid2 = 0.5 * (coords_def[1] + coords_def[2])

        dx = mid2[0] - mid1[0]
        dy = mid2[1] - mid1[1]

        L = np.sqrt(dx**2 + dy**2)

        c = dx / L
        s = dy / L

        R = np.array([[c, s],
                      [-s, c]])

        return R, L


    # SEPARATION COMPUTATION


    def compute_separation(self, U):

        R, L = self.rotation_matrix(U)

        U_local = np.zeros_like(U)

        for i in range(4):
            U_local[2*i:2*i+2] = R @ U[2*i:2*i+2]

        del_left  = U_local[7] - U_local[1]
        del_right = U_local[5] - U_local[3]

        GP = [-1/np.sqrt(3), 1/np.sqrt(3)]
        delta_gp = []

        for xi in GP:
            N1 = 0.5*(1-xi)
            N2 = 0.5*(1+xi)
            delta = N1*del_left + N2*del_right
            delta_gp.append(max(delta, 0.0))

        return np.array(delta_gp), L


    # CONSTITUTIVE LAW


    def constitutive(self, delta, gp_id):

        Kn = self.mat.Kn
        delta0 = self.mat.delta0
        deltaf = self.mat.deltaf

        self.delta_max[gp_id] = max(self.delta_max[gp_id], delta)
        delta_eff = self.delta_max[gp_id]

        if delta_eff <= delta0:
            d = 0.0
        else:
            d = deltaf*(delta_eff - delta0) / \
                (delta_eff*(deltaf - delta0))
            d = min(d, 1.0)

        self.damage[gp_id] = d

        T = (1 - d) * Kn * delta

        if delta > delta0 and delta < deltaf:
            D = Kn*(1-d) - Kn*deltaf*delta0/(delta*(deltaf-delta0))
        else:
            D = Kn*(1-d)

        return T, D


    # ELEMENT STIFFNESS & INTERNAL FORCE


    def element_matrices(self, U):

        delta_gp, L = self.compute_separation(U)

        K = np.zeros((8,8))
        F = np.zeros(8)

        GP = [-1/np.sqrt(3), 1/np.sqrt(3)]

        print("\n GAUSS POINT DETAILS ")

        for gp_id, xi in enumerate(GP):

            N1 = 0.5*(1-xi)
            N2 = 0.5*(1+xi)

            delta = delta_gp[gp_id]
            Tn, Dn = self.constitutive(delta, gp_id)

            B = np.zeros((1,8))
            B[0,1] = -N1
            B[0,3] = -N2
            B[0,5] =  N2
            B[0,7] =  N1

            print(f"\nGauss Point {gp_id+1}")
            print("xi =", xi)
            print("N1 =", N1, " N2 =", N2)
            print("B matrix =\n", B)
            print("D (tangent stiffness) =", Dn)

            weight = 0.5 * L * self.mat.thickness

            K += weight * (B.T @ np.array([[Dn]]) @ B)
            F += weight * (B.T.flatten() * Tn)

        print("\nELEMENT MATRICES ")

        print("\nStiffness Matrix [K] =\n", K)
        print("\nInternal Force Vector [F] =\n", F)
        # Create symbolic displacement vector
        U_print = np.array([
            "u1x",
            "u1y",
            "u2x",
            "u2y",
            "u3x",
            "u3y",
            "u4x",
            "u4y"
        ], dtype=object)

        # Insert prescribed values
        U_print[1] = -0.001  # u1y
        U_print[7] = 0.001  # u4y

        print("\n[K] =\n", K)
        print("\n{U} =\n", U_print.reshape(-1, 1))
        print("\n{F} =\n", F.reshape(-1, 1))

        return K, -F


    # TRACTION-SEPARATION PLOT


    def plot_traction_separation(self):

        delta_values = np.linspace(0, 1.2*self.mat.deltaf, 400)
        traction = []

        for d in delta_values:
            if d <= self.mat.delta0:
                T = self.mat.Kn * d
            elif d < self.mat.deltaf:
                damage = self.mat.deltaf*(d-self.mat.delta0)/(d*(self.mat.deltaf-self.mat.delta0))
                T = (1-damage)*self.mat.Kn*d
            else:
                T = 0.0
            traction.append(T)

        plt.figure()
        plt.plot(delta_values, traction)
        plt.xlabel("Separation (δ)")
        plt.ylabel("Traction (T)")
        plt.title("Mode-I Bilinear Traction–Separation")
        plt.grid(True)
        plt.show()


# DRIVER

if __name__ == "__main__":

    coords = np.array([
        [0, 0],
        [1, 0],
        [1, 0.01],
        [0, 0.01]
    ])

    material = ModeICohesiveMaterial(
        Kn=80.816,
        sigma_c=6.4087,
        Gc=0.41,
        thickness=1.0
    )

    element = ModeICohesiveUEL(coords, material)

    # Numerical test displacement (for evaluation only)
    U = np.zeros(8)
    U[7] = 0.001
    U[1] = -0.001

    K, R = element.element_matrices(U)

    print("\nResidual Vector (returned to solver) =\n", R)

    element.plot_traction_separation()
