import numpy as np
import matplotlib.pyplot as plt

# Parameters 
L = 1300                        # Fixed baseline distance (km)
E = np.logspace(-1, 1, 2000)    # Neutrino energy from 0.1 to 10 GeV (log scale)

# Mass-squared differences (eV^2)
dm21 = 7.42e-5
dm31 = 2.517e-3
dm32 = dm31 - dm21

# Mixing angles and CP phase
theta12 = np.radians(33.44)     # solar angle
theta13 = np.radians(8.57)      # reactor angle
theta23 = np.radians(49.2)      # atmospheric angle
delta_cp = np.radians(197)

delta = np.exp(-1j * delta_cp)
delta_pos = np.exp(1j * delta_cp)

c12, s12 = np.cos(theta12), np.sin(theta12)
c13, s13 = np.cos(theta13), np.sin(theta13)
c23, s23 = np.cos(theta23), np.sin(theta23)

# PMNS matrix
U = np.array([
    [c12*c13,                           s12*c13,                           s13*delta],
    [-s12*c23 - c12*s23*s13*delta_pos,  c12*c23 - s12*s23*s13*delta_pos,   s23*c13],
    [ s12*s23 - c12*c23*s13*delta_pos, -c12*s23 - s12*c23*s13*delta_pos,   c23*c13]
])

# Three-flavor oscillation probability function
# Flavors: e = 0, mu = 1, tau = 2
def prob(alpha, beta):
    delta_ab = 1.0 if alpha == beta else 0.0
    P = np.full_like(E, delta_ab, dtype=float)  # matches length of E now

    pairs = [(1, 0, dm21), (2, 0, dm31), (2, 1, dm32)]

    for i, j, dm_ij in pairs:
        term = np.conj(U[alpha, i]) * U[beta, i] * U[alpha, j] * np.conj(U[beta, j])
        phase = 1.267 * dm_ij * L / E

        P -= 4 * np.real(term) * (np.sin(phase) ** 2)
        P += 2 * np.imag(term) * np.sin(2 * phase)

    return P

# Calculate probabilities starting from a muon neutrino (alpha = 1)
P_mue   = prob(1, 0)
P_mumu  = prob(1, 1)
P_mutau = prob(1, 2)

# Plot
plt.figure(figsize=(10, 5))
plt.plot(E, P_mue,   label=r'$\nu_\mu \rightarrow \nu_e$',   color='blue')
plt.plot(E, P_mumu,  label=r'$\nu_\mu \rightarrow \nu_\mu$', color='green')
plt.plot(E, P_mutau, label=r'$\nu_\mu \rightarrow \nu_\tau$', color='red')

plt.xscale('log')
plt.title('Probability of Neutrino Oscillation in Vacuum\nBaseline: 1300 km')
plt.xlabel('Neutrino Energy (GeV)')
plt.ylabel('Probability')
plt.ylim(0, 1.05)
plt.legend(loc='upper left')
plt.grid(True, which='both', linestyle='-', alpha=0.3)
plt.show()