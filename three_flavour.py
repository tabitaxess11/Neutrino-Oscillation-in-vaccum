import numpy as np
import matplotlib.pyplot as plt

# Parameters
E = 1.0                      # Neutrino energy (GeV)
L = np.linspace(0, 10000, 5000)  # Distance array (km)

#mass squared difference 
dm12 = 7.42e-5
dm13 = 2.517e-3
dm23 = dm13 - dm12

theta12 = np.radians(33.44) #solar angle
theta13 = np.radians(8.57) #reactor angle
theta23 = np.radians(49.2) #atmospheric angle
delta_cp = np.radians(197)
delta = np.exp(-1j*delta_cp)
delta_pos = np.exp(1j*delta_cp)

c12,s12 = np.cos(theta12),np.sin(theta12)
c13,s13 = np.cos(theta13),np.sin(theta13)
c23,s23 = np.cos(theta23),np.sin(theta23)

U = np.array([
    [c12*c13, s12*s13, s13*delta],
    [-s12*c23-c12*s23*s13*delta_pos, c12*c23-s12*s23*s13*delta_pos, s23*c13],
    [s12*s23-c12*c23*s13*delta_pos, -c12*s23-s12*c23*s12*delta_pos, c23*c13]
])


# Three-flavor oscillation
def prob(alpha, beta):
    delta_ab = 1.0 if alpha == beta else 0.0
    P = np.full_like(L, delta_ab, dtype=float)

    pairs = [(1,0,dm12), (2,0,dm13), (2,1,dm23)]

    for i, j, dm_ij in pairs:
        term = np.conj(U[alpha, i]) * U[beta, i] * U[alpha, j] * np.conj(U[beta, j])
        phase = 1.267 * dm_ij * L / E  # Δm^2 L / (4E) in practical units

        P -= 4 * np.real(term) * (np.sin(phase) ** 2)
        P += 2 * np.imag(term) * np.sin(2 * phase)

    return P

# Calculate probabilities starting from an electron neutrino (alpha = 0)
P_ee   = prob(0, 0)
P_emu  = prob(0, 1)
P_etau = prob(0, 2)

# Plot
plt.figure(figsize=(8, 4.5))
plt.plot(L, P_ee,   label=r'$P(\nu_e \rightarrow \nu_e)$', color='green')
plt.plot(L, P_emu,  label=r'$P(\nu_e \rightarrow \nu_\mu)$', color='blue')
plt.plot(L, P_etau, label=r'$P(\nu_e \rightarrow \nu_\tau)$', color='red')

plt.title('Three-Flavor Neutrino Oscillation Probabilities (E = 1.0 GeV)')
plt.xlabel('Distance L (km)')
plt.ylabel('Probability')
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(True)
plt.show()