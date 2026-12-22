import numpy as np
import matplotlib.pyplot as plt

# Parameters
sin2_2theta = 0.8
delta_m2 = 2.4e-3              # Mass-squared difference (eV^2)
E = 0.8                        # Neutrino energy (GeV)
L = np.linspace(0, 1000, 500)  # Distance array (km)

# Two-flavor oscillation and survival probabilities
P = sin2_2theta * (np.sin(1.267 * delta_m2 * L / E) ** 2)
S = 1 - P

P_1000 = sin2_2theta * (np.sin(1.267 * delta_m2 * 1000 / E) ** 2)
print(f"Oscillation Probability at L = 1000 km: {P_1000:.4f}")

# Plot
plt.figure(figsize=(8, 4.5))
plt.plot(L, S, label=r'$P(\nu_e \rightarrow \nu_e)$', color='green')
plt.plot(L, P, label=r'$P(\nu_e \rightarrow \nu_\mu)$', color='blue')

plt.title('Two-Flavor Neutrino Oscillation Probabilities (E = 0.8 GeV)')
plt.xlabel('Distance L (km)')
plt.ylabel('Probability')
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(True)
plt.show()