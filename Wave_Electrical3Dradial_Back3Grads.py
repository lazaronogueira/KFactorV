import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from scipy.interpolate import interp1d

# Domínio e função composta
x = np.linspace(0, 12, 1000)
#y = 5 * np.sin(x) + 2 * np.sin(3 * x) + np.sin(5 * x + np.pi/4)
y = 4 * np.sin(x) + 1* np.sin(4 * x) + np.sin(x + 2*np.pi/3)  

# Coordenadas polares
theta = 2 * np.pi * x / max(x)
r_curve = y - min(y) + 0.5
r_max = max(r_curve) * 1.1

# Interpolação da curva como função de θ
f_theta = interp1d(theta, r_curve, kind='cubic', fill_value="extrapolate")

# ================================
# FUNDO EM COORDENADAS POLARES
# ================================
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, polar=True)

# Malha de coordenadas polares
n_r = 300
n_theta = 300
r_vals = np.linspace(0, r_max, n_r)
theta_vals = np.linspace(0, 2*np.pi, n_theta)
R, T = np.meshgrid(r_vals, theta_vals)

# Para cada (r, θ), avalia a curva naquele θ
# e calcula diferença entre r e valor da curva naquele ponto
curve_r_at_T = f_theta(T)

# Diferença entre o raio da malha e o raio da curva
# Isso cria bandas de cor baseadas na variação da curva
Z = curve_r_at_T - R

# Define colormap baseado nos valores da curva
norm = Normalize(vmin=np.min(Z), vmax=np.max(Z))
cmap = cm.plasma

# Desenha fundo com cores condicionadas à curva
ax.pcolormesh(T, R, Z, shading='auto', cmap=cmap, norm=norm, zorder=0)

# ================================
# CURVA COM GRADIENTE
# ================================
points = np.array([theta, r_curve]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)
colors = cmap(norm(f_theta(theta[:-1])))  # mesma normalização do fundo
lc = LineCollection(segments, colors=colors, linewidth=2.5, zorder=2)
ax.add_collection(lc)

# ================================
# AJUSTES FINAIS
# ================================
ax.set_ylim(0, r_max)
ax.grid(False)
ax.set_title("Harmonic Curve with Dynamic Background based on the Function Profile", fontsize=13, va='bottom')

# Barra de cores para a curva/fundo
sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax, orientation='horizontal', pad=0.1, label='Relative value of the curve')

plt.tight_layout()
plt.show()
