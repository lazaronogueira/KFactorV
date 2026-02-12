import numpy as np
import matplotlib.pyplot as plt

# ===== 1. Dados de entrada =====
N = 50
x = np.linspace(0, 2*np.pi, N, endpoint=False)
y = np.random.rand(N)  # seus valores reais entrariam aqui

# ===== 2. FFT =====
Y = np.fft.fft(y) / N
freqs = np.fft.fftfreq(N, d=(x[1]-x[0]))

# ===== 3. Coeficientes de Fourier =====
a0 = np.real(Y[0])
ak = 2 * np.real(Y[1:N//2])  # coeficientes de cosseno
bk = -2 * np.imag(Y[1:N//2]) # coeficientes de seno
fk = freqs[1:N//2]           # frequências associadas

# ===== 4. Montar equação em texto =====
equacao = f"f(t) = {a0:.5f}"
for i in range(len(fk)):
    equacao += f" + ({ak[i]:.5f})*cos(2π*{fk[i]:.5f}*t)"
    equacao += f" + ({bk[i]:.5f})*sin(2π*{fk[i]:.5f}*t)"

print("\nEquação de Fourier aproximada:\n")
print(equacao)

# ===== 5. Função de reconstrução =====
def fourier_series(t):
    result = a0 * np.ones_like(t)
    for i in range(len(fk)):
        result += ak[i] * np.cos(2*np.pi*fk[i]*t)
        result += bk[i] * np.sin(2*np.pi*fk[i]*t)
    return result

# ===== 6. Plot =====
t_fino = np.linspace(0, 2*np.pi, 1000)
y_recon = fourier_series(t_fino)

plt.figure(figsize=(10,5))
plt.plot(x, y, 'o', label="Valores originais")
plt.plot(t_fino, y_recon, '-', label="Reconstrução Fourier")
plt.xlabel("t")
plt.ylabel("f(t)")
plt.legend()
plt.grid(True)
plt.show()
