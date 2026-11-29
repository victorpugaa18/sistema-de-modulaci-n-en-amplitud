import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Definición de la señal de entrada
# ==========================================
fs = 20000          # Frecuencia de muestreo (Hz) -> cumple Nyquist para fc + fm
T = 0.05            # Duración de la señal (s)
t = np.linspace(0, T, int(fs * T), endpoint=False)

fm = 100            # Frecuencia del mensaje (Hz)
Am = 1.0            # Amplitud del mensaje
mensaje = Am * np.cos(2 * np.pi * fm * t)

# ==========================================
# 2. Implementación de la modulación AM
# ==========================================
fc = 2000           # Frecuencia de la portadora (Hz)
Ac = 1.0            # Amplitud de la portadora
indice_mod = 0.8    # Índice de modulación (0 < m <= 1 evita sobremodulación)

# Señal AM estándar: s(t) = Ac * [1 + m * x_norm(t)] * cos(2*pi*fc*t)
portadora = Ac * np.cos(2 * np.pi * fc * t)
senial_am = Ac * (1 + indice_mod * (mensaje / Am)) * np.cos(2 * np.pi * fc * t)

# ==========================================
# 3. Análisis de ruido, atenuación y distorsión
# ==========================================
# Escenario A: Atenuación (factor de pérdida en el canal)
factor_atenuacion = 0.4
senial_atenuada = factor_atenuacion * senial_am

# Escenario B: Ruido aditivo (AWGN)
ruido_std = 0.35
ruido = np.random.normal(0, ruido_std, size=t.shape)
senial_con_ruido = senial_am + ruido

# Escenario C: Distorsión no lineal (recorte / clipping por saturación)
limite_clip = 1.1
senial_distorsionada = np.clip(senial_am, -limite_clip, limite_clip)

# ==========================================
# Función auxiliar para espectro de magnitud (FFT)
# ==========================================
def calcular_espectro(senial, fs):
    N = len(senial)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    espectro = np.abs(np.fft.rfft(senial)) / N
    return freqs, espectro

f_am, mag_am = calcular_espectro(senial_am, fs)
f_ruido, mag_ruido = calcular_espectro(senial_con_ruido, fs)
f_dist, mag_dist = calcular_espectro(senial_distorsionada, fs)

# ==========================================
# 4. Visualización en dominio del tiempo y frecuencia
# ==========================================
plt.figure(figsize=(12, 9))

# Mensaje y señal modulada
plt.subplot(3, 2, 1)
plt.plot(t * 1000, mensaje, color="tab:blue")
plt.title("Señal de entrada (Mensaje, 100 Hz)")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(3, 2, 2)
plt.plot(t * 1000, senial_am, color="tab:green")
plt.title(f"Señal AM modulada (fc = {fc} Hz, m = {indice_mod})")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud")
plt.grid(True)

# Atenuación y Ruido
plt.subplot(3, 2, 3)
plt.plot(t * 1000, senial_atenuada, color="tab:orange")
plt.title(f"Señal AM atenuada (factor = {factor_atenuacion})")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(3, 2, 4)
plt.plot(t * 1000, senial_con_ruido, color="tab:red", alpha=0.85)
plt.title(f"Señal AM con ruido (sigma = {ruido_std})")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud")
plt.grid(True)

# Espectro en frecuencia: Ruido vs Distorsión
plt.subplot(3, 2, 5)
plt.plot(f_ruido, mag_ruido, color="tab:purple")
plt.xlim(0, 5000)
plt.title("Espectro con ruido")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("|X(f)|")
plt.grid(True)

plt.subplot(3, 2, 6)
plt.plot(f_dist, mag_dist, color="tab:brown")
plt.xlim(0, 6500)
plt.title("Espectro con distorsión no lineal (armónicos)")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("|X(f)|")
plt.grid(True)

plt.tight_layout()
plt.show()