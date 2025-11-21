import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def robot_planar_2gdl(t, x):
    q1, q2, qp1, qp2 = x

    # Matriz de inercia M
    M = np.array([
        [3.117 + 0.2 * np.cos(q2), 0.108 + 0.1 * np.cos(q2)],
        [0.108 + 0.1 * np.cos(q2), 0.108]
    ])

    # Fuerzas de Coriolis (corregido)
    C = np.array([
        -0.2 * np.sin(q2) * qp2 * qp1 - 0.1 * np.sin(q2) * qp2**2,
        0.1 * np.sin(q2) * qp1**2
    ])

    # Pares gravitacionales
    G = np.array([
        39.3 * np.sin(q1) + 1.95 * np.sin(q1 + q2),
        1.95 * np.sin(q1 + q2)
    ])

    # Fricción viscosa (sin sign)
    F = np.array([1.86 * qp1, 0.16 * qp2])

    # Torques
    tau1 = (1 - np.exp(-0.8*t)) * (32*np.sin(16*t+0.1) + 12*np.sin(20*t+0.15))
    tau2 = (1 - np.exp(-1.8*t)) * (8*np.sin(26*t+0.08) + 2*np.sin(12*t+0.34))
    tau = np.array([tau1, tau2])

    # Aceleraciones
    qpp = np.linalg.solve(M, tau - C - G - F)

    return [qp1, qp2, qpp[0], qpp[1]]


# Simulación
t_span = [0, 10]
x0 = [0, 0, 0, 0]
sol = solve_ivp(robot_planar_2gdl, t_span, x0,
                method='RK45', dense_output=True,
                rtol=1e-6, atol=1e-9)

t = np.linspace(0, 10, 1000)
x = sol.sol(t)

# Gráficas
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(t, np.rad2deg(x[0]), 'b-', linewidth=2)
plt.xlabel('Tiempo (s)')
plt.ylabel('Ángulo q1 (°)')
plt.title('Articulación q1')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(t, np.rad2deg(x[1]), 'g-', linewidth=2)
plt.xlabel('Tiempo (s)')
plt.ylabel('Ángulo q2 (°)')
plt.title('Articulación q2')
plt.grid(True)

plt.tight_layout()
plt.show()
