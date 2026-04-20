"""
TP2 - Algoritmos Divide y Vencerás
Opción 2: Algoritmo de Multiplicación Matricial Subcúbico de Strassen
Autor: Jorge Cuenca
Especialización en Inteligencia Artificial - UBA
"""

import numpy as np
import time


def next_power_of_two(n: int) -> int:
    """Devuelve la siguiente potencia de 2 mayor o igual a n."""
    p = 1
    while p < n:
        p *= 2
    return p


def pad_to_power_of_two(M: np.ndarray) -> np.ndarray:
    """Rellena la matriz con ceros para llevarla a tamaño 2^k x 2^k."""
    n = M.shape[0]
    m = next_power_of_two(n)
    if n == m:
        return M
    P = np.zeros((m, m), dtype=M.dtype)
    P[:n, :n] = M
    return P


def split_matrix(M: np.ndarray):
    """Divide una matriz cuadrada en 4 submatrices iguales."""
    n = M.shape[0] // 2
    return M[:n, :n], M[:n, n:], M[n:, :n], M[n:, n:]


def strassen(A: np.ndarray, B: np.ndarray, umbral: int = 2) -> np.ndarray:
    """
    Multiplica dos matrices cuadradas A y B de tamaño 2^k x 2^k con Strassen.
    Usa el caso base (producto usual) cuando el tamaño es menor o igual a `umbral`.
    """
    n = A.shape[0]
    if n <= umbral:
        return A @ B

    A11, A12, A21, A22 = split_matrix(A)
    B11, B12, B21, B22 = split_matrix(B)

    # Los 7 productos de Strassen (en lugar de los 8 del algoritmo usual)
    M1 = strassen(A11 + A22, B11 + B22, umbral)
    M2 = strassen(A21 + A22, B11,        umbral)
    M3 = strassen(A11,        B12 - B22, umbral)
    M4 = strassen(A22,        B21 - B11, umbral)
    M5 = strassen(A11 + A12, B22,        umbral)
    M6 = strassen(A21 - A11, B11 + B12, umbral)
    M7 = strassen(A12 - A22, B21 + B22, umbral)

    # Reconstrucción de los bloques del resultado
    C11 = M1 + M4 - M5 + M7
    C12 = M3 + M5
    C21 = M2 + M4
    C22 = M1 - M2 + M3 + M6

    # Ensamblado
    top    = np.hstack((C11, C12))
    bottom = np.hstack((C21, C22))
    return np.vstack((top, bottom))


def strassen_multiply(A: np.ndarray, B: np.ndarray, umbral: int = 2) -> np.ndarray:
    """Wrapper: pads a 2^k, ejecuta Strassen y recorta al tamaño original."""
    n = A.shape[0]
    Ap = pad_to_power_of_two(A.astype(float))
    Bp = pad_to_power_of_two(B.astype(float))
    Cp = strassen(Ap, Bp, umbral)
    return Cp[:n, :n]


def producto_usual(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Producto matricial usual O(n^3) implementado manualmente (triple for)."""
    n = A.shape[0]
    C = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C


# ---------------------------------------------------------------------------
# Demostración con 3 productos de ejemplo de matrices 10x10
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)

    ejemplos = []
    ejemplos.append(("Ejemplo 1: matrices enteras aleatorias en [0, 9]",
                     np.random.randint(0, 10, (10, 10)),
                     np.random.randint(0, 10, (10, 10))))
    ejemplos.append(("Ejemplo 2: matrices con valores negativos en [-5, 5]",
                     np.random.randint(-5, 6, (10, 10)),
                     np.random.randint(-5, 6, (10, 10))))
    ejemplos.append(("Ejemplo 3: matriz identidad x matriz arbitraria",
                     np.eye(10, dtype=int),
                     np.random.randint(0, 10, (10, 10))))

    np.set_printoptions(linewidth=140, precision=2, suppress=True)

    for titulo, A, B in ejemplos:
        print("=" * 78)
        print(titulo)
        print("-" * 78)
        print("Matriz A =")
        print(A)
        print("\nMatriz B =")
        print(B)

        t0 = time.perf_counter()
        C_usual = producto_usual(A, B)
        t_usual = time.perf_counter() - t0

        t0 = time.perf_counter()
        C_strassen = strassen_multiply(A, B, umbral=2)
        t_strassen = time.perf_counter() - t0

        C_numpy = A @ B

        print("\nC = A x B (Strassen) =")
        print(C_strassen.astype(int))
        print(f"\n¿Coincide con el producto usual?    {np.allclose(C_usual, C_strassen)}")
        print(f"¿Coincide con numpy (A @ B)?        {np.allclose(C_numpy, C_strassen)}")
        print(f"Tiempo producto usual  : {t_usual*1000:8.3f} ms")
        print(f"Tiempo Strassen (n=10) : {t_strassen*1000:8.3f} ms")
        print()
