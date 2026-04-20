"""
TP3 - Alineación global de secuencias con Needleman-Wunsch
Autor: Jorge Cuenca
Especialización en Inteligencia Artificial - UBA
"""

import numpy as np


# Parámetros de puntuación pedidos por la consigna
MATCH    = +1
MISMATCH = -1
GAP      = -2


def needleman_wunsch(seq1: str, seq2: str,
                     match: int = MATCH,
                     mismatch: int = MISMATCH,
                     gap: int = GAP):
    """
    Implementación desde cero del algoritmo de Needleman-Wunsch.

    Parámetros
    ----------
    seq1, seq2 : str
        Secuencias de nucleótidos a alinear.
    match, mismatch, gap : int
        Puntajes para coincidencias, desajustes y huecos (gaps).

    Devuelve
    --------
    H       : np.ndarray  matriz de puntuación completa
    T       : np.ndarray  matriz de traceback (codifica la dirección tomada)
    aln1    : str         secuencia 1 alineada (con '-' para gaps)
    aln2    : str         secuencia 2 alineada (con '-' para gaps)
    score   : int         puntaje final del alineamiento óptimo
    """
    n, m = len(seq1), len(seq2)

    # Matriz de programación dinámica H[i,j]
    H = np.zeros((n + 1, m + 1), dtype=int)
    # Matriz de traceback:
    #   0 = diagonal (match/mismatch), 1 = arriba (gap en seq2), 2 = izquierda (gap en seq1)
    T = np.zeros((n + 1, m + 1), dtype=int)

    # Inicialización: solo huecos en una secuencia
    for i in range(1, n + 1):
        H[i, 0] = H[i - 1, 0] + gap
        T[i, 0] = 1  # flecha hacia arriba
    for j in range(1, m + 1):
        H[0, j] = H[0, j - 1] + gap
        T[0, j] = 2  # flecha hacia la izquierda

    # Llenado de la matriz según la ecuación de recurrencia
    #   H[i,j] = max( H[i-1,j-1] + s(ai,bj),   -> diagonal
    #                 H[i-1,j]   + gap,        -> arriba  (gap en seq2)
    #                 H[i,j-1]   + gap )       -> izquierda (gap en seq1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if seq1[i - 1] == seq2[j - 1] else mismatch
            diag = H[i - 1, j - 1] + s
            up   = H[i - 1, j]     + gap
            left = H[i,   j - 1]   + gap
            best = max(diag, up, left)
            H[i, j] = best
            # Prioridad: diagonal > arriba > izquierda (para desempatar)
            if best == diag:
                T[i, j] = 0
            elif best == up:
                T[i, j] = 1
            else:
                T[i, j] = 2

    # Traceback desde H[n,m] hasta H[0,0] reconstruyendo el alineamiento
    aln1, aln2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        d = T[i, j]
        if i > 0 and j > 0 and d == 0:
            aln1.append(seq1[i - 1])
            aln2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and d == 1:
            aln1.append(seq1[i - 1])
            aln2.append('-')
            i -= 1
        else:
            aln1.append('-')
            aln2.append(seq2[j - 1])
            j -= 1

    aln1 = ''.join(reversed(aln1))
    aln2 = ''.join(reversed(aln2))
    score = int(H[n, m])
    return H, T, aln1, aln2, score


def linea_coincidencias(aln1: str, aln2: str) -> str:
    """Genera la línea central '|' para matches, ' ' para mismatches/gaps."""
    out = []
    for a, b in zip(aln1, aln2):
        if a == b and a != '-':
            out.append('|')
        elif a == '-' or b == '-':
            out.append(' ')
        else:
            out.append('.')
    return ''.join(out)


# ---------------------------------------------------------------------------
# Demostración con las 3 parejas pedidas por la consigna
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parejas = [
        ("GATTACA", "GCATGCU"),
        ("ACGT",    "ACCT"),
        ("ATGCT",   "AGCT"),
    ]

    for s1, s2 in parejas:
        print("=" * 72)
        print(f"Alineando:  seq1 = {s1}   vs   seq2 = {s2}")
        print("-" * 72)
        H, T, a1, a2, score = needleman_wunsch(s1, s2)

        # Imprimir matriz con encabezados ('_' representa la cadena vacía)
        print("Matriz de puntuacion H:")
        print("       _   " + "   ".join(f"{c:>1}" for c in s2))
        for i in range(H.shape[0]):
            header = "_" if i == 0 else s1[i - 1]
            fila = "  ".join(f"{v:3d}" for v in H[i])
            print(f"  {header}  {fila}")

        print("\nAlineamiento óptimo:")
        print(f"  {a1}")
        print(f"  {linea_coincidencias(a1, a2)}")
        print(f"  {a2}")
        print(f"\nPuntaje final = {score}\n")
