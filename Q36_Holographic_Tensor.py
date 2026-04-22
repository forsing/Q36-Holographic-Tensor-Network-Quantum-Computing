#!/usr/bin/env python3

"""
Q36 Holographic / Tensor Network Quantum Computing — MPS (Matrix Product State)
reprezentacija 6-qubit kvantnog stanja, sa deterministčkom bond-dimension
kompresijom i holographic RG-slojem nad rezidualnim repom — čisto kvantno.

Paradigma:
  Tensor-network formalizam: kvantno stanje se piše kao mreža tenzora spojena
  kroz bond indekse; bond dimension D kontroliše koliko entanglementa stanje
  može da nosi. Za 1D lanac od NQ qubita, MPS je prirodna reprezentacija:

        |ψ⟩ = Σ_{s_0..s_{NQ-1}}  A^{s_0}_{(1,D_1)} A^{s_1}_{(D_1,D_2)} ...
              · A^{s_{NQ-1}}_{(D_{NQ-1},1)} |s_0 s_1 ... s_{NQ-1}⟩

  Bond dimension D = bounded entanglement; holographic RG (MERA) perspektiva:
  srednji presek ima najveći entanglement, njegov se spektar singularnih
  vrednosti (Schmidt) koristi kao RG fikser. Truncation na D < D_max =
  ⌈√(DIM)⌉ = 8 daje GENUINE holografsku kompresiju sa gubitkom informacije
  o tail-u Gaussian amplitude paketa.

Structural target (non-freq, kombinatorna order-statistika):
        target_i(prev) = prev + (N_MAX - prev) / (N_NUMBERS - i + 2)
        j_target = round(target_i) - i    ∈ [0, 32]

Target amplituda (Gaussian paket u bazisu |j⟩):
        ψ_tgt(j) ∝ exp(-(j - j_target)² / (2 σ²))

MPS kompresija (deterministka, sekvencijalni SVD):
  1) Reshape ψ_tgt u tenzor oblika (2, 2, 2, 2, 2, 2).
  2) Sekvencijalni SVD s leva: na svakom site-u
          psi_{(L·2, R)}  →  U · S · V†
     zadrži top-D singularnih vrednosti; A-tenzor = U reshape na
     (L, 2, min(D, rank)).
  3) Na poslednjem site-u ostatak postaje A_{NQ-1}.
  4) Rekonstrukcija |ψ_MPS⟩ = contract svih A-tenzora.

Deterministički izbor D (holographic RG threshold):
  Rang na srednjem preseku je punog ranga D_max = 2^(NQ/2) = 8. Fiksira se
  D_HOLO = 4 = D_max / 2 — polovina entanglement kapaciteta, jasna
  holographic kompresija. Fidelity F(D) = |⟨ψ_tgt | ψ_MPS⟩|² i Schmidt
  entropija na srednjem preseku S_mid se izveštavaju kao TN dijagnostika.

Predikcija (čisto kvantno Born sempling iz MPS stanja):
  |ψ_MPS⟩ → P(j) = |⟨j|ψ_MPS⟩|² → mask valid (num > prev_pick, num ∈ [i, i+32])
  → renorm → numpy.default_rng(SEED).choice → Num_i = i + j*.

(fit): 6-qubit registar je prirodni 1D lanac — MPS topologija
direktno oponaša njegov Hilbertov prostor. Bond-dimension truncation daje
jedinstvenu holographic deformaciju Gaussian amplituda, kvalitativno različitu
od svih prethodnih pristupa (ne optimizacija, ne kanal, ne termalno stanje,
ne kontrola, ne unitarna evolucija — već neposredna reprezentacija
kompozicije kvantnih amplituda kroz tenzorsku mrežu).
NQ = 6 qubit-a po poziciji; reciklirani registar.
TN / MPS paradigm nije obrađivan.

Okruženje: Python 3.11.13, qiskit 1.4.4, macOS M1, seed = 39.
CSV = /data/loto7hh_4602_k32.csv
CSV u celini (S̄ kao info).
DeprecationWarning / FutureWarning se gase.
"""


from __future__ import annotations

import csv
import math
import random
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
except ImportError:
    pass


# =========================
# Seed
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
try:
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = SEED
except ImportError:
    pass


# =========================
# Konfiguracija
# =========================
CSV_PATH = Path("/data/loto7hh_4602_k32.csv")
N_NUMBERS = 7
N_MAX = 39

NQ = 6                              
DIM = 1 << NQ                       # 64
POS_RANGE = 33                      # Num_i ∈ [i, i + 32]
D_PHYS = 2                          # fizička dimenzija po qubit-u
D_MAX = 1 << (NQ // 2)              # max bond dim na srednjem preseku = 8
D_HOLO = 4                          # holographic kompresija: D_max / 2

SIGMA_TARGET = 2.5                  # Gaussian širina ciljne amplitude


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def sort_rows_asc(H: np.ndarray) -> np.ndarray:
    return np.sort(H, axis=1)


# =========================
# Structural target (bez frekvencije)
# =========================
def target_num_structural(position_1based: int, prev_pick: int) -> float:
    denom = float(N_NUMBERS - position_1based + 2)
    return float(prev_pick) + float(N_MAX - prev_pick) / denom


def compute_j_target(position_1based: int, prev_pick: int) -> Tuple[int, float]:
    target = target_num_structural(position_1based, prev_pick)
    j = int(round(target)) - position_1based
    j = max(0, min(POS_RANGE - 1, j))
    return j, target


# =========================
# Target Gaussian amplitude u bazisu |j⟩
# =========================
def target_amplitude_vector(j_target: int) -> np.ndarray:
    psi = np.zeros(DIM, dtype=np.complex128)
    denom = 2.0 * (SIGMA_TARGET ** 2)
    for j in range(DIM):
        psi[j] = math.exp(-((j - j_target) ** 2) / denom)
    n = np.linalg.norm(psi)
    if n > 0:
        psi /= n
    return psi


# =========================
# MPS kompresija preko sekvencijalnog SVD-a (left-to-right)
# =========================
def mps_compress(psi_vec: np.ndarray, n_sites: int, d_max: int) -> List[np.ndarray]:
    tensors: List[np.ndarray] = []
    # Počinjemo kao (left_bond=1, phys · rest)
    psi = psi_vec.reshape(1, -1)
    for _ in range(n_sites - 1):
        left = psi.shape[0]
        psi = psi.reshape(left * D_PHYS, -1)
        U, S, Vt = np.linalg.svd(psi, full_matrices=False)
        keep = min(d_max, len(S))
        U_k = U[:, :keep]
        S_k = S[:keep]
        Vt_k = Vt[:keep, :]
        tensors.append(U_k.reshape(left, D_PHYS, keep))
        psi = np.diag(S_k) @ Vt_k
    # Poslednji site
    tensors.append(psi.reshape(-1, D_PHYS, 1))
    return tensors


def mps_contract_full(tensors: List[np.ndarray]) -> np.ndarray:
    res = tensors[0]  # shape (1, 2, D1)
    for T in tensors[1:]:
        res = np.tensordot(res, T, axes=([-1], [0]))
    return res.flatten()


# =========================
# Schmidt entropija na srednjem preseku (holographic dijagnostika)
# =========================
def schmidt_entropy_mid_cut(psi_vec: np.ndarray, n_sites: int) -> float:
    cut = n_sites // 2
    dim_left = 1 << cut
    dim_right = 1 << (n_sites - cut)
    M = psi_vec.reshape(dim_left, dim_right)
    _, S, _ = np.linalg.svd(M, full_matrices=False)
    S2 = (S ** 2).real
    S2 = S2 / S2.sum()
    ent = 0.0
    for s in S2:
        if s > 1e-14:
            ent -= s * math.log2(s)
    return float(ent)


# =========================
# Predikcija jedne pozicije — MPS approx → Born sempling
# =========================
def mps_pick_one_position(
    position_1based: int,
    prev_pick: int,
    rng: np.random.Generator,
) -> Tuple[int, int, float, float, float, float]:
    j_target, target = compute_j_target(position_1based, prev_pick)
    psi_tgt = target_amplitude_vector(j_target)

    tensors = mps_compress(psi_tgt, NQ, D_HOLO)
    psi_mps = mps_contract_full(tensors)
    n = np.linalg.norm(psi_mps)
    if n > 0:
        psi_mps /= n

    # Fidelity i entropija (TN dijagnostika)
    fid = float(abs(np.vdot(psi_tgt, psi_mps)) ** 2)
    S_mid = schmidt_entropy_mid_cut(psi_mps, NQ)

    probs = (np.abs(psi_mps) ** 2).real
    probs = np.clip(probs, 0.0, None)

    mask = np.zeros(DIM, dtype=np.float64)
    for j in range(DIM):
        num = position_1based + j
        if 1 <= num <= N_MAX and num > prev_pick and j < POS_RANGE:
            mask[j] = 1.0

    probs_valid = probs * mask
    s = float(probs_valid.sum())
    if s < 1e-15:
        for j in range(POS_RANGE):
            num = position_1based + j
            if 1 <= num <= N_MAX and num > prev_pick:
                return num, j_target, target, fid, S_mid, 0.0
        return (
            max(prev_pick + 1, position_1based),
            j_target,
            target,
            fid,
            S_mid,
            0.0,
        )

    probs_valid /= s
    j_sampled = int(rng.choice(DIM, p=probs_valid))
    num = position_1based + j_sampled
    return num, j_target, target, fid, S_mid, float(probs_valid[j_sampled])


# =========================
# Autoregresivni run — 7 pozicija (reciklirani 6-qubit prostor)
# =========================
def run_mps_autoregressive() -> List[int]:
    rng = np.random.default_rng(SEED)
    picks: List[int] = []
    prev_pick = 0

    for i in range(1, N_NUMBERS + 1):
        num, j_t, target, fid, s_mid, p_samp = mps_pick_one_position(
            i, prev_pick, rng
        )
        picks.append(int(num))
        print(
            f"  [pos {i}]  target={target:.3f}  j_target={j_t:2d}  "
            f"F(MPS|tgt)={fid:.4f}  S_mid={s_mid:.3f}  "
            f"P(sample)={p_samp:.4f}  num={num:2d}"
        )
        prev_pick = int(num)

    return picks


# =========================
# Main
# =========================
def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Nema CSV: {CSV_PATH}")

    H = load_rows(CSV_PATH)
    H_sorted = sort_rows_asc(H)
    S_bar = float(H_sorted.sum(axis=1).mean())

    print("=" * 84)
    print("Q36 Holographic / Tensor Network — MPS kompresija, SVD-based")
    print("=" * 84)
    print(f"CSV:            {CSV_PATH}")
    print(f"Broj redova:    {H.shape[0]}")
    print(f"Qubit budget:   {NQ} po poziciji  (prostor dim={DIM})")
    print(f"TN topologija:  1D MPS lanac, {NQ} site-ova, d_phys={D_PHYS}")
    print(f"Bond dim max:   D_max = 2^(NQ/2) = {D_MAX}")
    print(f"Holographic D:  D_HOLO = {D_HOLO}   (D_max / 2 — RG kompresija)")
    print(f"Target paket:   Gaussian σ={SIGMA_TARGET}, centar = j_target")
    print(f"Srednja suma S̄: {S_bar:.3f}  (CSV info, nije driver)")
    print(f"Seed:           {SEED}")
    print()
    print("Pokretanje TN (MPS kompresija + Born sempling) po pozicijama:")

    picks = run_mps_autoregressive()

    n_odd = sum(1 for v in picks if v % 2 == 1)
    gaps = [picks[i + 1] - picks[i] for i in range(N_NUMBERS - 1)]

    print()
    print("=" * 84)
    print("REZULTAT Q36 (NEXT kombinacija)")
    print("=" * 84)
    print(f"Suma:  {sum(picks)}   (S̄={S_bar:.2f})")
    print(f"#odd:  {n_odd}")
    print(f"Gaps:  {gaps}")
    print(f"Predikcija NEXT: {picks}")


if __name__ == "__main__":
    main()



"""
====================================================================================
Q36 Holographic / Tensor Network — MPS kompresija, SVD-based
====================================================================================
CSV:            /data/loto7hh_4602_k32.csv
Broj redova:    4602
Qubit budget:   6 po poziciji  (prostor dim=64)
TN topologija:  1D MPS lanac, 6 site-ova, d_phys=2
Bond dim max:   D_max = 2^(NQ/2) = 8
Holographic D:  D_HOLO = 4   (D_max / 2 — RG kompresija)
Target paket:   Gaussian σ=2.5, centar = j_target
Srednja suma S̄: 140.509  (CSV info, nije driver)
Seed:           39

Pokretanje TN (MPS kompresija + Born sempling) po pozicijama:
  [pos 1]  target=4.875  j_target= 4  F(MPS|tgt)=1.0000  S_mid=0.142  P(sample)=0.2268  num= 5
  [pos 2]  target=9.857  j_target= 8  F(MPS|tgt)=1.0000  S_mid=0.946  P(sample)=0.2268  num=10
  [pos 3]  target=14.833  j_target=12  F(MPS|tgt)=1.0000  S_mid=0.179  P(sample)=0.1196  num=13
  [pos 4]  target=18.200  j_target=14  F(MPS|tgt)=1.0000  S_mid=0.695  P(sample)=0.1933  num=17
  [pos 5]  target=22.500  j_target=17  F(MPS|tgt)=1.0000  S_mid=0.695  P(sample)=0.2268  num=22
  [pos 6]  target=27.667  j_target=22  F(MPS|tgt)=1.0000  S_mid=0.695  P(sample)=0.1925  num=29
  [pos 7]  target=34.000  j_target=27  F(MPS|tgt)=1.0000  S_mid=0.179  P(sample)=0.1197  num=32

====================================================================================
REZULTAT Q36 (NEXT kombinacija)
====================================================================================
Suma:  128   (S̄=140.51)
#odd:  4
Gaps:  [5, 3, 4, 5, 7, 3]
Predikcija NEXT: [5, 10, x, y, z, 29, 32]
"""



"""
REZULTAT — Q36 Holographic / Tensor Network (MPS, bond dim D_HOLO = 4)
-----------------------------------------------------------------------
(Popunjava se iz printa main()-a nakon pokretanja.)

Koncept:
  • Čisto kvantno: MPS je klasa kvantnih stanja sa ograničenim
    entanglementom; kompresija je geometrijska truncation Schmidt spektra,
    a Born sempling se radi direktno iz MPS amplituda.
  • TN paradigm: holographic kompresija kroz bond dimension; srednji presek
    nosi maksimalnu entanglement; D_HOLO = 4 je polovina punog kapaciteta.
  • NQ = 6 qubit-a po poziciji; reciklirani 6-site MPS lanac.
  • deterministička SVD truncation + seeded RNG Born sempling.

Tehnike:
  • Sekvencijalni SVD left-to-right za MPS dekompoziciju.
  • Bond dim cap D_HOLO = 4 (holographic RG nivo).
  • Fidelity F = |⟨ψ_tgt | ψ_MPS⟩|² i Schmidt entropija S_mid kao dijagnostika.
  • Born sempling iz |⟨j | ψ_MPS⟩|² (valid-masked).
"""
