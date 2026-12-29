# Why the intervals contain the true eigenvalues

This is the argument implemented in `rigorous_levels.guaranteed_intervals`. The assembly of the steps is the author's; it has
had no external human review (its adversarial reviews were automated, by an independent agent, reports in the author's
repository); each step is standard and cited.

## The operator

H = 4E_C(n − n_g)² + Σ_m c_m cos(mφ) on ℓ²(ℤ), in the charge basis, with cosines only and integer harmonics
1 ≤ m ≤ 24 (sines make the matrix complex: no interval, refused with a reason). Matrix elements: diagonal
d_n = 4E_C(n − n_g)²; off the diagonal, between n and n ± m, b_m = c_m/2. D is self-adjoint on its maximal domain and V
is bounded (‖V‖ ≤ Σ|c_m|), so H = D + V is self-adjoint, has compact resolvent (d_n → ∞), and the finite sequences are a
form core. The spectrum is discrete: λ_0 ≤ λ_1 ≤ …

Fix N ≥ |n_g|, I = {|n| ≤ N}, O = ℤ \ I.

## (a) Upper bound: Rayleigh–Ritz

Let H_N be the compression of H to I. Take ψ in the span of the first j+1 eigenvectors of H_N, extended by zeros.
Then ⟨ψ,Hψ⟩ = ⟨ψ,H_Nψ⟩ ≤ λ_j(H_N)‖ψ‖². By Theorem 4.12(i) of Teschl, for any λ > λ_j(H_N), H has at least j+1
eigenvalues < λ. Hence **λ_j(H) ≤ λ_j(H_N)**.

## (b) Lower bound, with the truncation closed

For each pair (i ∈ I, o ∈ O) with |i − o| = m and any α > 0: `2 b x_i x_o ≥ −|b| (α x_i² + x_o²/α)`, because
[[|b|α, b], [b, |b|/α]] is positive semidefinite (determinant 0, trace > 0). Summing over every pair that crosses the
border gives, as quadratic forms, **H ≥ B = H_N′ ⊕ H_O′**, where

- H_N′ is H_N with the diagonal of site i lowered by α·Σ|b| over its pairs that cross the border;
- H_O′ is H restricted to O, with the diagonal lowered by Σ|b|/α over its pairs that cross the border.

H − B is bounded and ≥ 0, so by Corollary 4.11 of Teschl (A ≥ B ⇒ E_n(A) ≥ E_n(B)) λ_j(H) ≥ λ_j(B).

On H_O′ use `|2 b x y| ≤ |b|(x² + y²)` (Gershgorin as a quadratic form). For each harmonic a site of O has at most two
partners and at most one of them is in I. Hence

`H_O′ ≥ L_out := 4E_C (N + 1 − |n_g|)² − Σ_m (|c_m|/2)(1 + max(1, 1/α))`,

where the first term is the minimum of d_n on O, because N ≥ |n_g|.

If L_out > λ_{k−1}(H_N′), the first k eigenvalues of B are those of H_N′, and for j < k:

**λ_j(H_N′) ≤ λ_j(H) ≤ λ_j(H_N).**

If the condition on L_out does not hold, no interval comes out: N grows, or the result is `FuoriDominio` with the
reason. α is chosen so that Σ(|c_m|/2)/α is about half the margin; α changes the width, never the validity.

## (c) Eigenvalues of the finite matrices, rigorously

Sylvester's law of inertia: if A − xI = L D Lᵀ (banded, no pivoting), the number of eigenvalues of A below x is the
number of D_i < 0. The factorization runs in Arb ball arithmetic (python-flint) at 128 bits, raised up to 1024 if
needed. If every pivot has a certain sign (the ball does not contain 0), the count is proven: the true pivots lie in
the balls and are all ≠ 0, so L D Lᵀ really exists. If a pivot has an uncertain sign, the point x moves or the
precision rises; a guessed count is never used. Bisection on these counts gives a ≤ λ_j ≤ b with exact (dyadic) a and
b. The float64 inputs (E_C, c_m, n_g) are exact numbers; d_n and b_m are computed exactly (Fraction) and converted to
Arb.

Output: [low_j, high_j] = [lower end for λ_j(H_N′), upper end for λ_j(H_N)], written as decimal strings rounded
OUTWARDS to 24 significant digits (float64 is not enough: at |E| ≈ 1e6 GHz one ulp is 1.2e-10). Transitions:
[low_j − high_0, high_j − low_0].

## Conditions

1. E_C > 0 and distinct integer harmonics m ≥ 1. `livelli_garantiti` accepts only a real `Rotore`, whose constructor
   checks them.
2. H is the one of the exact float64 parameters: 0.1 is 0.1000000000000000055…
3. Arb/FLINT rounds its balls correctly: a declared assumption, not proven here. No formal verification (Coq/Lean).

## Where the float numbers enter, and why the ends are the same on every machine (0.3.0)

Float estimates of the eigenvalues (and, for the matrix elements, of the eigenvectors) choose the points at which the
exact counts are taken: they enter no bound, but the ends of a published interval ARE such points (the fluxonium,
sphere, molecule and Mathieu modules centre the trial interval on the estimate; the rotor bisects from it; the matrix
element is built on the float eigenvector). Until 2026-11-12 the estimates came from numpy/scipy (`eigvalsh`,
`eig_banded`, `eigvalsh_tridiagonal`), whose last bits depend on the BLAS/LAPACK kernel: the published ends changed
with `OPENBLAS_CORETYPE` and between CI machines, while staying correct.

Since then every estimate comes from `rigorous_levels._deterministic`, which uses only Python float operations whose result
IEEE 754 fixes bit for bit (+, −, ×, ÷, comparisons, `math.sqrt`, `math.fsum`, `math.ldexp`/`frexp`, `float()` of an
int or a Fraction) in a fixed order: bisection on the Sturm count (tridiagonal), Householder reduction then the same
bisection (dense), bisection on the LDLᵀ inertia (band), inverse iteration with banded partial pivoting from a fixed
start vector (eigenvectors; sign fixed by the largest entry, the first one on a tie). No BLAS/LAPACK, no libm transcendental, no builtin
`sum()` of floats (its algorithm changed in Python 3.12). The other float decisions (initial cut, basis growth, α)
use the same operations. Hence the ends depend only on the inputs, on this code and on python-flint (Arb's balls).

Assumptions, declared: binary64 with round-to-nearest and no flush-to-zero (every 64-bit platform CPython supports;
a library loaded in the same process that turns on flush-to-zero would change subnormal results); python-flint at the
pinned version (another version may round a radius differently). Measured on 2026-11-12: README, "Tests,
reproduction, determinism".

The method "lehmann" (2026-12-29, opt-in) and the two coupled rotors take their float eigenvectors from LAPACK, so this
argument does not cover them: every end is still proven, but nothing in the construction forbids another end on another
machine. They were equal wherever they were compared (README, "Tests, reproduction, determinism").

## Bounds from trial vectors and one count (method "lehmann", 2026-12-29)

The steps (a)–(c) need 2k bisections. One count is enough, by the method of Lehmann (1949, 1950), known also as
Lehmann–Maehly; what follows is self-contained. H is any operator of this file with a discrete spectrum, u₁…u_p are
vectors of finite support (so H uᵢ is finite and exact, whatever the cut), and the Gram matrices are

G = (⟨uᵢ, uⱼ⟩),  A₁ = (⟨uᵢ, H uⱼ⟩),  A₂ = (⟨H uᵢ, H uⱼ⟩),   neg(M) = number of negative eigenvalues of M.

**The count.** For σ < L_out, step (b) gives H ≥ H_N′ ⊕ H_O′ with H_O′ ≥ L_out > σ, so #{λ(H) < σ} ≤ #{λ(H_N′) < σ}.
One LDLᵀ of H_N′ − σ proves #{λ(H) < σ} ≤ p; if it gives more than p, the basis grows.

**Upper bounds.** If neg(A₁ − xG) ≥ j + 1, the form of H − x is negative on a subspace of dimension j + 1 (a negative
direction c of the matrix has Σ cᵢuᵢ ≠ 0, else its form would vanish), so λ_j(H) < x (min-max, Teschl Theorem 4.10).

**Lower bounds.** Let x < σ and Q(x) = A₂ − (x + σ)A₁ + xσG, the matrix of the form q(u) = ⟨(H − x)u, (H − σ)u⟩ =
Σ_l (λ_l − x)(λ_l − σ)|⟨v_l, u⟩|². Its terms are negative only for x < λ_l < σ. On a subspace of dimension r = neg(Q(x))
where q < 0 the spectral projection onto (x, σ) is injective (q(u) ≥ 0 if the projection of u is 0), so H has at least r
eigenvalues in (x, σ). At most p lie below σ, hence at most p − r are ≤ x: **if neg(Q(x)) ≥ p − j then λ_j(H) > x.**

**The guard x < σ.** The code tests a lower bound only at x < σ, as the proof asks. With this search order the guard
changes no result (it is kept). The search for level 0 starts below its Rayleigh quotient and ends only with
neg(Q(x₀)) = p at some x₀ < σ. Write a(u) = Σ_{λ<σ} (σ − λ)|⟨v_λ, u⟩|² and b(u) = Σ_{λ>σ} (λ − σ)|⟨v_λ, u⟩|². In q_{x₀}(u) < 0 the
negative terms are at most (σ − x₀)a(u) and the positive ones at least (σ − x₀)b(u), so b(u) < a(u) on the whole span; then for
x > σ, q_x(u) ≥ (x − σ)(a(u) − b(u)) > 0, and q_σ(u) ≥ 0: Q(x) has no negative eigenvalue and no count passes. Before that
end, a count at x ≥ σ could pass for level 0 only with q_x < 0 on the whole span; the same comparison with x in the place of
σ puts every Rayleigh quotient of the span below x, and the search tries only x below the Rayleigh quotient of u₁.
(Measured on 2026-12-29: 3802 calls on exact diagonal operators with good, noisy, mixed and random vectors, 394 of them
with an upper end above σ: the same output with and without the guard; a count asked for one direction less gives another
output in 1756 and a false interval in 565.)

Nothing is asked of the u's: not orthogonal, not normalised, not close to eigenvectors, not independent. If they are
within ε of eigenvectors, both bounds are within O(ε²) of the levels; if they are bad, neg falls short and the interval
is wide or there is none (tests: noise, a level left out, repeated, random and zero vectors). There is no separate
truncation error: A₁ and A₂ contain the components of H u outside the basis.

**Arithmetic.** The u's are the float eigenvectors of H_N multiplied by 2⁶² and rounded to integers; H has dyadic entries,
so G, A₁, A₂ are exact integers after scaling. neg of a p × p integer matrix is an LDLᵀ in Arb as in step (c). p ≥ k is
chosen where the float spectrum has its widest gap among the next levels, σ in the middle of the gap; the tried x are
the Rayleigh quotient ± width/4, then doubled distances, then a bisection with the same two tests.

## Two coupled rotors (`rigorous_levels.coupled_rotors`, 2026-12-29)

On ℓ²(ℤ²), H = D(n₁, n₂) + V₁ + V₂ with D = 4E_C1(n₁ − n_g1)² + 4E_C2(n₂ − n_g2)² + g n₁n₂ and V_i the cosines of φ_i. The
coupling is diagonal. **Domain: g² < 64 E_C1E_C2**, that is, D positive definite in its quadratic part; then D → ∞, V is
bounded, and H is self-adjoint with a discrete spectrum. Anything else is refused.

**Outside the box** I = {|n₁| ≤ N₁, |n₂| ≤ N₂}. With a_i = 4E_Ci, for fixed n₁ the minimum of D over real n₂ is
f₁(n₁) = a₁(n₁ − n_g1)² + g n₁n_g2 − g²n₁²/(4a₂), a convex parabola; if its vertex is within N₁ + 1 of 0 (checked in rationals)
D ≥ o₁ := min f₁(±(N₁ + 1)) wherever |n₁| > N₁; o₂ likewise. A pair of sites that crosses the border does so along one
axis only. Young with weight α_i on axis i, as in step (b), gives H ≥ H_I′ ⊕ H_O′. A site with |n₁| > N₁ has, for each
harmonic of φ₁, at most one partner in I; its partners along axis 2 have the same n₁, so none is in I. With
s_i = Σ_m |c_im|/2:

H_O′ ≥ L_out := min( o₁ − s₁(1 + max(1, 1/α₁)) − 2s₂,  o₂ − s₂(1 + max(1, 1/α₂)) − 2s₁ ).

If L_out > σ, one count on H_I′ (a band matrix) bounds #{λ(H) < σ}, and the previous section encloses the levels, with
trial vectors from the float problem in the products of 18 bare levels per rotor.

**The label (i, j) and ZZ.** As for the resonator: with ψ the trial vector of joint level ℓ, û_i, ŵ_j those of the bare
rotors, all normalised, ‖b_i ⊗ b_j − û_i ⊗ ŵ_j‖ ≤ ‖b_i − û_i‖ + ‖b_j − ŵ_j‖ (unit vectors), so

|⟨b_i ⊗ b_j, v_ℓ⟩| ≥ |⟨û_i ⊗ ŵ_j, ψ⟩| − e_i − e_j − e_ℓ > 1/√2

proves that ℓ is the level overlapping b_i ⊗ b_j most, and that it is the only one; each e is residual over gap,
s(1 + s²), the residual with the full H. ZZ = E₁₁ − E₁₀ − E₀₁ + E₀₀ is then the interval sum of four enclosed levels. A label
that does not pass (equal qubits: overlap 1/√2) is refused with the reason.

**A flux-tunable transmon** given as a scqubits object: E_J(Φ) = EJmax √(cos²πΦ + d² sin²πΦ) is enclosed in Arb, δ bounds
its distance from the float E_J of scqubits, and the levels are computed for the float and widened by δ on both sides
(‖cos φ‖ = 1, Weyl): they contain the levels of the exact E_J(Φ) and of the float one.

## Sources

- Lower bounds from trial vectors: N. J. Lehmann, *Beiträge zur numerischen Lösung linearer Eigenwertprobleme* I, II,
  Z. Angew. Math. Mech. 29 (1949) 341–356 and 30 (1950) 1–16. Not consulted: cited after T. Vejchodský,
  arXiv:1602.08961 (references 27, 28), read on 2026-12-29.

- G. Teschl, *Mathematical Methods in Quantum Mechanics*, 2nd ed., AMS GSM 157 (2014). Online version
  https://www.mat.univie.ac.at/~gerald/ftp/book-schroe/schroe.pdf (sha256
  8dc8de0b58aa0a3fedfe594a345f9b5875322e5526ea581cb640a98d55b82818, downloaded 2026-11-08): Theorem 4.10 (min-max),
  Corollary 4.11, Theorem 4.12. The numbering of the printed AMS edition was not compared.
- Sylvester's law of inertia and LDLᵀ: Horn & Johnson, *Matrix Analysis*, 2nd ed., CUP 2013, §4.5.
- Bisection by eigenvalue counts: Barth, Martin, Wilkinson, Numer. Math. 9 (1967) 386–393, DOI 10.1007/BF02162154.
- Arb: F. Johansson, IEEE Trans. Computers 66(8) (2017) 1281–1292, DOI 10.1109/TC.2017.2690633.

## Prior art (search of 2026-11-08)

Rigorous intervals for eigenvalues of finite matrices exist (INTLAB `verifyeig`, FLINT `acb_mat_eig_*`, symveig,
arXiv:2606.16217); they cover rounding, not truncation. Proven bounds for the finite Hill equation exist since
Wagenführer, Numer. Math. 41 (1983) 255–279; verified enclosures with guaranteed index for Bloch eigenvalues
(Hoang–Plum–Wieners, ZAMP 60, 2009) and, for a Mathieu case at small q, with the basis truncation included (Liu,
arXiv:2607.04247, 2026). This repository applies known methods to the rotor in the charge basis, with any n_g and up to
24 harmonics. We did not find a tool for superconducting-qubit spectra that gives guaranteed intervals including
the truncation (searched: scqubits and CircuitQ, documentation and papers; SQcircuit, QuTiP and Qiskit Metal only by
web search, without reading their code). Not consulted (paywall): Volkmer 2004, Nagatou 2008, Shivakumar 1987,
Weinstein–Stenger 1972.

Search of 2026-12-10 (of the five papers of 2026 that follow the abstracts were read, of the last one also the text):
bounds that include the truncation exist for other Schrödinger operators than the ones here, on R² (Liu,
arXiv:2603.27823) and for the ground state on R³ with Coulomb potentials, verified in interval arithmetic with released
code (Liu, arXiv:2608.25760); without the verification of rounding or of the integrals: Liu, arXiv:2605.05177, and
Gräßle, Hauck, Liang, arXiv:2611.03567. There are also eigenvalues of single problems certified with Arb (Colbrook,
arXiv:2606.23821). scqubits 5.0 (release notes read) gives no bound on the truncation. Again no tool for
superconducting-qubit spectra with such intervals was found; the search was on arXiv, PyPI, GitHub and the web, and is
not exhaustive.

## The same argument on the sphere and for the molecule (0.2.0)

`rotore_sferico_garantito` (H = B N(N+1) − D_c [N(N+1)]² − dE cos θ, fixed M) and `molecola_iperfine_garantita`
(rotation, hyperfine, Zeeman and Stark terms, one M_F sector) use the three steps above with a different lattice:

- **Upper bound.** H_L is the compression of H to the states with N ≤ L: λ_j(H) ≤ λ_j(H_L) (Rayleigh–Ritz, Teschl
  Theorem 4.12(i)); the sector M_F is an invariant subspace when the fields are along z, so the argument is applied
  there.
- **Lower bound.** Only cos θ (ΔN = 1) and the rank-2 terms (quadrupoles and tensor spin–spin, ΔN = 2) couple the
  inner block A (N ≤ L) to the outer block C (N ≥ L + 1); the coupling V is a finite matrix built in Arb. For any
  η > 0, 2⟨x, Vy⟩ ≥ −η‖P_B x‖² − ‖V‖²‖y‖²/η with P_B the projector on the rows of A that V touches, so
  H ≥ (A − ηP_B) ⊕ (C − ‖V‖²/η) as forms, with ‖V‖₂ ≤ √(‖V‖₁‖V‖_∞). The outer block is bounded below by
  g(L+1) = B(L+1)(L+2) − D[(L+1)(L+2)]² − (block norms of the terms diagonal in N: Zeeman, spin–rotation, scalar
  spin–spin) − (K_T + K_Q) − dE, where K_T + K_Q bounds the norm of the rank-2 terms on the whole space (sum of the
  norms of the spin components, sup|C²_q| ≤ 1) and dE the Stark term (sup|C¹₀| ≤ 1): a compression does not increase
  a norm, so C ≥ (diagonal blocks) − ‖R‖ − ‖S‖. That g is increasing from L + 1 on is checked with exact increments in
  rational arithmetic (with D_c > 0 the model is defined on N ≤ N_fis, where the diagonal still grows; declared;
  since 0.5.0 the increment is evaluated at the first N, at the last N before the Zeeman step and at the last N,
  which decide for every N between them because the increment is a concave cubic on each side of the step). If
  t = g(L+1) − ‖V‖²/η exceeds the upper bound of λ_j(H), then λ_j(H) ≥ λ_j(A − ηP_B) (Teschl Corollary 4.11).
- **Counts.** "How many eigenvalues below x" by LDLᵀ in Arb balls on the tridiagonal (sphere) or banded (molecule)
  matrix; an uncertain pivot raises the precision or moves the point, never counts.

Measured controls (2026-11-10/11, in the author's repository, not re-run here): the intervals contain the numpy
reference at a much larger truncation in every case tried (sphere: 177 of 177 cuts; molecule: 0 violations on 197
random and extreme cases by an independent reviewer, while the mutant with the wrong sign of η gives 50 violations);
RbCs with the constants of Gregory et al. 2016 reproduces their 16 hyperfine transitions within 100 Hz with intervals
7 mHz wide; TlF with the constants of CeNTREX-TlF 0.4.0 agrees with their code within 0.5 Hz at zero field and at
173 V/cm.

## Mathieu characteristic values (0.3.0)

`rigorous_levels.mathieu`: a_r(q), b_r(q) are the eigenvalues of the four Jacobi matrices of the Fourier sectors (DLMF
28.4): d_k = (2k+ν)² on the diagonal, q off the diagonal, except (0,1) = √2·q for a_{2n} and d_0 = 1 ± q for
a_{2n+1} / b_{2n+1}; b_{2n+2} starts at k = 1. The three steps above apply on each sector with the cut K:

- Upper bound: λ_n(H) ≤ λ_n(H_K) (Rayleigh–Ritz).
- Lower bound: only the pair (K, K+1) with coupling q crosses the cut. For η > 0,
  2q x_K x_{K+1} ≥ −η x_K² − (q²/η) x_{K+1}², so H ≥ (H_K − η e_K e_Kᵀ) ⊕ H_O′ with, on the outer block (Gershgorin
  as a form, the first outer site has one outer neighbour and the others two, d_k increasing),
  H_O′ ≥ t = min(d_{K+1} − |q| − q²/η, d_{K+2} − 2|q|); η = |q| is used. If t > high_n, λ_n(H) ≥ λ_n(H_K − η e_K e_Kᵀ).
- Counts: the squares of the off-diagonal entries (q², 2q²) are exact rationals, so the tridiagonal LDLᵀ runs in Arb
  on exact data; uncertain pivots raise the precision or move the point.

Measured (2026-11-12, bench/mathieu_vs_scipy.py, deterministic estimates): r ≤ 12, q = −400…400 step 0.5, 40 025
values, 40 025 GUARANTEED at 1e-12 relative width (0 WIDE; 6 WIDE on 2026-11-11 with the LAPACK estimates), median
0.50 ms; a_r(0) = b_r(0) = r² contained for
r ≤ 50; DLMF 28.2.3–4 symmetries; the sorted levels of the charge-basis rotor (E_C = 1, n_g = ν/2, 2q cos φ: a
different code path) meet the sector intervals in the order a_0 < b_2 < a_2 < … and b_1 < a_1 < b_3 < …;
scipy 1.17.1/1.18.1: 52 values outside, all confirmed wrong by an independent tridiagonal reference (K = 400).

## Fluxonium in the oscillator basis (0.3.0)

`rigorous_levels.fluxonium`: H = H_0 + V with H_0 = ω(a†a + ½), ω = √(8E_LE_C), V = −E_J cos(φ − φ_ext), ‖V‖ ≤ E_J,
φ = φ_zpf(a + a†). V is dense in the Fock basis: cos(φ − φ_ext)_{mn} = cos(π(|m−n|/2 − 2·flux)) · g_{mn} with
g_{mn} = φ_zpf^{d} e^{−φ_zpf²/2} √(min!/max!) L_min^{(d)}(φ_zpf²), d = |m − n| (matrix elements of the displacement
operator D(iφ_zpf)); built in Arb from the exact rationals 2E_C/E_L and 8E_LE_C.

- Upper bound: λ_j(H) ≤ λ_j(PHP), P the projector on the first N Fock states.
- Lower bound: PH_0Q = 0. For every pair (i < N, o ≥ N), 2V_io x_i x_o ≥ −|V_io|(x_i² + x_o²); summing,
  H ≥ (PHP − diag r) ⊕ (QH_0Q + QVQ − diag c), r_i = Σ_{o≥N} |V_io|, c_o = Σ_{i<N} |V_io|. The outer block is
  ≥ t = ω(N+½) − E_J − max_o c_o. If t > high_j, λ_j(H) ≥ λ_j(PHP − diag r). The couplings with o < N + N2 are
  computed; for o ≥ N + N2 the bound |⟨i|D|o⟩| ≤ y^{d/2} √(o!/i!)/d! (DLMF 18.14.8, |L_n^{(α)}(x)| ≤ ((α+1)_n/n!) e^{x/2},
  y = φ_zpf²) has ratio ≤ ρ = √(y(N+N2+1))/(N2+1) between consecutive o; with ρ ≤ ½ the row tails are ≤ 2v(i, N+N2)
  and the column tails ≤ Σ_i v(i, N+N2). Why this is tight where the operator-norm route is not: ‖PVQ‖ stays O(E_J)
  for every N (cos φ couples neighbouring Fock states with O(1) amplitude), while r_i is O(E_J) only for i near N,
  where the low eigenvectors are negligible, so λ_j(PHP) − λ_j(PHP − diag r) shrinks super-exponentially with N.
- Counts: dense LDLᵀ in Arb (N ≤ 240).

Measured (2026-11-12, bench/fluxonium_devices.py, scqubits 4.3.1): four published parameter sets, 4 levels, width
5e-10 GHz, N = 54…117, 0.34–6.0 s; scqubits `Fluxonium(cutoff=110)` inside every interval, `cutoff=6` outside in at
least one level (negative control); with a vanishing E_J the levels are ω(j+½) (exact control).

## Parameters as intervals (0.3.0)

`rigorous_levels.parameter_balls`: for the charge-basis rotor H(E_C, c) = 4E_C(n − n_g)² + Σ c_m cos(mφ) with E_C ∈ [E_C⁻, E_C⁺]
and c_m ∈ [c_m⁻, c_m⁺] (n_g exact):

- E_C ↦ λ_j is non-decreasing: H(E_C⁺) − H(E_C⁻) = 4(E_C⁺ − E_C⁻)(n − n_g)² ≥ 0 as a quadratic form on the common
  form domain, so λ_j(E_C⁻, c) ≤ λ_j(E_C, c) ≤ λ_j(E_C⁺, c) (Teschl, Corollary 4.11).
- c ↦ λ_j is Lipschitz: H(E_C, c) − H(E_C, c′) = Σ (c_m − c′_m) cos(mφ) is bounded with norm ≤ Σ|c_m − c′_m|, and a
  bounded self-adjoint perturbation B moves every min-max eigenvalue by at most ‖B‖ (Teschl, Theorem 4.10:
  λ_j(A + B) ≤ λ_j(A) + ‖B‖ and symmetrically), so |λ_j(E_C, c) − λ_j(E_C, c′)| ≤ Σ|c_m − c′_m|.

- n_g ↦ λ_j: with ψ(φ) ↦ e^{i n_g φ}ψ(φ), H(n_g) is unitarily the Floquet operator of Hill's equation
  −y″ + V(φ) y on the cell [0, 2π] with quasi-momentum 2π n_g: λ_j(n_g) is 1-periodic and even, and on [0, ½] every
  band function is monotone (Reed–Simon IV, Theorem XIII.89; Eastham, *The Spectral Theory of Periodic Differential
  Equations*, 1973, Theorem 2.3.1; for cos φ alone DLMF 28.12(i): the characteristic value a_ν(q) is monotone in ν on
  each band). Hence over n_g ∈ [a, b] the extremes of λ_j are at a, b and at the band edges 0 and ½ (mod 1) inside
  [a, b]: a finite set G of candidates, two guaranteed computations each.

With c⁰ the midpoint and ρ = Σ(c_m⁺ − c_m⁻)/2: min_{g∈G} low_j(E_C⁻, c⁰, g) − ρ ≤ λ_j(E_C, c, n_g) ≤
max_{g∈G} high_j(E_C⁺, c⁰, g) + ρ on the whole box. The bound is rigorous and in general not tight (the Lipschitz constant
is attained only by a level that follows the potential rigidly); the true spread of the levels can be much smaller.
Measured (2026-11-11, bench/parameter_balls.py): see README "Measurements".

## Matrix elements between eigenvectors (0.3.0)

`rigorous_levels.matrix_elements`: the eigenvectors are not enclosed directly; the float eigenvectors ψ_j of H_N are
approximations whose distance from the true v_j is bounded.

- Residual, exact: r_j = (H − λ̃_j)ψ_j with λ̃_j the midpoint of the guaranteed enclosure of λ_j; ψ_j has finite
  support, so Hψ_j is a finite vector and ε_j = ‖r_j‖/‖ψ_j‖ is computed in rational arithmetic (square roots
  bounded by integer square roots).
- Gap: δ_j = min(λ̃_j − high_{j−1}, low_{j+1} − λ̃_j) from the guaranteed enclosures of the neighbours (k + 1 levels
  are enclosed; above level k the spectrum is ≥ low_{k}). If δ_j ≤ 0 the level is not separated: no bound.
- Spectral theorem: for ψ normalised, ‖(H − λ̃)ψ‖² = Σ_l |⟨v_l, ψ⟩|² (λ_l − λ̃)² ≥ δ² Σ_{l≠j} |⟨v_l, ψ⟩|², hence
  ‖(1 − P_j)ψ_j‖ ≤ ε_j/δ_j =: s_j (requires every eigenvalue other than λ_j to be at distance ≥ δ_j, which the
  enclosures give). With the sign of v_j fixed by ⟨v_j, ψ_j⟩ ≥ 0: ‖ψ_j − v_j‖² = s² + (1 − √(1 − s²))² ≤ s_j² + s_j⁴
  for s_j < 1, so ‖ψ_j − v_j‖ ≤ e_j := s_j(1 + s_j²).
- For a bounded X: ⟨v_i|X|v_j⟩ − ⟨ψ_i|X|ψ_j⟩ = ⟨v_i − ψ_i|X v_j⟩ + ⟨X ψ_i|v_j − ψ_j⟩, so the error is ≤ ‖X‖(e_i + e_j);
  ‖cos mφ‖ = ‖sin mφ‖ = 1. For X = n: the same identity with ‖n ψ_i‖ exact and
  ‖n v_j‖ ≤ ‖(n − n_g)v_j‖ + |n_g|, ‖(n − n_g)v_j‖² = ⟨v_j|(H − V)|v_j⟩/(4E_C) ≤ (high_j + Σ|c_m|)/(4E_C).
- ⟨ψ_i|X|ψ_j⟩ is exact: ⟨n′|cos mφ|n⟩ = ½(δ_{n′,n+m} + δ_{n′,n−m}), ⟨n′|sin mφ|n⟩ = (δ_{n′,n+m} − δ_{n′,n−m})/(2i); the
  normalisation ‖ψ_i‖‖ψ_j‖ is enclosed by integer square roots.

Measured (2026-11-11, bench/matrix_elements.py and tests): widths 1e-14 … 1e-13 on the device regime (residuals
≈ 1e-14, gaps of GHz); scqubits `matrixelement_table` (ncut 40) inside the enclosures; the exact symmetry values
(⟨j|n|j⟩ = ½ at n_g = ½, 0 at n_g = 0; ⟨0|cos φ|1⟩ = 0 at n_g = 0) inside; a vector of another rotor gives no bound
(OutOfDomain), a vector mixed with 1e-4 of its neighbour widens the enclosure to ≈ 1e-4 and keeps the truth inside.

## Transmon coupled to a resonator (0.4.0)

`rigorous_levels.coupled_resonator`: on ℓ²(ℤ) ⊗ ℓ²(ℕ), sites (n, k),

H = 4E_C(n − n_g)² + Σ_m c_m cos(mφ) + Ω a†a + G n (a + a†),   Ω > 0, 4E_C > 8G²/Ω, cosines only, 1 ≤ m ≤ 24,

the model of Willsch et al. (Nat. Phys. 20, 815; dataset doi:10.26165/JUELICH-DATA/LGRHUH, CC0), coupling on n as in
their code. (Coupling on n − n_g instead is not this H plus a constant unless n_g = 0: displacing the oscillator by
G n_g/Ω turns it into this H with n_g replaced by n_g(1 − G²/(4E_CΩ)), plus a constant; numpy, 2026-12-06,
E_C = 0.3, E_J = 3, Ω = 6, G = 0.3, n_g = ½: the shifts of the ten lowest levels differ by up to 64 MHz.)
Matrix elements: d(n, k) = 4E_C(n − n_g)² + Ωk; (n, k)–(n ± m, k): c_m/2; (n, k)–(n, k + 1): G n √(k+1).

**The operator, and its domain: 4E_C > γ := G²/(εΩ) for an ε < 1** (the code fixes ε = 1/8: 4E_C > 8G²/Ω; anything
else is refused with that reason). For ε > 0, εΩ a†a + G n (a + a†) + γ n² = εΩ (a + c n)†(a + c n) ≥ 0 with
c = G/(εΩ), since n commutes with a. Hence |⟨ψ, G n (a + a†) ψ⟩| ≤ εΩ⟨a†a⟩ + γ⟨n²⟩ (apply it with ±G). Take δ > 0 with
(1 + δ)γ < 4E_C; since n² ≤ (1 + δ)(n − n_g)² + (1 + 1/δ)n_g², the coupling is form-bounded with respect to
H₀ = 4E_C(n − n_g)² + Ω a†a with relative bound η = max(ε, (1 + δ)γ/(4E_C)) < 1. By KLMN (Reed–Simon II, Theorem X.17)
H = H₀ + V + G n(a + a†) is self-adjoint and bounded below on the form domain of H₀, with the finite sequences as a
form core. H ≥ (1 − η)H₀ − C with C finite, so by min-max λ_j(H) → ∞ and the spectrum is discrete.
The condition is not a convenience of the method: Ω a†a + G n(a + a†) = Ω(a + Gn/Ω)†(a + Gn/Ω) − (G²/Ω)n², so on the
states |n⟩ ⊗ (oscillator vacuum displaced by −Gn/Ω) the form is 4E_C(n − n_g)² − (G²/Ω)n²: for G²/Ω > 4E_C it is not
bounded below and there are no levels to enclose (tests: the lowest eigenvalue of the truncations falls without
limit). For G²/Ω < 4E_C ≤ 8G²/Ω the operator exists, and this bound does not cover it.

Fix N ≥ |n_g| and K ≥ 0, I = {|n| ≤ N, k ≤ K}, O = the rest.

**(a) Upper bound.** H_IK, the compression to I, gives λ_j(H) ≤ λ_j(H_IK) (Rayleigh–Ritz, Teschl Theorem 4.12(i)).

**(b) Lower bound.** Two kinds of pairs cross the border, both bounded: charge pairs ((n, k), (n ± m, k)) with
|n| ≤ N < |n ± m|, k ≤ K, weight |c_m|/2; photon pairs ((n, K), (n, K + 1)) with |n| ≤ N, weight w_n = |G|√(K+1)|n|.
Young as in step (b) of the rotor, with α for the charge pairs and β for the photon pairs, gives H ≥ B = H_IK′ ⊕ H_O′
as forms, H − B bounded and ≥ 0 (a sum of positive semidefinite 2 × 2 blocks with bounded entries), where

- H_IK′ is H_IK with the diagonal of (n, k) lowered by α Σ|c_m|/2 over its charge pairs that cross and, for k = K, by
  β w_n;
- H_O′ is the compression of H to O with the diagonal lowered by Σ|c_m|/(2α) over its charge pairs that cross and, at
  (n, K + 1) with |n| ≤ N, by w_n/β.

On H_O′: (i) the compression of εΩ a†a + G n (a + a†) to O is ≥ −γ n² with γ = G²/(εΩ) (the compression of a
non-negative form is non-negative); (ii) Gershgorin as a form on the cosines inside O, and for each harmonic a site of
O has at most two partners, at most one of them in I (if |n| > N, n + m and n − m are not both in [−N, N]; if k > K,
none is in I). With f(n) = 4E_C(n − n_g)² − γ n², C_ch = Σ_m (|c_m|/2)(1 + max(1, 1/α)) on the first region and
Σ_m |c_m| on the second (no charge pair of a site with k > K crosses):

H_O′ ≥ L_out := min( min_{|n| ≥ N+1} f(n) − C_ch,  f_min + (1 − ε)Ω(K + 1) − |G|√(K+1) N/β − Σ_m |c_m| ),

where f_min = −4E_C n_g² γ/(4E_C − γ) is the minimum of f over the reals. Requirements, checked in exact rationals:
4E_C > γ, and the vertex n* = 4E_C n_g/(4E_C − γ) satisfies |n*| ≤ N + 1, so that the first minimum is
min(f(N + 1), f(−N − 1)). √(K+1) is bounded above by an integer square root. On the second region the (1 − ε)Ωk term
is smallest at k = K + 1, the only photon layer with crossing pairs. If L_out > high_j, λ_j(H_IK′) ≤ λ_j(H) ≤ λ_j(H_IK)
(Teschl Corollary 4.11), as for the rotor. ε, α, β change the width, never the validity.

**(c) Counts.** Sites ordered (k, n): a band matrix of half-width 2N + 1 (photon pairs) containing the cosine pairs
(m ≤ 2N). Entries: exact rationals, except G n √(k+1), enclosed in Arb (√ of an exact integer). LDLᵀ in Arb as in
step (c); an uncertain pivot raises the precision or moves the point, never counts.

**Labels of the dressed levels.** Willsch et al. label a joint eigenvector v by the bare product state it overlaps
most (argmax; Methods of the article), and their code takes, for each product state, the eigenvector with the largest
component on it. `guaranteed_dressed_levels` proves the label instead of guessing it: for (k, j) it finds the joint
level ℓ whose float eigenvector ψ_ℓ of H_IK overlaps φ_j ⊗ |k⟩ most (φ_j the float eigenvector of the bare rotor) and
checks, with ψ̂, φ̂ normalised,

|⟨b_j ⊗ k, v_ℓ⟩| ≥ |⟨φ̂_j ⊗ k, ψ̂_ℓ⟩| − ‖b_j − φ̂_j‖ − ‖v_ℓ − ψ̂_ℓ‖ > 1/√2,

where b_j is the TRUE bare eigenvector and v_ℓ the TRUE joint one. Both distances come from the argument of the
matrix elements (residual over gap, e = s(1 + s²)): for the bare rotor as in that section; for the joint vector the
residual ‖(H − λ̃_ℓ)ψ_ℓ‖ is taken with the full operator (ψ_ℓ has finite support, Hψ_ℓ is finite; the entries
G n √k are Arb balls) and the gap from the guaranteed enclosures of levels ℓ − 1 and ℓ + 1. Since Σ_ℓ |⟨b_j ⊗ k, v_ℓ⟩|²
= 1 and Σ_{k′,j′} |⟨b_j′ ⊗ k′, v_ℓ⟩|² = 1, an overlap above 1/√2 makes ℓ the unique argmax over the eigenvectors and
(k, j) the unique argmax over the product states: the label of the article and of their code, for the true
eigenvectors. A label that does not pass is refused with the reason (a mixed level), never guessed. The comparison is an Arb comparison
with a certain answer.
