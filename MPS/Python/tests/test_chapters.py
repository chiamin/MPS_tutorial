"""Standalone correctness tests for the core operations taught in each chapter.

These are independent of the notebooks: they re-implement / re-verify the key claims so a
broken result makes a test FAIL (via assert), rather than just printing True/False.

Run via tests/run_all.py, or directly:  python tests/test_chapters.py
Pure Python + numpy + ncon -- no pytest required.
"""
import copy

import numpy as np
from ncon import ncon

rng = np.random.default_rng(0)


# ===========================================================================
# Helpers copied from the chapters (kept in sync with the notebooks)
# ===========================================================================

# Chapter 3 -- svd_split: SVD-split a tensor across its first n_row_legs legs.
def svd_split(A, n_row_legs, maxdim=None, cutoff=0.0, absorb="right"):
    row_dims, col_dims = A.shape[:n_row_legs], A.shape[n_row_legs:]
    U, s, Vh = np.linalg.svd(A.reshape(int(np.prod(row_dims)), int(np.prod(col_dims))),
                             full_matrices=False)
    lam = np.abs(s) ** 2 / np.sum(np.abs(s) ** 2)
    D = len(s) if maxdim is None else min(len(s), maxdim)
    while D > 1 and lam[D - 1] < cutoff:
        D -= 1
    discarded = max(0.0, 1.0 - lam[:D].sum())
    U, Vh = U[:, :D].reshape(*row_dims, D), Vh[:D, :].reshape(D, *col_dims)
    sk = s[:D]
    if absorb == "right":
        return U, Vh * sk.reshape(D, *([1] * len(col_dims))), discarded
    elif absorb == "left":
        return U * sk.reshape(*([1] * len(row_dims)), D), Vh, discarded
    else:
        return U, sk, Vh, discarded


# Chapter 4 -- MPS as a list of (l,i,r) tensors, plus canonical-form helpers.
def random_mps(N, d, D):
    bd = [1, 1] if N == 1 else [1] + [D] * (N - 1) + [1]
    return [rng.standard_normal((bd[k], d, bd[k + 1])) for k in range(N)]


def bond_dims(mps):
    return [mps[0].shape[0]] + [A.shape[2] for A in mps]


def inner(bra, ket):
    env = np.ones((1, 1))
    for K, B in zip(ket, bra):
        env = ncon([env, K, B.conj()], ((1, 2), (1, 3, -1), (2, 3, -2)))
    return env.item()


def mps_norm(mps):
    return np.sqrt(np.real(inner(mps, mps)))


def orthogonalize_MPS(mps):
    for s in range(len(mps) - 1, 0, -1):
        US, Vh, _ = svd_split(mps[s], 1, absorb="left")
        mps[s - 1] = ncon([mps[s - 1], US], ((-1, -2, 1), (1, -3)))
        mps[s] = Vh
    return 0


def move_center(mps, oc, oc_new):
    while oc < oc_new:
        U, Vh, _ = svd_split(mps[oc], 2, absorb="right")
        mps[oc + 1] = ncon([Vh, mps[oc + 1]], ((-1, 1), (1, -2, -3)))
        mps[oc] = U
        oc += 1
    while oc > oc_new:
        US, Vh, _ = svd_split(mps[oc], 1, absorb="left")
        mps[oc - 1] = ncon([mps[oc - 1], US], ((-1, -2, 1), (1, -3)))
        mps[oc] = Vh
        oc -= 1
    return oc


def normalize_center(mps, oc):
    mps[oc] = mps[oc] / mps_norm(mps)
    return oc


def check_canonical(mps, oc):
    for i in range(oc):
        A = mps[i]
        M = A.reshape(A.shape[0] * A.shape[1], A.shape[2])
        assert np.allclose(M.conj().T @ M, np.eye(M.shape[1]), atol=1e-10), \
            f"site {i} not left-orthogonal"
    for i in range(len(mps) - 1, oc, -1):
        A = mps[i]
        M = A.reshape(A.shape[0], A.shape[1] * A.shape[2])
        assert np.allclose(M @ M.conj().T, np.eye(M.shape[0]), atol=1e-10), \
            f"site {i} not right-orthogonal"
    return True


# Chapter 2 -- truncated SVD helper
def SVD_truncate(M, maxdim=None, cutoff=0.0, normalize=False):
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    lam = S ** 2
    total = lam.sum()
    p = lam / total
    D = len(S) if maxdim is None else min(len(S), maxdim)
    while D > 1 and p[D - 1] < cutoff:
        D -= 1
    terr = lam[D:].sum()
    Ut, St, Vht = U[:, :D], S[:D], Vh[:D, :]
    if normalize:
        St = St * np.sqrt(total / lam[:D].sum())
    return Ut, St, Vht, terr


# Chapter 3 -- tensor -> MPS (via svd_split), and MPS -> tensor
def tensor_to_MPS(T, maxdim=None, cutoff=0.0):
    d = T.shape[0]
    assert all(dim == d for dim in T.shape)
    N = T.ndim
    M = T.reshape(1, *T.shape, 1)                 # dummy bonds at BOTH ends
    Ds = np.ones(N + 1, dtype=int)
    mps = []
    discarded_tot = 0.0
    for i in range(N - 1):
        A, M, disc = svd_split(M, 2, maxdim=maxdim, cutoff=cutoff, absorb="right")
        mps.append(A)
        Ds[i + 1] = A.shape[2]
        discarded_tot += disc
    mps.append(M)                                 # remainder is already (D, d, 1)
    return mps, Ds, discarded_tot


def MPS_to_tensor(mps):
    res = mps[0]
    for A in mps[1:]:
        n = res.ndim
        res_labels = [-i for i in range(1, n)] + [1]
        A_labels = [1, -n, -(n + 1)]
        res = ncon([res, A], (res_labels, A_labels))
    return res


# Chapter 5 -- entanglement: reduced density matrix, entropy, Schmidt via canonical MPS.
def reduced_density_matrix(psi_vec, dA, dB):
    M = np.reshape(psi_vec, (dA, dB))
    return M @ M.conj().T


def entropy(lam, tol=1e-15):
    p = np.real(np.asarray(lam))
    p = p[p > tol]
    return -np.sum(p * np.log(p))


def entanglement_entropy(mps, ell):
    mps = copy.deepcopy(mps)
    oc = orthogonalize_MPS(mps)
    oc = move_center(mps, oc, ell)
    _, S, _, _ = svd_split(mps[ell], 2, absorb=None)
    return entropy(S ** 2)


def product_mps(vectors):
    return [(v / np.linalg.norm(v)).reshape(1, len(v), 1) for v in vectors]


# ============================================================
# Chapter 1 — tensors, contraction, reshape, permute
# ============================================================
def test_ch1_state_dimension():
    """An N-site state vector has dimension d**N."""
    d = 2
    for N in [1, 2, 3, 10]:
        assert d ** N == 2 ** N


def test_ch1_ncon_matmul():
    """ncon contracting one shared index reproduces matrix multiplication."""
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    C = ncon([A, B], ((-1, 1), (1, -2)))
    assert np.array_equal(C, A @ B)


def test_ch1_ncon_triangle():
    """Triangle contraction T_{ikn} = sum_{jqm} A_{ijm} B_{jkq} C_{mqn}."""
    A = rng.random((2, 2, 2))
    B = rng.random((2, 2, 2))
    C = rng.random((2, 2, 2))
    T = ncon([A, B, C], ((-1, 1, 3), (1, -2, 2), (3, 2, -3)))
    # brute-force reference
    ref = np.zeros((2, 2, 2))
    for i in range(2):
        for k in range(2):
            for n in range(2):
                for j in range(2):
                    for q in range(2):
                        for m in range(2):
                            ref[i, k, n] += A[i, j, m] * B[j, k, q] * C[m, q, n]
    assert T.shape == (2, 2, 2)
    assert np.allclose(T, ref)


def test_ch1_reshape_roundtrip():
    """Reshape combines/splits indices without changing data (row-major)."""
    A = np.array([[1, 2], [3, 4]])
    V = A.reshape(4)
    assert np.array_equal(V, [1, 2, 3, 4])          # row-major flatten
    assert np.array_equal(V.reshape(2, 2), A)
    # 2x2x2x2 -> 4x4 merges (0,1) and (2,3)
    T = rng.random((2, 2, 2, 2))
    M = T.reshape(4, 4)
    assert M.shape == (4, 4)
    assert np.array_equal(M.reshape(2, 2, 2, 2), T)


def test_ch1_permute():
    """np.transpose reorders indices; matches .T for a matrix."""
    A = np.array([[1, 3], [2, 4]])
    assert np.array_equal(np.transpose(A, (1, 0)), A.T)
    X = rng.random((2, 3, 4))
    assert np.transpose(X, (1, 0, 2)).shape == (3, 2, 4)


# ============================================================
# Chapter 2 — eigendecomposition, SVD, truncation
# ============================================================
def test_ch2_dagger():
    """Hermitian conjugate = conjugate transpose; A + A^dag is Hermitian."""
    M = rng.random((3, 3)) + 1j * rng.random((3, 3))
    A = M + M.conj().T
    assert np.allclose(A, A.conj().T)


def test_ch2_eigh_hermitian():
    """eigh: A = U Lambda U^dag, real eigenvalues, U unitary."""
    M = rng.random((3, 3)) + 1j * rng.random((3, 3))
    A = M + M.conj().T
    evals, U = np.linalg.eigh(A)
    assert np.isrealobj(evals)
    assert np.allclose(U @ np.diag(evals) @ U.conj().T, A)
    assert np.allclose(U.conj().T @ U, np.eye(3))
    assert np.allclose(U @ U.conj().T, np.eye(3))


def test_ch2_svd_tall_isometry():
    """For a tall 3x2 matrix: A=U S Vh; U^dag U = I but U U^dag != I."""
    A = np.array([[1., 6.], [6., 2.], [5., 4.]])
    U, S, Vh = np.linalg.svd(A, full_matrices=False)
    assert U.shape == (3, 2) and Vh.shape == (2, 2)
    assert np.all(S >= 0)
    assert np.allclose(U @ np.diag(S) @ Vh, A)
    assert np.allclose(U.conj().T @ U, np.eye(2))          # isometry
    assert not np.allclose(U @ U.conj().T, np.eye(3))      # but NOT unitary


def test_ch2_svd_norm_identity():
    """sum of squared singular values = squared Frobenius norm."""
    A = rng.random((5, 7))
    S = np.linalg.svd(A, compute_uv=False)
    assert np.isclose(np.sum(S ** 2), np.linalg.norm(A) ** 2)


def test_ch2_truncation_error_equals_reconstruction_error():
    """The truncation error equals ||A - A_trun||^2 for every maxdim."""
    A = rng.random((100, 100))
    A = A / np.linalg.norm(A)
    for maxdim in range(20, 100, 10):
        U, S, Vh, terr = SVD_truncate(A, maxdim=maxdim)
        A_trun = U @ np.diag(S) @ Vh
        assert np.isclose(np.linalg.norm(A - A_trun) ** 2, terr)


def test_ch2_truncate_maxdim_shapes():
    """Truncation keeps exactly `maxdim` states."""
    A = rng.random((50, 40))
    U, S, Vh, terr = SVD_truncate(A, maxdim=10)
    assert U.shape == (50, 10) and S.shape == (10,) and Vh.shape == (10, 40)
    assert terr >= 0


# ============================================================
# Chapter 3 — tensor -> MPS
# ============================================================
def test_ch3_leg_order_shapes():
    """Every MPS tensor is (left, physical, right); dummy bonds are 1 at the ends."""
    T = rng.random((2, 2, 2, 2))
    mps, Ds, terr = tensor_to_MPS(T)
    assert mps[0].shape[0] == 1 and mps[-1].shape[-1] == 1
    for A in mps:
        assert A.ndim == 3 and A.shape[1] == 2


def test_ch3_exact_reconstruction():
    """Without truncation, contracting the MPS returns the original tensor."""
    T = rng.random((2, 2, 2, 2, 2))
    mps, Ds, terr = tensor_to_MPS(T)
    T_re = MPS_to_tensor(mps).reshape(T.shape)
    assert np.allclose(T, T_re)


def test_ch3_bond_dimensions_exponential():
    """Untruncated bond dimensions double from each edge toward the center."""
    T = rng.random((2,) * 8)
    mps, Ds, terr = tensor_to_MPS(T)
    assert list(Ds) == [1, 2, 4, 8, 16, 8, 4, 2, 1]


def test_ch3_truncation_error_tracks_reconstruction():
    """Total truncation error ~ squared reconstruction error (within a small factor)."""
    T = rng.random((2,) * 10)
    T = T / np.linalg.norm(T)
    mps, Ds, terr = tensor_to_MPS(T, maxdim=16)
    T_re = MPS_to_tensor(mps).reshape(T.shape)
    sq_err = np.linalg.norm(T - T_re) ** 2
    # they accumulate over bonds, so allow a modest relative tolerance
    assert abs(sq_err - terr) < 0.2 * max(sq_err, terr)


# ============================================================
# Chapter 4 — canonical form (self-contained, list-of-tensors MPS)
# ============================================================
def test_ch4_gauge_freedom():
    """Inserting G G^{-1} on a bond leaves the overall tensor unchanged."""
    d, D = 2, 3
    A = rng.standard_normal((2, d, D))
    Ap = rng.standard_normal((D, d, 2))
    G = rng.standard_normal((D, D))
    Ginv = np.linalg.inv(G)
    At = ncon([A, G], ((-1, -2, 1), (1, -3)))
    Apt = ncon([Ginv, Ap], ((-1, 1), (1, -2, -3)))
    before = ncon([A, Ap], ((-1, -2, 1), (1, -3, -4)))
    after = ncon([At, Apt], ((-1, -2, 1), (1, -3, -4)))
    assert np.allclose(before, after)


def test_ch4_left_orthogonal_from_qr():
    """A left-orthogonal tensor (from QR) satisfies U^dag U = I."""
    l, i, r = 2, 2, 3
    Q, _ = np.linalg.qr(rng.standard_normal((l * i, r)))
    A = Q.reshape(l, i, Q.shape[1])
    LtL = ncon([A.conj(), A], ((1, 2, -1), (1, 2, -2)))
    assert np.allclose(LtL, np.eye(LtL.shape[0]))


def test_ch4_orthogonalize_and_move_center():
    """orthogonalize -> canonical (center at site 0); move_center keeps it canonical
    and preserves the norm (no truncation)."""
    psi = random_mps(8, 2, 4)
    oc = orthogonalize_MPS(psi)
    assert oc == 0
    assert check_canonical(psi, oc)            # asserts on failure
    n1 = mps_norm(psi)
    oc = move_center(psi, oc, 4)
    assert oc == 4
    assert check_canonical(psi, oc)
    assert np.isclose(mps_norm(psi), n1)       # center move preserves the norm


def test_ch4_norm_is_center_tensor_norm():
    """In canonical form, <psi|psi> equals the squared norm of the center tensor."""
    psi = random_mps(6, 2, 4)
    oc = orthogonalize_MPS(psi)
    assert np.isclose(np.real(inner(psi, psi)), np.sum(np.abs(psi[oc]) ** 2))
    normalize_center(psi, oc)
    assert np.isclose(mps_norm(psi), 1.0)


def test_ch4_center_move_is_gauge_change():
    """Moving the center is a gauge change: the state (hence <psi|psi2>) is unchanged."""
    psi = random_mps(10, 2, 2)
    oc = orthogonalize_MPS(psi)
    normalize_center(psi, oc)
    psi2 = copy.deepcopy(psi)
    oc2 = move_center(psi2, oc, 4)
    assert np.isclose(mps_norm(psi2), 1.0)
    assert np.isclose(inner(psi, psi2), 1.0)


def test_ch4_single_site_expectation():
    """With the center on site j, contracting only the center tensor through O gives the
    same value as contracting the whole ladder."""
    psi = random_mps(8, 2, 4)
    oc = orthogonalize_MPS(psi)
    normalize_center(psi, oc)
    oc = move_center(psi, oc, 4)
    O = np.array([[0.5, 0.0], [0.0, -0.5]])

    A = psi[4]
    center_val = ncon([A.conj(), O, A], ((1, 2, 3), (2, 4), (1, 4, 3))).item()

    env = np.ones((1, 1))
    for k, Ak in enumerate(psi):
        if k == 4:
            env = ncon([env, Ak, O, Ak.conj()],
                       ((1, 2), (1, 3, -1), (4, 3), (2, 4, -2)))
        else:
            env = ncon([env, Ak, Ak.conj()], ((1, 2), (1, 3, -1), (2, 3, -2)))
    assert np.isclose(center_val, env.item())


# ============================================================
# Chapter 5 — entanglement & bond dimension
# ============================================================
def test_ch5_two_spin_states():
    """A product state is separable (rank 1, rho_A pure, S_A=0); the singlet is maximally
    entangled (rank 2, rho_A = I/2, S_A=log2); a doubly-superposed product is still
    separable (rank 1, S_A=0) despite superposing all four basis states."""
    up = np.array([1.0, 0.0])
    down = np.array([0.0, 1.0])
    product = np.kron(up, up)
    singlet = (np.kron(up, down) - np.kron(down, up)) / np.sqrt(2)
    super_ = np.kron(up + down, up + down) / 2
    rp = reduced_density_matrix(product, 2, 2)
    rs = reduced_density_matrix(singlet, 2, 2)
    ru = reduced_density_matrix(super_, 2, 2)
    assert np.allclose(np.sort(np.real(np.linalg.eigvalsh(rp)))[::-1], [1.0, 0.0])
    assert np.allclose(np.sort(np.real(np.linalg.eigvalsh(rs)))[::-1], [0.5, 0.5])
    assert np.allclose(np.sort(np.real(np.linalg.eigvalsh(ru)))[::-1], [1.0, 0.0])
    assert np.isclose(entropy(np.linalg.eigvalsh(rp)), 0.0, atol=1e-12)
    assert np.isclose(entropy(np.linalg.eigvalsh(rs)), np.log(2))
    assert np.isclose(entropy(np.linalg.eigvalsh(ru)), 0.0, atol=1e-12)


def test_ch5_schmidt_values_normalized():
    """Schmidt values are the singular values of the (A|B)-reshaped state; sum of
    squares = 1 for a normalized state."""
    N, d, ell = 6, 2, 3
    psi = rng.standard_normal(d ** N)
    psi = psi / np.linalg.norm(psi)
    xi = np.linalg.svd(psi.reshape(d ** ell, d ** (N - ell)), compute_uv=False)
    assert np.isclose(np.sum(np.abs(xi) ** 2), 1.0)
    assert np.count_nonzero(xi > 1e-12) <= min(d ** ell, d ** (N - ell))


def test_ch5_rho_eigenvalues_are_squared_schmidt():
    """Eigenvalues of rho_A equal the squared Schmidt values:  lambda_i = xi_i^2."""
    N, d, ell = 6, 2, 3
    psi = rng.standard_normal(d ** N)
    psi = psi / np.linalg.norm(psi)
    dA, dB = d ** ell, d ** (N - ell)
    xi = np.linalg.svd(psi.reshape(dA, dB), compute_uv=False)
    lamA = np.sort(np.real(np.linalg.eigvalsh(reduced_density_matrix(psi, dA, dB))))[::-1]
    assert np.allclose(lamA, np.sort(np.abs(xi) ** 2)[::-1])


def test_ch5_rhoA_rhoB_same_spectrum():
    """rho_A and rho_B share the same nonzero spectrum."""
    N, d, ell = 6, 2, 2
    psi = rng.standard_normal(d ** N)
    psi = psi / np.linalg.norm(psi)
    dA, dB = d ** ell, d ** (N - ell)
    M = psi.reshape(dA, dB)
    lamA = np.sort(np.real(np.linalg.eigvalsh(M @ M.conj().T)))[::-1]
    lamB = np.sort(np.real(np.linalg.eigvalsh(M.conj().T @ M)))[::-1]

    def nz(x):
        return x[x > 1e-12]

    assert np.allclose(nz(lamA), nz(lamB))


def test_ch5_product_state_has_no_entanglement():
    """A product state has bond dimension 1 and zero entanglement at every cut."""
    ps = product_mps([rng.standard_normal(2) for _ in range(6)])
    assert bond_dims(ps) == [1] * 7
    for ell in range(5):
        assert np.isclose(entanglement_entropy(ps, ell), 0.0, atol=1e-10)


def test_ch5_mps_entropy_matches_state_vector():
    """MPS canonical-form entropy matches the state-vector Schmidt entropy."""
    N, d, ell = 6, 2, 3
    psi = random_mps(N, d, 4)
    oc = orthogonalize_MPS(psi)
    normalize_center(psi, oc)
    S_mps = entanglement_entropy(psi, ell)
    vec = MPS_to_tensor(psi).reshape(d ** N)
    xi = np.linalg.svd(vec.reshape(d ** (ell + 1), d ** (N - ell - 1)), compute_uv=False)
    assert np.isclose(S_mps, entropy(np.abs(xi) ** 2))


def test_ch5_entropy_bounded_by_log_bond_dimension():
    """The entanglement entropy is bounded by log of the cut's Schmidt rank (<= log D)."""
    N, d = 8, 2
    psi = random_mps(N, d, 4)
    oc = orthogonalize_MPS(psi)
    normalize_center(psi, oc)
    for ell in range(N - 1):
        D_bond = bond_dims(psi)[ell + 1]
        assert entanglement_entropy(psi, ell) <= np.log(D_bond) + 1e-10


# ============================================================
# runner
# ============================================================
def run():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = 0
    failed = []
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}  -- {e}")
            failed.append(t.__name__)
        except Exception as e:
            print(f"  ERROR {t.__name__}  -- {type(e).__name__}: {e}")
            failed.append(t.__name__)
    print(f"\n  {passed}/{len(tests)} passed")
    return len(failed) == 0


if __name__ == "__main__":
    import sys
    sys.exit(0 if run() else 1)
