"""
Gram-Schmidt orthogonalization (modified variant) with support for
extending an existing orthogonal basis.

Only dependency: numpy.
"""

import warnings

import numpy as np


def project(a, v):
    """Projection of a onto v: (a.v / v.v) * v. v must be non-zero."""
    return (a @ v) / (v @ v) * v


def _to_float_vectors(vectors, name):
    """Convert an iterable of array-likes into a list of 1-D float arrays."""
    out = [np.asarray(v, dtype=float) for v in vectors]
    for i, v in enumerate(out):
        if v.ndim != 1:
            raise ValueError(f"{name}[{i}] must be 1-D, got shape {v.shape}")
    return out


def _check_basis(basis, tol):
    """Verify basis vectors are non-zero and mutually orthogonal."""
    for i, v in enumerate(basis):
        if np.linalg.norm(v) <= tol:
            raise ValueError(f"basis[{i}] is a zero vector")
    if len(basis) > 1:
        B = np.array(basis)
        norms = np.linalg.norm(B, axis=1)
        cos = (B @ B.T) / np.outer(norms, norms)
        off_diag = cos - np.diag(np.diag(cos))
        if not np.allclose(off_diag, 0, atol=1e-8):
            raise ValueError("supplied basis is not mutually orthogonal")


def gram_schmidt(new_vectors, basis=None, normalize=False, tol=1e-10,
                 return_full=False, verbose=False):
    """
    Orthogonalize `new_vectors` against each other and any existing `basis`.

    Parameters
    ----------
    new_vectors : list/array of 1-D arrays
        The vectors to process (e.g. x3, x4).
    basis : list/array of 1-D arrays, optional
        Already-orthogonal vectors (e.g. v1, v2). Never modified.
    normalize : bool
        If True, normalize the NEW vectors only (existing basis untouched).
    tol : float
        A residual with norm <= tol * (original norm) is treated as linearly
        dependent and skipped with a warning.
    return_full : bool
        If True, return basis + new vectors; otherwise only the new ones.
    verbose : bool
        Print each step.

    Returns
    -------
    list of np.ndarray
    """
    new_vectors = _to_float_vectors(new_vectors, "new_vectors")
    basis = _to_float_vectors(basis, "basis") if basis is not None else []

    if not new_vectors:
        raise ValueError("new_vectors must be non-empty")

    dim = new_vectors[0].shape[0]
    for i, v in enumerate(new_vectors):
        if v.shape[0] != dim:
            raise ValueError(f"new_vectors[{i}] has length {v.shape[0]}, expected {dim}")
    for i, v in enumerate(basis):
        if v.shape[0] != dim:
            raise ValueError(f"basis[{i}] has length {v.shape[0]}, expected {dim}")

    _check_basis(basis, tol)

    ortho = list(basis)          # copy; grows as new vectors are added
    n_old = len(ortho)
    added = []

    for k, a in enumerate(new_vectors):
        a_norm = np.linalg.norm(a)
        v = a.copy()

        # Modified GS: subtract each projection from the running residual
        for j, u in enumerate(ortho):
            p = project(v, u)
            v = v - p
            if verbose:
                print(f"  x{k + 1}: subtract projection onto "
                      f"{'basis' if j < n_old else 'new'}[{j if j < n_old else j - n_old}] "
                      f"-> {v}")

        if a_norm <= tol or np.linalg.norm(v) <= tol * a_norm:
            warnings.warn(
                f"new_vectors[{k}] is linearly dependent on earlier vectors "
                f"(or zero); skipping.", stacklevel=2)
            continue

        ortho.append(v)          # raw orthogonal vector stays in the working set
        added.append(v)
        if verbose:
            print(f"Step {k + 1}: v = {v}")

    result = [v / np.linalg.norm(v) for v in added] if normalize else added
    if return_full:
        result = list(basis) + result
    return result


def is_orthogonal(vectors, atol=1e-8):
    """Check that the Gram matrix of `vectors` is diagonal."""
    V = np.array(vectors)
    G = V @ V.T
    return np.allclose(G, np.diag(np.diag(G)), atol=atol)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    x = [np.array([1, 1, 0]), np.array([1, 0, 1]), np.array([0, 1, 1])]

    # 1) All at once
    full = gram_schmidt(x, verbose=True)
    print("\nAll at once:")
    for v in full:
        print(" ", v)
    print("Orthogonal:", is_orthogonal(full))

    # 2) In two stages: v1, v2 first, then extend with x3
    first = gram_schmidt(x[:2])
    extended = gram_schmidt(x[2:], basis=first, return_full=True)
    print("\nTwo stages matches one shot:",
          all(np.allclose(a, b) for a, b in zip(full, extended)))

    # 3) Normalized new vectors, compared against QR (equal up to sign)
    ortho_n = gram_schmidt(x, normalize=True)
    Q, _ = np.linalg.qr(np.array(x, dtype=float).T)
    print("Matches QR up to sign:",
          all(np.allclose(q, v) or np.allclose(q, -v)
              for q, v in zip(Q.T, ortho_n)))

    # 4) Dependent vector gets skipped with a warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = gram_schmidt([[1, 0, 0], [2, 0, 0], [0, 1, 0]])
    print(f"\nDependent case: kept {len(res)} of 3, warnings: {len(w)}")

    # 5) Non-orthogonal basis raises an error
    try:
        gram_schmidt([[0, 0, 1]], basis=[[1, 0, 0], [1, 1, 0]])
    except ValueError as e:
        print("Bad basis caught:", e)
