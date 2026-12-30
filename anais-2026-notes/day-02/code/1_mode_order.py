"""Same numbers, different order (idea: Prof. Yipeng Liu, slide 'Mode order can change a TT rank from 1 to 64').

X[i,j,k,l] = 1 if i == j and k == l, else 0. Every order of the four modes holds the same 4,096 numbers.
A tensor train is fitted exactly for each order, then the numbers it has to store are counted.
"""
import itertools, json, pathlib
import numpy as np


def tensor_train(x, tol=1e-10):
    """Sequential SVD. Returns the cores of an exact tensor train."""
    cores, r, rest = [], 1, x
    for n in x.shape[:-1]:
        u, s, vt = np.linalg.svd(rest.reshape(r * n, -1), full_matrices=False)
        keep = int((s > tol * s[0]).sum())
        cores.append(u[:, :keep].reshape(r, n, keep))
        rest, r = s[:keep, None] * vt[:keep], keep
    return cores + [rest.reshape(r, x.shape[-1], 1)]


def rebuild(cores):
    out = cores[0]
    for c in cores[1:]:
        out = np.tensordot(out, c, 1)
    return out[0, ..., 0]


m, eye = 8, np.eye(8)
X = np.einsum("ij,kl->ijkl", eye, eye)
rows = {}
for perm in itertools.permutations(range(4)):
    x = X.transpose(perm)
    cores = tensor_train(x)
    assert np.allclose(rebuild(cores), x)
    name = "".join("ijkl"[p] for p in perm)
    rows[name] = dict(ranks=[c.shape[2] for c in cores[:-1]], stored=int(sum(c.size for c in cores)))
for name in ("ijkl", "ikjl", "iklj"):
    print(name, rows[name], f"full tensor: {X.size}")
good = sum(r["ranks"][1] == 1 for r in rows.values())
print(f"{good} of {len(rows)} orders give the small version")
out = pathlib.Path(__file__).parent.parent / "results" / "1_mode_order.json"
out.write_text(json.dumps(dict(full=X.size, small_orders=good, orders=rows), indent=2))
