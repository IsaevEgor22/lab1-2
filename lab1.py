import subprocess
import sys
import time
import numpy as np
from scipy import sparse


def sum_of_squares_py(data):
    total = 0.0
    for x in data:
        total += x * x
    return total


def main():
    print("Задача 1")
    arr_f32 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    sum_f32 = np.sum(arr_f32)
    exact = 0.6
    print(arr_f32, sum_f32, abs(float(sum_f32) - exact))
    print(np.finfo(np.float32).eps, np.finfo(np.float64).eps)
    a = np.float32(1.0 + 1e-6)
    b = np.float32(1.0)
    a64 = np.float64(1.0 + 1e-6)
    b64 = np.float64(1.0)
    print(a - b, a64 - b64)

    print("Задача 2")
    rng = np.random.default_rng(42)
    A = rng.integers(-10, 10, size=(4, 5))
    row_2 = A[1, :]
    col_3 = A[:, 3]
    sub_A = A[1:4, 2:5]
    fancy_A = A[np.ix_([0, 2, 3], [1, 4])]
    A_nonneg = A.copy()
    A_nonneg[A_nonneg < 0] = 0
    B = np.array([[10], [20], [30], [40]])
    C = np.array([[1, 2, 3, 4, 5]])
    res_bc = B + C
    print(row_2)
    print(col_3)
    print(sub_A)
    print(fancy_A)
    print(A_nonneg)
    print(res_bc)

    print("Задача 3")
    filename = "mmap_data.dat"
    shape = (1000, 1000)
    mm_write = np.memmap(filename, dtype=np.float64, mode="w+", shape=shape)
    mm_write[:] = rng.random(shape)
    mm_write.flush()
    del mm_write
    mm_read = np.memmap(filename, dtype=np.float64, mode="r", shape=shape)
    print(mm_read[5, :][:5], mm_read[:, 10][:5])

    def sum_by_rows(arr):
        total = 0.0
        for i in range(arr.shape[0]):
            total += arr[i, :].sum()
        return total

    def sum_by_cols(arr):
        total = 0.0
        for j in range(arr.shape[1]):
            total += arr[:, j].sum()
        return total

    t0 = time.perf_counter()
    sum_by_rows(mm_read)
    t_rows = time.perf_counter() - t0
    t0 = time.perf_counter()
    sum_by_cols(mm_read)
    t_cols = time.perf_counter() - t0
    print(t_rows, t_cols)

    print("Задача 4")
    A_csr = sparse.random(5, 5, density=0.2, format="csr", random_state=rng)
    A_coo = A_csr.tocoo()
    A_csc = A_csr.tocsc()
    vec = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    print(A_csr @ vec, type(A_coo).__name__, type(A_csc).__name__)
    N_sp = 1000
    S1 = sparse.random(N_sp, N_sp, density=0.01, format="csr", random_state=rng)
    S2 = sparse.random(N_sp, N_sp, density=0.01, format="csr", random_state=rng)
    D1 = S1.toarray()
    D2 = S2.toarray()
    t0 = time.perf_counter()
    _ = S1 @ S2
    t_sparse = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = D1 @ D2
    t_dense = time.perf_counter() - t0
    print(t_sparse, t_dense)

    print("Задача 5")
    with open("sum_sq_cy.pyx", "w", encoding="utf-8") as f:
        f.write(
            "def sum_of_squares_cy(list data):\n"
            "    cdef double total = 0.0\n"
            "    cdef double x\n"
            "    cdef Py_ssize_t i, n = len(data)\n"
            "    for i in range(n):\n"
            "        x = data[i]\n"
            "        total += x * x\n"
            "    return total\n"
        )
    with open("setup.py", "w", encoding="utf-8") as f:
        f.write(
            "from setuptools import setup\n"
            "from Cython.Build import cythonize\n"
            "setup(ext_modules=cythonize('sum_sq_cy.pyx', language_level='3'))\n"
        )
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        check=True,
    )
    from sum_sq_cy import sum_of_squares_cy

    N_cy = 10_000_000
    data = list(range(N_cy))
    t0 = time.perf_counter()
    res_py = sum_of_squares_py(data)
    t_py = time.perf_counter() - t0
    t0 = time.perf_counter()
    res_cy = sum_of_squares_cy(data)
    t_cy = time.perf_counter() - t0
    print(t_py, res_py, t_cy, res_cy)


if __name__ == "__main__":
    main()