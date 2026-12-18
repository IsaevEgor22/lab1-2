import os
import time
import numpy as np
from scipy import sparse


def main():
    rng = np.random.default_rng(42)

    print("Задача 6")
    arr = np.arange(20)
    print(arr[1::3])
    print(arr[5:15][::-1])
    print(arr[-5:][::-1])

    M = rng.integers(0, 10, size=(6, 6))
    print(M[2:5, 1:4])
    print(np.diagonal(M))
    idx6 = np.arange(6)
    print(M[(idx6[:, None] + idx6[None, :]) % 2 == 0])

    a = np.array([10, 20, 30, 40, 50, 60])
    m = np.arange(12).reshape(3, 4)
    print(a[[0, 2, 4]])
    print(m[[0, 1, 2], [1, 3, 0]])
    print(m[np.ix_([0, 2], [1, 3])])

    x = rng.standard_normal(1000)
    print(int((x > 1).sum()))
    x_nonneg = x.copy()
    x_nonneg[x_nonneg < 0] = 0.0
    x_sign = x.copy()
    sign_mask = (np.sign(x[:-2]) * np.sign(x[2:])) < 0
    x_sign[1:-1][sign_mask] = 0.0
    print(int((x_sign == 0).sum()))

    print("Задача 7")
    big_path = "big.dat"
    big_shape = (50000, 200)
    expected_bytes = big_shape[0] * big_shape[1] * 4
    mm_w = np.memmap(big_path, dtype=np.float32, mode="w+", shape=big_shape)
    batch_size = 5000
    for start in range(0, big_shape[0], batch_size):
        end = min(start + batch_size, big_shape[0])
        mm_w[start:end] = rng.standard_normal((end - start, big_shape[1])).astype(np.float32)
    mm_w.flush()
    del mm_w
    actual_bytes = os.path.getsize(big_path)
    print(actual_bytes, expected_bytes, actual_bytes == expected_bytes)

    mm_r = np.memmap(big_path, dtype=np.float32, mode="r", shape=big_shape)
    g_min = np.inf
    g_max = -np.inf
    g_sum = 0.0
    g_count = 0
    for start in range(0, big_shape[0], batch_size):
        end = min(start + batch_size, big_shape[0])
        chunk = mm_r[start:end]
        c_min = float(chunk.min())
        c_max = float(chunk.max())
        if c_min < g_min:
            g_min = c_min
        if c_max > g_max:
            g_max = c_max
        g_sum += float(chunk.sum(dtype=np.float64))
        g_count += chunk.size
    print(g_min, g_max, g_sum / g_count)
    del mm_r

    n_cache = 3000
    c_arr = rng.standard_normal((n_cache, n_cache))
    f_arr = np.asfortranarray(c_arr)

    def sum_rows_loop(mat):
        total = 0.0
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                total += mat[i, j]
        return total

    def sum_cols_loop(mat):
        total = 0.0
        for j in range(mat.shape[1]):
            for i in range(mat.shape[0]):
                total += mat[i, j]
        return total

    t0 = time.perf_counter()
    c_rows_sum = sum_rows_loop(c_arr)
    t_c_rows = time.perf_counter() - t0
    t0 = time.perf_counter()
    c_cols_sum = sum_cols_loop(c_arr)
    t_c_cols = time.perf_counter() - t0
    t0 = time.perf_counter()
    f_rows_sum = sum_rows_loop(f_arr)
    t_f_rows = time.perf_counter() - t0
    t0 = time.perf_counter()
    f_cols_sum = sum_cols_loop(f_arr)
    t_f_cols = time.perf_counter() - t0
    print(t_c_rows, t_c_cols, c_rows_sum, c_cols_sum)
    print(t_f_rows, t_f_cols, f_rows_sum, f_cols_sum)

    n_vec = 10_000_000
    a_np = rng.random(n_vec, dtype=np.float64) + 2.0
    b_np = rng.random(n_vec, dtype=np.float64)
    a_list = a_np.tolist()
    b_list = b_np.tolist()

    t0 = time.perf_counter()
    res_list = [(x + y) / (x - y + 1.0) for x, y in zip(a_list, b_list)]
    t_list = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_expr = (a_np + b_np) / (a_np - b_np + 1.0)
    t_expr = time.perf_counter() - t0

    num = np.empty_like(a_np)
    den = np.empty_like(a_np)
    t0 = time.perf_counter()
    np.add(a_np, b_np, out=num)
    np.subtract(a_np, b_np, out=den)
    den += 1.0
    np.divide(num, den, out=num)
    t_out = time.perf_counter() - t0
    print(t_list, t_expr, t_out, res_list[0], res_expr[0], num[0])

    print("Задача 8")
    row = rng.integers(0, 5000, size=10000)
    col = rng.integers(0, 5000, size=10000)
    data = rng.random(10000)
    coo = sparse.coo_matrix((data, (row, col)), shape=(5000, 5000))
    coo.sum_duplicates()
    csr = coo.tocsr()
    unique_pairs = len(set(zip(row.tolist(), col.tolist())))
    print(coo.nnz, csr.nnz, unique_pairs)

    sp_4k = sparse.random(4000, 4000, density=0.005, format="csr", random_state=rng, dtype=np.float64)
    dn_4k = sp_4k.toarray()
    vec_4k = rng.random(4000, dtype=np.float64)
    mem_csr = sp_4k.data.nbytes + sp_4k.indices.nbytes + sp_4k.indptr.nbytes
    mem_dense = dn_4k.nbytes

    t0 = time.perf_counter()
    out_sp = sp_4k @ vec_4k
    t_sp_4k = time.perf_counter() - t0
    t0 = time.perf_counter()
    out_dn = dn_4k @ vec_4k
    t_dn_4k = time.perf_counter() - t0
    print(mem_csr, mem_dense, t_sp_4k, t_dn_4k, float(np.max(np.abs(out_sp - out_dn))))

    densities = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
    n_bench = 2000
    x_bench = rng.random(n_bench, dtype=np.float64)
    crossover = None
    print("density | sparse_s | dense_s | sparse_faster")
    for d in densities:
        s_mat = sparse.random(n_bench, n_bench, density=d, format="csr", random_state=rng, dtype=np.float64)
        d_mat = s_mat.toarray()
        _ = s_mat @ x_bench
        _ = d_mat @ x_bench

        repeats = 5
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = s_mat @ x_bench
        t_s = (time.perf_counter() - t0) / repeats

        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = d_mat @ x_bench
        t_d = (time.perf_counter() - t0) / repeats

        faster = t_s < t_d
        if crossover is None and not faster:
            crossover = d
        print(f"{d:7.3f} | {t_s:8.6f} | {t_d:7.6f} | {faster}")
    print("crossover_density:", crossover)


if __name__ == "__main__":
    main()