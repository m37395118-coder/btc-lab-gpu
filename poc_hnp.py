# -*- coding: utf-8 -*-
"""poc_hnp.py — ECDSA 有偏 nonce 的 Hidden Number Problem 格攻击 PoC

场景：某钱包签名时用弱 RNG 生成 nonce k，k 的高 (256-b) 位恒为 0（k < 2^b）。
同一私钥 d 的 m 个签名 (r,s,z) 满足：k_i ≡ B_i + A_i*d (mod N)，
其中 A_i = r_i * s_i^-1，B_i = z_i * s_i^-1，且 0 <= k_i < 2^b。
Boneh-Venkatesan 格：向量 (t_1..t_m, d, 1) 左乘基矩阵得到短向量
(k_1, ..., k_m, K*d/N, K)，LLL 可将其找出 → d。
经验法则：m * (256 - b) > 256（加余量），即每个签名泄漏 (256-b) 位。

自检：
  1) bias=64  (k < 2^192), m=8  → 必须恢复
  2) bias=128 (k < 2^128), m=4  → 必须恢复
  3) bias=8   (k < 2^248), m=8  → 阴性对照，不得恢复
直接运行: python poc_hnp.py
"""
import secrets

import mpmath

from btc_key import N, G, scalar_mult

mpmath.mp.dps = 400

mpf = mpmath.mpf


def sign_with_nonce(d: int, z: int, k: int):
    """真实 ECDSA（secp256k1），指定 nonce。"""
    r = scalar_mult(k)[0] % N
    s = pow(k, -1, N) * (z + r * d) % N
    return r, s


# ------------------------------------------------------------------ LLL
def _lll(B, delta=mpf("0.99")):
    """浮点 LLL（mpmath）。规模缩减用增量 mu 更新，仅交换时全量重算 GS。"""
    n, dim = len(B), len(B[0])
    B = [[mpf(x) for x in row] for row in B]

    def dot(u, v):
        return mpmath.fsum(u[i] * v[i] for i in range(dim))

    def gram_schmidt():
        Bs = [[mpf(0)] * dim for _ in range(n)]
        mu = [[mpf(0)] * n for _ in range(n)]
        nb = [mpf(0)] * n
        for i in range(n):
            Bs[i] = B[i][:]
            for j in range(i):
                mu[i][j] = dot(B[i], Bs[j]) / nb[j]
                for c in range(dim):
                    Bs[i][c] -= mu[i][j] * Bs[j][c]
            nb[i] = dot(Bs[i], Bs[i])
        return Bs, mu, nb

    Bs, mu, nb = gram_schmidt()
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):  # 规模缩减 + 增量 mu 维护
            q = mpmath.nint(mu[k][j])
            if q:
                for c in range(dim):
                    B[k][c] -= q * B[j][c]
                for jj in range(j):
                    mu[k][jj] -= q * mu[j][jj]
                mu[k][j] -= q
        if nb[k] >= (delta - mu[k][k - 1] ** 2) * nb[k - 1]:
            k += 1
        else:  # Lovász 条件不满足，交换并重算 GS
            B[k], B[k - 1] = B[k - 1], B[k]
            Bs, mu, nb = gram_schmidt()
            k = max(k - 1, 1)
    return B


# ------------------------------------------------------------------ HNP 恢复
def recover_privkey(sigs, bound_bits: int, pub):
    """sigs: [(r, s, z), ...]；bound_bits: nonce 上界 log2；pub: d*G。返回 d 或 None。"""
    m = len(sigs)
    K = mpf(2) ** bound_bits
    A = [pow(s, -1, N) * r % N for (r, s, z) in sigs]
    Bv = [pow(s, -1, N) * z % N for (r, s, z) in sigs]

    M = []
    for i in range(m):
        row = [mpf(0)] * (m + 2)
        row[i] = mpf(N)
        M.append(row)
    M.append([mpf(a) for a in A] + [K / N, mpf(0)])
    M.append([mpf(b) for b in Bv] + [mpf(0), K])

    for v in _lll(M):
        if abs(v[-1]) != K:  # 目标向量末位必为 ±K
            continue
        sign = 1 if v[-1] > 0 else -1
        d_cand = int(mpmath.nint(sign * v[-2] * N / K)) % N
        # 密码学硬校验：d*G == pub 且所有 nonce 确实 < 2^bound
        if scalar_mult(d_cand) != pub:
            continue
        if all((Bv[i] + A[i] * d_cand) % N < (1 << bound_bits) for i in range(m)):
            return d_cand
    return None


# ------------------------------------------------------------------ 自检
def make_case(d: int, bias: int, m: int):
    sigs = []
    for _ in range(m):
        k = secrets.randbelow(1 << (256 - bias)) or 1  # k < 2^(256-bias)：高 bias 位为 0
        z = secrets.randbelow(N)
        r, s = sign_with_nonce(d, z, k)
        sigs.append((r, s, z))
    return sigs


def run_case(name: str, bias: int, m: int, expect_success: bool) -> bool:
    d = secrets.randbelow(N - 1) + 1
    pub = scalar_mult(d)
    sigs = make_case(d, bias, m)
    rec = recover_privkey(sigs, 256 - bias, pub)
    ok = (rec == d) if expect_success else (rec is None)
    print(f"  [{'OK' if ok else 'FAIL'}] {name}: bias={bias}bit m={m} "
          f"-> {'recovered' if rec == d else 'not recovered'} (期望{'成功' if expect_success else '失败'})")
    return ok


def main():
    print("[selftest] HNP 格攻击 PoC（Boneh-Venkatesan 格 + mpmath LLL）")
    results = [
        run_case("case1", bias=64, m=8, expect_success=True),
        run_case("case2", bias=128, m=4, expect_success=True),
        run_case("case3", bias=8, m=8, expect_success=False),
    ]
    print(f"[{'OK' if all(results) else 'FAIL'}] selftest {sum(results)}/{len(results)} 通过")


if __name__ == "__main__":
    main()
