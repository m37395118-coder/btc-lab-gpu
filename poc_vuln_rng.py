M32 = 0xFFFFFFFF


class MicroPythonFallbackRNG:
    def __init__(self, uid32: int, systick_val: int, rtc_tr: int, rtc_ssr: int):
        # if (!seeded) { pad = *(uint32_t *)MP_HAL_UNIQUE_ID_ADDRESS ^ SysTick->VAL;
        #                n = RTC->TR; d = RTC->SSR; }
        self.pad = (uid32 ^ systick_val) & M32
        self.n = rtc_tr & M32
        self.d = rtc_ssr & M32
        self.dat = 0

    def rng_get(self) -> int:
        # pad += dat + d * n;
        # pad = (pad << 3) + (pad >> 29);
        # n = pad | 2;
        # d ^= (pad << 31) + (pad >> 1);
        # dat ^= (char)pad ^ (d >> 8) ^ 1;
        # return pad ^ (d << 5) ^ (pad >> 18) ^ (dat << 1);
        self.pad = (self.pad + self.dat + (self.d * self.n & M32)) & M32
        self.pad = ((self.pad << 3) & M32) + (self.pad >> 29)
        self.n = self.pad | 2
        self.d = (self.d ^ (((self.pad << 31) & M32) + (self.pad >> 1))) & M32
        self.dat = (self.dat ^ (self.pad & 0xFF) ^ (self.d >> 8) ^ 1) & 0xFF
        return (self.pad ^ ((self.d << 5) & M32) ^ (self.pad >> 18) ^ (self.dat << 1)) & M32


class LibNguYasmarang:
    def __init__(self):
        self.pad = 0x0A8CE26F
        self.n = 69
        self.d = 233
        self.dat = 0

    def next(self) -> int:
        self.pad = (self.pad + self.dat + (self.d * self.n & M32)) & M32
        self.pad = ((self.pad << 3) & M32) + (self.pad >> 29)
        self.n = self.pad | 2
        self.d = (self.d ^ (((self.pad << 31) & M32) + (self.pad >> 1))) & M32
        self.dat = (self.dat ^ (self.pad & 0xFF) ^ (self.d >> 8) ^ 1) & 0xFF
        return (self.pad ^ ((self.d << 5) & M32) ^ (self.pad >> 18) ^ (self.dat << 1)) & M32


def ngu_random_bytes(chip_rng: MicroPythonFallbackRNG, mixer: LibNguYasmarang,
                     count: int) -> bytes:
    out = bytearray()
    last = 0
    remaining = count
    while remaining:
        chip = chip_rng.rng_get()
        if chip == last:
            raise OSError(14)
        last = chip
        chip ^= mixer.next()
        take = min(4, remaining)
        out += chip.to_bytes(4, 'little')[:take]
        remaining -= take
    return bytes(out)


def vulnerable_seed_entropy(uid32: int, rtc_tr: int, rtc_ssr: int,
                            systick_val: int, prior_rng_calls: int) -> bytes:
    import hashlib
    chip = MicroPythonFallbackRNG(uid32, systick_val, rtc_tr, rtc_ssr)
    mixer = LibNguYasmarang()
    for _ in range(prior_rng_calls):
        chip.rng_get()
    raw = ngu_random_bytes(chip, mixer, 32)
    assert len(set(raw)) > 4
    return hashlib.sha256(raw).digest()
