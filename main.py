import os
from math import gcd, isqrt

# Primes up to 1000, sieved once at import (168 primes).
def _sieve(limit=1000):
    bs = bytearray(b"\x01") * (limit + 1)
    bs[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if bs[i]:
            bs[i * i :: i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i in range(limit + 1) if bs[i]]

SMALL = _sieve()

# Deterministic Miller-Rabin bases for n < 2^64 (Sinclair's set).
BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard(n):
    """Brent's Pollard rho with batched gcd; deterministic seed sequence."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    c = 1
    while True:
        y = c + 1
        r = 1
        q = 1
        g = 1
        ys = y
        x = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                m = r - k
                if m > 256:
                    m = 256
                # Unrolled by 4: q (product of differences) is reduced
                # mod n once per chunk instead of every step; measured
                # ~8% faster on a 2^31 x 2^31 semiprime than mod/step.
                for _ in range(m >> 2):
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    q %= n
                for _ in range(m & 3):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            # Batch overshot: replay the last block one step at a time.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def sigma(x):
    """Sum of all positive divisors of x (2 <= x < 2^62)."""
    result = 1
    n = x
    for p in SMALL:
        if p * p > n:
            break
        if n % p == 0:
            term = 1
            pw = 1
            while n % p == 0:
                n //= p
                pw *= p
                term += pw
            result *= term
            if n == 1:
                return result
    if n == 1:
        return result
    # Factor the remaining part (all prime factors > 1000, or n prime).
    counts = {}
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            counts[m] = counts.get(m, 0) + 1
            continue
        r = isqrt(m)
        if r * r == m:
            stack.append(r)
            stack.append(r)
            continue
        d = pollard(m)
        stack.append(d)
        stack.append(m // d)
    for p, e in counts.items():
        result *= (pow(p, e + 1) - 1) // (p - 1)
    return result


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    n = nums[0]
    cache = {}
    out = []
    for x in nums[1 : 1 + n]:
        v = cache.get(x)
        if v is None:
            v = sigma(x)
            cache[x] = v
        out.append(str(v))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
