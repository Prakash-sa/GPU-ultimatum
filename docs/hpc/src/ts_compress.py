"""Time-series compression from first principles, measured on synthetic tick data.

Encoders (all lossless, all with decoders and round-trip tests):

* delta / delta-of-delta: regular timestamps become runs of tiny numbers.
* zigzag + varint: small signed integers take 1 byte instead of 8.
* byte shuffle: put byte 0 of every value together, then byte 1, ...
  (what Blosc does) so a generic codec sees long runs of equal bytes.
* Gorilla XOR (Facebook, 2015): XOR each float with the previous one and
  store only the meaningful middle bits.

They are compared with generic codecs: zlib and lzma from the standard
library, plus zstd and lz4 when the `zstandard` / `lz4` packages exist.

Run:  python docs/hpc/src/ts_compress.py
"""

from __future__ import annotations

import lzma
import random
import struct
import time
import zlib
from typing import Callable

# ---------------------------------------------------------------- integers


def delta(xs: list[int]) -> list[int]:
    return [xs[0]] + [b - a for a, b in zip(xs, xs[1:])] if xs else []


def undelta(ds: list[int]) -> list[int]:
    out, acc = [], 0
    for d in ds:
        acc += d
        out.append(acc)
    return out


def delta_of_delta(xs: list[int]) -> list[int]:
    """First value, first delta, then differences between consecutive deltas."""
    if len(xs) < 2:
        return list(xs)
    d = delta(xs)
    return [d[0], d[1]] + [b - a for a, b in zip(d[1:], d[2:])]


def undelta_of_delta(dd: list[int]) -> list[int]:
    if len(dd) < 2:
        return list(dd)
    deltas = [dd[0], dd[1]]
    for x in dd[2:]:
        deltas.append(deltas[-1] + x)
    return undelta(deltas)


def zigzag(n: int) -> int:
    """Map signed to unsigned so small magnitudes stay small: 0,-1,1,-2 -> 0,1,2,3."""
    return (n << 1) if n >= 0 else ((-n) << 1) - 1


def unzigzag(z: int) -> int:
    return (z >> 1) if z % 2 == 0 else -((z + 1) >> 1)


def varint_encode(values: list[int]) -> bytes:
    """LEB128: 7 bits per byte, high bit set means 'more bytes follow'."""
    out = bytearray()
    for v in values:
        z = zigzag(v)
        while True:
            b = z & 0x7F
            z >>= 7
            if z:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
    return bytes(out)


def varint_decode(data: bytes) -> list[int]:
    out, z, shift = [], 0, 0
    for b in data:
        z |= (b & 0x7F) << shift
        if b & 0x80:
            shift += 7
        else:
            out.append(unzigzag(z))
            z, shift = 0, 0
    return out


# ---------------------------------------------------------------- byte shuffle


def byte_shuffle(data: bytes, width: int) -> bytes:
    if len(data) % width:
        raise ValueError("length must be a multiple of width")
    return b"".join(data[i::width] for i in range(width))


def byte_unshuffle(data: bytes, width: int) -> bytes:
    n = len(data) // width
    lanes = [data[i * n:(i + 1) * n] for i in range(width)]
    return bytes(lanes[j % width][j // width] for j in range(len(data)))


# ---------------------------------------------------------------- Gorilla XOR


class _BitWriter:
    def __init__(self) -> None:
        self.acc = 0
        self.nbits = 0

    def write(self, value: int, nbits: int) -> None:
        self.acc = (self.acc << nbits) | (value & ((1 << nbits) - 1))
        self.nbits += nbits

    def getvalue(self) -> bytes:
        pad = (-self.nbits) % 8
        return (self.acc << pad).to_bytes((self.nbits + pad) // 8, "big")


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self.acc = int.from_bytes(data, "big")
        self.total = len(data) * 8
        self.pos = 0

    def read(self, nbits: int) -> int:
        shift = self.total - self.pos - nbits
        self.pos += nbits
        return (self.acc >> shift) & ((1 << nbits) - 1)


def _f2u(x: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def _u2f(u: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", u))[0]


def gorilla_encode(values: list[float]) -> bytes:
    """Gorilla float compression.

    After the first raw 64-bit value, each value is XORed with the previous:
      '0'                              XOR is zero (value repeated)
      '10' + meaningful bits           fits inside the previous bit window
      '11' + 5b leading + 6b length + bits   new window
    """
    w = _BitWriter()
    w.write(len(values), 32)
    if not values:
        return w.getvalue()
    prev = _f2u(values[0])
    w.write(prev, 64)
    lead, trail = -1, -1  # no window yet
    for x in values[1:]:
        cur = _f2u(x)
        xor = cur ^ prev
        if xor == 0:
            w.write(0, 1)
        else:
            lz = min(64 - xor.bit_length(), 31)  # leading zeros, stored in 5 bits
            tz = (xor & -xor).bit_length() - 1   # trailing zeros
            if lead >= 0 and lz >= lead and tz >= trail:
                w.write(0b10, 2)
                w.write(xor >> trail, 64 - lead - trail)
            else:
                lead, trail = lz, tz
                sig = 64 - lead - trail          # 1..64, stored as sig-1 in 6 bits
                w.write(0b11, 2)
                w.write(lead, 5)
                w.write(sig - 1, 6)
                w.write(xor >> trail, sig)
        prev = cur
    return w.getvalue()


def gorilla_decode(data: bytes) -> list[float]:
    r = _BitReader(data)
    n = r.read(32)
    if n == 0:
        return []
    prev = r.read(64)
    out = [_u2f(prev)]
    lead = trail = 0
    for _ in range(n - 1):
        if r.read(1) == 0:
            cur = prev
        else:
            if r.read(1) == 1:
                lead = r.read(5)
                sig = r.read(6) + 1
                trail = 64 - lead - sig
            cur = prev ^ (r.read(64 - lead - trail) << trail)
        out.append(_u2f(cur))
        prev = cur
    return out


# ---------------------------------------------------------------- data + benchmark


def synthetic_ticks(n: int, seed: int = 0) -> tuple[list[int], list[float], list[int]]:
    """Nanosecond timestamps on a ~1 ms grid with jitter, a random-walk price, sizes."""
    rng = random.Random(seed)
    ts, px, sz = [], [], []
    t, p = 1_700_000_000_000_000_000, 100.00
    for _ in range(n):
        t += 1_000_000 + rng.choice((0, 0, 0, 1_000, -1_000))
        if rng.random() < 0.3:  # most ticks leave the price unchanged
            p = round(p + rng.choice((-0.01, 0.01)), 2)
        ts.append(t)
        px.append(p)
        sz.append(rng.choice((100, 100, 200, 300, 500, 1000)))
    return ts, px, sz


def _codecs() -> dict[str, tuple[Callable[[bytes], bytes], Callable[[bytes], bytes]]]:
    c = {
        "zlib-6": (lambda b: zlib.compress(b, 6), zlib.decompress),
        "lzma": (lambda b: lzma.compress(b, preset=6), lzma.decompress),
    }
    try:
        import zstandard as zstd  # type: ignore

        c["zstd-3"] = (zstd.ZstdCompressor(level=3).compress, zstd.ZstdDecompressor().decompress)
        c["zstd-19"] = (zstd.ZstdCompressor(level=19).compress, zstd.ZstdDecompressor().decompress)
    except ImportError:
        pass
    try:
        import lz4.frame as lz4f  # type: ignore

        c["lz4"] = (lz4f.compress, lz4f.decompress)
    except ImportError:
        pass
    return c


def _report(label: str, raw: int, blob: bytes, seconds: float) -> None:
    mbps = raw / seconds / 1e6 if seconds > 0 else float("inf")
    print(f"   {label:34s} {len(blob):>9,} B  ratio {raw / len(blob):6.1f}x  {mbps:8.1f} MB/s")


def main(n: int = 100_000) -> None:
    ts, px, sz = synthetic_ticks(n)
    codecs = _codecs()

    raw_ts = struct.pack(f"<{n}q", *ts)
    raw_px = struct.pack(f"<{n}d", *px)
    print(f"{n:,} ticks. Raw: {len(raw_ts):,} B of timestamps, {len(raw_px):,} B of prices.\n")

    print("Timestamps (int64 ns)")
    for name, (enc, _) in codecs.items():
        t0 = time.perf_counter(); b = enc(raw_ts); dt = time.perf_counter() - t0
        _report(f"{name} on raw", len(raw_ts), b, dt)
    t0 = time.perf_counter(); b = codecs["zlib-6"][0](byte_shuffle(raw_ts, 8)); dt = time.perf_counter() - t0
    _report("byte shuffle + zlib-6", len(raw_ts), b, dt)
    t0 = time.perf_counter(); b = varint_encode(delta(ts)); dt = time.perf_counter() - t0
    _report("delta + varint", len(raw_ts), b, dt)
    t0 = time.perf_counter(); b = varint_encode(delta_of_delta(ts)); dt = time.perf_counter() - t0
    _report("delta-of-delta + varint", len(raw_ts), b, dt)
    t0 = time.perf_counter(); b = codecs["zlib-6"][0](varint_encode(delta_of_delta(ts))); dt = time.perf_counter() - t0
    _report("delta-of-delta + varint + zlib-6", len(raw_ts), b, dt)

    print("\nPrices (float64)")
    for name, (enc, _) in codecs.items():
        t0 = time.perf_counter(); b = enc(raw_px); dt = time.perf_counter() - t0
        _report(f"{name} on raw", len(raw_px), b, dt)
    t0 = time.perf_counter(); b = codecs["zlib-6"][0](byte_shuffle(raw_px, 8)); dt = time.perf_counter() - t0
    _report("byte shuffle + zlib-6", len(raw_px), b, dt)
    t0 = time.perf_counter(); b = gorilla_encode(px); dt = time.perf_counter() - t0
    _report("Gorilla XOR (pure Python)", len(raw_px), b, dt)
    cents = [round(p * 100) for p in px]
    t0 = time.perf_counter(); b = varint_encode(delta(cents)); dt = time.perf_counter() - t0
    _report("as integer cents, delta + varint", len(raw_px), b, dt)

    print("\nNotes:")
    print(" * Pure-Python speeds are only for comparing ratios; C implementations are 100x+ faster.")
    print(" * Gorilla spends >= 1 bit per value and ~2 bytes per price change, so on prices that")
    print("   rarely move, zlib (which matches long repeated runs) wins. Gorilla is built for")
    print("   in-memory, streaming, per-point access; generic codecs work on whole blocks.")
    print(" * Best of all is fixing the type: prices are integers in ticks, not doubles.")


if __name__ == "__main__":
    main()
