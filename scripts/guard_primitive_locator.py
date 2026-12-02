#!/usr/bin/env python3
"""Locate integrity/hash primitives in an UNPACKED VMProtect image by byte signature.

VMProtect's self-integrity guards select their jump target from a hash of a code
region (see vmpx-emulate/examples/vmp_neutralize.rs: `jmp rsi`, rsi = hash-selected;
on tamper rsi == the error handler). The guard's *callers* are virtualized, so a
static call-xref finds nothing. Signatures do not need the call graph, so this finds
the primitive's runtime VA directly -- feed it to VMPX_GUARDS / oep_disasm.

On-disk shipping binaries are LZMA-packed (no cleartext constants); run this on an
UNPACKED memory image (e.g. native_dump/vmpcon_native.exe, or a detonation dump).

usage: guard_primitive_locator.py <image.exe> [--json out.json]
"""
import struct, sys, json, bisect, re, os

# (name, [constants], window) -- a cluster of all constants within <window> bytes is a hit.
# Branchless/inline forms embed the polynomial as an immediate.
SIGS = [
    ("sha1",   [0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xCA62C1D6], 0x300),
    ("sha256", [0x6A09E667, 0x428A2F98, 0x71374491, 0xB5C0FBCF], 0x400),
    ("md5",    [0x67452301, 0xEFCDAB89, 0xD76AA478, 0x98BADCFE], 0x400),
    ("crc32",  [0xEDB88320],                                     0x10),   # reflected poly (inline/table-gen)
    ("crc32f", [0x04C11DB7],                                     0x10),   # forward poly
]

# Table-driven CRC has NO inline poly -- the 256-entry table is precomputed DATA.
# These are the fixed head rows of the standard tables, a unique fingerprint.
# (This is the form the VMProtect.exe GUI guard uses: table @0x1461EBE48.)
CRC_TABLES = [
    ("crc32-table",  [0x00000000, 0x77073096, 0xEE0E612C, 0x990951BA]),   # reflected (0xEDB88320)
    ("crc32f-table", [0x00000000, 0x04C11DB7, 0x09823B6E, 0x0D4326D9]),   # forward (0x04C11DB7)
]

def parse_pe(b):
    e = struct.unpack_from("<I", b, 0x3c)[0]
    nsec = struct.unpack_from("<H", b, e + 6)[0]
    opt = e + 24
    imgbase = struct.unpack_from("<Q", b, opt + 24)[0]
    sh = opt + struct.unpack_from("<H", b, e + 20)[0]
    secs = []
    for i in range(nsec):
        o = sh + i * 40
        name = b[o:o+8].split(b"\x00")[0].decode("latin1")
        vsz, va, rsz, raw = struct.unpack_from("<IIII", b, o + 8)
        ch = struct.unpack_from("<I", b, o + 36)[0]
        secs.append((name, va, vsz, raw, rsz, ch))
    return imgbase, secs

def sec_of(secs, off):
    for name, va, vsz, raw, rsz, ch in secs:
        # dump is file-offset == rva (va aligned to raw); match on va range
        if va <= off < va + max(vsz, rsz):
            return name, bool(ch & 0x20000000)  # name, executable
    return "?", False

def fn_starts(image_path):
    """Function boundaries from the decompiled dump, if present (for enclosing-fn mapping).
    Only applies to the image the dump was generated from (vmpcon_native.exe), else the
    map's RVAs would mislabel a different image that merely shares the directory."""
    if os.path.basename(image_path).lower() != "vmpcon_native.exe":
        return None
    cand = os.path.join(os.path.dirname(image_path), "decompiled_all_cpp.txt")
    if not os.path.exists(cand):
        cand = os.path.join(os.path.dirname(image_path), "decompiled_all.txt")
    if not os.path.exists(cand):
        return None
    H = re.compile(r"^// ==== native_[0-9a-f]+ \[0x([0-9a-f]+)\]", re.M)
    txt = open(cand, encoding="utf-8", errors="ignore").read()
    return sorted(int(m.group(1), 16) for m in H.finditer(txt))

def find_all(b, const):
    n = struct.pack("<I", const); out = []; st = 0
    while True:
        j = b.find(n, st)
        if j < 0: break
        out.append(j); st = j + 1
    return out

def locate(image_path, json_out=None):
    b = open(image_path, "rb").read()
    imgbase, secs = parse_pe(b)
    starts = fn_starts(image_path)
    def enclosing(rva):
        if not starts: return None
        i = bisect.bisect_right(starts, rva) - 1
        return starts[i] if i >= 0 else None

    print(f"image {os.path.basename(image_path)}  base=0x{imgbase:x}  size={len(b)}")
    print(f"sections: {', '.join(n for n,*_ in secs)}")
    hits = []
    for name, consts, window in SIGS:
        pos = [find_all(b, c) for c in consts]
        anchor = pos[0]
        for a in anchor:
            if all(any(a <= x < a + window for x in pos[k]) for k in range(1, len(consts))):
                sname, ex = sec_of(secs, a)
                fn = enclosing(a)
                rva_fn = fn if fn is not None else a
                hits.append({
                    "primitive": name,
                    "match_rva": a,
                    "match_va": imgbase + a,
                    "fn_rva": rva_fn,
                    "fn_va": imgbase + rva_fn,
                    "section": sname,
                    "executable": ex,
                })
    # table-driven CRC: 4 consecutive dwords at the table head
    for name, rows in CRC_TABLES:
        blob = b"".join(struct.pack("<I", r) for r in rows)
        st = 0
        while True:
            j = b.find(blob, st)
            if j < 0: break
            st = j + 1
            sname, ex = sec_of(secs, j)
            hits.append({
                "primitive": name, "match_rva": j, "match_va": imgbase + j,
                "fn_rva": j, "fn_va": imgbase + j, "section": sname, "executable": ex,
                "salt": 0,
            })

    # SALTED CRC table (VMProtect obfuscation): table[i] = stock[i] XOR salt, salt=table[0].
    # A per-build/per-guard constant salt cancels in row deltas. Verify against the FULL
    # computed stock table for 16 rows (512-bit constraint) so a table's own internal
    # structure can't produce overlapping sub-window false positives.
    def stock_crc_table(poly):
        t = []
        for i in range(16):
            c = i
            for _ in range(8):
                c = (poly ^ (c >> 1)) if (c & 1) else (c >> 1)
            t.append(c & 0xFFFFFFFF)
        return t
    for name, poly in (("crc32-table", 0xEDB88320),):
        stock = stock_crc_table(poly)           # stock[0]=0
        d = [stock[k] for k in range(1, 16)]     # deltas vs salt (=stock[k]^stock[0])
        for o in range(0, len(b) - 64, 4):
            t0 = struct.unpack_from("<I", b, o)[0]
            if t0 == 0:
                continue                          # stock handled above
            if (struct.unpack_from("<I", b, o + 4)[0] ^ t0) != d[0]:
                continue                          # fast reject
            if all((struct.unpack_from("<I", b, o + 4*k)[0] ^ t0) == d[k-1]
                   for k in range(2, 16)):
                sname, ex = sec_of(secs, o)
                hits.append({
                    "primitive": name + "-salted", "match_rva": o,
                    "match_va": imgbase + o, "fn_rva": o, "fn_va": imgbase + o,
                    "section": sname, "executable": ex, "salt": t0,
                })

    # A 256-entry CRC table is GF(2)-linear (table[i^j]=table[i]^table[j]), so sub-windows
    # at every 16-entry (0x40) boundary inside it ALSO match the stock pattern. One real
    # table spans 0x400 bytes -> cluster salted matches within 0x400 and keep the lowest
    # (= the true table[0], whose salt is the per-build/per-guard value).
    salted = sorted((h for h in hits if "salted" in h["primitive"]), key=lambda h: h["match_rva"])
    other = [h for h in hits if "salted" not in h["primitive"]]
    tables = []
    for h in salted:
        if tables and h["match_rva"] - tables[-1]["match_rva"] < 0x400:
            continue
        tables.append(h)
    hits = other + tables

    # de-dup non-table primitives: collapse repeats within one function (0x200).
    hits.sort(key=lambda h: (h["primitive"], h["match_rva"]))
    uniq = []
    for h in hits:
        if uniq and h["primitive"] == uniq[-1]["primitive"] \
           and "table" not in h["primitive"] \
           and h["match_rva"] - uniq[-1]["match_rva"] < 0x200:
            continue
        uniq.append(h)

    if not uniq:
        print("\nNO primitive signatures found.")
        print("  -> likely a PACKED on-disk binary; run on an UNPACKED memory image.")
    else:
        print(f"\n{len(uniq)} primitive(s) located:")
        for h in uniq:
            ex = "exec" if h["executable"] else "DATA"
            salt = f"  SALT=0x{h['salt']:x}" if h.get("salt") else ""
            print(f"  {h['primitive']:13s} @ VA 0x{h['fn_va']:x} (rva 0x{h['fn_rva']:x})"
                  f"  sec={h['section']}/{ex}{salt}")
        print("\nnext: oep_disasm each fn VA to confirm it is the guard's hash;")
        print("      guard dispatch is `jmp rsi` with rsi = hash output "
              "(VMPX_GUARDS=<from>:<badto>:<goodto>).")
    if json_out:
        json.dump({"image": image_path, "imagebase": imgbase, "hits": uniq},
                  open(json_out, "w"), indent=2)
        print(f"\nwrote {json_out}")
    return uniq

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    jo = None
    if "--json" in sys.argv:
        jo = sys.argv[sys.argv.index("--json") + 1]
    locate(sys.argv[1], jo)
