#!/usr/bin/env python3
"""Generate src/unicode_tables.h: sorted code point ranges for the Unicode classes the
byte-level BPE pre-tokenizers need (\\p{L}, \\p{N}, whitespace).

Usage:  python3 tools/gen/gen_unicode_tables.py > src/unicode_tables.h

The tables come from Python's `unicodedata` (so they track the Unicode version of the
interpreter that runs the generator; the version is recorded in the header).

Class definitions mirror what llama.cpp's tokenizer uses:
  * letter     = general category L* (Lu, Ll, Lt, Lm, Lo)
  * number     = general category N* (Nd, Nl, No)
  * whitespace = regex `\\s`: Unicode White_Space = {U+0009..U+000D, U+0020, U+0085, U+00A0,
                 U+1680, U+2000..U+200A, U+2028, U+2029, U+202F, U+205F, U+3000}
"""
import sys
import unicodedata

MAX_CP = 0x110000

# The Unicode White_Space property (python's unicodedata has no direct accessor for it).
WHITESPACE = (
    list(range(0x09, 0x0E)) + [0x20, 0x85, 0xA0, 0x1680] + list(range(0x2000, 0x200B)) +
    [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)


def ranges(pred):
    out = []
    start = None
    for cp in range(MAX_CP):
        ok = pred(cp)
        if ok and start is None:
            start = cp
        elif not ok and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, MAX_CP - 1))
    return out


def emit(name, rs, out):
    out.write(f"static const uint32_t {name}[][2] = {{\n")
    line = "   "
    for lo, hi in rs:
        item = f" {{0x{lo:X}, 0x{hi:X}}},"
        if len(line) + len(item) > 100:
            out.write(line + "\n")
            line = "   "
        line += item
    out.write(line + "\n};\n")
    out.write(f"static const size_t {name}Count = sizeof({name}) / sizeof({name}[0]);\n\n")


def main():
    letters = ranges(lambda cp: unicodedata.category(chr(cp)).startswith("L"))
    numbers = ranges(lambda cp: unicodedata.category(chr(cp)).startswith("N"))
    ws_set = set(WHITESPACE)
    # Sanity check: every Zs/Zl/Zp code point is White_Space.
    for cp in range(MAX_CP):
        if unicodedata.category(chr(cp)) in ("Zs", "Zl", "Zp"):
            assert cp in ws_set, hex(cp)
    spaces = ranges(lambda cp: cp in ws_set)

    out = sys.stdout
    out.write("// GENERATED FILE - DO NOT EDIT.\n")
    out.write("// Produced by tools/gen/gen_unicode_tables.py from Python's unicodedata\n")
    out.write(f"// (Unicode {unicodedata.unidata_version}).\n")
    out.write("#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\nnamespace llm {\nnamespace unicode_tables {\n\n")
    out.write(f"static const uint32_t kMaxCodePoint = 0x{MAX_CP - 1:X};\n\n")
    emit("kLetterRanges", letters, out)
    emit("kNumberRanges", numbers, out)
    emit("kWhitespaceRanges", spaces, out)
    out.write("}  // namespace unicode_tables\n}  // namespace llm\n")


if __name__ == "__main__":
    main()
