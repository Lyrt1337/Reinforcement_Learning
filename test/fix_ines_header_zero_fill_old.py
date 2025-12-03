# fix_ines_header_zero_fill.py

import sys
from pathlib import Path

if len(sys.argv) != 3:
    print("Usage: python fix_ines_header_zero_fill.py input.nes output_fixed.nes")
    sys.exit(1)

in_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])

data = in_path.read_bytes()
if len(data) < 16 or data[0:4] != b'NES\x1A':
    print("Error: not a valid iNES file.")
    sys.exit(1)

patched = bytearray(data)
patched[8:16] = bytes([0] * 8)  # zero out bytes 8..15

out_path.write_bytes(patched)
print(f"Wrote fixed ROM to {out_path}")
