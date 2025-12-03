# fix_ines_header_zero_fill.py

import sys
from pathlib import Path

# ROM and paths
original_rom = r"pacman.nes"
output_rom = r"pacman_fixed.nes"
in_path = Path(original_rom)
out_path = Path(output_rom)

# read original ROM
data = in_path.read_bytes()
if len(data) < 16 or data[0:4] != b'NES\x1A':
    print("Error: not a valid iNES file.")
    sys.exit(1)

# patch iNES header: zero out bytes 8..15
patched = bytearray(data)
patched[8:16] = bytes([0] * 8)  # zero out bytes 8..15

# write fixed ROM
out_path.write_bytes(patched)
print(f"Wrote fixed ROM to {out_path}")
