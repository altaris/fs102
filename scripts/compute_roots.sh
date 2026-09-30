#!/bin/sh
# Write roots/P.txt, the square roots of -r mod P (see compute_roots.py), for
# each of the first 53 odd primes. Run from the repository root.
set -eu

mkdir -p roots
uv run scripts/compute_roots.py 3 roots/3.txt
uv run scripts/compute_roots.py 5 roots/5.txt
uv run scripts/compute_roots.py 7 roots/7.txt
uv run scripts/compute_roots.py 11 roots/11.txt
uv run scripts/compute_roots.py 13 roots/13.txt
uv run scripts/compute_roots.py 17 roots/17.txt
uv run scripts/compute_roots.py 19 roots/19.txt
uv run scripts/compute_roots.py 23 roots/23.txt
uv run scripts/compute_roots.py 29 roots/29.txt
uv run scripts/compute_roots.py 31 roots/31.txt
uv run scripts/compute_roots.py 37 roots/37.txt
uv run scripts/compute_roots.py 41 roots/41.txt
uv run scripts/compute_roots.py 43 roots/43.txt
uv run scripts/compute_roots.py 47 roots/47.txt
uv run scripts/compute_roots.py 53 roots/53.txt
uv run scripts/compute_roots.py 59 roots/59.txt
uv run scripts/compute_roots.py 61 roots/61.txt
uv run scripts/compute_roots.py 67 roots/67.txt
uv run scripts/compute_roots.py 71 roots/71.txt
uv run scripts/compute_roots.py 73 roots/73.txt
uv run scripts/compute_roots.py 79 roots/79.txt
uv run scripts/compute_roots.py 83 roots/83.txt
uv run scripts/compute_roots.py 89 roots/89.txt
uv run scripts/compute_roots.py 97 roots/97.txt
uv run scripts/compute_roots.py 101 roots/101.txt
uv run scripts/compute_roots.py 103 roots/103.txt
uv run scripts/compute_roots.py 107 roots/107.txt
uv run scripts/compute_roots.py 109 roots/109.txt
uv run scripts/compute_roots.py 113 roots/113.txt
uv run scripts/compute_roots.py 127 roots/127.txt
uv run scripts/compute_roots.py 131 roots/131.txt
uv run scripts/compute_roots.py 137 roots/137.txt
uv run scripts/compute_roots.py 139 roots/139.txt
uv run scripts/compute_roots.py 149 roots/149.txt
uv run scripts/compute_roots.py 151 roots/151.txt
uv run scripts/compute_roots.py 157 roots/157.txt
uv run scripts/compute_roots.py 163 roots/163.txt
uv run scripts/compute_roots.py 167 roots/167.txt
uv run scripts/compute_roots.py 173 roots/173.txt
uv run scripts/compute_roots.py 179 roots/179.txt
uv run scripts/compute_roots.py 181 roots/181.txt
uv run scripts/compute_roots.py 191 roots/191.txt
uv run scripts/compute_roots.py 193 roots/193.txt
uv run scripts/compute_roots.py 197 roots/197.txt
uv run scripts/compute_roots.py 199 roots/199.txt
uv run scripts/compute_roots.py 211 roots/211.txt
uv run scripts/compute_roots.py 223 roots/223.txt
uv run scripts/compute_roots.py 227 roots/227.txt
uv run scripts/compute_roots.py 229 roots/229.txt
uv run scripts/compute_roots.py 233 roots/233.txt
uv run scripts/compute_roots.py 239 roots/239.txt
uv run scripts/compute_roots.py 241 roots/241.txt
uv run scripts/compute_roots.py 251 roots/251.txt
