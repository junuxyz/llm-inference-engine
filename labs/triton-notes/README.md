# Triton notes and kernels

Notes and GPU kernel experiments migrated from
[junuxyz/triton-notes](https://github.com/junuxyz/triton-notes).
This folder includes the source checkout's uncommitted notes, kernels, and assets.
The migration copies current files without importing Git history.

## Notes

- [Triton basics](01.md), with an [HTML version](01.html) and interactive diagrams
- [Advanced notes](ADVANCED.md)
- [Introduction](notes/intro.md)
- [Matrix multiplication and grouped ordering](notes/matmul.md)
- [FlashAttention worklog](notes/fa-worklog.md)
- [Additional diagrams](assets/diagrams/index.html)

Benchmark plots and CSV files are in `assets/benchmarks/`. Local Nsight reports
and SQLite exports are ignored by Git.

## Build and preview

From the `mlsys-notes` repository root, rebuild the HTML with Python's standard
library:

```sh
python3 labs/triton-notes/tools/build_site.py
python3 -m http.server 8000 --directory labs/triton-notes
```

Open [the local preview](http://localhost:8000/01.html). The builder currently
renders `01.md`; `ADVANCED.md` remains a Markdown document.

## Kernels

The scripts in `kernels/` cover vector addition, matrix multiplication, grouped
tile ordering, and attention. They require a GPU environment with PyTorch and
Triton installed. Benchmark plotting also uses Matplotlib.

For example, from this folder in that environment:

```sh
python kernels/vector_add.py
python kernels/matmul.py
python kernels/matmul.py --benchmark
```

Benchmark scripts write results relative to the current working directory.
The attention kernels are work in progress.

## Migration

Repository metadata, editor settings, and Python caches were excluded. The old
repository's GitHub Pages workflow was also excluded because it assumes a
standalone repository. The HTML, styles, scripts, and diagrams remain together
for local preview or future hosting. This migration does not change the old
repository or its published site.
