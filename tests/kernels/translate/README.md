# Cubins of the translator's tests

How the cubins here that are not built from a source of this directory were made:

- `triton_sort_topk.sm_75.cubin`: `k_sort` of `tests/gpu/triton_corpus.py`, case
  `sort-topk-i32-d0-2x1024w8` (`OP='topk'`, `DESC=False`, `K=16`, `BM=2`, `BN=1024`, 8 warps;
  pointers to int32, the four arguments divisible by 16), compiled for sm_75 by Triton 3.8.0 (the
  one of PyTorch 2.14.0+cu130, with its own `ptxas`) with `TRITON_DISABLE_LINE_INFO=1` and no GPU:
  `triton.compile(ASTSource(k_sort, signature, constexprs, attrs), target=GPUTarget('cuda', 75, 32),
  options={'num_warps': 8})`. Its `.text.k_sort` is, byte for byte, that of the same case built
  with line info for the corpus; the file holds no path. Unit test
  `triton_sort_reads_the_lane_where_its_matrix_load_takes_it` of `vf-sass`, and the controls
  (`tests/sass/controls.sh`).
