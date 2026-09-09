"""Vendored Samsung-equivalent pipeline.

These modules replicate, bit-for-bit where feasible, the on-device
face-recognition pipeline shipped by Samsung Gallery:

* :mod:`quram_decoder` -- JPEG decode (libjpeg-turbo via ctypes) + Samsung
  YUV->BGR + the FCFR / BST13PT affine warpers.
* :mod:`face_match`    -- ncnn-based face detect / landmark / MobileFace
  embedding pipeline.
* :mod:`cluster_match` -- Stage B (cosine rule matching).
* :mod:`gcn_cluster`   -- Stage C (GCN mini-graph inference).
* :mod:`bc_unified`    -- B + C composition, virtual-cluster discovery,
  and the unified verdict logic.

The numerical constants come from reverse-engineering Samsung's native
libraries (Ghidra + Frida). Each module's docstring cites the exact
function name and address where applicable.
"""
