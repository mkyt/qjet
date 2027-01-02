"""The ggml tensor types by number: the sizes of their blocks, the names, and which of them the engine runs. The one table
on the Python side; the engine's is common/safetensors.cc ggml_block (engine/tests_cpu/test_ggml_types.py compares them)."""

# type id -> (name, values per block, bytes per block)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2), 43: ("F8_E4M3", 1, 1),  # (43's scale: the tensor .scale)
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56),
    39: ("MXFP4", 32, 17),  # (an E8M0 scale and 32 E2M1 codes)
    40: ("NVFP4", 64, 36),  # (4 E4M3 scales and 64 E2M1 codes; the matrix's scale is the tensor .scale)
}
_NAMED = {9: "Q8_1", 34: "TQ1_0", 35: "TQ2_0"}  # (types of files that are refused by name)
# The types of matrices the engine runs (kernels.h GgType), and F32 for the norms and the GDN's small tensors. The
# others (F16 / BF16 matrices among them: unsloth's UD-Q8_K_XL) are refused before a download.
ENGINE_TYPES = frozenset(TYPES) - {1, 6, 30, 43}
# Bytes of 256 values in the engine's layout of a matrix where they are not the file's (kernels.h gg_unit_bytes): padded
# to words, and Q8_K without its sums.
TILED = {11: 112, 14: 212, 15: 272, 16: 68, 17: 76, 18: 100, 19: 52, 21: 112, 22: 84, 39: 144}


def type_name(t):
    return TYPES[t][0] if t in TYPES else _NAMED.get(t, f"type {t}")


def size(t, values):
    """Bytes of `values` values (whole blocks) in type t."""
    _, n, b = TYPES[t]
    return values // n * b


def tiled_size(t, values):
    """Bytes the engine keeps of a matrix of `values` values in type t."""
    return values // 256 * TILED[t] if t in TILED else size(t, values)
