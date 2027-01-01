// The joined launches of a decode step on GGUF block weights: step.cu with the products of step_gg.cuh in place of those
// of MXFP8 and MXFP4 weights, and q8_1 activations. (A kernel of its own: a step's blocks read their instructions from the
// memory, and both sets of products in one would slow each other down.)
#define NC_GG 1
#include "step.cu"
