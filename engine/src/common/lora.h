// LoRA adapters (PEFT directories, llama.cpp's GGUF adapters) applied at run time: a projection's output gets
// B (A x) added, A and B kept beside the quantized weights. (Merged into 4-bit weights a typical adapter vanishes: its
// change of a weight is a few hundredths of a percent, the step between two values some ten percent.)
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "kernels.h"
#include "linear.h"
#include "memory.h"
#include "safetensors.h"

namespace q27 {

// The activations a projection read, as the engines hold them.
struct LoraAct {
  enum Kind { kFloat, kBf16, kFp4, kFp8, kQ8_1, kFp4x2, kI8b } kind = kFloat;
  const void* x = nullptr;          // [T][K], rows adjacent (kFp4: packed e2m1; kFp4x2: quant_fp4x2's two terms)
  const uint8_t* sf = nullptr;      // kFp4: swizzled scale factors; kFp4x2: row-major
  const float2* ds = nullptr;       // kQ8_1: (d, sum) per 32 values
  const float* row_scale = nullptr; // kFp4, kFp8: a scale per row besides `scale`; kI8b: per 128 values (i8b_at)
  float scale = 1.f;                // kFp4, kFp4x2, kFp8: the input scale
  int row2 = 0;                     // kFp4: > 0: the second term's first row
};

// Scratch of lora_apply for up to T rows and `rank` ranks (rb).
size_t lora_ws_bytes(int T, int rank);
// out[t][n] += b[n] . (a x[t]) for T rows ldout apart. Up to 64 rows a row does not depend on T (decode, verify);
// more run on tensor cores when ldout = m.out, unless per_row (batched steps of more rows).
void lora_apply(const LoraMat& m, const LoraAct& x, int T, float* out, int64_t ldout, void* ws,
                cudaStream_t s, bool per_row = false);
// The same into the a | b rows of a GDN verify (GdnSpec::ab of the step's parity, by lane): h [T][K], m.out = 2 heads.
void lora_apply_ab(const LoraMat& m, const float* h, int T, const GdnSpec& sp, void* ws, cudaStream_t s);

// Row maps between HF's order of the GDN value heads (grouped: key head g's heads are g * per .. g * per + per - 1, per
// = value heads / key heads) and llama.cpp's (tiled: head j * kheads + g), over rows v0 .. rows - 1 of a matrix, the
// rows before them as they are: the tiled row of a grouped one, and the grouped row of a tiled one.
int64_t tiled_row(int64_t r, int64_t rows, int64_t v0, int vheads, int kheads);
int64_t grouped_row(int64_t r, int64_t rows, int64_t v0, int vheads, int kheads);

// QJET_LORA: the adapters the engine starts with (LoraSet's spec; empty: none).
std::string lora_env();

// The adapters of an engine: which module goes where (add, while planning), their memory (plan), their values (load).
class LoraSet {
 public:
  // spec: adapters separated by ';', each PATH[*SCALE]: a PEFT directory, its .safetensors file or a .gguf adapter.
  // arch: general.architecture a GGUF adapter must have.
  LoraSet(const std::string& spec, const std::string& arch);
  bool on() const { return !files_.empty(); }

  using RowMap = std::function<int64_t(int64_t)>;
  // One module: its name in PEFT files (without "model." / "language_model.") and in GGUF ones (without ".weight"), and
  // how its rows and columns lie in the engine's matrix (null: as they are).
  struct Module {
    std::string hf, gg;
    int out = 0;                 // the module's rows
    RowMap dst;                  // the matrix's row of the module's row r (in the engine's order; null: r)
    RowMap hf_row, gg_row;       // the file's row of the module's row r
    RowMap hf_col, gg_col;       // the file's column of the engine's column c
    const float* div = nullptr;  // the rows are divided by *div (read in load())
  };
  struct View {  // rows [row0, row0 + out) of the matrix, with the ranks of module `module` (-1: all of them)
    LoraMat* m;
    int row0, out, module;
  };
  // A matrix [out][in] made of modules; no adapter has any of them: nothing is planned, the views stay empty.
  void add(const std::string& what, int out, int in, std::vector<Module> modules, std::vector<View> views);
  // After every add: fails on modules of the adapters nothing took. Reserves the device memory.
  void plan(Pool& dev);
  void load(cudaStream_t s);
  int max_rank() const { return max_rank_; }  // (the widest rb)

 private:
  struct File {
    std::string path;
    std::unique_ptr<SafeTensors> t;
    bool gguf = false;
    struct Mod {
      std::string a, b;  // the tensors' names
      int64_t in = 0, out = 0, r = 0;
      float scale = 0.f;
      bool taken = false;
    };
    std::map<std::string, Mod> mods;
  };
  struct Part {
    int file, module, first;
    File::Mod* mod;
  };
  struct Mat {
    std::string what;
    int out, in, rb;
    std::vector<Module> modules;
    std::vector<View> views;
    std::vector<Part> parts;
    size_t off_a = 0, off_b = 0;
  };
  std::vector<std::unique_ptr<File>> files_;
  std::vector<Mat> mats_;
  Pool* dev_ = nullptr;
  int max_rank_ = 0;
};

}  // namespace q27
