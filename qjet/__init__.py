"""What the server, the downloads and the scripts share for every model. No PyTorch; the image and the Windows package have
this directory.

  checkpoints     the repositories and revisions QJet was tested with
  paths           a name (model.weights, a drafter, a table) -> its files on this system
  downloads       what is downloaded, its versions, and removing them
  releases        what a directory of a safetensors release holds
  model_dirs      the directory the server reads for weights that are not one (a GGUF, a Basalt pack, some releases)
  gguf_names      GGUF files named as llama.cpp names them
  ggufmeta, ggml  a GGUF's header and whether the engine runs it; the ggml tensor types
  basalt          a Basalt pack's header as a GGUF's
  gguf_tokenizer  tokenizer.json and the chat template from a GGUF's header; tekken: from Mistral's tekken.json
  adapters        LoRA adapters; drafters: DFlash 2 drafters
  image_tokens    the image and video tokens of a prompt
"""
