"""The checkpoints QJet was tested with: Hugging Face repositories at pinned revisions, and the names model.weights has for
some of them."""

TARGET = ("nvidia/Qwen3.8-27B-NVFP4", "dbb8f445b3145f8a4c18ddc769f032d57d32867c")
DFLASH2 = ("incoai/Qwen3.8-27B-DFlash2", "015e795645c74b1a0eeef3b570031fb62e769bc5")
DSPINE = ("tencent/Qwen3.8-27B-DSpine-b16", "5f54174d301dbca65d9aa4448dc47e56732d9a12")  # draft (SPEC=dspine)
DRAFTS = {"dflash2": DFLASH2, "dspine": DSPINE}  # SPEC value -> draft checkpoint
# allfp4 candidate (Phase Q): every linear in NVFP4 (QAT), compressed-tensors; lm_head is the BF16 original,
# so the engine takes the NVFP4 lm_head of TARGET (Q27_LM_HEAD_CKPT).
QUASAR = ("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", "15d2e47bffe5d8ad23928879f8f7d2f74909e259")
BF16 = ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")  # the original (Phase Q quality reference)
# The gdnfp4 weight variant as published: scripts/build-gdnfp4.sh + scripts/export_gdnfp4.py (the GDN projections in
# NVFP4, the rest as TARGET). The serve default; scripts/download-weights.sh fetches it.
GDNFP4 = ("juzbox/Qwen3.8-27B-NVFP4-GDN", "3e686408cf61c2b579c67ab21696c9fc94e41e25")
# A GGUF (Phase G): llama.cpp blocks, read by reference/formats/gguf.py (repo, revision, file). The one measured
# (docs/models/qwen3.8-27b.md); WEIGHTS takes any GGUF of the model the way llama.cpp names it (ggufmeta), this one as GGUF_TESTED.
GGUF_Q4KXL = ("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "Qwen3.8-27B-UD-Q4_K_XL.gguf")
GGUF_TESTED = f"{GGUF_Q4KXL[0]}@{GGUF_Q4KXL[1]}:UD-Q4_K_XL"
# Qwen4-35B-A3B (libqwen4), a GGUF named like any (WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL): the one measured
# and tested, unsloth's (the model file; the n-gram table is the second part next to it), its MTP block, and
# RadixArk's DFlash 2 drafter, which every Qwen4-35B-A3B GGUF uses. The tokenizer is made from the GGUF
# (gguf_model_dir).
QWEN4 = ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c",
         "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
QWEN4_TESTED = f"{QWEN4[0]}@{QWEN4[1]}:UD-Q4_K_XL"
# The MTP GGUF (QWEN4_SPEC=mtp:D) is pinned on its own: unsloth's updated MTP layer of 2026-12-07 (the same tensors and
# types, new weights; greedy MTP D 3 accepts 2.2-3.4 tokens per step on chat and code instead of 2.0-2.7). The model files stay at QWEN4[1]:
# the update changed only the MTP layer built into them, which the engine does not read, and moving would download 24.7 GB.
QWEN4_MTP = (QWEN4[0], "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
QWEN4_DFLASH2 = ("RadixArk/Qwen4-35B-A3B-Dflash2", "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7")
# RadixArk's safetensors release of it (NVFP4 experts, the rest BF16; the vision tower and the MTP block built in;
# qwen4_model_dir). Its n-gram table is BF16 (41 GB): the server takes QWEN4_TESTED's instead unless model.ple_table names one.
QWEN4_NVFP4 = ("RadixArk/Qwen4-35B-A3B-NVFP4", "b5e5f103d0413640b83981af5b9cb932fd0e6d53")
# Muse Glimmer 1.5 30B (libglimmer, model_type muse_glimmer): Meta's NVFP4 checkpoint (ModelOpt MIXED_PRECISION) and
# its DFlash 2 drafter (W4A16 NVFP4).
GLIMMER = ("meta-models/Muse-Glimmer-1.5-30B-NVFP4", "10be8b0abc62ea899ac715f7d9ad29517b203604")
GLIMMER_DFLASH2 = ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "29586efd3008f8df8f0c6fd573ec283e3cd85e43")
# NemoChonk Nano 95B A7B (libnemochonk, model_type nemochonk): Mistral's release (MXFP4 experts, the rest FP8, the MTP
# block built in; params.json and tekken.json instead of Hugging Face's files: nemochonk_model_dir). GGUFs of it, unsloth's or
# ISTA's, are named like any.
NEMOCHONK = ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "001e8a39c5a0559a4da5683056bcc5547f0a2a18")
RELEASES = {"glimmer": GLIMMER, "nemochonk": NEMOCHONK, "qwen4-nvfp4": QWEN4_NVFP4}  # the other models' tested checkpoints, by their WEIGHTS value
# Its DFlash 2 drafter (SPEC=dflash2 instead of the MTP block): blocks of 16, BF16.
NEMOCHONK_DFLASH2 = ("tlwu/NemoChonk-Nano-95B-A7B-DFlash2", "9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6")
DFLASH2S = dict((DFLASH2, QWEN4_DFLASH2, GLIMMER_DFLASH2, NEMOCHONK_DFLASH2))  # the tested DFlash 2 drafters (repository: commit)
# Words in the repository names of the models served (the Windows fix of the links, unreadable_repos)
MODEL_WORDS = ("qwen3.8-27b", "qwen4-35b-a3b", "muse-glimmer-1.5-30b", "nemochonk-nano")

WEIGHT_VARIANTS = ("gdnfp4", "nvidia", "quasar")

# What a checkpoint's own repository is, for removal(): the weight variants and the releases.
VARIANT_REPOS = {"gdnfp4": GDNFP4, "nvidia": TARGET, "quasar": QUASAR, "bf16": BF16, **RELEASES}
