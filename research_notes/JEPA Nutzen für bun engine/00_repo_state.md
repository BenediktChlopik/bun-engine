# What the repository has on JEPA today (read from the repository, 29 December 2026; StepJEPA is out of scope)

- bun-engine: local LLM inference. Main model Qwen4-35B-A3B UD-IQ3_XXS (MoE, 40 layers, 256 experts per layer, 8 used, d_model 2048) on RustingStrata (Rust + CUDA);
  second model Muse Glimmer 1.5 30B. Target PC: GTX 1660 6 GB (Turing, no tensor cores), sometimes RTX 2060 6 GB; Ryzen 7 5800X; 16 GB RAM hard cap. Second PC: RTX 3060 12 GB, used for games.
  FPGA boards (Arria 10) optional. Inference only; no training of large models.
- Bottlenecks: reading prompts (most experts are not on the card and are copied per piece of prompt), experts computed on the CPU while writing, 16 GB RAM (SSD reads).
  Only 1,722 of 10,496 experts fit on the card (simulated). One MTP draft is on by default (+0 to +16 % measured by users).
- `research_notes/jepa_vla`: PyTorch prototype, frozen V-JEPA 2 + adapters + ACT/flow head, A2A contract, predictor, LoRA. Only a 0.8M-parameter JEPA trained on a simulated 2-joint
  arm (48x48 pixels). An UNTRAINED encoder did as well (100 % vs 100 %), 100 demos per task gave 12 %. Never tried: real V-JEPA 2 weights (ViT-L, 304M parameters, 1.2 GB), a GPU, a robot,
  real demonstrations, a real planner model. SIGReg as added did harm, but it was not LeJEPA's recipe.
- `pool talk` + patch 17: two Qwen4 exchange vectors instead of text; a small predictor guesses the latent (from a text embedding model, `embed`) of the next message and stops repetitions.
  Tried with stand-ins only; it speaks up after five saved talks and only if it beats simple guesses. The engine never ran with the patch; threshold 0.9 is a guess.
- `rusting run --vision`: pictures for Qwen4 through its own vision tower (mmproj).
- Plan notes already read: Platonic Representation Hypothesis (2405.07987), Proving and Improving the PRH with JEPAs (2610.39302), LeJEPA (2511.08544), DINOv2, Plato's Key.
- StepJEPA prototype: no advantage over chain-of-thought. Excluded from this research.
