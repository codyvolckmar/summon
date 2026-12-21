# Changelog

## Unreleased

- **Cascade 3 30B** (`cascade3`, NVIDIA Nemotron-Labs, OpenMDW-1.1): 31.6B MoE (3B active) post-trained from Nemotron 3 Nano for agentic coding, 1M context. Vendor: SWE-bench Verified 75.7, Terminal-Bench 2.1 85.3. bartowski's GGUFs (pinned rev c7f1d2f), on the default llama.cpp b12429 (tensor tables checked against its loader). Only 6 of 52 layers keep a cache: 6 KB/token at f16. Most tensors can't use K/IQ quants, so Q6_K is really Q8_0 (not offered) and nothing goes much below 18 GB. Fits: 48 GB cards Q8_0 at up to 1M (~40 GB); 24 GB cards Q4_1 at 128K, or Q5_K_M with experts in RAM. No MTP layer: n-gram drafts only. Users report very long reasoning in coding agents. Not run on real hardware by Summon yet.

- **`qwen4obl` gets an MTP draft:** the stock Qwen4 MTP head (ggml-org Q8_0, 1.9 GB, pinned rev 06c1bf2) as a separate draft file, since the abliterated GGUFs dropped theirs. Community-tested with this abliteration: 61.9% acceptance, decode 12.7-17.6 -> 24.8-31.7 tok/s (RTX 4090). Counted in the VRAM fit; fits are unchanged (A6000: Q8_0 at 128K).

- **Qwen3.8 27B NVFP4-QAD** (`qwen38nvfp4`, NVIDIA Open Model Agreement): NVIDIA's quantization-aware distillation of Qwen3.8 27B into NVFP4, near-BF16 quality at ~4.5 bits. NVIDIA ships ModelOpt safetensors for vLLM/SGLang only; llama.cpp b12973's converter keeps NVFP4 tensors as-is, so Summon converts it once on the machine in `ghcr.io/ggml-org/llama.cpp:full-b12973` (pinned revision; text only; MTP layer kept; FP8 layers to Q8_0). In-file MTP draft. ~31 GB at 128K.
- **Blackwell FP4 lane:** Summon reads the GPU's compute capability. On Blackwell (10.x/12.x) FP4 models show "FP4-native here" and one that reaches 128K is pre-selected; elsewhere they show "No FP4 cores here: slower". Only quantization-aware FP4 builds are carried. `SUMMON_CC` previews a card.
- **Text only, by design** (README): no vision projectors are loaded; OCR/vision belong in a separate step.
- Catalog: `LC_CONVERT` (convert an HF checkpoint once when no GGUF exists) and `LC_FP4`. Uninstall also removes the converter image.

- **Qwen4 35B-A3B** (`qwen4`, Qwen, Apache-2.0): stock Qwen4, Artificial Analysis Intelligence Index 25, the top open model under 150B. unsloth's GGUFs (pinned rev 400b911, UD-Q8_K_XL down to UD-Q2_K_XL), llama.cpp b12973. Their part 2 is exactly the per-layer n-gram table, which stays in system RAM (`-ot per_layer_token_embd=CPU`), so the VRAM fit uses its exact size per quant. The MTP layer is in the file: draft on by default. Card thinking-mode sampling (1.0 / 0.95 / top-k 20). Fits: 48 GB+ cards UD-Q8_K_XL at 128K (~45 GB); 24 GB cards UD-Q3_K_XL at 128K, or UD-Q5_K_XL with experts in RAM.
- Catalog: per-quant split GGUFs in their own folders (`LC_QPARTS`, `LC_QDIR`) and exact host-memory bytes per quant (`LC_HOST_BYTES`); the experts-in-RAM check now counts host-kept tables too.
- **Fix: Ollama's own installer service is stopped.** `ollama.com/install.sh` enables and starts its own `ollama` unit (and nohups a server where there is no systemd). That second server answered on 11434 with neither the API key nor the IP lock, held VRAM Summon had counted as free, and came back on every reboot. `stop_ollama()` now disables/stops it (and kills a non-systemd one) before `summon-ollama` starts, so switching engines really frees the GPU.
- **Fix: `--auto` / `GO=1` no longer picks an opt-in model.** When no curated Ollama row fit, the default fell through to the first *offered* row, which can be a community / uncensored build — `GO=1 ./summon.sh ollama` on a 16 GB card pulled an abliterated 8B with no prompt. Rows ranked `-` are never pre-selected now; without a menu the run stops and names the row to pass via `ONLY=`.
- **Fix: a failed size lookup no longer reads as "too big for your card".** Registry lookups are bounded (`--max-time 20 --retry 2`); a failure says how many sizes couldn't be fetched, those rows show `size unknown` instead of a made-up `~5G@64K`, and the "nothing fits" messages point at the lookup.
- **Fix: a NAT'd SSH address no longer leaves the port open.** When the SSH session comes from a private address (provider NAT), an IP lock can't tell clients apart, and `lock_port` used to warn and continue — leaving Ollama listening on `0.0.0.0` with no key. It now stops and offers the three ways forward (`TUNNEL=1`, `ALLOW_IP=<public IP>`, or `ALLOW_IP=any` on purpose).
- **Fix: `--lock PORT` refuses a port the container isn't publishing.** A published container port skips `INPUT`, so locking a different port quietly did nothing; it now says which port is serving and exits. A running Ollama server on another port gets a note instead.
- **Fix: `--uninstall` no longer sizes the current directory.** With no model folder present, `du -shc` (no operands) summed the working directory, so the confirmation prompt offered to delete "(none) (~4.9M)". The size is now shown only when there is something to measure.
- **Fix: failed downloads and installs say so.** `curl … | sh` for Ollama's installer, and `curl … | gpg` / `curl … | sed` for NVIDIA's container-toolkit key and apt list, ran an empty file and exited 0 when the download failed (no `pipefail` here); they now download first, check, and stop with the reason. `apt_get` re-runs a failed `apt-get` with its output instead of dying silently under `set -e`.
- **Fix: `--help` and the rerun hints work when the script is piped.** They used `$0`, which is `bash` for `curl … | bash` (`sed: can't read bash`, and hints like `bash ornith9b 20001`). They now use the running file, or `~/.summon/summon.sh` (where `install.sh` puts it), with a compact usage block when there is no file to read.
- **Fix: `--connect` reads the state file instead of sourcing it.** A truncated or hand-edited `~/.summon/connect.env` used to run its contents and die with `27B: command not found`; it now names the bad file and tells you to delete it.
- **Fix: the out-of-VRAM hint named the port but not the model** (`CTX=65536 ./summon.sh 20001` reopened the wizard instead of restarting that model). It now includes the model id.

- **Qwen4 35B-A3B OBLITERATED** (`qwen4obl`, OBLITERATUS, Apache-2.0): abliterated Qwen4 MoE (35B, 3B active, 1M context), via dmognie's GGUFs (Q8_0/Q6_K/Q4_K_M, pinned revision). Qwen4 needs llama.cpp >= b12969, so it runs on `server-cuda-b12973` (flags and spec types audited); everything else stays on b12429. Its per-layer n-gram embedding table (37-43% of each file) stays in system RAM (`-ot per_layer_token_embd=CPU`): Q8_0 at 128K needs ~41 GB VRAM; 24 GB cards run Q4_K_M with experts in RAM (~64 GB RAM). Card sampling (0.7 / 0.95 / min-p 0.08), thinking on. No draft: the GGUFs dropped the MTP block. Vendor benchmarks only.
- **Fix: Inkling 2 Mini (`inklingmini`) failed to load** ("unknown model architecture: 'inkling2_loop'", found on an A100). ggml-org's GGUFs use the loop architecture, which llama.cpp only loads from b12600 on. Inkling now runs on its own image, `server-cuda-b12602` (the first published one with it; every Summon flag and speculative type checked against its source); all other models stay on the tested b12429. Its cache estimate was also half the real size: the loop build gives each repeated pass its own cache slots, so it's 8 global slots, 32 KB/token (was 16 KB). The VRAM fit now reflects that.
- **Inkling 2 Mini on Ollama** (`robit/inkling-2-mini:orin-iq4-xs`, community row 17, opt-in): bartowski's IQ4_XS language GGUF + the BF16 vision projector (15.0 GB), with Ollama's native `inkling2` renderer/parser for tool calls and thinking. Needs Ollama >= 0.40.18. Sized conservatively (every looped pass assumed to keep its own cache: 32 KB/token + 256 MB): ~20 GB at 128K, so it fits 24 GB cards; too big for 16 GB. The `inklingmini` llama.cpp row (DSpark draft, 1M context) stays the faster option.
- **Fix: models that ship their own `num_ctx`** (Inkling's Ollama build bakes in 8K, which overrode Summon's 128K server default) now get the context Summon sized for the card. Failed Ollama pulls suggest updating Ollama instead of exiting silently.

- **Inkling 2 Mini** (`inklingmini`, Thinking Machines Lab, Apache-2.0): the first open looped transformer — 26.4B MoE, 3.4B active but the middle 12 layers run 3x (~5.4B effective compute per token). ggml-org GGUFs (Q8_0, IQ4_NL); unsloth's DSpark drafter wired as a draft model (KV estimated, acceptance unmeasured). Vendor: SWE-bench Verified 79.2, TB 2.1 71.6, BrowseComp 79.0 — top of its weight class. 1M context; tiny KV (4 global layers, 16 KB/token + 84 MB sliding window). Card warnings honored: reasoning loops (cap output) and destructive-action risk (sandbox it).

- **DaisyRose 27B** (`daisyrose`, RadixArk, Apache-2.0): Qwen3.8-27B post-trained with RL only on ~1,200 long-horizon agent tasks — vendor: Terminal-Bench 4.1 5.6 → 12.0, SWE Bench Pro v2 94.7. Official single-file GGUFs (Q8_0 down to Q2_K_XL); the GGUF header carries `nextn_predict_layers=1`, so the MTP layer ships in-file (draft wired, acceptance on the RL tune unmeasured). 256K context, 64 KB/token KV. Vision (mmproj) not loaded — text only.

- **Granite 4.2 30B** (`granite42`, ibm-granite, Apache-2.0): dense 30B reasoning model, official IBM GGUFs (Q8_0 down to Q3_K_M). Vendor: SWE-bench Verified 57.0, AIME25 89.17, RULER 128K 81.38. Native 128K context (no rope scaling — the 512K extension is a separate artifact); heavy KV: 256 KB/token at f16, so 128K wants q8_0 cache or a 48 GB card.

- **Ternary Bonsai 2.5 27B** (`bonsai25`, prism-ml, Apache-2.0): the agentic release of Bonsai 27B — same ternary Qwen3.8-27B weights (7.7 GB, `Q2_0-mtp`, stock llama.cpp b11556+) plus an in-file MTP head (vendor: 1.5-1.8x faster decode, FP16-level tool calling, SWE-bench Verified 75.6). 256K on a 24 GB card, 128K on 16 GB.

- **Four CPU-friendly models added to the Ollama menu** (fits a RAM-only box, e.g. 6-core Xeon + 27 GB RAM): gpt-oss 20B (rank 7, ~24 KB/token KV thanks to sliding-window attention — the fastest quality option on CPU), Qwen3 30B-A3B (rank 8, 3B active params), Phi-4 14B (rank 9) and Qwen2.5 14B (rank 10). Ranked below the GPU-first models so 24 GB+ cards keep their current recommendations.

- **Ternary Bonsai 2 27B** (`bonsai27b`, prism-ml, Apache-2.0): Qwen3.8 27B in ternary weights, 7.6 GB. Uses the `Q2_0` file, which runs on stock llama.cpp (b11556+); the smaller `PQ2_0`/`PTQ1_0` files still need PrismML's fork. 256K on a 24 GB card, 128K on 16 GB. No MTP layer, so n-gram drafts only. Tested on an A100 80GB: install, tool-call test, 24/24 coherence, needle recall.
- `tools/bench.py`: speed and coherence benchmark for any Summon server.
- **Model menu shows each model's longest context** on this machine (`max 384K`), so contexts past 128K are visible before the context step.
- **Just go:** `./summon.sh --auto` (or `GO=1`) asks nothing: the recommended model, context and weights for the machine, port 20001.
- **`./summon.sh status`:** engine, model, context, port, health, last decode speed, HTTPS URL and GPU memory in one screen.
- **Ollama survives reboots:** it runs as the `summon-ollama` systemd service (starts on boot, re-applies the IP lock). No systemd (many pod containers): the old `screen` session, and Summon says so.
- **Plainer wording:** tagline "Your GPU. Your model. Your API."; the banner drops the stars and the "summoning" line; menus ask "Which model do you want to run?". Screenshots and the hero image regenerated.
- **Context limits:** the context menu now goes past 256K for models trained further (Nanbeige 4.3: 512K, DeepSeek V4.1 Flash: 1M), shown only when they fit. `CTX=` above a model's trained context (read from its GGUF) is refused instead of silently degrading it.
- **"What should I rent?"** table on the site and in the README: Lium's prices for 24, 48 and 96 GB cards and what Summon runs on each.

## v1.2.0 (2026-11-20)

- Docs site, terminal UI (banner + whiptail theme) and all screenshots restyled: enterprise slate/blue theme (replaces purple).
- **Logic-precision fixes (full-script audit).**
  - `--lock` works with no server running (Ollama's screen session dies on a reboot): `./summon.sh --lock PORT` defaults to host mode; a llama.cpp container on that port still locks via DOCKER-USER. `--dry-run --lock` now previews instead of locking.
  - `ENGINE=ollama` on a card where no Ollama model fits now errors out instead of silently running a llama.cpp model; Ollama also never starts with zero models.
  - DSpark no longer receives `--spec-ngram-mod-*` flags (its makers measured no gain from them).
  - The host-RAM prompt cache is half the RAM left after the MoE experts, never negative, with no fixed 8 GB floor (which could exceed free RAM after the expert deduction).
  - Leading-zero ports (`08001`) are accepted and normalized; `read` in the plain-text menu/confirm fallbacks no longer dies under `set -e` on piped stdin.
  - Small: menu descriptions live in the model definitions (`LC_BLURB`, can't drift from the id list), the Ollama plan prints the recommendation, the "locked" access line falls back to `SSH_CONNECTION`, the speed-reference quant falls back to the first quant's size, `/tmp/Modelfile.ctx` is removed after use, the EXIT trap is append-only, and the busy-port error shows the listening address (`ss -ltn`).
- **API keys instead of IP locking (llama.cpp).** A key is generated once, kept in the data folder across reruns and model switches, and passed to llama-server as a file (`--api-key-file`, so it never shows in `docker inspect`). Rented pods no longer break when your IP changes or the provider NATs traffic. `API_KEY=...` sets your own, `API_KEY=none` restores IP locking, `--new-key` rotates it, `ALLOW_IP` adds a firewall on top. Ollama models keep the IP lock (Ollama has no keys).
- **`TUNNEL=1`:** a free public HTTPS URL through a Cloudflare quick tunnel (`cloudflare/cloudflared:2026.11.1`). The raw port then only listens on 127.0.0.1. Cursor needs this.
- **Connect your tools.** The Done screen prints llama-server's browser chat page, the key, and copy-paste setup for Hermes Agent, pi, opencode, OpenClaw and Cursor with the real URL, model, key and context filled in. `./summon.sh --connect` prints it again (it also picks up a restarted tunnel's new URL).
- The tool-call test sends the key; the public address is detected via api.ipify.org (`PUBLIC_HOST=...` overrides).

- **OBLITERATUS models (uncensored abliterations, published Aug-Nov 2026).** Listed last, so they are never pre-selected:
  - llama.cpp: Qwen3.8 27B OBLITERATED (V3), Ornith 1.5 9B OBLITERATED, feyospace-s1 OBLITERATED (cybersecurity ~28B, mradermacher's GGUFs). All three use their built-in MTP layer.
  - Ollama (opt-in Hugging Face rows): Llama 3.1 8B Lexi V2 OBLITERATED, Qwen3 4B structured-output stage A OBLITERATED.
  - Qwen3.8 27B OBLITERATED's GGUFs ship a template without tool support, so Summon serves Qwen3.8's official template (pinned revision, sha256-checked) with thinking off and the card's repetition penalty 1.15.
  - DeepSeek V4.1 Flash OBLITERATED (748B MoE, HumanjavaEnterprises' 2.66-bit GGUF, 237 GB in 26 files): routed experts in RAM with a GPU expert cache, the 103 GB Engram table read from disk, the official template for DSML tool calls, and unsloth's DSpark drafter when it fits. Offered on a 96 GB card with ~130 GB free RAM, or ~160 GB of VRAM across cards (all on the GPUs).
  - Not added: Mistral 7B v0.3 (base model, no chat), GLM-4 9B chat (its GGUF lost the 128K RoPE scaling), Qwen3.8 27B E03 (already here via `robit/` builds; OBLITERATUS ships no GGUF).
- **The menu shows only models that fit** this machine (VRAM, and RAM for experts-in-RAM). The rest are listed in one line instead of as `TOO BIG` rows.
- llama.cpp catalog: per-model chat template override (`LC_TEMPLATE`), extra server arguments (`LC_ARGS`), file-name separator (`LC_FILE_SEP`), split GGUFs (`LC_PARTS`, every part verified, disk checked up front), weights kept on host/disk (`LC_HOST_PCT`) and DSpark drafters.
- Fix: with experts in RAM, the host-RAM prompt cache no longer counts the RAM the experts will use.
- `SUMMON_GPU="H100:81559:2"` previews multi-GPU machines in dry runs.

## v1.1.0 (2026-11-19)

- **Draft models (speculative decoding).** Each llama.cpp model gets its draft, combined with n-gram drafts:
  - Qwen3.8 27B pi: Qwen3.8's MTP head (ggml-org's separate file, 3 GB). Measured on base Qwen3.8 27B: +60% decode on an RTX 3090, 1.9x on code.
  - Ornith 1.5 35B / 9B: the MTP layer built into the model file, no extra download.
  - ThinkingCap Qwen3.8 27B (new on llama.cpp; the Ollama row stays): its built-in MTP layer, `--spec-draft-n-max 3` as its makers serve it (~1.3x measured on Q4_K_M). It thinks ~37% less than Qwen3.8, so the gains multiply. PolyForm Small Business licence; listed last, so it's never the default.
  - Nanbeige 4.3 33B: the Nanbeige4.1-3B draft model, padded once at install to the 33B's vocabulary (pad_draft.py, MIT, run in a throwaway container). Community-measured: ~70% faster decoding, ~3x faster tool calls.
  - The VRAM fit counts every draft. A draft that costs nothing is on by default; one that would lower the weights (Nanbeige's 3B on a 48 GB card: Q4_K_M instead of Q6_K at 128K) is asked about, with "No" pre-selected. `DRAFT=on|off` decides up front, `SPEC=off` turns all speculation off.
- **MoE experts in system RAM.** Mixture-of-experts models that don't fit VRAM run with their routed experts in RAM and the hot ones cached on the GPU (`--cpu-moe` + `--moe-cache-mib`, which llama.cpp leaves off by default). Ornith 1.5 35B now runs on a 24 GB card (Q6_K at 128K with ~30 GB free RAM). Offered only when the GPU cache holds >= 60% of the experts; shown as `+RAM`; never pre-selected.
- **Accuracy fix:** speculative decoding was described as lossless. Quality holds on average, but outputs aren't bit-identical (batched verification changes float rounding); docs and messages now say so.
- Dry runs can preview another machine's RAM: `SUMMON_RAM=65536`.
- llama.cpp models serve Prometheus metrics at `/metrics` (`--metrics`): tokens/s, draft acceptance, cache use. Same port and access rules as the API.

## v1.0.1 (2026-11-19)

- **One menu for every model.** llama.cpp and Ollama models share a single list, grouped under engine headers, with a description from each model's card and what fits on your card (weights ~VRAM@context, or TOO BIG). It fits on one screen; short terminals get a compact list.
- **The port is the last question**, after the model, context and weights.
- **New models:** Qwen3.8 27B pi (Qwen3.8 27B + harness-hub's pi-adapted LoRA, on llama.cpp) and `robit/qwen3.8-27b-e03-pi-adapted` (Ollama, Q8_0).
- **LoRA support** in the llama.cpp catalog: adapters are downloaded, verified and counted in the VRAM fit like the weights.
- Community and Hugging Face Ollama models are opt-in; `ONLY=1,3` pulls several Ollama models without the menu.
- `--version`; the version shows in the banner and the menu title.
- Fixes: menus no longer break on labels starting with `-`; prompts fall back to defaults when there is no terminal (e.g. `curl | bash` without a tty); dry runs flag Ollama models that don't fit.

## v1.0.0 (2026-11-18)

First public release: one-command setup for Nanbeige 4.3 33B, Ornith 1.5 35B/9B (llama.cpp) and a ranked Ollama list; dry runs, local/locked access, Linux and Windows (WSL 2) one-line installers, GitHub Pages site.
