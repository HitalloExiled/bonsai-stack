# bonsai-stack

`llama-server` launcher for **Bonsai 2 27B** ternary GGUF
([prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf))
on an RTX 4090, via Docker. Companion to `gguf-stack` (stock llama.cpp).

- `serve-bonsai.sh` — profiles max/duo256/trio256/duo128/quad128/penta128/hexa128/octo64/vision, VRAM pre-flight gate
- `Dockerfile` — PrismML llama.cpp fork build (CUDA sm_89), labelled `org.prismml.ternary`
- `llama.cpp/` — PrismML fork submodule, tagged `prism-b12128-d7b2896` (the gitlink is the pin)
- `models/` — local `.gguf` artifacts (git-ignored)

## Why a separate stack

The ternary packs (`PTQ1_0` at 1.75 bpw, `PQ2_0` at 2.13 bpw) are
Prism-private ggml types. Stock llama.cpp rejects them — and silently
mis-loads legacy `Q2_0`, emitting garbage. The current group-64 `Q2_0` file is
stock-compatible from b11556; the launcher still refuses any image without the
`org.prismml.ternary` label (exit 4) unless `--allow-stock` is given with a
`Q2_0` model. The default remains the fork.

## Packing A/B (2026-11-16)

Compared the three Bonsai packings on the RTX 4090 with the same `bonsai-max`
profile (262144 ctx, q4_0 KV) and the same 3.8K-token prompt / 128 generated
tokens. Servers were started directly by `serve-bonsai.sh`; the stock image is
`ghcr.io/ggml-org/llama.cpp:server-cuda-b12375` (v1.0.0). `--model-file` and
`--allow-stock` (Q2_0 only) are the A/B overrides; the defaults are unchanged.

| packing | engine | VRAM (loaded) | prefill 3.8K | decode | tool call | slot save/restore |
|---|---|---:|---:|---:|---|---|
| `PTQ1_0` | fork `prism-b12128` | 12,394 MiB | 2,930 t/s | **99.7 t/s** | valid | 200/200, `cache_n` 3,804 |
| `PQ2_0` | fork `prism-b12128` | 13,511 MiB | 2,960 t/s | 85.4 t/s | valid | 200/200, `cache_n` 3,804 |
| `Q2_0` | stock b12375 (v1.0.0) | 14,883 MiB | 3,013 t/s | 74.8 t/s | valid | 200/200, `cache_n` 3,804 |

The older 4090 benchmark's ~2x PQ2_0 prefill did not reproduce on b12128: the
fork's newer PTQ1_0 CUDA kernels closed the gap, and PTQ1_0 also decodes faster
with the smallest footprint. Q2_0 on stock adds ~2.5 GiB (the stock image
overhead is ~1.4 GiB above the launcher estimate) and loses ~25% decode; that
overhead also pushes `trio256` (~22.4 + overhead) and `hexa128` (~22.8 +
overhead) beyond the 24 GB card. The full VRAM matrix is in the A/B run output.

**Decision: keep PTQ1_0; do not change the default.** The other packings remain
available for future re-tests via `--model-file` plus
`MODEL_ROUTER_BONSAI_IMAGE`.

## Profiles

Ternary weights are ~5.95 GB instead of the Qwen3.8 IQ3_S ~11 GB, so the
slot quota doubles at the same 24 GB card budget:

| profile | slots | ctx/slot | total ctx | KV | est. VRAM | measured |
|---|---|---|---|---|---|---|
| `max` | 1 | 262144 | 256K | q4_0 | ~11.6 GiB | 12.2 GiB (+mmproj) |
| `duo256` | 2 | 262144 | 512K | q4_0 | ~16.2 GiB | — |
| `trio256` | 3 | 262144 | 768K | q4_0 | ~20.9 GiB | 21.0 GiB (+mmproj) |
| `trio200` | 3 | 204800 | 600K | q4_0 | ~18.5 GiB | 18.0 GiB (+mmproj), 3.9 GiB free |
| `duo128` | 2 | 131072 | 256K | q4_0 | ~11.7 GiB | — |
| `quad128` | 4 | 131072 | 512K | q4_0 | ~16.5 GiB | 16.5 GiB |
| `penta128` | 5 | 131072 | 640K | q4_0 | ~19.4 GiB | 18.8 GiB (+mmproj) |
| `hexa128` | 6 | 131072 | 768K | q4_0 | ~21.2 GiB | 21.2 GiB (+mmproj) |
| `octo64` | 8 | 65536 | 512K | q4_0 | ~17.0 GiB | 17.0 GiB |
| `vision` | 1 | 65536 | 64K + mmproj | q8_0 | ~9.8 GiB | — |

`quad128` is 2x the `gguf-duo128` quota; `octo64` is 2x the `gguf-quad` quota.
Measured on the RTX 4090 (`nvidia-smi` after boot): the launcher estimate is
within ~1% of the real footprint. Concurrency verified with
`scripts/parallel-probe.py`: 4/4 and 8/8 slots busy simultaneously, ~68-83
tok/s per stream at 4-way.

### Maximum parallelism on the 24 GB card

The `qwen35` backbone is hybrid: only 16 of 64 layers carry attention KV
(`full_attention_interval=4`), so a q4_0 token costs **18 MiB/1k** rather than
the 28 MiB/1k of a dense 27B. That is why the ternary tiers can hold more than
the GGUF stack at the same quality.

Measured container footprint (booted alone, `nvidia-smi` after healthy):

| profile | slots × ctx | total ctx | container | GPU free |
|---|---|---|---|---|
| `max` + mmproj | 1 × 256K | 256K | 12.2 GiB | ~10.8 GiB |
| `trio200` + mmproj | 3 × 200K | 600K | 18.0 GiB | ~3.9 GiB |
| `penta128` + mmproj | 5 × 128K | 640K | 18.8 GiB | ~3.6 GiB |
| `trio256` + mmproj | 3 × 256K | 768K | 21.0 GiB | ~1.3 GiB |
| `hexa128` + mmproj | 6 × 128K | 768K | 21.2 GiB | ~1.1 GiB |

The frontier at full windows:

| slots × ctx | KV | total | fits 24.5 GiB |
|---|---|---|---|
| 2 × 256K | 9.0 GiB | ~16.3 GiB | yes, ~6 GiB spare |
| 3 × 192K | 10.1 GiB | ~17.2 GiB | yes, ~4.3 GiB spare |
| **3 × 200K** | **10.5 GiB** | **~18.0 GiB** | **yes, ~3.9 GiB spare** |
| **3 × 256K** | **13.5 GiB** | **~21.0 GiB** | **yes, ~1.3 GiB spare** |
| 4 × 256K | 18.0 GiB | ~25.6 GiB | no |
| 5 × 128K | 11.3 GiB | 18.8 GiB | yes, ~3.6 GiB spare |
| **6 × 128K** | **13.5 GiB** | **21.2 GiB** | **yes, ~1.1 GiB spare** |
| 7 × 128K | 15.8 GiB | ~23.6 GiB | no (with the desktop) |

The launcher now refuses to start a profile that would leave less than
`NINFER_MIN_HEADROOM_MIB` free (default **2048**; `--min-headroom` overrides);
it warns below the 4 GiB ideal. That means `trio256` and `hexa128` are
rejected by default — they fit the card but leave ~1.2 GiB, so they need
`--min-headroom 1024` or `NINFER_NO_VRAM_CHECK=1` to be used deliberately.

`trio200` is the 3-slot sweet spot for a 2-4 GiB reserve: three concurrent
200K sessions at ~3.9 GiB free, verified with 3/3 streams and 3 × 8K-token
concurrent prefills (peak 20,278 MiB). The 202.8K-token prompts seen earlier
fit a 204800 window with only ~2K tokens to spare; sessions that need more
output headroom should use `duo256` (2 × 256K, ~6 GiB free) or accept the
thinner `trio256` margin. `penta128` gives 5 slots but only ~3.6 GiB free.

Prefill is not a Bonsai penalty: 3.2k tok/s at an 11.4k-token prompt on
`quad128`, against 3.1k tok/s for the Qwen3.8 27B IQ3_S GGUF on the same card.
Small prompts look slower only because of the fixed ~100 ms first-batch cost
(~850 tok/s at 91 tokens), which the GGUF stack pays identically. Slot count
does not change prefill (`max` 3.2k vs `quad128` 3.2k).


## Setup

```bash
# 1. runtime image, built from the pinned fork submodule (no network, no /tmp)
git submodule update --init --recursive          # inside the model-router clone
docker build -f Dockerfile \
    --build-arg PRISM_TAG="$(git -C llama.cpp describe --tags --exact-match)" \
    -t bonsai-llama-4090:sm89 .

# 2. ternary weights (5.95 GB + 0.63 GB mmproj)
hf download prism-ml/Ternary-Bonsai-2-27B-gguf \
    Ternary-Bonsai-2-27B-PTQ1_0.gguf \
    Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf --local-dir models
```

## Runtime pin

The submodule gitlink points at the PrismML release tag
**`prism-b10831-9d9efea`** (2026-10-29, `9d9efea`), the newest `prism-b*`
build. `git -C llama.cpp describe --tags --exact-match` prints it, and `--version`
reports `commit 9d9efea`, so the running container can be traced back to the tag.

The `stable` / `v0.0.1-prism` (2026-03-02) and `v0.0.2-prism` (2026-03-18) tags
are older than the PTQ1_0 pack: `v0.0.2-prism` does not even contain
`GGML_TYPE_PTQ1_0`, so it cannot load this model. The `prism-b*` tags are the
actual release line.

`llama.cpp/` is a submodule of this stack; **its gitlink is the pin**. Restore
it with `git submodule update --init --recursive` and the image rebuilds from
the exact same tree, offline. To move the pin, check out another `prism-b*`
tag inside `llama.cpp`, rebuild, and commit the new gitlink — nothing else in
this repo stores a commit.

Run `./check.sh` to validate.
