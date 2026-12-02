# bonsai-stack

`llama-server` launcher for **Bonsai 2.5 27B** ternary GGUF
([prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF))
on an RTX 4090, via Docker. Companion to `gguf-stack` (stock llama.cpp) and
`ninfer-stack`.

- `serve-bonsai.sh` — profiles max/duo256/duo200/trio256/trio200/duo128/quad128/penta128/hexa128/octo64/vision, VRAM pre-flight gate
- `Dockerfile` — PrismML llama.cpp fork build (CUDA sm_89), labelled `org.prismml.ternary`
- `llama.cpp/` — PrismML fork submodule at `prism-b12232-f702476` + 30 commits (`43f31f4`, the gitlink is the pin)
- `models/` — local `.gguf` artifacts (git-ignored)

## Why a separate stack

The ternary packs (`PTQ1_0` at 1.76 bpw, `PQ2_0` at 2.13 bpw) are
Prism-private ggml types. Stock llama.cpp rejects them — and silently
mis-loads legacy `Q2_0`, emitting garbage. The launcher refuses any image
without the `org.prismml.ternary` label (exit 4).

## Profiles

Ternary weights are ~6.23 GB (MTP head included) instead of the Qwen3.8
IQ3_S ~11 GB, so the
slot quota doubles at the same 24 GB card budget:

| profile | slots | ctx/slot | total ctx | KV | est. VRAM | measured |
|---|---|---|---|---|---|---|
| `max` | 1 | 262144 | 256K | q4_0 | ~11.6 GiB | 12.2 GiB (+mmproj) |
| `duo256` | 2 | 262144 | 512K | q4_0 | ~16.2 GiB | — |
| `duo200` | 2 | 204800 | 400K | q4_0 | ~14.5 GiB | 17.4 GiB (+MTP), 6.6 GiB free |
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
`MODEL_ROUTER_MIN_HEADROOM_MIB` free (default **2048**; `--min-headroom` overrides);
it warns below the 4 GiB ideal. That means `trio256` and `hexa128` are
rejected by default — they fit the card but leave ~1.2 GiB, so they need
`--min-headroom 1024` or `MODEL_ROUTER_NO_VRAM_CHECK=1` to be used deliberately.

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

At long context the `43f31f4` pin (GQA-6 prefill FA + PTQ1_0 L2 prefetch) is
what moves the needle. Cold 111K-token prompt, three runs: **2.10k tok/s
(52.7-53.0 s) on `duo200`** and 2.15k tok/s (51.7 s) on `max`, against
1.79k tok/s (62.0 s) on the `prism-b12128` image — about +17%. A 205K-token
prompt on `max` prefills at 1.64k tok/s (125 s). Decode holds: 115-116 tok/s
at 111K on `duo200`, 121 tok/s on `max`, and 98-102 tok/s at 205K on `max`.
MTP acceptance on prose at that depth is 0.44-0.58, above the older image's
~0.32. The new CUDA kernels cost nothing in VRAM: post-boot free memory is
unchanged (10.1 GiB on `max`, 6.5 GiB on `duo200`, 12.8 GiB on `vision`).


## MTP (speculative decoding)

The 2.5 pack carries its own nextn head (`blk.64.nextn.*`), so `--spec-type
draft-mtp` drafts with the same file — no `-md` and no second weights file.
The launcher applies the 4090 preset from the model card
(`--spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0`, which
overrides the fork's `n-max 2` default for draft-mtp on CUDA) and disables
`--min-p` (the card samples at `min_p 0`; llama.cpp defaults to 0.05).

On the tiers where MTP is on, the launcher also sets
`LLAMA_MTP_PREFILL_LEAN=1` (Prism b12220+), which runs the draft head's held
batch while the target batch computes instead of serializing the two. It is
read with `getenv()` inside the container, so `serve-bonsai.sh` forwards it
explicitly with `docker run -e`; `LLAMA_MTP_PREFILL_LEAN=0` opts out.
`GGML_CUDA_PREFILL_OPT` is forwarded the same way when set on the host, but is
left unset by default until it is measured on Ada.

Everything else the b12232 line added stays off until it has a measured win
here: `--checkpoint-every-nt` (default 0 — extra checkpoints cost slot-file
space and there is no divergent-tool-output case measured yet),
`--spec-draft-window` (0 = full draft history; the draft context is ~437 MiB
per slot and the tightest MTP tier still leaves 6.5 GiB free), `pq2_0m`
(`q4_0` KV; 2-bit KV trades quality for memory we do not need), and
`GGML_CUDA_PREFILL_OPT` (unset; the +17% prefill above comes from the default
kernels).

MTP gives every slot its own draft context, which costs 0.8-1.2 GiB per slot
(~+2 to +6 GiB per profile). The VRAM pre-flight estimate above does not model
it, so `MODEL_ROUTER_BONSAI_MTP=auto` (the default) is the measured set that
still leaves the 2 GiB reserve on the RTX 4090: `max`, `duo256`, `duo128`,
`quad128` and `vision`. `on`/`off` override; forcing `on` elsewhere warns and
can run the card out of VRAM.

| profile | free VRAM with MTP | decode with | without |
|---|---|---|---|
| max (1×256K) | 10.3 GiB | 138 t/s | 103 t/s |
| duo256 (2×256K) | 4.2 GiB | 123 t/s | — |
| duo200 (2×200K) | 6.6 GiB | 130 t/s | — |
| duo128 (2×128K) | 9.8 GiB | 126 t/s | 102 t/s |
| quad128 (4×128K) | 3.1 GiB | 130 t/s | 104 t/s |
| vision (1×64K) | 12.8 GiB | 135 t/s | 104 t/s |
| trio200 (3×200K) | 1.6 GiB — off | 141 t/s | 101 t/s |
| octo64 (8×64K) | 0.8 GiB — off | 122 t/s | 104 t/s |
| trio256 / penta128 / hexa128 | OOM at load — off | — | 102-104 t/s |

PrismML's 214.6 t/s (against 113.3 without) is the card's own benchmark;
here, at the launcher's sampling (`temp 1.0`), draft acceptance settles around
0.32 on prose, so the real gain is ~+20-30% at temp 1.0 and ~2x at temp 0
(acceptance ~0.59 on code).

## Setup

```bash
# 1. runtime image, built from the pinned fork submodule (no network, no /tmp)
git submodule update --init --recursive          # inside the model-router clone
docker build -f Dockerfile \
    --build-arg PRISM_TAG="$(git -C llama.cpp describe --tags)" \
    -t bonsai-llama-4090:sm89 .

# 2. ternary weights (6.23 GB, MTP head included, + 0.63 GB mmproj)
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF \
    Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
    Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf --local-dir models
```

## Runtime pin

The submodule gitlink points at **`43f31f4`** (2026-11-26), 30 commits after
the release tag **`prism-b12232-f702476`**: `git -C llama.cpp describe --tags`
prints `prism-b12232-f702476-30-g43f31f400`. That head is where the PTQ1_0
L2 prefetch for Ada (the 4090), the GQA-6 prefill flash-attention path and the
`pq2_0m` CUDA kernels landed. The image label `org.prismml.tag` and `--version`
(`commit 43f31f4`) trace the running container back to it.

The build therefore passes `PRISM_TAG` explicitly with `describe --tags`
(no `--exact-match`): that flag fails on a commit that is not itself a tag, and
the Dockerfile only stamps the string for provenance — the gitlink is still the
build input.

The pre-upgrade image is kept as **`bonsai-llama-4090:sm89-prev`**
(`prism-b12128-d7b2896`, image `99e530fb`); `docker tag` it back to `:sm89` to
roll back the runtime without touching the gitlinks.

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
