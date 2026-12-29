# FITQ 2.0 Specification & Delta vs TensorFold v1.5.0

Grounded directly in:
- Published checkpoint: `cglab-org/Hy4.1-flash-FITQ2-3.05bpw`
- TensorFold v1.5.0 source (`ashhart/TensorFold`: `zig/src/core/fitq.zig`, `fitq_codes.zig`, `fitq2.zig`, `fitq2_codes.zig`, `fitq2_test.zig`, `zig/tests/fixtures/fitq2_golden/`)
- WarpGrid v0.12.3 reference (`cglab-public/warpgrid`: `src/fitq2_format.hpp`, `src/fitq2_loader.hpp`, `src/models/hy4_flash/fitq2_layout.hpp`, `src/rocm/quant_skeleton.hpp`, `src/models/hy4_flash/rocm/fitq2_tiles.hpp`, `src/models/hy4_flash/rocm/fitq2.hip`)

---

## 1. Checkpoint Overview (`Hy4.1-flash-FITQ2-3.05bpw`)

| Field | Value (Verified on Disk) |
|---|---|
| Architecture | `HYV4FlashForConditionalGeneration` (`model_type: "hy_v4_flash"`) |
| Quantization metadata (`config.json`) | `quant_method: "fitq2"`, `format: "FITQ"`, `version: 2`, `tile_order: "input_major"`, `rot_in: 128`, `rot_out: 1`, `effort: "balanced"`, `engram_quant: "int4_group128"`, `engram_group_size: 128`, `target_bpw: 3.05`, `avg_bpw: 3.1868`, `total_gib: 83.5824` |
| Safetensors shards | **53 shards**: `fitq2-00001.safetensors` .. `fitq2-00053.safetensors` (total **89,745,933,244 bytes = 83.5824 GiB**) |
| Total safetensors entries | **86,372** (`BF16`: 986, `F32`: 386, `U32`: 8, `U8`: 42,494, `F16`: 42,494, `I32`: 4) |
| Shard header `__metadata__` | `{"format": "fitq", "version": "2.0"}` on all 53 shards |
| Shard `data_offset` alignment | Multiple of 8 (not always 16 or 256; e.g., shard 0 = `520`, shard 39 = `368`, shard 14 = `9352`, shard 52 = `1272`) |
| Manifest file | `fitq_manifest.json` (**24,088,768 bytes**, **43,882** logical records: `42,490` `packed`, `1,384` `exact`, `8` `signs`) |
| Companion files | `config.json`, `generation_config.json`, `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`, `README.md`, `.gitattributes` |
| Target backends listed | `["cuda_sm_121a", "metal_4_0", "rocm_gfx1151"]` |

### Component Footprint (Verified Across All 53 Shards)

| Component | Safetensors Entries | Bytes | GiB | Notes |
|---|---:|---:|---:|---|
| Routed MoE experts (L1–L41 × 512) | 83,968 | 50,172,788,736 | 46.7271 | `gate_up_proj` + `down_proj` (`streams` + `s_row`) |
| Engram INT4 hash tables (L1, 11, 21, 31) | 8 | 33,000,320,800 | 30.7339 | 4× `qweight` (`U8`) + 4× `scales` (`F16`) |
| Text `self_attn` (42 layers) | 768 | 3,169,504,512 | 2.9518 | 6 packed `fq5` projections + norms/sinks/compressed indexer |
| Vision tower (`vit.*`, 27 layers) | 441 | 933,258,720 | 0.8692 | All exact `BF16` |
| `model.embed_tokens.weight.data` | 1 | 742,391,808 | 0.6914 | Exact `BF16` `[120832, 3072]` |
| DFly2.1 drafter (`model.dfly_layers.*`, 5 layers) | 136 | 535,473,360 | 0.4987 | 45 packed `fq4` projections + 46 exact `BF16` tensors |
| Dense MLP (L0) + `routed_expert_{up,down}_proj` | 294 | 386,919,424 | 0.3603 | Packed `fq4` + exact routers/norms |
| Shared experts (L1–L41) | 246 | 290,697,216 | 0.2707 | 123 packed `fq4` (`gate`/`up`/`down`) |
| `lm_head.weight` | 2 | 278,638,592 | 0.2595 | Packed `fq6` `[120832, 3072]` |
| Engram projections/norms/`lookup_table` | 160 | 191,131,424 | 0.1780 | Includes 4× `I32` `lookup_table` `[120818]` |
| iHC (`hc_attn_layer`, `hc_mlp_layer`, `hc_head`) | 255 | 33,230,132 | 0.0309 | Exact `F32` |
| Norms & misc | 85 | 522,240 | 0.0005 | Exact `BF16` |
| Shared sign tables (`fitq2.signs.b128.k*`) | 8 | 6,720 | 0.0000 | `U32` LSB-first sign masks |
| **Total (payload)** | **86,372** | **89,734,883,684** | **83.5721** | File total incl. headers = `83.5824 GiB` |

---

## 2. Exact `fitq_manifest.json` Schema (Published Checkpoint)

Top-level keys:
- `format`: `"FITQ"`
- `version`: `2`
- `tile_order`: `"input_major"`
- `meta`:
  - `shards`: array of 53 `{file, bytes, data_offset, sha256, group}` (groups: `global_embed`, `layer_000`..`layer_041` with 3 shards each for Engram layers `001`/`011`/`021`/`031`, `dfly`, `global_head`)
  - `required_features`: `[]`
  - `signature`, `weights_sha256`, `tensor_sha256`
  - `target_backends`: `["cuda_sm_121a", "metal_4_0", "rocm_gfx1151"]`
  - `recipe_model`: `"HY-4.1-Flash"`
  - `hardware_preset`: `"1x_128gb_unified"`
  - `effort`: `"balanced"`
  - `rot_in`: `128`
  - `eaq_eps`: `0.01`
  - `avg_bpw`: `3.1868`
  - `engram_quant`: `"int4_group128"`
  - `engram_group_size`: `128`
- `tensors`: map of 43,882 logical tensor names to one of 4 record shapes:
  1. **Packed** (42,490 records):
     `{kind: "packed", shape: [N, K], parts: {streams: "<name>.streams", s_row: "<name>.s_row"}, shard, layer, role, code, code_id, unit, effort: "balanced", tile_order: "input_major", rot_in: 128, rot_out: 1, sign_in: "fitq2.signs.b128.k<K>"}`
     - On disk: `.streams` is **`U8` rank 1** `[ (K/16)*(N/16)*W*4 ]` (little-endian `u32` words packed flat), `.s_row` is **`F16` rank 1** `[N]` (NOT `F32`!).
  2. **Exact** (1,380 records):
     `{kind: "exact", shape: [...], parts: {data: "<name>.data"}, shard, layer, role, dtype}` (`BF16`/`F16`/`F32`/`I32`/`U8`)
  3. **Exact Engram `qweight`** (4 records):
     Adds `engram_quant: "int4_group128"`, `engram_group_size: 96` (note: **96**, matching `head_dim = 96` -> `48` bytes/row, despite `meta.engram_group_size = 128`!).
  4. **Signs** (8 records):
     `{kind: "signs", shape: [K], parts: {bits: "<name>.bits"}, shard, layer: -1, role: "signs", n: K, block: 128}`

### Roles Present in `fitq_manifest.json`
- `packed`: `attn` (282), `linear` (100), `lm_head` (1), `moe_w2` (20,992), `moe_w3` (20,992), `shared_expert` (123)
- `exact`: `attn` (626), `embed` (5), `engram` (168), `linear` (335), `norm` (250)
- `signs`: `signs` (8)

---

## 3. Binary Layout & Trellis Code Math (15 Codes + `plain8`)

### Tile Ordering (`input_major`)
For a matrix of logical shape `[N, K]` (where `N % 16 == 0` and `K % 16 == 0`):
- Number of output tiles: `T_n = N / 16`
- Number of input tiles: `T_k = K / 16`
- Tile `(tn, tk)` is located at tile index `tk * T_n + tn`
- Each tile occupies `W` little-endian `u32` words (`4 * W` bytes):
  - Coarse ring: `W_c = (256 / V) * kS / 32 = (8 * kS) / V` `u32` words
  - Fine plane: `W_f = 8 * f_bits` `u32` words immediately after the coarse ring
  - Total: `W = W_c + W_f`
- Decoded 256 `u8` codes inside a tile are in **row-major 16×16 order**: `q[r * 16 + c]` for output row `r ∈ [0, 16)`, input col `c ∈ [0, 16)`.

### Shared Value-Function Multipliers (`phase = t & 3`)
```text
K0 = { 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 }
K1 = { 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 }
```

### Complete 15-Code Table (Identical Between TensorFold `fitq2_codes.zig` and WarpGrid `fitq2_format.hpp`)

| Code | `code_id` | bpw | Fam | `V` | `L` | `kS` | `f_bits` | `sc` | `delta` | `W_c` | `W_f` | `W` | `bytes/tile` | `centre` | `unit_bits` (FP32) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fq0p5` | 20050 | 0.50 | `v16_lin` | 16 | 32 | 8 | 0 | 1 | 0 | 4 | 0 | 4 | 16 | 1.5 | `0x3F40BFF2` |
| `fq0p75` | 20075 | 0.75 | `v16_tern` | 16 | 32 | 12 | 0 | 1 | 0 | 6 | 0 | 6 | 24 | 1.0 | `0x3FA43882` |
| `fq1` | 20100 | 1.00 | `u4_v8` | 8 | 32 | 8 | 0 | 1 | 0 | 8 | 0 | 8 | 32 | 7.5 | `0x3E56958A` |
| `fq1p25` | 20125 | 1.25 | `q2_v8` | 8 | 32 | 10 | 0 | 1 | 0 | 10 | 0 | 10 | 40 | 15.0 | `0x3E18AD25` |
| `fq1p5` | 20150 | 1.50 | `q2_v8` | 8 | 32 | 12 | 0 | 1 | 0 | 12 | 0 | 12 | 48 | 15.0 | `0x3E19EED5` |
| `fq1p75` | 20175 | 1.75 | `q2` | 4 | 32 | 7 | 0 | 1 | 0 | 14 | 0 | 14 | 56 | 15.0 | `0x3E24ED9B` |
| `fq2` | 2020 | 2.00 | `q3` | 4 | 32 | 8 | 0 | 1 | 0 | 16 | 0 | 16 | 64 | 22.5 | `0x3E004030` |
| `fq2p5` | 10325 | 2.50 | `q3` | 4 | 32 | 10 | 0 | 1 | 0 | 20 | 0 | 20 | 80 | 22.5 | `0x3E05617A` |
| `fq3` | 2030 | 3.00 | `q2` | 4 | 32 | 8 | 1 | 1 | 8 | 16 | 8 | 24 | 96 | 19.0 | `0x3E18A01C` |
| `fq3p5` | 10235 | 3.50 | `q2` | 4 | 24 | 6 | 2 | 1 | 4 | 12 | 16 | 28 | 112 | 21.0 | `0x3E14F4B8` |
| `fq4` | 4 | 4.00 | `q3` | 4 | 32 | 8 | 2 | 1 | 4 | 16 | 16 | 32 | 128 | 28.5 | `0x3DF62ACF` |
| `fq4p5` | 10345 | 4.50 | `q3` | 4 | 32 | 10 | 2 | 1 | 4 | 20 | 16 | 36 | 144 | 28.5 | `0x3DFCE181` |
| `fq5` | 1035 | 5.00 | `q3` | 4 | 32 | 8 | 3 | 4 | 7 | 16 | 24 | 40 | 160 | 114.5 | `0x3D073D59` |
| `fq5p5` | 10355 | 5.50 | `q3` | 4 | 24 | 6 | 4 | 3 | 4 | 12 | 32 | 44 | 176 | 97.5 | `0x3D1DDC2B` |
| `fq6` | 1046 | 6.00 | `q4` | 4 | 32 | 8 | 4 | 3 | 4 | 16 | 32 | 48 | 192 | 120.0 | `0x3D116618` |
| `plain8` | 8 | 8.00 | `plain8` | — | — | — | — | — | — | — | — | — | 1 B/elem | 128.0 | `0x3F800000` |

### Codes Actually Used in `Hy4.1-flash-FITQ2-3.05bpw` (All 42,490 Packed Tensors)

| Component | Shape `[N, K]` | Code | Count |
|---|---|---|---:|
| Routed experts `gate_up_proj` (L1–L41 × 512) | `[3072, 1536]` | `fq2p5` | 20,992 |
| Routed experts `down_proj` (35 layers × 512) | `[1536, 1536]` | `fq3` | 17,920 |
| Routed experts `down_proj` (L1, L18–L22 × 512) | `[1536, 1536]` | `fq3p5` | 3,072 |
| Dense MLP (L0): `gate`/`up` (`[13824, 3072]`), `down` (`[3072, 13824]`) | as shown | `fq4` | 3 |
| Shared experts (L1–L41): `gate`/`up` (`[1536, 3072]`), `down` (`[3072, 1536]`) | as shown | `fq4` | 123 |
| `routed_expert_up_proj` (`[3072, 1536]`), `routed_expert_down_proj` (`[1536, 3072]`) | as shown | `fq4` | 82 |
| DFly2.1 (5 layers × 9 projections) | MLA + dense 9216 | `fq4` | 45 |
| Text `self_attn` (12 MLA + 30 SWA × 6 projs: `q_a`, `q_b`, `kv_a`, `kv_b`, `o_proj`, `linear_gate`) | MLA/SWA shapes | `fq5` | 252 |
| `lm_head.weight` | `[120832, 3072]` | `fq6` | 1 |
| **Total** | | | **42,490** |

Every single MoE layer has a **uniform `(gate_up, down)` code pair across all 512 experts** (`0` mixed-code layers).

### Coarse Ring State & Value Decoding
For step `t ∈ [0, 256 / V)`:
- `end = kS * (t + 1)`
- `w = (end - 1) >> 5`
- `prev = (w == 0) ? (W_c - 1) : (w - 1)`
- `shift = 32 * (w + 1) - end`
- `x = (((uint64_t)cw[prev] << 32) | cw[w]) >> shift` masked to `L` bits (`L=24` or `L=32`)
- `a = x * K0[t & 3]`, `b = x * K1[t & 3]` (mod `2^32`)
- Packed 4-byte decode (`nib(u) = (u & 0x0F0F0F0F) + ((u >> 4) & 0x0F0F0F0F)`):
  - `q2`: `c = nib(a)`
  - `q3`: `c = nib(a) + (b & 0x0F0F0F0F)`
  - `q4`: `c = nib(a) + nib(b)`
  - `u4_v8` (8 values/step): `[a & 0x0F0F0F0F, (a >> 4) & 0x0F0F0F0F]` (interleaved across 2×4 bytes)
  - `q2_v8` (8 values/step): `[nib(a), nib(b)]` (interleaved across 2×4 bytes)
  - `v16_lin` (16 values/step): 4× 2-bit lanes `(a >> (2*q)) & 0x03030303`
  - `v16_tern` (16 values/step): `src = a - ((a >> 1) & 0x55555555)`, then 4× 2-bit lanes `(src >> (2*q)) & 0x03030303`
- Fine bits (`f_bits ∈ {0, 1, 2, 3, 4}`, 4 values per step, LSB-first):
  - `f_bits = 1`: `(wf[t >> 3] >> (t & 7)) & 0x01010101`
  - `f_bits = 2`: `(wf[t >> 2] >> (2 * (t & 3))) & 0x03030303`
  - `f_bits = 3`: packed 3 `u32` words per 8 steps (`g = t >> 3`, `s = t & 7`):
    - `s=0..5`: `(wf[3*g + s/2] >> (3*(s&1))) & 0x07070707`
    - `s=6`: `((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404)`
    - `s=7`: `((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606)`
  - `f_bits = 4`: `(wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0F`
- Final integer code: `q = sc * c + delta * f` (each byte ∈ `[0, 255]`)
- Rotated-basis weight: `W_rot[n, k] = ((float(q) - centre) * unit) * s_row[n]`
- `plain8`: `W_rot[n, k] = s_row[n] * (float(u8[n, k]) - 128.0)`
- Input rotation (`rot_in = 128`, `rot_out = 1`): multiply activation `x` elementwise by `(-1)^sign_in[k]`, apply normalized FWHT of block size `128` (`H_128 / sqrt(128)`), then dot with `W_rot` rows.

### Shared Sign Tables (`fitq2.signs.b128.k<K>`)
All 8 tables live across shards 2, 3, 6, 52 (`U32`, LSB-first, bit `i == 1` means negate channel `i`):
- `k512` (16 words), `k1024` (32), `k1536` (48), `k3072` (96), `k8192` (256), `k9216` (288), `k13824` (432), `k16384` (512).

### INT4 Engram Tables (Layers 1, 11, 21, 31)
| Layer | Shard | Rows | `qweight` (`U8`) | `scales` (`F16`) | `lookup_table` (`I32`) |
|---:|---|---:|---|---|---|
| 1 | `fitq2-00004` | 164,994,380 | `[164994380, 48]` (7.38 GiB) | `[164994380, 1]` | `[120818]` (shard 3) |
| 11 | `fitq2-00016` | 164,999,008 | `[164999008, 48]` (7.38 GiB) | `[164999008, 1]` | `[120818]` (shard 15) |
| 21 | `fitq2-00028` | 165,004,086 | `[165004086, 48]` (7.38 GiB) | `[165004086, 1]` | `[120818]` (shard 27) |
| 31 | `fitq2-00040` | 165,008,942 | `[165008942, 48]` (7.38 GiB) | `[165008942, 1]` | `[120818]` (shard 39) |

Decode math (`head_dim = 96`, `row_bytes = 48`):
- Element `d ∈ [0, 96)`: `nibble = (qrow[d >> 1] >> ((d & 1) * 4)) & 0xF`
- Value: `(float(nibble) - 8.0f) * f16_to_f32(scales[row])`

### Vision Tower (`vit.*`, 441 Exact `BF16` Tensors, 0.87 GiB)
- `vit.embeddings.patch_embedding.{weight,bias}.data`: `[1152, 3, 16, 16]`, `[1152]`
- `vit.embeddings.position_embedding.weight.data`: `[16385, 1152]` (`128 × 128 + 1`)
- `vit.layers.{0..26}.*`: 27 transformer blocks (`hidden=1152`, `heads=16`, `intermediate=4304`, GELU, `rmsnorm_mlp_adapter`, `q/k/v/o_proj` + `dense_h_to_4h`/`dense_4h_to_h` + LayerNorm weights/biases)
- `vit.perceive.*`: `norm.weight.data` `[1152]`, `proj.0.{weight,bias}.data` `[4608, 1152, 2, 2]`, `proj.2.{weight,bias}.data` `[3072, 4608, 1, 1]`, `image_newline.data` `[3072]`

### DFly2.1 Drafter (`model.dfly_layers.{0..4}.*`, 136 Tensors, 0.50 GiB)
- 5 layers, dense MLP (`intermediate=9216`), MLA attention (`q_a/q_b/kv_a/kv_b/o_proj/linear_gate`, all `fq4`)
- Target tap layers: `[25, 29, 33, 37, 41]`, `dfly_mtp_fusion: "fuse012"`, `dfly_block_size: 8`
- Logit correction (`rank=128`, `intermediate=3072`, `num_slots=7`) and confidence head in exact `BF16`

---

## 4. Exact Delta: FITQ v1 vs TensorFold v1.5.0 FITQ v2 vs Published `Hy4.1-flash-FITQ2-3.05bpw`

| Aspect | FITQ v1 (`fitq_codes.zig` / `.fitq`) | TensorFold v1.5.0 `fitq2.zig` (strict golden) | Published `Hy4.1-flash-FITQ2-3.05bpw` |
|---|---|---|---|
| Container | Single `.fitq` file | `fitq_manifest.json` + `.safetensors` | `fitq_manifest.json` (24 MB) + 53 `.safetensors` |
| Code names | `t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6` | `fq0p5`..`fq6` (15 codes) + `plain8` | Same 15 codes (`fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq5`, `fq6` used) |
| Low-bit math | Monolithic `SyAv` (`K_T2`, `V=4`) | Split/multi-value `V∈{4,8,16}` (`K0`/`K1`) | Identical to TF `fitq2_codes.zig` |
| `config.json` `quantization_config` | `.fitq` | Requires `quant_method: "fitq"` AND `manifest: "fitq_manifest.json"` | Has `quant_method: "fitq2"`, NO `manifest` key |
| Manifest `meta` keys | `.fitq` header | Expects `model`, `names`, `partial`, `snapshot`, `source_files` | Has `shards`, `required_features`, `target_backends`, `recipe_model`, `engram_quant`, `engram_group_size`, etc. |
| Packed record keys | — | Requires `L`, `V`, `centre`, `kS` per record | Omits `L`/`V`/`centre`/`kS`; stores `code_id` instead |
| `streams` safetensors dtype/shape | Row-wise ring | Requires `U32` rank 3 `[K/16, N/16, W]` (`fitq2.zig:408`) | Stored as **`U8` rank 1** `[(K/16)*(N/16)*W*4]` |
| `s_row` dtype | `F32` | Requires **`F32`** normal positive (`fitq2.zig:408,492`) | Stored as **`F16`** (2 bytes/row) on all 42,490 packed tensors |
| Shard `data_offset` alignment | — | Golden fixture aligned to 256 B | Multiple of 8 B only (some shards `data_offset % 16 == 8`) |
| Engram `engram_group_size` | Not present | Not present | Record says `96` (`head_dim`), `meta`/`config.json` say `128` |
| `rot_in` / `rot_out` | Both used | Arbitrary `rot_in`/`rot_out` + `out_signs` | Always `rot_in = 128`, `rot_out = 1`, no `out_signs` |

**Key takeaway:** TensorFold v1.5.0's **math** (`zig/src/core/fitq2_codes.zig`) already matches FITQ 2.0 bit-for-bit on all 15 trellis codes — the gaps are:
1. Container/manifest/dtype reader compatibility (`U8` flat `streams`, `F16` `s_row`, `quant_method: "fitq2"`, `code_id` lookup, `engram_quant`/`engram_group_size=96`, relaxed shard alignment)
2. Missing `zig/src/families/hy4_flash/hip/` backend + RDNA 3 FITQ2 HIP kernels
3. Missing `vit.*` vision encoder wiring on HIP
4. Missing INT4 Engram runtime table lookup on HIP
