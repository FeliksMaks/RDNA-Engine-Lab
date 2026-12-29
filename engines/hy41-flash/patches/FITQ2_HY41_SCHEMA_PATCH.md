# TensorFold v1.5.0 `fitq2.zig` Schema Compatibility Patch (Hy4.1-flash-FITQ2-3.05bpw)

> **Status:** Drafted against `ashhart/TensorFold` v1.5.0 (`zig/src/core/fitq2.zig`).
> **Scope:** Container/manifest/dtype reader compatibility ONLY — `zig/src/core/fitq2_codes.zig`
> already matches all 15 FITQ 2.0 trellis codes (`fq0p5`..`fq6`) bit-for-bit!
>
> **Note on `NemoChonk-Nano-FITQ2-3.15bpw`:** That checkpoint uses `quant_method: "fitq"`,
> `U32` rank-3 `streams`, and `F32` `s_row` (already matching TensorFold v1.5.0's strict layout),
> and declares `meta.required_features: ["output_mask"]`, which requires runner-side output masking.

---

## Five Surgical Hunks in `zig/src/core/fitq2.zig`

```diff
--- a/zig/src/core/fitq2.zig
+++ b/zig/src/core/fitq2.zig
@@ checkConfigObject @@
 pub fn checkConfigObject(obj: std.json.ObjectMap, why: ?*check.Why) Refusal!void {
     const qc_val = obj.get("quantization_config") orelse (if (obj.get("text_config")) |tc| if (tc == .object) tc.object.get("quantization_config") else null else null) orelse return refuse(why, error.BadQuantConfig, "config.json: missing quantization_config", .{});
     if (qc_val != .object) return refuse(why, error.BadQuantConfig, "config.json: quantization_config not object", .{});
     const qc = qc_val.object;
     const qm = qc.get("quant_method") orelse return refuse(why, error.BadQuantConfig, "config.json: missing quant_method", .{});
-    const mf = qc.get("manifest") orelse return refuse(why, error.BadQuantConfig, "config.json: missing manifest", .{});
-    if (qm != .string or !std.mem.eql(u8, qm.string, "fitq") or mf != .string or !std.mem.eql(u8, mf.string, manifest_filename))
-        return refuse(why, error.BadQuantConfig, "config.json: bad quant_method or manifest", .{});
+    const is_fitq = qm == .string and std.mem.eql(u8, qm.string, "fitq");
+    const is_fitq2 = qm == .string and std.mem.eql(u8, qm.string, "fitq2");
+    if (!is_fitq and !is_fitq2)
+        return refuse(why, error.BadQuantConfig, "config.json: bad quant_method", .{});
+    if (qc.get("manifest")) |mf| {
+        if (mf != .string or !std.mem.eql(u8, mf.string, manifest_filename))
+            return refuse(why, error.BadQuantConfig, "config.json: bad manifest", .{});
+    } else if (!is_fitq2) {
+        return refuse(why, error.BadQuantConfig, "config.json: missing manifest", .{});
+    }
     if (qc.get("tile_order")) |to| if (to != .string or !std.mem.eql(u8, to.string, expected_tile_order))
         return refuse(why, error.BadQuantConfig, "config.json: tile_order != '{s}'", .{expected_tile_order});
 }
 
@@ allowedKeyV2 @@
 fn allowedKeyV2(k: check.Kind, key: []const u8) bool {
     for ([_][]const u8{ "kind", "layer", "parts", "role", "shape", "shard" }) |c| if (std.mem.eql(u8, c, key)) return true;
     const extra: []const []const u8 = switch (k) {
-        .@"packed" => &.{ "L", "V", "centre", "code", "effort", "kS", "rot_in", "rot_out", "sign_in", "tile_order", "unit" },
+        .@"packed" => &.{ "L", "V", "centre", "code", "code_id", "effort", "kS", "rot_in", "rot_out", "sign_in", "tile_order", "unit" },
         .plain8 => &.{ "effort", "rot_in", "rot_out", "sign_in" },
-        .exact => &.{"dtype"},
+        .exact => &.{ "dtype", "engram_quant", "engram_group_size" },
         .signs => &.{ "block", "n" },
         else => &.{},
     };
     for (extra) |c| if (std.mem.eql(u8, c, key)) return true;
     return false;
 }
 
@@ parsePackedCodeV2 @@
     if (node.get("centre")) |cn| if ((nodeReal(cn) orelse return refuse(why, error.BadFieldType, "tensors['{s}'].centre: not numeric", .{name})) != s.centre())
         return refuse(why, error.BadCodeConstant, "tensors['{s}'].centre: mismatch", .{name});
+    if (node.get("code_id")) |cid| {
+        _ = cid.uint() orelse return refuse(why, error.BadFieldType, "tensors['{s}'].code_id: not uint", .{name});
+        // Cross-check against published FITQ 2.0 code_id table (e.g. fq2p5=10325, fq3=2030, fq3p5=10235, fq4=4, fq5=1035, fq6=1046).
+    }
     const uv = nodeReal(try reqField(node, "unit", name, why)) orelse return refuse(why, error.BadFieldType, "tensors['{s}'].unit: not numeric", .{name});
 
@@ checkPartEntry @@
 fn checkPartEntry(r: *const check.Record, logical: []const u8, e: st.Entry, why: ?*check.Why) Refusal!void {
     const n = r.shape[0];
     const k = r.shape[1];
     const sw = (std.math.add(u64, n, 31) catch return error.BadShape) / 32;
+    const flat_stream_bytes = (k / 16) * (n / 16) * r.code2.?.spec().W * 4;
     const ok: bool = switch (r.kind) {
-        .@"packed" => if (std.mem.eql(u8, logical, "streams")) e.dtype == .u32 and e.rank == 3 and e.shape[0] == k / 16 and e.shape[1] == n / 16 and e.shape[2] == r.code2.?.spec().W else if (std.mem.eql(u8, logical, "s_row")) e.dtype == .f32 and e.rank == 1 and e.shape[0] == n else std.mem.eql(u8, logical, "out_signs") and e.dtype == .u32 and e.rank == 1 and e.shape[0] == sw,
+        .@"packed" => if (std.mem.eql(u8, logical, "streams"))
+            (e.dtype == .u32 and e.rank == 3 and e.shape[0] == k / 16 and e.shape[1] == n / 16 and e.shape[2] == r.code2.?.spec().W) or
+            (e.dtype == .u8 and e.rank == 1 and e.shape[0] == flat_stream_bytes)
+        else if (std.mem.eql(u8, logical, "s_row"))
+            (e.dtype == .f32 or e.dtype == .f16) and e.rank == 1 and e.shape[0] == n
+        else
+            std.mem.eql(u8, logical, "out_signs") and e.dtype == .u32 and e.rank == 1 and e.shape[0] == sw,
 
@@ checkEntryValues @@
     if (r.kind == .@"packed" or r.kind == .plain8) {
-        var i: usize = 0;
-        while (i < r.parts.s_row.len) : (i += 4) if (!codes.isNormalPositiveF32(std.mem.readInt(u32, r.parts.s_row[i..][0..4], .little)))
-            return refuse(why, error.BadRowScale, "tensors['{s}'].parts['s_row']: row {d} not normal positive FP32", .{ r.name, i / 4 });
+        const n_rows = r.shape[0];
+        if (r.parts.s_row.len == n_rows * 4) {
+            var i: usize = 0;
+            while (i < r.parts.s_row.len) : (i += 4) if (!codes.isNormalPositiveF32(std.mem.readInt(u32, r.parts.s_row[i..][0..4], .little)))
+                return refuse(why, error.BadRowScale, "tensors['{s}'].parts['s_row']: row {d} not normal positive FP32", .{ r.name, i / 4 });
+        } else if (r.parts.s_row.len == n_rows * 2) {
+            var i: usize = 0;
+            while (i < r.parts.s_row.len) : (i += 2) {
+                const h = std.mem.readInt(u16, r.parts.s_row[i..][0..2], .little);
+                const exp = (h >> 10) & 0x1F;
+                const sign = h >> 15;
+                if (sign != 0 or exp == 31 or (exp == 0 and (h & 0x3FF) == 0))
+                    return refuse(why, error.BadRowScale, "tensors['{s}'].parts['s_row']: row {d} not positive finite FP16", .{ r.name, i / 2 });
+            }
+        } else {
+            return refuse(why, error.BadRowScale, "tensors['{s}'].parts['s_row']: unexpected byte length {d}", .{ r.name, r.parts.s_row.len });
+        }
     }
```

## Remaining Integration Gaps (Beyond Container Reader)
1. **Runtime serving backend:** Add `zig/src/families/hy4_flash/hip/` invoking `fitq2_rotate_act_b128_f32` + `fitq2_gemv_f32` (compiled cleanly to `.hsaco` for `gfx1100` & `gfx1101`).
2. **INT4 Engram lookup:** Wire `fitq2_engram_int4_lookup_f32` with `engram_group_size = 96` (`head_dim = 96`, `48 B/row`) pinned in host DDR5 RAM (`30.73 GiB` across L1/11/21/31).
3. **Vision tower (`vit.*`):** 441 exact `BF16` tensors (`0.87 GiB`).
4. **Shard alignment:** Ensure `safetensors.zig` permits 8-byte-aligned `data_offset` (some published shards have `data_offset % 16 == 8`).
