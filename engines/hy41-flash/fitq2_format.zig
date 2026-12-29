//! Standalone FITQ 2.0 format, layout, CPU reference dequantizer, and Hy4.1-flash compatibility module.
//!
//! Matches both:
//!   - TensorFold v1.5.0 `zig/src/core/fitq2_codes.zig` (all 15 trellis codes + `plain8`, F32 `s_row`)
//!   - Published `cglab-org/Hy4.1-flash-FITQ2-3.05bpw` (flat U8 `streams`, F16 `s_row`, INT4 Engram row-scale 96)
//!
//! Target compiler: Zig 0.17.0 (`zig test fitq2_format.zig`).

const std = @import("std");
const builtin = @import("builtin");

pub const tile_dim: usize = 16;
pub const tile_elems: usize = tile_dim * tile_dim;
pub const rot_block_default: u32 = 128;

pub const Code = enum(u8) {
    fq0p5,
    fq0p75,
    fq1,
    fq1p25,
    fq1p5,
    fq1p75,
    fq2,
    fq2p5,
    fq3,
    fq3p5,
    fq4,
    fq4p5,
    fq5,
    fq5p5,
    fq6,

    pub fn parse(text: []const u8) ?Code {
        return std.meta.stringToEnum(Code, text);
    }

    pub fn fromCodeId(code_id: u32) ?Code {
        inline for (std.enums.values(Code)) |c| {
            if (c.spec().code_id == code_id) return c;
        }
        return null;
    }

    pub fn name(c: Code) []const u8 {
        return @tagName(c);
    }

    pub fn spec(c: Code) Spec {
        return specs[@backingInt(c)];
    }
};

pub const Fam = enum(u8) {
    v16_lin,
    v16_tern,
    u4_v8,
    q2_v8,
    q2,
    q3,
    q4,

    pub fn cmax(f: Fam) u8 {
        return switch (f) {
            .v16_lin => 3,
            .v16_tern => 2,
            .u4_v8 => 15,
            .q2_v8, .q2 => 30,
            .q3 => 45,
            .q4 => 60,
        };
    }
};

pub const RowScaleDtype = enum(u8) {
    f16,
    f32,

    pub fn byteWidth(self: RowScaleDtype) usize {
        return switch (self) {
            .f16 => 2,
            .f32 => 4,
        };
    }
};

pub const Spec = struct {
    code_id: u32,
    quarter_bits: u8,
    V: u8,
    L: u8,
    kS: u8,
    f_bits: u8,
    fam: Fam,
    sc: u8,
    delta: u8,
    centre256: i32,
    unit_bits: u32,
    W: u8,

    pub fn steps(s: Spec) usize {
        return tile_elems / @as(usize, s.V);
    }

    pub fn coarseWords(s: Spec) usize {
        return (s.steps() * @as(usize, s.kS)) / 32;
    }

    pub fn fineWords(s: Spec) usize {
        return 8 * @as(usize, s.f_bits);
    }

    pub fn tileBytes(s: Spec) usize {
        return @as(usize, s.W) * 4;
    }

    pub fn centre(s: Spec) f64 {
        return @as(f64, @floatFromInt(s.centre256)) / 256.0;
    }

    pub fn centre32(s: Spec) f32 {
        return @floatCast(s.centre());
    }

    pub fn unit32(s: Spec) f32 {
        return @bitCast(s.unit_bits);
    }

    pub fn bpw(s: Spec) f32 {
        return @as(f32, @floatFromInt(s.quarter_bits)) * 0.25;
    }
};

pub const specs = [15]Spec{
    .{ .code_id = 20050, .quarter_bits = 2, .V = 16, .L = 32, .kS = 8, .f_bits = 0, .fam = .v16_lin, .sc = 1, .delta = 0, .centre256 = 384, .unit_bits = 0x3F40BFF2, .W = 4 },
    .{ .code_id = 20075, .quarter_bits = 3, .V = 16, .L = 32, .kS = 12, .f_bits = 0, .fam = .v16_tern, .sc = 1, .delta = 0, .centre256 = 256, .unit_bits = 0x3FA43882, .W = 6 },
    .{ .code_id = 20100, .quarter_bits = 4, .V = 8, .L = 32, .kS = 8, .f_bits = 0, .fam = .u4_v8, .sc = 1, .delta = 0, .centre256 = 1920, .unit_bits = 0x3E56958A, .W = 8 },
    .{ .code_id = 20125, .quarter_bits = 5, .V = 8, .L = 32, .kS = 10, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E18AD25, .W = 10 },
    .{ .code_id = 20150, .quarter_bits = 6, .V = 8, .L = 32, .kS = 12, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E19EED5, .W = 12 },
    .{ .code_id = 20175, .quarter_bits = 7, .V = 4, .L = 32, .kS = 7, .f_bits = 0, .fam = .q2, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E24ED9B, .W = 14 },
    .{ .code_id = 2020, .quarter_bits = 8, .V = 4, .L = 32, .kS = 8, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E004030, .W = 16 },
    .{ .code_id = 10325, .quarter_bits = 10, .V = 4, .L = 32, .kS = 10, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E05617A, .W = 20 },
    .{ .code_id = 2030, .quarter_bits = 12, .V = 4, .L = 32, .kS = 8, .f_bits = 1, .fam = .q2, .sc = 1, .delta = 8, .centre256 = 4864, .unit_bits = 0x3E18A01C, .W = 24 },
    .{ .code_id = 10235, .quarter_bits = 14, .V = 4, .L = 24, .kS = 6, .f_bits = 2, .fam = .q2, .sc = 1, .delta = 4, .centre256 = 5376, .unit_bits = 0x3E14F4B8, .W = 28 },
    .{ .code_id = 4, .quarter_bits = 16, .V = 4, .L = 32, .kS = 8, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DF62ACF, .W = 32 },
    .{ .code_id = 10345, .quarter_bits = 18, .V = 4, .L = 32, .kS = 10, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DFCE181, .W = 36 },
    .{ .code_id = 1035, .quarter_bits = 20, .V = 4, .L = 32, .kS = 8, .f_bits = 3, .fam = .q3, .sc = 4, .delta = 7, .centre256 = 29312, .unit_bits = 0x3D073D59, .W = 40 },
    .{ .code_id = 10355, .quarter_bits = 22, .V = 4, .L = 24, .kS = 6, .f_bits = 4, .fam = .q3, .sc = 3, .delta = 4, .centre256 = 24960, .unit_bits = 0x3D1DDC2B, .W = 44 },
    .{ .code_id = 1046, .quarter_bits = 24, .V = 4, .L = 32, .kS = 8, .f_bits = 4, .fam = .q4, .sc = 3, .delta = 4, .centre256 = 30720, .unit_bits = 0x3D116618, .W = 48 },
};

pub const plain8_code_id: u32 = 8;
pub const plain8_centre: f32 = 128.0;

pub const K0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const K1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

pub const FormatError = error{
    InvalidMatrixShape,
    InvalidTileOrder,
    InvalidRotation,
    UnknownCode,
    ForbiddenV1Code,
    InvalidStreamSize,
    InvalidRowScaleSize,
    InvalidSignSize,
    InvalidEngramShape,
    Overflow,
};

/// Minimal parsed header view for a FITQ 2.0 packed matrix tensor (supports both TF golden and published Hy4.1-flash).
pub const MatrixLayout = struct {
    code: ?Code, // null denotes plain8
    n: usize,
    k: usize,
    rot_in: u32,
    rot_out: u32,
    s_row_dtype: RowScaleDtype,
    unit: f32,

    pub fn initPacked(
        code: Code,
        n: usize,
        k: usize,
        rot_in: u32,
        rot_out: u32,
        s_row_dtype: RowScaleDtype,
        unit_override: ?f32,
    ) FormatError!MatrixLayout {
        if (n == 0 or k == 0 or (n % tile_dim) != 0 or (k % tile_dim) != 0) return error.InvalidMatrixShape;
        try validateRotation(rot_in, k);
        try validateRotation(rot_out, n);
        return .{
            .code = code,
            .n = n,
            .k = k,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .s_row_dtype = s_row_dtype,
            .unit = unit_override orelse code.spec().unit32(),
        };
    }

    pub fn tilesN(self: MatrixLayout) usize {
        return self.n / tile_dim;
    }

    pub fn tilesK(self: MatrixLayout) usize {
        return self.k / tile_dim;
    }

    pub fn tileOffset(self: MatrixLayout, tn: usize, tk: usize) FormatError!usize {
        const s = (self.code orelse return error.UnknownCode).spec();
        if (tn >= self.tilesN() or tk >= self.tilesK()) return error.InvalidMatrixShape;
        const tile_idx = try std.math.mul(usize, tk, self.tilesN());
        return std.math.mul(usize, try std.math.add(usize, tile_idx, tn), s.tileBytes());
    }

    pub fn streamBytes(self: MatrixLayout) FormatError!usize {
        if (self.code) |c| {
            const tiles = try std.math.mul(usize, self.tilesN(), self.tilesK());
            return std.math.mul(usize, tiles, c.spec().tileBytes());
        }
        return std.math.mul(usize, self.n, self.k);
    }

    pub fn rowScaleBytes(self: MatrixLayout) FormatError!usize {
        return std.math.mul(usize, self.n, self.s_row_dtype.byteWidth());
    }

    pub fn signInBytes(self: MatrixLayout) FormatError!usize {
        if (self.rot_in == 1) return 0;
        const words = (self.k + 31) / 32;
        return std.math.mul(usize, words, 4);
    }

    pub fn totalPayloadBytes(self: MatrixLayout) FormatError!usize {
        const sb = try self.streamBytes();
        const rb = try self.rowScaleBytes();
        return std.math.add(usize, sb, rb);
    }
};

/// Describes one safetensors `streams` entry layout check (accepts both TF U32[K/16,N/16,W] and published U8[flat]).
pub const StreamStorageKind = enum {
    u32_tiled_3d,
    u8_flat_1d,
};

pub fn validateStreamBytes(layout: MatrixLayout, actual_bytes: usize) FormatError!void {
    const expected = try layout.streamBytes();
    if (actual_bytes != expected) return error.InvalidStreamSize;
}

pub fn validateRowScaleBytes(layout: MatrixLayout, actual_bytes: usize) FormatError!void {
    const expected = try layout.rowScaleBytes();
    if (actual_bytes != expected) return error.InvalidRowScaleSize;
}

/// Infer FITQ 2.0 code from `(N, K, stream_bytes)` when metadata omits `code_id`.
pub fn inferCodeFromSize(n: usize, k: usize, stream_bytes: usize) FormatError!Code {
    if (n == 0 or k == 0 or (n % tile_dim) != 0 or (k % tile_dim) != 0) return error.InvalidMatrixShape;
    const tiles = try std.math.mul(usize, n / tile_dim, k / tile_dim);
    const tile_word_bytes = try std.math.mul(usize, tiles, 4);
    if (tile_word_bytes == 0 or (stream_bytes % tile_word_bytes) != 0) return error.InvalidStreamSize;
    const w = stream_bytes / tile_word_bytes;
    inline for (std.enums.values(Code)) |c| {
        if (c.spec().W == w) return c;
    }
    return error.UnknownCode;
}

pub fn isV1ForbiddenName(text: []const u8) bool {
    const forbidden = [_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" };
    for (forbidden) |f| if (std.mem.eql(u8, text, f)) return true;
    return false;
}

pub fn isNormalPositiveF32(bits: u32) bool {
    return bits >= 0x0080_0000 and bits < 0x7F80_0000;
}

pub fn isPowerOfTwo(x: usize) bool {
    return x > 0 and (x & (x - 1)) == 0;
}

pub fn validateRotation(block: u32, length: usize) FormatError!void {
    if (block == 1) return;
    if (block < 16 or !isPowerOfTwo(block)) return error.InvalidRotation;
    if (length == 0 or (length % block) != 0) return error.InvalidRotation;
}

pub inline fn f16ToF32(h: u16) f32 {
    const s: u32 = @as(u32, h >> 15) << 31;
    var e: u32 = (h >> 10) & 31;
    var m: u32 = h & 1023;
    var bits: u32 = 0;
    if (e == 31) {
        bits = s | 0x7F80_0000 | (m << 13);
    } else if (e != 0) {
        bits = s | ((e + 112) << 23) | (m << 13);
    } else if (m == 0) {
        bits = s;
    } else {
        e = 113;
        while ((m & 1024) == 0) : (e -= 1) {
            m <<= 1;
        }
        bits = s | (e << 23) | ((m & 1023) << 13);
    }
    return @bitCast(bits);
}

inline fn readU32Le(bytes: []const u8, word_idx: usize) u32 {
    return std.mem.readInt(u32, bytes[4 * word_idx ..][0..4], .little);
}

inline fn readU16Le(bytes: []const u8, elem_idx: usize) u16 {
    return std.mem.readInt(u16, bytes[2 * elem_idx ..][0..2], .little);
}

pub fn readRowScale(s_row_bytes: []const u8, dtype: RowScaleDtype, row: usize) f32 {
    return switch (dtype) {
        .f16 => f16ToF32(readU16Le(s_row_bytes, row)),
        .f32 => @bitCast(readU32Le(s_row_bytes, row)),
    };
}

pub inline fn signBit(bits: []const u8, idx: usize) u1 {
    return @truncate(readU32Le(bits, idx >> 5) >> @intCast(idx & 31));
}

inline fn nibSum4(u: u32) u32 {
    return (u & 0x0F0F_0F0F) +% ((u >> 4) & 0x0F0F_0F0F);
}

inline fn coarseState(comptime s: Spec, cw: []const u32, t: usize) u32 {
    const w_c = comptime s.coarseWords();
    const mask_l: u64 = if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << s.L) - 1;
    const end = (t + 1) * @as(usize, s.kS);
    const w = (end - 1) >> 5;
    const prev = if (w == 0) w_c - 1 else w - 1;
    const shift: u6 = @intCast(32 * (w + 1) - end);
    const comb: u64 = (@as(u64, cw[prev]) << 32) | @as(u64, cw[w]);
    return @intCast((comb >> shift) & mask_l);
}

inline fn fineWord(wf: []const u8, t: usize, comptime f_bits: u8) u32 {
    return switch (f_bits) {
        0 => 0,
        1 => (readU32Le(wf, t >> 3) >> @intCast(t & 7)) & 0x0101_0101,
        2 => (readU32Le(wf, t >> 2) >> @intCast(2 * (t & 3))) & 0x0303_0303,
        3 => blk: {
            const g = t >> 3;
            const ph = t & 7;
            const w0 = readU32Le(wf, 3 * g);
            const w1 = readU32Le(wf, 3 * g + 1);
            const w2 = if (ph >= 4) readU32Le(wf, 3 * g + 2) else 0;
            break :blk switch (ph) {
                0 => w0 & 0x0707_0707,
                1 => (w0 >> 3) & 0x0707_0707,
                2 => w1 & 0x0707_0707,
                3 => (w1 >> 3) & 0x0707_0707,
                4 => w2 & 0x0707_0707,
                5 => (w2 >> 3) & 0x0707_0707,
                6 => ((w0 >> 6) & 0x0303_0303) | ((w1 >> 4) & 0x0404_0404),
                else => ((w1 >> 7) & 0x0101_0101) | ((w2 >> 5) & 0x0606_0606),
            };
        },
        4 => (readU32Le(wf, t >> 1) >> @intCast(4 * (t & 1))) & 0x0F0F_0F0F,
        else => unreachable,
    };
}

/// Decodes one 16×16 FITQ 2.0 tile (`4 * W` LE bytes) into 256 u8 codes in row-major tile order.
pub fn decodeTile(code: Code, tile_bytes: []const u8, out_q: *[tile_elems]u8) void {
    switch (code) {
        inline else => |c| decodeTileComptime(c, tile_bytes, out_q),
    }
}

fn decodeTileComptime(comptime code: Code, tile_bytes: []const u8, out_q: *[tile_elems]u8) void {
    const s = comptime code.spec();
    const n_steps = comptime s.steps();
    const w_c = comptime s.coarseWords();
    std.debug.assert(tile_bytes.len >= comptime s.tileBytes());

    var cw: [w_c]u32 = undefined;
    inline for (0..w_c) |i| cw[i] = readU32Le(tile_bytes, i);
    const wf = tile_bytes[4 * w_c ..];

    for (0..n_steps) |t| {
        const x = coarseState(s, &cw, t);
        const a = x *% K0[t & 3];
        const b = x *% K1[t & 3];
        switch (comptime s.fam) {
            .q2, .q3, .q4 => {
                const cv: u32 = switch (comptime s.fam) {
                    .q2 => nibSum4(a),
                    .q3 => nibSum4(a) +% (b & 0x0F0F_0F0F),
                    .q4 => nibSum4(a) +% nibSum4(b),
                    else => unreachable,
                };
                const fv = fineWord(wf, t, s.f_bits);
                const r = @as(u32, s.sc) *% cv +% @as(u32, s.delta) *% fv;
                inline for (0..4) |ei| out_q[4 * t + ei] = @truncate(r >> (8 * ei));
            },
            .u4_v8, .q2_v8 => {
                const w0: u32 = if (comptime s.fam == .u4_v8) a & 0x0F0F_0F0F else nibSum4(a);
                const w1: u32 = if (comptime s.fam == .u4_v8) (a >> 4) & 0x0F0F_0F0F else nibSum4(b);
                const r0 = @as(u32, s.sc) *% w0;
                const r1 = @as(u32, s.sc) *% w1;
                inline for (0..4) |ei| {
                    out_q[8 * t + ei] = @truncate(r0 >> (8 * ei));
                    out_q[8 * t + 4 + ei] = @truncate(r1 >> (8 * ei));
                }
            },
            .v16_lin, .v16_tern => {
                const src = if (comptime s.fam == .v16_tern) a -% ((a >> 1) & 0x5555_5555) else a;
                inline for (0..4) |qi| {
                    const r = @as(u32, s.sc) *% ((src >> (2 * qi)) & 0x0303_0303);
                    inline for (0..4) |ei| out_q[16 * t + 4 * qi + ei] = @truncate(r >> (8 * ei));
                }
            },
        }
    }
}

/// Decodes an entire input-major FITQ 2.0 matrix (or `plain8`) into rotated-basis FP32 `[N, K]`.
pub fn decodeMatrixRotated(
    layout: MatrixLayout,
    streams_or_u8: []const u8,
    s_row_bytes: []const u8,
    out_nk: []f32,
) FormatError!void {
    try validateStreamBytes(layout, streams_or_u8.len);
    try validateRowScaleBytes(layout, s_row_bytes.len);
    if (out_nk.len < layout.n * layout.k) return error.InvalidMatrixShape;

    if (layout.code) |code| {
        const s = code.spec();
        const tn_count = layout.tilesN();
        const tk_count = layout.tilesK();
        const tb = s.tileBytes();
        const centre = s.centre32();
        var tile: [tile_elems]u8 = undefined;

        for (0..tk_count) |tk| {
            for (0..tn_count) |tn| {
                const off = (tk * tn_count + tn) * tb;
                decodeTile(code, streams_or_u8[off..][0..tb], &tile);
                for (0..tile_dim) |r| {
                    const row = tile_dim * tn + r;
                    const sr = readRowScale(s_row_bytes, layout.s_row_dtype, row);
                    const dst = out_nk[row * layout.k + tile_dim * tk ..][0..tile_dim];
                    const src = tile[tile_dim * r ..][0..tile_dim];
                    for (0..tile_dim) |c| {
                        dst[c] = ((@as(f32, @floatFromInt(src[c])) - centre) * layout.unit) * sr;
                    }
                }
            }
        }
    } else {
        for (0..layout.n) |row| {
            const sr = readRowScale(s_row_bytes, layout.s_row_dtype, row);
            const dst = out_nk[row * layout.k ..][0..layout.k];
            const src = streams_or_u8[row * layout.k ..][0..layout.k];
            for (0..layout.k) |col| {
                dst[col] = sr * (@as(f32, @floatFromInt(src[col])) - plain8_centre);
            }
        }
    }
}

/// Applies LSB-first `sign_in` flip and normalized in-place FWHT of block size `block` (power of 2) to `vec`.
pub fn rotateActivationFwhtF32(vec: []f32, sign_bits: ?[]const u8, block: u32) FormatError!void {
    try validateRotation(block, vec.len);
    if (block == 1) return;
    if (sign_bits) |sb| {
        const needed = ((vec.len + 31) / 32) * 4;
        if (sb.len < needed) return error.InvalidSignSize;
        for (vec, 0..) |*v, i| {
            if (signBit(sb, i) == 1) v.* = -v.*;
        }
    }
    const b: usize = block;
    const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(b)));
    var base: usize = 0;
    while (base < vec.len) : (base += b) {
        const seg = vec[base .. base + b];
        var h: usize = 1;
        while (h < b) : (h <<= 1) {
            var i: usize = 0;
            while (i < b) : (i += h << 1) {
                for (0..h) |j| {
                    const a = seg[i + j];
                    const c = seg[i + j + h];
                    seg[i + j] = a + c;
                    seg[i + j + h] = a - c;
                }
            }
        }
        for (seg) |*v| v.* *= inv_sqrt;
    }
}

/// CPU reference GEMV: `y[n] = sum_k x_rot[k] * W_rot[n, k]` (matches HIP `fitq2_gemv_f32`).
pub fn gemvRotatedRef(
    layout: MatrixLayout,
    streams_or_u8: []const u8,
    s_row_bytes: []const u8,
    x_rot: []const f32,
    y_out: []f32,
) FormatError!void {
    try validateStreamBytes(layout, streams_or_u8.len);
    try validateRowScaleBytes(layout, s_row_bytes.len);
    if (x_rot.len < layout.k or y_out.len < layout.n) return error.InvalidMatrixShape;
    @memset(y_out[0..layout.n], 0.0);

    if (layout.code) |code| {
        const s = code.spec();
        const tn_count = layout.tilesN();
        const tk_count = layout.tilesK();
        const tb = s.tileBytes();
        const centre = s.centre32();
        var tile: [tile_elems]u8 = undefined;

        for (0..tn_count) |tn| {
            var acc: [tile_dim]f32 = @splat(0.0);
            for (0..tk_count) |tk| {
                const off = (tk * tn_count + tn) * tb;
                decodeTile(code, streams_or_u8[off..][0..tb], &tile);
                const x_blk = x_rot[tk * tile_dim ..][0..tile_dim];
                for (0..tile_dim) |r| {
                    var sum_r: f32 = 0.0;
                    const q_row = tile[r * tile_dim ..][0..tile_dim];
                    for (0..tile_dim) |c| {
                        sum_r += (@as(f32, @floatFromInt(q_row[c])) - centre) * x_blk[c];
                    }
                    acc[r] += sum_r;
                }
            }
            for (0..tile_dim) |r| {
                const row = tn * tile_dim + r;
                const sr = readRowScale(s_row_bytes, layout.s_row_dtype, row);
                y_out[row] = (acc[r] * layout.unit) * sr;
            }
        }
    } else {
        for (0..layout.n) |row| {
            var acc: f32 = 0.0;
            const src = streams_or_u8[row * layout.k ..][0..layout.k];
            for (0..layout.k) |col| {
                acc += (@as(f32, @floatFromInt(src[col])) - plain8_centre) * x_rot[col];
            }
            const sr = readRowScale(s_row_bytes, layout.s_row_dtype, row);
            y_out[row] = acc * sr;
        }
    }
}

/// Decodes one INT4 Engram hash table row (`head_dim` even; low nibble first, zero-point 8, per-row FP16 scale).
pub fn decodeEngramRowInt4(qrow: []const u8, scale_f16: u16, head_dim: usize, out: []f32) FormatError!void {
    if (head_dim < 2 or (head_dim & 1) != 0) return error.InvalidEngramShape;
    const row_bytes = head_dim / 2;
    if (qrow.len < row_bytes or out.len < head_dim) return error.InvalidEngramShape;
    const scale = f16ToF32(scale_f16);
    for (0..head_dim) |d| {
        const nibble: u8 = (qrow[d >> 1] >> @intCast((d & 1) * 4)) & 0x0F;
        out[d] = (@as(f32, @floatFromInt(nibble)) - 8.0) * scale;
    }
}

/// Returns expected payload bytes for a Hy4.1-flash INT4 Engram layer (`qweight` + `scales`).
pub fn engramTableBytes(rows: usize, head_dim: usize) FormatError!usize {
    if (head_dim < 2 or (head_dim & 1) != 0) return error.InvalidEngramShape;
    const qw = try std.math.mul(usize, rows, head_dim / 2);
    const sc = try std.math.mul(usize, rows, 2);
    return std.math.add(usize, qw, sc);
}

// ============================================================================
// Unit Tests
// ============================================================================

const testing = std.testing;

fn xorshiftWords(comptime n: usize) [n * 4]u8 {
    var out: [n * 4]u8 = undefined;
    var x: u32 = 0x12345678;
    for (0..n) |i| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        std.mem.writeInt(u32, out[4 * i ..][0..4], x, .little);
    }
    return out;
}

const GoldenTile = struct { code: Code, q16: [16]u8, sum: u32, check: u32 };

// Golden vectors pinned directly against TensorFold v1.5.0 `zig/src/core/fitq2_test.zig`.
const golden_tiles = [_]GoldenTile{
    .{ .code = .fq0p5, .q16 = .{ 1, 3, 2, 3, 1, 1, 1, 3, 0, 1, 2, 0, 1, 0, 1, 1 }, .sum = 360, .check = 0x0000B4AD },
    .{ .code = .fq0p75, .q16 = .{ 2, 2, 1, 1, 1, 1, 1, 1, 2, 0, 1, 0, 1, 0, 2, 1 }, .sum = 268, .check = 0x0000862D },
    .{ .code = .fq1, .q16 = .{ 5, 10, 0, 5, 4, 9, 9, 0, 8, 10, 15, 5, 0, 7, 1, 15 }, .sum = 1871, .check = 0x0003C452 },
    .{ .code = .fq1p25, .q16 = .{ 21, 18, 15, 20, 28, 5, 3, 9, 13, 17, 19, 25, 3, 13, 15, 10 }, .sum = 3997, .check = 0x0007DD02 },
    .{ .code = .fq1p5, .q16 = .{ 22, 12, 12, 14, 6, 9, 16, 21, 17, 17, 24, 17, 9, 26, 14, 16 }, .sum = 3803, .check = 0x00077919 },
    .{ .code = .fq1p75, .q16 = .{ 20, 25, 13, 23, 10, 27, 6, 8, 29, 18, 19, 20, 17, 20, 8, 8 }, .sum = 3891, .check = 0x00079329 },
    .{ .code = .fq2, .q16 = .{ 24, 23, 20, 32, 16, 27, 33, 31, 17, 28, 22, 14, 26, 22, 23, 27 }, .sum = 5812, .check = 0x000B6203 },
    .{ .code = .fq2p5, .q16 = .{ 35, 21, 6, 31, 16, 26, 35, 15, 29, 31, 26, 10, 31, 16, 27, 20 }, .sum = 5853, .check = 0x000B6044 },
    .{ .code = .fq3, .q16 = .{ 9, 15, 13, 25, 16, 25, 28, 19, 15, 26, 23, 16, 23, 11, 30, 26 }, .sum = 4949, .check = 0x0009DB57 },
    .{ .code = .fq3p5, .q16 = .{ 6, 14, 24, 21, 13, 13, 39, 31, 21, 26, 26, 18, 26, 27, 29, 20 }, .sum = 5395, .check = 0x000A6906 },
    .{ .code = .fq4, .q16 = .{ 32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39 }, .sum = 7444, .check = 0x000E8E63 },
    .{ .code = .fq4p5, .q16 = .{ 47, 29, 6, 35, 28, 38, 39, 27, 41, 43, 30, 18, 39, 24, 31, 20 }, .sum = 7437, .check = 0x000E4E68 },
    .{ .code = .fq5, .q16 = .{ 110, 134, 108, 163, 78, 108, 139, 131, 103, 133, 102, 98, 125, 116, 113, 143 }, .sum = 29464, .check = 0x00395CEA },
    .{ .code = .fq5p5, .q16 = .{ 45, 64, 104, 123, 124, 96, 146, 129, 74, 94, 74, 50, 76, 170, 102, 39 }, .sum = 25405, .check = 0x0030E86D },
    .{ .code = .fq6, .q16 = .{ 110, 120, 111, 172, 90, 133, 155, 162, 103, 96, 133, 131, 135, 106, 123, 140 }, .sum = 31042, .check = 0x003C9528 },
};

test "all 15 FITQ 2.0 codes match TensorFold v1.5.0 golden tile vectors and code_id round-trip" {
    const words = xorshiftWords(48);
    try testing.expectEqual(@as(usize, 15), golden_tiles.len);
    for (golden_tiles) |gv| {
        const s = gv.code.spec();
        try testing.expectEqual(gv.code, Code.parse(gv.code.name()).?);
        try testing.expectEqual(gv.code, Code.fromCodeId(s.code_id).?);
        try testing.expect(!isV1ForbiddenName(gv.code.name()));
        try testing.expectEqual(@as(usize, s.W), s.coarseWords() + s.fineWords());
        try testing.expectEqual(@as(usize, 0), (s.steps() * s.kS) % 32);
        try testing.expect(isNormalPositiveF32(s.unit_bits));

        const max_q: usize = @as(usize, s.sc) * s.fam.cmax() + @as(usize, s.delta) * ((@as(usize, 1) << @intCast(s.f_bits)) - 1);
        try testing.expectEqual(@as(f64, @floatFromInt(max_q)) / 2.0, s.centre());

        var q: [tile_elems]u8 = undefined;
        decodeTile(gv.code, words[0..s.tileBytes()], &q);
        try testing.expectEqualSlices(u8, &gv.q16, q[0..16]);

        var sum: u32 = 0;
        var chk: u32 = 0;
        for (q, 1..) |val, idx| {
            sum += val;
            chk += @as(u32, val) * @as(u32, @intCast(idx));
        }
        try testing.expectEqual(gv.sum, sum);
        try testing.expectEqual(gv.check, chk);
    }
    try testing.expect(isV1ForbiddenName("t4"));
    try testing.expect(isV1ForbiddenName("t2p5"));
}

test "Hy4.1-flash-FITQ2-3.05bpw tensor byte math matches published shard sizes" {
    // Routed expert gate_up_proj: [3072, 1536] fq2p5 = 1,474,560 B
    const gu = try MatrixLayout.initPacked(.fq2p5, 3072, 1536, 128, 1, .f16, null);
    try testing.expectEqual(@as(usize, 1_474_560), try gu.streamBytes());
    try testing.expectEqual(@as(usize, 6_144), try gu.rowScaleBytes());
    try testing.expectEqual(Code.fq2p5, try inferCodeFromSize(3072, 1536, 1_474_560));

    // Routed expert down_proj: [1536, 1536] fq3 = 884,736 B; fq3p5 = 1,032,192 B
    const dn3 = try MatrixLayout.initPacked(.fq3, 1536, 1536, 128, 1, .f16, null);
    try testing.expectEqual(@as(usize, 884_736), try dn3.streamBytes());
    const dn35 = try MatrixLayout.initPacked(.fq3p5, 1536, 1536, 128, 1, .f16, null);
    try testing.expectEqual(@as(usize, 1_032_192), try dn35.streamBytes());

    // Dense L0 mlp.down_proj: [3072, 13824] fq4 = 21,233,664 B
    const l0_dn = try MatrixLayout.initPacked(.fq4, 3072, 13824, 128, 1, .f16, null);
    try testing.expectEqual(@as(usize, 21_233_664), try l0_dn.streamBytes());

    // L0 o_proj (MLA): [3072, 8192] fq5 = 15,728,640 B
    const l0_o = try MatrixLayout.initPacked(.fq5, 3072, 8192, 128, 1, .f16, null);
    try testing.expectEqual(@as(usize, 15_728_640), try l0_o.streamBytes());

    // lm_head: [120832, 3072] fq6 = 278,396,928 B, F16 s_row = 241,664 B
    const head = try MatrixLayout.initPacked(.fq6, 120_832, 3072, 128, 1, .f16, null);
    try testing.expectEqual(@as(usize, 278_396_928), try head.streamBytes());
    try testing.expectEqual(@as(usize, 241_664), try head.rowScaleBytes());

    // Engram L1 INT4 table: [164994380, 48] + [164994380, 1] F16 = 8,249,719,000 B
    try testing.expectEqual(@as(usize, 8_249_719_000), try engramTableBytes(164_994_380, 96));

    // Invalid shape / rotation rejected
    try testing.expectError(error.InvalidMatrixShape, MatrixLayout.initPacked(.fq4, 30, 32, 16, 1, .f16, null));
    try testing.expectError(error.InvalidRotation, MatrixLayout.initPacked(.fq4, 32, 96, 128, 1, .f16, null));
}

test "decodeMatrixRotated agrees with gemvRotatedRef for F16 and F32 s_row and FWHT-128 is orthogonal" {
    const words = xorshiftWords(48 * 4);
    const n: usize = 32;
    const k: usize = 128;
    const code: Code = .fq4;
    const s = code.spec();
    const n_tiles = (n / tile_dim) * (k / tile_dim);
    var streams: [16 * 128]u8 = undefined;
    for (0..n_tiles) |ti| {
        const src_off = (ti % 4) * s.tileBytes();
        @memcpy(streams[ti * s.tileBytes() ..][0..s.tileBytes()], words[src_off..][0..s.tileBytes()]);
    }
    const stream_slice = streams[0 .. n_tiles * s.tileBytes()];

    var srow_f16: [n * 2]u8 = undefined;
    var srow_f32: [n * 4]u8 = undefined;
    for (0..n) |r| {
        // Exact F16 powers/halves so F16 and F32 match exactly.
        const f: f32 = 0.25 + @as(f32, @floatFromInt(r % 4)) * 0.125;
        const h: u16 = @intCast((@as(u32, @bitCast(f)) - ((127 - 15) << 23)) >> 13);
        std.mem.writeInt(u16, srow_f16[r * 2 ..][0..2], h, .little);
        std.mem.writeInt(u32, srow_f32[r * 4 ..][0..4], @bitCast(f), .little);
    }

    var x: [k]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.17);
    var x_rot = x;
    const signs: [k / 8]u8 = @splat(0x5A);
    try rotateActivationFwhtF32(&x_rot, &signs, 128);

    // Orthogonality check: ||H_128 D x||^2 == ||x||^2
    var n0: f32 = 0;
    var n1: f32 = 0;
    for (x, x_rot) |a, b| {
        n0 += a * a;
        n1 += b * b;
    }
    try testing.expectApproxEqAbs(n0, n1, 1e-3);

    const layout_f16 = try MatrixLayout.initPacked(code, n, k, 128, 1, .f16, null);
    const layout_f32 = try MatrixLayout.initPacked(code, n, k, 128, 1, .f32, null);

    var w_f16: [n * k]f32 = undefined;
    var w_f32: [n * k]f32 = undefined;
    try decodeMatrixRotated(layout_f16, stream_slice, &srow_f16, &w_f16);
    try decodeMatrixRotated(layout_f32, stream_slice, &srow_f32, &w_f32);
    try testing.expectEqualSlices(f32, &w_f16, &w_f32);

    var y_gemv: [n]f32 = undefined;
    try gemvRotatedRef(layout_f16, stream_slice, &srow_f16, &x_rot, &y_gemv);
    for (0..n) |r| {
        var dot: f32 = 0;
        for (0..k) |c| dot += w_f16[r * k + c] * x_rot[c];
        try testing.expectApproxEqAbs(dot, y_gemv[r], 1e-4);
    }
}

test "INT4 Engram row decode matches (nibble - 8) * f16_scale" {
    const qrow = [_]u8{ 0x80, 0xF7, 0xA3, 0x09 }; // low, high nibbles: 0,8, 7,15, 3,10, 9,0
    const scale_f16: u16 = 0x3800; // 0.5 exact in FP16
    var out: [8]f32 = undefined;
    try decodeEngramRowInt4(&qrow, scale_f16, 8, &out);
    const want = [_]f32{ -4.0, 0.0, -0.5, 3.5, -2.5, 1.0, 0.5, -4.0 };
    try testing.expectEqualSlices(f32, &want, &out);
    try testing.expectError(error.InvalidEngramShape, decodeEngramRowInt4(&qrow, scale_f16, 7, &out));
}
