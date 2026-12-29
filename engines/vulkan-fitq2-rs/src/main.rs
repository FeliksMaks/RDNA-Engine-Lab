// vulkan-fitq2-rs: Universal cross-vendor Rust + Vulkan FITQ 2.0 compute runner/benchmark
// Runs identical SPIR-V shaders on AMD RADV/AMDVLK, NVIDIA, Intel, Linux & Windows — ZERO ROCm/CUDA lock-in!
// Supports ALL 6 FITQ 2.0 codes (fq2p5=7, fq3=8, fq3p5=9, fq4=10, fq5=12, fq6=14),
// optional `dotPacked4x8EXT` (--dot4, 4x less activation traffic), grouped k=8 MoE via BDA (--moe-k8),
// real safetensors parity, and deterministic synthetic mode (--synthetic) for any machine.
use ash::{vk, Entry};
use std::ffi::CStr;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConst {
    n: u32,
    k: u32,
    s_row_is_f32: u32,
    unit: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoePushConst {
    n: u32,
    k: u32,
    s_row_is_f32: u32,
    unit: f32,
    exp_off: u32,
}

#[derive(Clone, Copy)]
struct CodeMeta {
    w_tile: usize,
    centre: f64,
}

fn code_meta(code_id: u32) -> CodeMeta {
    match code_id {
        0 => CodeMeta { w_tile: 4, centre: 1.5 },
        1 => CodeMeta { w_tile: 6, centre: 1.0 },
        2 => CodeMeta { w_tile: 8, centre: 7.5 },
        3 => CodeMeta { w_tile: 10, centre: 15.0 },
        4 => CodeMeta { w_tile: 12, centre: 15.0 },
        5 => CodeMeta { w_tile: 14, centre: 15.0 },
        6 => CodeMeta { w_tile: 16, centre: 22.5 },
        7 => CodeMeta { w_tile: 20, centre: 22.5 },
        8 => CodeMeta { w_tile: 24, centre: 19.0 },
        9 => CodeMeta { w_tile: 28, centre: 21.0 },
        10 => CodeMeta { w_tile: 32, centre: 28.5 },
        11 => CodeMeta { w_tile: 36, centre: 28.5 },
        12 => CodeMeta { w_tile: 40, centre: 114.5 },
        13 => CodeMeta { w_tile: 44, centre: 97.5 },
        14 => CodeMeta { w_tile: 48, centre: 120.0 },
        _ => panic!("Unsupported code_id {code_id}"),
    }
}

fn find_st_tensor(path: &str, target: &str) -> Result<Vec<u8>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb).map_err(|e| e.to_string())?;
    let hlen = u64::from_le_bytes(lb);
    let mut hbuf = vec![0u8; hlen as usize];
    f.read_exact(&mut hbuf).map_err(|e| e.to_string())?;
    let hdr = String::from_utf8_lossy(&hbuf);
    let pat = format!("\"{target}\":");
    let pos = hdr.find(&pat).ok_or_else(|| format!("tensor {target} not found"))?;
    let end = hdr[pos..].find('}').ok_or("bad json")? + pos;
    let rec = &hdr[pos..=end];
    let op = rec.find("\"data_offsets\":[").ok_or("no data_offsets")? + 16;
    let cm = rec[op..].find(',').ok_or("no comma")? + op;
    let cl = rec[cm..].find(']').ok_or("no bracket")? + cm;
    let o0: u64 = rec[op..cm].trim().parse().map_err(|_| "bad o0")?;
    let o1: u64 = rec[cm + 1..cl].trim().parse().map_err(|_| "bad o1")?;
    let mut data = vec![0u8; (o1 - o0) as usize];
    f.seek(SeekFrom::Start(8 + hlen + o0)).map_err(|e| e.to_string())?;
    f.read_exact(&mut data).map_err(|e| e.to_string())?;
    Ok(data)
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let m = b & 0x7FFFFF;
    if e <= 0 {
        s
    } else if e >= 31 {
        s | 0x7C00
    } else {
        s | ((e as u16) << 10) | ((m >> 13) as u16)
    }
}

fn fp16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let mut e = ((h >> 10) & 0x1F) as u32;
    let mut m = (h & 0x3FF) as u32;
    let bits = if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else if e != 0 {
        s | ((e + 112) << 23) | (m << 13)
    } else if m == 0 {
        s
    } else {
        e = 113;
        while (m & 0x400) == 0 { m <<= 1; e -= 1; }
        s | (e << 23) | ((m & 0x3FF) << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn nib4(u: u32) -> u32 {
    (u & 0x0F0F_0F0F).wrapping_add((u >> 4) & 0x0F0F_0F0F)
}

fn decode_row4_cpu(tw: &[u32], code_id: u32, r: usize) -> [u32; 4] {
    const K0: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
    const K1: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];
    let align_r = |wp: u32, wc: u32, sh: u32| -> u32 {
        (((wp as u64) << 32) | (wc as u64)).wrapping_shr(sh) as u32
    };
    match code_id {
        0 => {
            let w = r >> 2; let p = if w == 0 { 3 } else { w - 1 }; let ph = r & 3;
            let x = align_r(tw[p], tw[w], 24 - ((ph as u32) << 3));
            let a = x.wrapping_mul(K0[ph]);
            [a & 0x0303_0303, (a >> 2) & 0x0303_0303, (a >> 4) & 0x0303_0303, (a >> 6) & 0x0303_0303]
        }
        1 => {
            let end = (12 * (r + 1)) as u32; let w = ((end - 1) >> 5) as usize;
            let p = if w == 0 { 5 } else { w - 1 };
            let x = align_r(tw[p], tw[w], (((w as u32) + 1) << 5) - end);
            let a = x.wrapping_mul(K0[r & 3]);
            let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
            [s & 0x0303_0303, (s >> 2) & 0x0303_0303, (s >> 4) & 0x0303_0303, (s >> 6) & 0x0303_0303]
        }
        2 => {
            let t0 = r << 1; let t1 = t0 + 1;
            let w0 = t0 >> 2; let p0 = if w0 == 0 { 7 } else { w0 - 1 }; let ph0 = t0 & 3;
            let a0 = align_r(tw[p0], tw[w0], 24 - ((ph0 as u32) << 3)).wrapping_mul(K0[ph0]);
            let w1 = t1 >> 2; let p1 = if w1 == 0 { 7 } else { w1 - 1 }; let ph1 = t1 & 3;
            let a1 = align_r(tw[p1], tw[w1], 24 - ((ph1 as u32) << 3)).wrapping_mul(K0[ph1]);
            [a0 & 0x0F0F_0F0F, (a0 >> 4) & 0x0F0F_0F0F, a1 & 0x0F0F_0F0F, (a1 >> 4) & 0x0F0F_0F0F]
        }
        3 => {
            let t0 = r << 1; let t1 = t0 + 1;
            let e0 = (10 * (t0 + 1)) as u32; let w0 = ((e0 - 1) >> 5) as usize;
            let p0 = if w0 == 0 { 9 } else { w0 - 1 };
            let x0 = align_r(tw[p0], tw[w0], (((w0 as u32) + 1) << 5) - e0);
            let e1 = (10 * (t1 + 1)) as u32; let w1 = ((e1 - 1) >> 5) as usize;
            let p1 = if w1 == 0 { 9 } else { w1 - 1 };
            let x1 = align_r(tw[p1], tw[w1], (((w1 as u32) + 1) << 5) - e1);
            [nib4(x0.wrapping_mul(K0[t0 & 3])), nib4(x0.wrapping_mul(K1[t0 & 3])), nib4(x1.wrapping_mul(K0[t1 & 3])), nib4(x1.wrapping_mul(K1[t1 & 3]))]
        }
        4 => {
            let t0 = r << 1; let t1 = t0 + 1;
            let e0 = (12 * (t0 + 1)) as u32; let w0 = ((e0 - 1) >> 5) as usize;
            let p0 = if w0 == 0 { 11 } else { w0 - 1 };
            let x0 = align_r(tw[p0], tw[w0], (((w0 as u32) + 1) << 5) - e0);
            let e1 = (12 * (t1 + 1)) as u32; let w1 = ((e1 - 1) >> 5) as usize;
            let p1 = if w1 == 0 { 11 } else { w1 - 1 };
            let x1 = align_r(tw[p1], tw[w1], (((w1 as u32) + 1) << 5) - e1);
            [nib4(x0.wrapping_mul(K0[t0 & 3])), nib4(x0.wrapping_mul(K1[t0 & 3])), nib4(x1.wrapping_mul(K0[t1 & 3])), nib4(x1.wrapping_mul(K1[t1 & 3]))]
        }
        _ => [0, 1, 2, 3].map(|g| decode_step_cpu(tw, code_id, r * 4 + g)),
    }
}

fn decode_step_cpu(tw: &[u32], code_id: u32, t: usize) -> u32 {
    const K0: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
    const K1: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];
    let align_r = |wp: u32, wc: u32, sh: u32| -> u32 {
        (((wp as u64) << 32) | (wc as u64)).wrapping_shr(sh) as u32
    };
    match code_id {
        5 => {
            let end = (7 * (t + 1)) as u32; let w = ((end - 1) >> 5) as usize;
            let prev = if w == 0 { 13 } else { w - 1 };
            let x = align_r(tw[prev], tw[w], (((w as u32) + 1) << 5) - end);
            nib4(x.wrapping_mul(K0[t & 3]))
        }
        6 => {
            let w = t >> 2; let prev = if w == 0 { 15 } else { w - 1 }; let ph = t & 3;
            let x = align_r(tw[prev], tw[w], 24 - ((ph as u32) << 3));
            nib4(x.wrapping_mul(K0[ph])).wrapping_add(x.wrapping_mul(K1[ph]) & 0x0F0F_0F0F)
        }
        7 => {
            let end = (10 * (t + 1)) as u32;
            let w = ((end - 1) >> 5) as usize;
            let prev = if w == 0 { 19 } else { w - 1 };
            let sh = (((w as u32) + 1) << 5) - end;
            let x = align_r(tw[prev], tw[w], sh);
            let ph = t & 3;
            nib4(x.wrapping_mul(K0[ph])).wrapping_add(x.wrapping_mul(K1[ph]) & 0x0F0F_0F0F)
        }
        8 => {
            let w = t >> 2;
            let prev = if w == 0 { 15 } else { w - 1 };
            let ph = t & 3;
            let x = align_r(tw[prev], tw[w], 24 - ((ph as u32) << 3));
            let c = nib4(x.wrapping_mul(K0[ph]));
            let f = (tw[16 + (t >> 3)] >> (t & 7)) & 0x0101_0101;
            c.wrapping_add(f << 3)
        }
        9 => {
            let end = (6 * (t + 1)) as u32;
            let w = ((end - 1) >> 5) as usize;
            let prev = if w == 0 { 11 } else { w - 1 };
            let sh = (((w as u32) + 1) << 5) - end;
            let x = align_r(tw[prev], tw[w], sh) & 0x00FF_FFFF;
            let ph = t & 3;
            let c = nib4(x.wrapping_mul(K0[ph]));
            let f = (tw[12 + (t >> 2)] >> (ph << 1)) & 0x0303_0303;
            c.wrapping_add(f << 2)
        }
        10 => {
            let w = t >> 2;
            let prev = if w == 0 { 15 } else { w - 1 };
            let ph = t & 3;
            let x = align_r(tw[prev], tw[w], 24 - ((ph as u32) << 3));
            let c = nib4(x.wrapping_mul(K0[ph])).wrapping_add(x.wrapping_mul(K1[ph]) & 0x0F0F_0F0F);
            let f = (tw[16 + (t >> 2)] >> (ph << 1)) & 0x0303_0303;
            c.wrapping_add(f << 2)
        }
        12 => {
            let w = t >> 2;
            let prev = if w == 0 { 15 } else { w - 1 };
            let ph4 = t & 3;
            let x = align_r(tw[prev], tw[w], 24 - ((ph4 as u32) << 3));
            let c = nib4(x.wrapping_mul(K0[ph4])).wrapping_add(x.wrapping_mul(K1[ph4]) & 0x0F0F_0F0F);
            let g = t >> 3;
            let ph = t & 7;
            let wf = &tw[16 + 3 * g..];
            let f = if ph < 6 {
                (wf[ph / 2] >> ((ph & 1) * 3)) & 0x0707_0707
            } else if ph == 6 {
                ((wf[0] >> 6) & 0x0303_0303) | ((wf[1] >> 4) & 0x0404_0404)
            } else {
                ((wf[1] >> 7) & 0x0101_0101) | ((wf[2] >> 5) & 0x0606_0606)
            };
            (c << 2).wrapping_add(7u32.wrapping_mul(f))
        }
        11 => {
            let end = (10 * (t + 1)) as u32; let w = ((end - 1) >> 5) as usize;
            let prev = if w == 0 { 19 } else { w - 1 };
            let x = align_r(tw[prev], tw[w], (((w as u32) + 1) << 5) - end);
            let ph = t & 3;
            let c = nib4(x.wrapping_mul(K0[ph])).wrapping_add(x.wrapping_mul(K1[ph]) & 0x0F0F_0F0F);
            let f = (tw[20 + (t >> 2)] >> (ph << 1)) & 0x0303_0303;
            c.wrapping_add(f << 2)
        }
        13 => {
            let end = (6 * (t + 1)) as u32; let w = ((end - 1) >> 5) as usize;
            let prev = if w == 0 { 11 } else { w - 1 };
            let x = align_r(tw[prev], tw[w], (((w as u32) + 1) << 5) - end) & 0x00FF_FFFF;
            let ph = t & 3;
            let c = nib4(x.wrapping_mul(K0[ph])).wrapping_add(x.wrapping_mul(K1[ph]) & 0x0F0F_0F0F);
            let f = (tw[12 + (t >> 1)] >> ((t & 1) << 2)) & 0x0F0F_0F0F;
            3u32.wrapping_mul(c).wrapping_add(f << 2)
        }
        14 => {
            let w = t >> 2;
            let prev = if w == 0 { 15 } else { w - 1 };
            let ph4 = t & 3;
            let x = align_r(tw[prev], tw[w], 24 - ((ph4 as u32) << 3));
            let c = nib4(x.wrapping_mul(K0[ph4])).wrapping_add(nib4(x.wrapping_mul(K1[ph4])));
            let f = (tw[16 + (t >> 1)] >> ((t & 1) << 2)) & 0x0F0F_0F0F;
            3u32.wrapping_mul(c).wrapping_add(f << 2)
        }
        _ => panic!("bad code_id"),
    }
}

fn cpu_ref_row(
    streams: &[u32], srow: &[u8], x: &[f32], n: u32, k: u32, code_id: u32, is_f32: bool, unit: f32, row: u32,
) -> f64 {
    let meta = code_meta(code_id);
    let tiles_n = (n / 16) as usize;
    let tiles_k = (k / 16) as usize;
    let tn = (row / 16) as usize;
    let r = (row & 15) as usize;
    let mut acc = 0.0f64;
    for tk in 0..tiles_k {
        let tw = &streams[(tk * tiles_n + tn) * meta.w_tile..][..meta.w_tile];
        let ps = decode_row4_cpu(tw, code_id, r);
        for g in 0..4usize {
            let p = ps[g];
            let xb = tk * 16 + g * 4;
            for i in 0..4 {
                let q = ((p >> (i * 8)) & 0xFF) as f64;
                acc += (q - meta.centre) * (x[xb + i] as f64);
            }
        }
    }
    let sr = if is_f32 {
        let b = &srow[(row as usize) * 4..(row as usize) * 4 + 4];
        f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64
    } else {
        let b = &srow[(row as usize) * 2..(row as usize) * 2 + 2];
        fp16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64
    };
    (acc * unit as f64) * sr
}

fn quantize_x_q8(x: &[f32]) -> (Vec<i32>, Vec<f32>, Vec<i32>) {
    let tk_cnt = x.len() / 16;
    let mut xq = vec![0i32; x.len() / 4];
    let mut xs = vec![0.0f32; tk_cnt];
    let mut xqsum = vec![0i32; tk_cnt];
    for tk in 0..tk_cnt {
        let mut mx = 1e-12f32;
        for i in 0..16 { mx = mx.max(x[tk * 16 + i].abs()); }
        let sc = mx / 127.0;
        xs[tk] = sc;
        let mut sm = 0i32;
        for g in 0..4 {
            let mut pk = 0u32;
            for i in 0..4 {
                let qv = (x[tk * 16 + g * 4 + i] / sc).round().clamp(-127.0, 127.0) as i32;
                sm += qv;
                pk |= ((qv as i8 as u8) as u32) << (i * 8);
            }
            xq[tk * 4 + g] = pk as i32;
        }
        xqsum[tk] = sm;
    }
    (xq, xs, xqsum)
}

fn find_mem_type(mem_props: &vk::PhysicalDeviceMemoryProperties, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        if (bits & (1 << i)) != 0 && (mem_props.memory_types[i as usize].property_flags & flags) == flags {
            return Some(i);
        }
    }
    None
}

fn create_buf(
    dev: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    flags: vk::MemoryPropertyFlags,
    bda: bool,
) -> (vk::Buffer, vk::DeviceMemory) {
    let usage = if bda { usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS } else { usage };
    let info = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buf = unsafe { dev.create_buffer(&info, None).unwrap() };
    let req = unsafe { dev.get_buffer_memory_requirements(buf) };
    let mt = find_mem_type(mem_props, req.memory_type_bits, flags).expect("memory type");
    let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt);
    if bda { ai = ai.push_next(&mut alloc_flags); }
    let mem = unsafe { dev.allocate_memory(&ai, None).unwrap() };
    unsafe { dev.bind_buffer_memory(buf, mem, 0).unwrap() };
    (buf, mem)
}

fn upload_buf(
    dev: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd: vk::CommandBuffer,
    queue: vk::Queue,
    data: &[u8],
    usage: vk::BufferUsageFlags,
    bda: bool,
) -> (vk::Buffer, vk::DeviceMemory) {
    let sz = data.len() as u64;
    let (stage, smem) = create_buf(dev, mem_props, sz, vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, false);
    unsafe {
        let p = dev.map_memory(smem, 0, sz, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        dev.unmap_memory(smem);
    }
    let (dst, dmem) = create_buf(dev, mem_props, sz, usage | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL, bda);
    unsafe {
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        dev.cmd_copy_buffer(cmd, stage, dst, &[vk::BufferCopy::default().size(sz)]);
        dev.end_command_buffer(cmd).unwrap();
        let cmds = [cmd];
        dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null()).unwrap();
        dev.queue_wait_idle(queue).unwrap();
        dev.destroy_buffer(stage, None);
        dev.free_memory(smem, None);
    }
    (dst, dmem)
}

fn synthetic_weights(n: u32, k: u32, code_id: u32, is_f32: bool) -> (Vec<u8>, Vec<u8>) {
    let meta = code_meta(code_id);
    let words = ((n / 16) as usize) * ((k / 16) as usize) * meta.w_tile;
    let mut rng = 0xA5A5_5A5A_1234_5678u64 ^ (code_id as u64);
    let mut st = vec![0u8; words * 4];
    for i in 0..words {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        st[i * 4..i * 4 + 4].copy_from_slice(&((rng >> 32) as u32).to_le_bytes());
    }
    let mut sr = Vec::with_capacity((n as usize) * if is_f32 { 4 } else { 2 });
    for r in 0..n {
        let v = 0.25f32 + ((r % 17) as f32) * 0.05;
        if is_f32 { sr.extend_from_slice(&v.to_le_bytes()); } else { sr.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()); }
    }
    (st, sr)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 11 {
        eprintln!("Usage: {} <gpu_idx> <spv> <shard|--synthetic> <streams|-> <srow|-> <N> <K> <code_id> <is_f32> <unit> [tiles_per_blk] [--dot4] [--moe-k8] [--pool N]", args[0]);
        std::process::exit(2);
    }
    let gpu_idx: usize = args[1].parse().unwrap();
    let spv_path = &args[2];
    let shard = &args[3];
    let st_name = &args[4];
    let sr_name = &args[5];
    let n: u32 = args[6].parse().unwrap();
    let k: u32 = args[7].parse().unwrap();
    let code_id: u32 = args[8].parse().unwrap();
    let is_f32: u32 = args[9].parse().unwrap();
    let unit: f32 = args[10].parse().unwrap();
    let mut tpb: u32 = if code_id == 14 { 4 } else { 1 };
    let mut use_dot4 = false;
    let mut moe_k8 = false;
    let mut pool_n: usize = 128;
    let mut i = 11usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dot4" => use_dot4 = true,
            "--moe-k8" => moe_k8 = true,
            "--pool" => { pool_n = args[i + 1].parse().unwrap(); i += 1; }
            other => if let Ok(v) = other.parse::<u32>() { tpb = v; },
        }
        i += 1;
    }

    let (st_bytes, sr_bytes) = if shard == "--synthetic" {
        synthetic_weights(n, k, code_id, is_f32 != 0)
    } else {
        (find_st_tensor(shard, st_name).expect("streams"), find_st_tensor(shard, sr_name).expect("srow"))
    };
    let st_u32: Vec<u32> = st_bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    let mut x = vec![0.0f32; k as usize];
    let mut rng: u64 = 0xCAFEBABE12345678 ^ (code_id as u64);
    for v in &mut x {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = (((rng >> 40) & 0xFFFFFF) as f32) / 8388608.0 - 1.0;
    }
    let (xq, xs, xqsum) = quantize_x_q8(&x);
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xq_bytes: Vec<u8> = xq.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xs_bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xqs_bytes: Vec<u8> = xqsum.iter().flat_map(|v| v.to_le_bytes()).collect();

    let spv_raw = std::fs::read(spv_path).expect("read spv");
    let spv_words: Vec<u32> = spv_raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    let entry = unsafe { Entry::load().expect("load vulkan") };
    let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let inst = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap() };
    let pdevs = unsafe { inst.enumerate_physical_devices().unwrap() };
    if gpu_idx >= pdevs.len() {
        for (idx, &pd) in pdevs.iter().enumerate() {
            let p = unsafe { inst.get_physical_device_properties(pd) };
            eprintln!("  dev[{idx}]: {}", unsafe { CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy() });
        }
        panic!("gpu_idx {gpu_idx} out of range ({} devices)", pdevs.len());
    }
    let pdev = pdevs[gpu_idx];
    let props = unsafe { inst.get_physical_device_properties(pdev) };
    let gname = unsafe { CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy() };
    let ts_period = props.limits.timestamp_period as f64;
    let mem_props = unsafe { inst.get_physical_device_memory_properties(pdev) };

    let qprops = unsafe { inst.get_physical_device_queue_family_properties(pdev) };
    let qfam = qprops.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
    let prios = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prios)];

    let mut feat11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
    let mut feat12 = vk::PhysicalDeviceVulkan12Features::default()
        .buffer_device_address(moe_k8)
        .shader_int8(true);
    let mut feat13 = vk::PhysicalDeviceVulkan13Features::default()
        .shader_integer_dot_product(use_dot4);
    let feat2 = vk::PhysicalDeviceFeatures::default().shader_int64(moe_k8);
    let dci = vk::DeviceCreateInfo::default()
        .queue_create_infos(&qci)
        .enabled_features(&feat2)
        .push_next(&mut feat11)
        .push_next(&mut feat12)
        .push_next(&mut feat13);
    let dev = unsafe { inst.create_device(pdev, &dci, None).unwrap() };
    let queue = unsafe { dev.get_device_queue(qfam, 0) };
    let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).unwrap() };
    let cmd = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap()[0] };
    let qpool = unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).unwrap() };

    let sm = unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_words), None).unwrap() };
    let main_c = CStr::from_bytes_with_nul(b"main\0").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(main_c);

    if moe_k8 {
        const KEXP: usize = 8;
        let mut st_pool = Vec::with_capacity(pool_n);
        let mut sr_pool = Vec::with_capacity(pool_n);
        let mut st_addrs = Vec::with_capacity(pool_n);
        let mut sr_addrs = Vec::with_capacity(pool_n);
        for _ in 0..pool_n {
            let (bs, ms) = upload_buf(&dev, &mem_props, cmd, queue, &st_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true);
            let (br, mr) = upload_buf(&dev, &mem_props, cmd, queue, &sr_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true);
            let a_s = unsafe { dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(bs)) };
            let a_r = unsafe { dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(br)) };
            st_pool.push((bs, ms)); sr_pool.push((br, mr));
            st_addrs.push(a_s); sr_addrs.push(a_r);
        }
        let stp_b: Vec<u8> = st_addrs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let srp_b: Vec<u8> = sr_addrs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ids_b: Vec<u8> = (0..pool_n as i32).flat_map(|v| v.to_le_bytes()).collect();
        let (bstp, mstp) = upload_buf(&dev, &mem_props, cmd, queue, &stp_b, vk::BufferUsageFlags::STORAGE_BUFFER, false);
        let (bsrp, msrp) = upload_buf(&dev, &mem_props, cmd, queue, &srp_b, vk::BufferUsageFlags::STORAGE_BUFFER, false);
        let (bids, mids) = upload_buf(&dev, &mem_props, cmd, queue, &ids_b, vk::BufferUsageFlags::STORAGE_BUFFER, false);
        let (bx, mx) = upload_buf(&dev, &mem_props, cmd, queue, if use_dot4 { &xq_bytes } else { &x_bytes }, vk::BufferUsageFlags::STORAGE_BUFFER, false);
        let (bxs, mxs) = upload_buf(&dev, &mem_props, cmd, queue, if use_dot4 { &xs_bytes } else { &xs_bytes[..4] }, vk::BufferUsageFlags::STORAGE_BUFFER, false);
        let (bxqs, mxqs) = upload_buf(&dev, &mem_props, cmd, queue, if use_dot4 { &xqs_bytes } else { &xqs_bytes[..4] }, vk::BufferUsageFlags::STORAGE_BUFFER, false);
        let y_sz = (KEXP as u64) * (n as u64) * 4;
        let (by, my) = create_buf(&dev, &mem_props, y_sz, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::DEVICE_LOCAL, false);
        let (byh, myh) = create_buf(&dev, &mem_props, y_sz, vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, false);

        let mut bindings = vec![
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        if use_dot4 {
            bindings.push(vk::DescriptorSetLayoutBinding::default().binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
            bindings.push(vk::DescriptorSetLayoutBinding::default().binding(5).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
        }
        let dsl = unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap() };
        let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<MoePushConst>() as u32)];
        let pl_layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&pcr), None).unwrap() };
        let pipe = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl_layout)], None).unwrap()[0] };
        let psizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(8)];
        let dpool = unsafe { dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().pool_sizes(&psizes).max_sets(1), None).unwrap() };
        let ds = unsafe { dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&[dsl])).unwrap()[0] };
        let bi0 = [vk::DescriptorBufferInfo::default().buffer(bstp).range(stp_b.len() as u64)];
        let bi1 = [vk::DescriptorBufferInfo::default().buffer(bsrp).range(srp_b.len() as u64)];
        let bi2 = [vk::DescriptorBufferInfo::default().buffer(bids).range(ids_b.len() as u64)];
        let bi3 = [vk::DescriptorBufferInfo::default().buffer(bx).range((if use_dot4 { xq_bytes.len() } else { x_bytes.len() }) as u64)];
        let bi4 = [vk::DescriptorBufferInfo::default().buffer(bxs).range(xs_bytes.len() as u64)];
        let bi5 = [vk::DescriptorBufferInfo::default().buffer(bxqs).range(xqs_bytes.len() as u64)];
        let bi6 = [vk::DescriptorBufferInfo::default().buffer(by).range(y_sz)];
        let mut writes = vec![
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi0),
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi1),
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi2),
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi3),
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi6),
        ];
        if use_dot4 {
            writes.push(vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi4));
            writes.push(vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(5).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi5));
        }
        unsafe { dev.update_descriptor_sets(&writes, &[]) };

        let gx = (n / 16 + tpb - 1) / tpb;
        let pc0 = MoePushConst { n, k, s_row_is_f32: is_f32, unit, exp_off: 0 };
        let pc0_b: &[u8] = unsafe { std::slice::from_raw_parts(&pc0 as *const _ as *const u8, std::mem::size_of::<MoePushConst>()) };
        // Parity run
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_layout, 0, &[ds], &[]);
            dev.cmd_push_constants(cmd, pl_layout, vk::ShaderStageFlags::COMPUTE, 0, pc0_b);
            dev.cmd_dispatch(cmd, gx, 1, KEXP as u32);
            let bar = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            dev.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &bar, &[], &[]);
            dev.cmd_copy_buffer(cmd, by, byh, &[vk::BufferCopy::default().size(y_sz)]);
            dev.end_command_buffer(cmd).unwrap();
            let cmds = [cmd];
            dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null()).unwrap();
            dev.queue_wait_idle(queue).unwrap();
        }
        let y_gpu: Vec<f32> = unsafe {
            let p = dev.map_memory(myh, 0, y_sz, vk::MemoryMapFlags::empty()).unwrap() as *const f32;
            let v = std::slice::from_raw_parts(p, KEXP * (n as usize)).to_vec();
            dev.unmap_memory(myh);
            v
        };
        // Cold pool timing (40 dispatches x 8 distinct experts)
        let iters = 40usize;
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            dev.cmd_reset_query_pool(cmd, qpool, 0, 2);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_layout, 0, &[ds], &[]);
            dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qpool, 0);
            for it in 0..iters {
                let off = ((it * KEXP) % pool_n) as u32;
                let pc = MoePushConst { n, k, s_row_is_f32: is_f32, unit, exp_off: off };
                let pcb: &[u8] = std::slice::from_raw_parts(&pc as *const _ as *const u8, std::mem::size_of::<MoePushConst>());
                dev.cmd_push_constants(cmd, pl_layout, vk::ShaderStageFlags::COMPUTE, 0, pcb);
                dev.cmd_dispatch(cmd, gx, 1, KEXP as u32);
            }
            dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, 1);
            dev.end_command_buffer(cmd).unwrap();
            let cmds = [cmd];
            dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null()).unwrap();
            dev.queue_wait_idle(queue).unwrap();
        }
        let mut ts = [0u64; 2];
        unsafe { dev.get_query_pool_results(qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap() };
        let us_per = ((ts[1].wrapping_sub(ts[0]) as f64) * ts_period / 1000.0) / (iters as f64);
        let total_b = (KEXP as f64) * ((st_bytes.len() + sr_bytes.len()) as f64) + (x_bytes.len() as f64);
        let gbps = (total_b / 1e9) / (us_per / 1e6);
        let (mut err2, mut ref2, mut checked) = (0.0f64, 0.0f64, 0u32);
        for es in 0..KEXP {
            let mut row = 0u32;
            while row < n {
                let r = cpu_ref_row(&st_u32, &sr_bytes, &x, n, k, code_id, is_f32 != 0, unit, row);
                let d = (y_gpu[es * (n as usize) + (row as usize)] as f64) - r;
                err2 += d * d; ref2 += r * r; checked += 1; row += 32;
            }
        }
        let rel = (err2 / ref2.max(1e-30)).sqrt();
        let tol = if use_dot4 { 2e-2 } else { 1e-4 };
        println!(
            "[VK MOE k=8 {}] {gname} | code={code_id} [{n},{k}] ({:.2} MB, pool={pool_n}) | {us_per:.2} us | {gbps:.1} GB/s | chk={checked} rel_l2={rel:.3e} | {}",
            if use_dot4 { "DOT4" } else { "F32 " }, total_b / (1024.0 * 1024.0), if rel < tol { "PASS" } else { "FAIL" }
        );
        unsafe {
            dev.destroy_query_pool(qpool, None); dev.destroy_descriptor_pool(dpool, None);
            dev.destroy_pipeline(pipe, None); dev.destroy_shader_module(sm, None);
            dev.destroy_pipeline_layout(pl_layout, None); dev.destroy_descriptor_set_layout(dsl, None);
            for (b, m) in st_pool { dev.destroy_buffer(b, None); dev.free_memory(m, None); }
            for (b, m) in sr_pool { dev.destroy_buffer(b, None); dev.free_memory(m, None); }
            for (b, m) in [(bstp, mstp), (bsrp, msrp), (bids, mids), (bx, mx), (bxs, mxs), (bxqs, mxqs), (by, my), (byh, myh)] {
                dev.destroy_buffer(b, None); dev.free_memory(m, None);
            }
            dev.destroy_command_pool(pool, None); dev.destroy_device(None); inst.destroy_instance(None);
        }
        return;
    }

    // Dense single-matrix mode
    let n_rot = (340usize * 1024 * 1024 / st_bytes.len()).max(1);
    let mut ring = Vec::with_capacity(n_rot);
    for _ in 0..n_rot { ring.push(upload_buf(&dev, &mem_props, cmd, queue, &st_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, false)); }
    let (bsr, msr) = upload_buf(&dev, &mem_props, cmd, queue, &sr_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, false);
    let (bx, mx) = upload_buf(&dev, &mem_props, cmd, queue, if use_dot4 { &xq_bytes } else { &x_bytes }, vk::BufferUsageFlags::STORAGE_BUFFER, false);
    let (bxs, mxs) = upload_buf(&dev, &mem_props, cmd, queue, &xs_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, false);
    let (bxqs, mxqs) = upload_buf(&dev, &mem_props, cmd, queue, &xqs_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, false);
    let y_sz = (n as u64) * 4;
    let (by, my) = create_buf(&dev, &mem_props, y_sz, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::DEVICE_LOCAL, false);
    let (byh, myh) = create_buf(&dev, &mem_props, y_sz, vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, false);

    let mut bindings = vec![
        vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    if use_dot4 {
        bindings.push(vk::DescriptorSetLayoutBinding::default().binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
        bindings.push(vk::DescriptorSetLayoutBinding::default().binding(5).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
    }
    let dsl = unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap() };
    let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<PushConst>() as u32)];
    let pl_layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&pcr), None).unwrap() };
    let pipe = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl_layout)], None).unwrap()[0] };
    let psizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count((6 * n_rot) as u32)];
    let dpool = unsafe { dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().pool_sizes(&psizes).max_sets(n_rot as u32), None).unwrap() };
    let layouts = vec![dsl; n_rot];
    let dsets = unsafe { dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts)).unwrap() };
    for (idx, &ds) in dsets.iter().enumerate() {
        let bi0 = [vk::DescriptorBufferInfo::default().buffer(ring[idx].0).range(st_bytes.len() as u64)];
        let bi1 = [vk::DescriptorBufferInfo::default().buffer(bsr).range(sr_bytes.len() as u64)];
        let bi2 = [vk::DescriptorBufferInfo::default().buffer(bx).range((if use_dot4 { xq_bytes.len() } else { x_bytes.len() }) as u64)];
        let bi3 = [vk::DescriptorBufferInfo::default().buffer(by).range(y_sz)];
        let bi4 = [vk::DescriptorBufferInfo::default().buffer(bxs).range(xs_bytes.len() as u64)];
        let bi5 = [vk::DescriptorBufferInfo::default().buffer(bxqs).range(xqs_bytes.len() as u64)];
        let mut writes = vec![
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi0),
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi1),
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi2),
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi3),
        ];
        if use_dot4 {
            writes.push(vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi4));
            writes.push(vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(5).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi5));
        }
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
    }

    let pc = PushConst { n, k, s_row_is_f32: is_f32, unit };
    let pcb: &[u8] = unsafe { std::slice::from_raw_parts(&pc as *const _ as *const u8, std::mem::size_of::<PushConst>()) };
    let gx = (n / 16 + tpb - 1) / tpb;

    unsafe {
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_layout, 0, &[dsets[0]], &[]);
        dev.cmd_push_constants(cmd, pl_layout, vk::ShaderStageFlags::COMPUTE, 0, pcb);
        dev.cmd_dispatch(cmd, gx, 1, 1);
        let bar = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        dev.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &bar, &[], &[]);
        dev.cmd_copy_buffer(cmd, by, byh, &[vk::BufferCopy::default().size(y_sz)]);
        dev.end_command_buffer(cmd).unwrap();
        let cmds = [cmd];
        dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null()).unwrap();
        dev.queue_wait_idle(queue).unwrap();
    }
    let y_gpu: Vec<f32> = unsafe {
        let p = dev.map_memory(myh, 0, y_sz, vk::MemoryMapFlags::empty()).unwrap() as *const f32;
        let v = std::slice::from_raw_parts(p, n as usize).to_vec();
        dev.unmap_memory(myh);
        v
    };

    let iters = 60usize;
    unsafe {
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        dev.cmd_reset_query_pool(cmd, qpool, 0, 2);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_push_constants(cmd, pl_layout, vk::ShaderStageFlags::COMPUTE, 0, pcb);
        dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qpool, 0);
        for it in 0..iters {
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_layout, 0, &[dsets[it % n_rot]], &[]);
            dev.cmd_dispatch(cmd, gx, 1, 1);
        }
        dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, 1);
        dev.end_command_buffer(cmd).unwrap();
        let cmds = [cmd];
        dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], vk::Fence::null()).unwrap();
        dev.queue_wait_idle(queue).unwrap();
    }
    let mut ts = [0u64; 2];
    unsafe { dev.get_query_pool_results(qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap() };
    let us_per = ((ts[1].wrapping_sub(ts[0]) as f64) * ts_period / 1000.0) / (iters as f64);
    let total_bytes = (st_bytes.len() + sr_bytes.len() + if use_dot4 { xq_bytes.len() } else { x_bytes.len() }) as f64;
    let gbps = (total_bytes / 1e9) / (us_per / 1e6);

    let (mut err2, mut ref2, mut checked, mut row) = (0.0f64, 0.0f64, 0u32, 0u32);
    while row < n {
        let r = cpu_ref_row(&st_u32, &sr_bytes, &x, n, k, code_id, is_f32 != 0, unit, row);
        let d = (y_gpu[row as usize] as f64) - r;
        err2 += d * d; ref2 += r * r; checked += 1; row += 16;
    }
    let rel = (err2 / ref2.max(1e-30)).sqrt();
    let tol = if use_dot4 { 2e-2 } else { 1e-4 };
    println!(
        "[VK RUST {}] {gname} | code={code_id} [{n},{k}] ({:.2} MB, ring={n_rot}x) | {us_per:.2} us | {gbps:.1} GB/s | chk={checked} rel_l2={rel:.3e} | {}",
        if use_dot4 { "DOT4" } else { "F32 " }, total_bytes / (1024.0 * 1024.0), if rel < tol { "PASS" } else { "FAIL" }
    );
    unsafe {
        dev.destroy_query_pool(qpool, None); dev.destroy_descriptor_pool(dpool, None);
        dev.destroy_pipeline(pipe, None); dev.destroy_shader_module(sm, None);
        dev.destroy_pipeline_layout(pl_layout, None); dev.destroy_descriptor_set_layout(dsl, None);
        for (b, m) in ring { dev.destroy_buffer(b, None); dev.free_memory(m, None); }
        for (b, m) in [(bsr, msr), (bx, mx), (bxs, mxs), (bxqs, mxqs), (by, my), (byh, myh)] {
            dev.destroy_buffer(b, None); dev.free_memory(m, None);
        }
        dev.destroy_command_pool(pool, None); dev.destroy_device(None); inst.destroy_instance(None);
    }
}
