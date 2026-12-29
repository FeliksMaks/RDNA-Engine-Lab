// Minimal standalone Vulkan 1.3 FITQ 2.0 Prefill GEMM (`Y[M,N] = X_rot[M,K] * W_rot[N,K]^T`) benchmark + parity
// Compiles alongside `vulkan-fitq2-rs` as binary `vulkan-fitq2-prefill`!
use ash::{vk, Entry};
use std::ffi::CStr;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[repr(C)]
#[derive(Clone, Copy)]
struct PrefillPC { m: u32, n: u32, k: u32, s_row_is_f32: u32, unit: f32 }

fn code_meta(c: u32) -> (usize, f64) {
    match c {
        7 => (20, 22.5), 8 => (24, 19.0), 9 => (28, 21.0),
        10 => (32, 28.5), 12 => (40, 114.5), 14 => (48, 120.0),
        _ => panic!("bad code_id {c}"),
    }
}

fn find_st_tensor(path: &str, target: &str) -> Vec<u8> {
    let mut f = File::open(path).unwrap();
    let mut lb = [0u8; 8]; f.read_exact(&mut lb).unwrap();
    let hl = u64::from_le_bytes(lb);
    let mut hb = vec![0u8; hl as usize]; f.read_exact(&mut hb).unwrap();
    let h = String::from_utf8_lossy(&hb);
    let pos = h.find(&format!("\"{target}\":")).unwrap();
    let end = h[pos..].find('}').unwrap() + pos;
    let rec = &h[pos..=end];
    let op = rec.find("\"data_offsets\":[").unwrap() + 16;
    let cm = rec[op..].find(',').unwrap() + op;
    let cl = rec[cm..].find(']').unwrap() + cm;
    let o0: u64 = rec[op..cm].trim().parse().unwrap();
    let o1: u64 = rec[cm + 1..cl].trim().parse().unwrap();
    let mut d = vec![0u8; (o1 - o0) as usize];
    f.seek(SeekFrom::Start(8 + hl + o0)).unwrap();
    f.read_exact(&mut d).unwrap();
    d
}

fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits(); let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    if e <= 0 { s } else if e >= 31 { s | 0x7C00 } else { s | ((e as u16) << 10) | (((b & 0x7FFFFF) >> 13) as u16) }
}

fn fp16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let mut e = ((h >> 10) & 0x1F) as u32;
    let mut m = (h & 0x3FF) as u32;
    let bits = if e == 31 { s | 0x7F80_0000 | (m << 13) }
    else if e != 0 { s | ((e + 112) << 23) | (m << 13) }
    else if m == 0 { s }
    else { e = 113; while (m & 0x400) == 0 { m <<= 1; e -= 1; } s | (e << 23) | ((m & 0x3FF) << 13) };
    f32::from_bits(bits)
}

#[inline]
fn nib4(u: u32) -> u32 { (u & 0x0F0F_0F0F).wrapping_add((u >> 4) & 0x0F0F_0F0F) }

fn dec_cpu(tw: &[u32], code_id: u32, t: usize) -> u32 {
    const K0: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
    const K1: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];
    let ar = |wp: u32, wc: u32, sh: u32| -> u32 { (((wp as u64) << 32) | (wc as u64)).wrapping_shr(sh) as u32 };
    match code_id {
        7 => { let end = (10 * (t + 1)) as u32; let w = ((end - 1) >> 5) as usize; let p = if w == 0 { 19 } else { w - 1 }; let x = ar(tw[p], tw[w], (((w as u32) + 1) << 5) - end); let ph = t & 3; nib4(x.wrapping_mul(K0[ph])).wrapping_add(x.wrapping_mul(K1[ph]) & 0x0F0F_0F0F) }
        8 => { let w = t >> 2; let p = if w == 0 { 15 } else { w - 1 }; let ph = t & 3; let x = ar(tw[p], tw[w], 24 - ((ph as u32) << 3)); nib4(x.wrapping_mul(K0[ph])).wrapping_add(((tw[16 + (t >> 3)] >> (t & 7)) & 0x0101_0101) << 3) }
        9 => { let end = (6 * (t + 1)) as u32; let w = ((end - 1) >> 5) as usize; let p = if w == 0 { 11 } else { w - 1 }; let x = ar(tw[p], tw[w], (((w as u32) + 1) << 5) - end) & 0x00FF_FFFF; let ph = t & 3; nib4(x.wrapping_mul(K0[ph])).wrapping_add(((tw[12 + (t >> 2)] >> (ph << 1)) & 0x0303_0303) << 2) }
        10 => { let w = t >> 2; let p = if w == 0 { 15 } else { w - 1 }; let ph = t & 3; let x = ar(tw[p], tw[w], 24 - ((ph as u32) << 3)); nib4(x.wrapping_mul(K0[ph])).wrapping_add(x.wrapping_mul(K1[ph]) & 0x0F0F_0F0F).wrapping_add(((tw[16 + (t >> 2)] >> (ph << 1)) & 0x0303_0303) << 2) }
        12 => { let w = t >> 2; let p = if w == 0 { 15 } else { w - 1 }; let ph4 = t & 3; let x = ar(tw[p], tw[w], 24 - ((ph4 as u32) << 3)); let c = nib4(x.wrapping_mul(K0[ph4])).wrapping_add(x.wrapping_mul(K1[ph4]) & 0x0F0F_0F0F); let g = t >> 3; let ph = t & 7; let wf = &tw[16 + 3 * g..]; let f = if ph < 6 { (wf[ph / 2] >> ((ph & 1) * 3)) & 0x0707_0707 } else if ph == 6 { ((wf[0] >> 6) & 0x0303_0303) | ((wf[1] >> 4) & 0x0404_0404) } else { ((wf[1] >> 7) & 0x0101_0101) | ((wf[2] >> 5) & 0x0606_0606) }; (c << 2).wrapping_add(7u32.wrapping_mul(f)) }
        14 => { let w = t >> 2; let p = if w == 0 { 15 } else { w - 1 }; let ph4 = t & 3; let x = ar(tw[p], tw[w], 24 - ((ph4 as u32) << 3)); let c = nib4(x.wrapping_mul(K0[ph4])).wrapping_add(nib4(x.wrapping_mul(K1[ph4]))); 3u32.wrapping_mul(c).wrapping_add(((tw[16 + (t >> 1)] >> ((t & 1) << 2)) & 0x0F0F_0F0F) << 2) }
        _ => panic!("bad code"),
    }
}

fn ref_val(st: &[u32], sr: &[u8], xm: &[f32], n: u32, k: u32, code_id: u32, is_f32: bool, unit: f32, row: u32) -> f64 {
    let (wt, centre) = code_meta(code_id);
    let tn_c = (n / 16) as usize; let tk_c = (k / 16) as usize;
    let tn = (row / 16) as usize; let r = (row & 15) as usize;
    let mut acc = 0.0f64;
    for tk in 0..tk_c {
        let tw = &st[(tk * tn_c + tn) * wt..][..wt];
        for g in 0..4 {
            let p = dec_cpu(tw, code_id, r * 4 + g);
            let xb = tk * 16 + g * 4;
            for i in 0..4 { acc += (((p >> (i * 8)) & 0xFF) as f64 - centre) * (xm[xb + i] as f64); }
        }
    }
    let sc = if is_f32 { f32::from_le_bytes(sr[row as usize * 4..row as usize * 4 + 4].try_into().unwrap()) as f64 }
             else { fp16_to_f32(u16::from_le_bytes(sr[row as usize * 2..row as usize * 2 + 2].try_into().unwrap())) as f64 };
    (acc * unit as f64) * sc
}

fn find_mt(mp: &vk::PhysicalDeviceMemoryProperties, bits: u32, fl: vk::MemoryPropertyFlags) -> u32 {
    (0..mp.memory_type_count).find(|&i| (bits & (1 << i)) != 0 && (mp.memory_types[i as usize].property_flags & fl) == fl).unwrap()
}

fn mk_buf(dev: &ash::Device, mp: &vk::PhysicalDeviceMemoryProperties, sz: u64, u: vk::BufferUsageFlags, fl: vk::MemoryPropertyFlags) -> (vk::Buffer, vk::DeviceMemory) {
    let b = unsafe { dev.create_buffer(&vk::BufferCreateInfo::default().size(sz).usage(u).sharing_mode(vk::SharingMode::EXCLUSIVE), None).unwrap() };
    let r = unsafe { dev.get_buffer_memory_requirements(b) };
    let m = unsafe { dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(find_mt(mp, r.memory_type_bits, fl)), None).unwrap() };
    unsafe { dev.bind_buffer_memory(b, m, 0).unwrap() };
    (b, m)
}

fn up_buf(dev: &ash::Device, mp: &vk::PhysicalDeviceMemoryProperties, cmd: vk::CommandBuffer, q: vk::Queue, data: &[u8]) -> (vk::Buffer, vk::DeviceMemory) {
    let sz = data.len() as u64;
    let (s, sm) = mk_buf(dev, mp, sz, vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT);
    unsafe { let p = dev.map_memory(sm, 0, sz, vk::MemoryMapFlags::empty()).unwrap() as *mut u8; std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()); dev.unmap_memory(sm); }
    let (d, dm) = mk_buf(dev, mp, sz, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    unsafe {
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        dev.cmd_copy_buffer(cmd, s, d, &[vk::BufferCopy::default().size(sz)]);
        dev.end_command_buffer(cmd).unwrap();
        dev.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null()).unwrap();
        dev.queue_wait_idle(q).unwrap();
        dev.destroy_buffer(s, None); dev.free_memory(sm, None);
    }
    (d, dm)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 12 { eprintln!("Usage: {} <gpu> <spv> <shard|--synthetic> <st> <sr> <M> <BM> <N> <K> <code_id> <is_f32> [unit]", a[0]); std::process::exit(2); }
    let gpu: usize = a[1].parse().unwrap();
    let spv_p = &a[2]; let shard = &a[3]; let stn = &a[4]; let srn = &a[5];
    let m: u32 = a[6].parse().unwrap(); let bm: u32 = a[7].parse().unwrap();
    let n: u32 = a[8].parse().unwrap(); let k: u32 = a[9].parse().unwrap();
    let cid: u32 = a[10].parse().unwrap(); let is_f32: u32 = a[11].parse().unwrap();
    let unit: f32 = if a.len() > 12 { a[12].parse().unwrap() } else { 0.05 };
    let (wt, _) = code_meta(cid);

    let (st_b, sr_b) = if shard == "--synthetic" {
        let words = (n as usize / 16) * (k as usize / 16) * wt;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (cid as u64);
        let mut st = vec![0u8; words * 4];
        for i in 0..words { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1); st[i * 4..i * 4 + 4].copy_from_slice(&((rng >> 32) as u32).to_le_bytes()); }
        let mut sr = Vec::new();
        for r in 0..n { let v = 0.25 + ((r % 17) as f32) * 0.04; if is_f32 != 0 { sr.extend_from_slice(&v.to_le_bytes()); } else { sr.extend_from_slice(&f32_to_f16(v).to_le_bytes()); } }
        (st, sr)
    } else { (find_st_tensor(shard, stn), find_st_tensor(shard, srn)) };
    let st_u32: Vec<u32> = st_b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();

    let mut x = vec![0.0f32; (m as usize) * (k as usize)];
    let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
    for v in &mut x { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *v = (((rng >> 40) & 0xFFFFFF) as f32) / 8388608.0 - 1.0; }
    let tk_c = k as usize / 16;
    let mut xq = vec![0i32; (m as usize) * (k as usize / 4)];
    let mut xs = vec![0.0f32; (m as usize) * tk_c];
    let mut xqs = vec![0i32; (m as usize) * tk_c];
    for rm in 0..m as usize {
        for tk in 0..tk_c {
            let mut mx = 1e-12f32; for i in 0..16 { mx = mx.max(x[rm * k as usize + tk * 16 + i].abs()); }
            let sc = mx / 127.0; xs[rm * tk_c + tk] = sc; let mut sm = 0i32;
            for g in 0..4 { let mut pk = 0u32; for i in 0..4 { let qv = (x[rm * k as usize + tk * 16 + g * 4 + i] / sc).round().clamp(-127.0, 127.0) as i32; sm += qv; pk |= ((qv as i8 as u8) as u32) << (i * 8); } xq[rm * (k as usize / 4) + tk * 4 + g] = pk as i32; }
            xqs[rm * tk_c + tk] = sm;
        }
    }
    let to_b = |s: &[i32]| s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let xqb = to_b(&xq); let xqsb = to_b(&xqs);
    let xsb: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let spv_raw = std::fs::read(spv_p).unwrap();
    let spv_w: Vec<u32> = spv_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();

    let entry = unsafe { Entry::load().unwrap() };
    let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let inst = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap() };
    let pdev = unsafe { inst.enumerate_physical_devices().unwrap()[gpu] };
    let props = unsafe { inst.get_physical_device_properties(pdev) };
    let gname = unsafe { CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy() };
    let tsp = props.limits.timestamp_period as f64;
    let mp = unsafe { inst.get_physical_device_memory_properties(pdev) };
    let qfam = unsafe { inst.get_physical_device_queue_family_properties(pdev) }.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
    let prios = [1.0f32];
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default().shader_int8(true);
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default().shader_integer_dot_product(true);
    let dev = unsafe { inst.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&[vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prios)]).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13), None).unwrap() };
    let q = unsafe { dev.get_device_queue(qfam, 0) };
    let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).unwrap() };
    let cmd = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap()[0] };
    let qp = unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).unwrap() };

    let (bst, mst) = up_buf(&dev, &mp, cmd, q, &st_b);
    let (bsr, msr) = up_buf(&dev, &mp, cmd, q, &sr_b);
    let (bxq, mxq) = up_buf(&dev, &mp, cmd, q, &xqb);
    let (bxs, mxs) = up_buf(&dev, &mp, cmd, q, &xsb);
    let (bxqs, mxqs) = up_buf(&dev, &mp, cmd, q, &xqsb);
    let ysz = (m as u64) * (n as u64) * 4;
    let (by, my) = mk_buf(&dev, &mp, ysz, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let (byh, myh) = mk_buf(&dev, &mp, ysz, vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT);

    let bs: Vec<_> = (0..6u32).map(|b| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
    let dsl = unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bs), None).unwrap() };
    let pl = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&[vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(20)]), None).unwrap() };
    let sm = unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_w), None).unwrap() };
    let pipe = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(CStr::from_bytes_with_nul(b"main\0").unwrap())).layout(pl)], None).unwrap()[0] };
    let dp = unsafe { dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().pool_sizes(&[vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(6)]).max_sets(1), None).unwrap() };
    let ds = unsafe { dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dp).set_layouts(&[dsl])).unwrap()[0] };
    let infos = [(0, bst, st_b.len() as u64), (1, bsr, sr_b.len() as u64), (2, bxq, xqb.len() as u64), (3, by, ysz), (4, bxs, xsb.len() as u64), (5, bxqs, xqsb.len() as u64)];
    let bis: Vec<_> = infos.iter().map(|&(_, b, sz)| [vk::DescriptorBufferInfo::default().buffer(b).range(sz)]).collect();
    let wrs: Vec<_> = infos.iter().enumerate().map(|(i, &(bn, _, _))| vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(bn).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bis[i])).collect();
    unsafe { dev.update_descriptor_sets(&wrs, &[]) };

    let pc = PrefillPC { m, n, k, s_row_is_f32: is_f32, unit };
    let pcb: &[u8] = unsafe { std::slice::from_raw_parts(&pc as *const _ as *const u8, 20) };
    let gx = n / 16; let gy = (m + bm - 1) / bm;

    // Warm + verify
    unsafe {
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &[ds], &[]);
        dev.cmd_push_constants(cmd, pl, vk::ShaderStageFlags::COMPUTE, 0, pcb);
        dev.cmd_dispatch(cmd, gx, gy, 1);
        dev.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)], &[], &[]);
        dev.cmd_copy_buffer(cmd, by, byh, &[vk::BufferCopy::default().size(ysz)]);
        dev.end_command_buffer(cmd).unwrap();
        dev.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null()).unwrap();
        dev.queue_wait_idle(q).unwrap();
    }
    let yg: Vec<f32> = unsafe { let p = dev.map_memory(myh, 0, ysz, vk::MemoryMapFlags::empty()).unwrap() as *const f32; let v = std::slice::from_raw_parts(p, (m * n) as usize).to_vec(); dev.unmap_memory(myh); v };

    let iters = 30usize;
    unsafe {
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        dev.cmd_reset_query_pool(cmd, qp, 0, 2);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &[ds], &[]);
        dev.cmd_push_constants(cmd, pl, vk::ShaderStageFlags::COMPUTE, 0, pcb);
        dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
        for _ in 0..iters { dev.cmd_dispatch(cmd, gx, gy, 1); }
        dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
        dev.end_command_buffer(cmd).unwrap();
        dev.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null()).unwrap();
        dev.queue_wait_idle(q).unwrap();
    }
    let mut ts = [0u64; 2];
    unsafe { dev.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap() };
    let us = ((ts[1].wrapping_sub(ts[0]) as f64) * tsp / 1000.0) / (iters as f64);
    let macs = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = (macs / 1e12) / (us / 1e6);
    let eff_gbps = ((st_b.len() + sr_b.len()) as f64 / 1e9) * (m as f64) / (us / 1e6);

    let (mut e2, mut r2, mut chk) = (0.0f64, 0.0f64, 0u32);
    for rm in [0u32, m / 2, m - 1] {
        let mut row = 0u32;
        while row < n {
            let rv = ref_val(&st_u32, &sr_b, &x[rm as usize * k as usize..(rm as usize + 1) * k as usize], n, k, cid, is_f32 != 0, unit, row);
            let d = yg[(rm * n + row) as usize] as f64 - rv;
            e2 += d * d; r2 += rv * rv; chk += 1; row += 128;
        }
    }
    let rel = (e2 / r2.max(1e-30)).sqrt();
    println!("[VK PREFILL BM={bm:2}] {gname} | c={cid:2} M={m:3} [{n},{k}] | {us:7.2} us | {tflops:5.2} TF/s | eff_w={eff_gbps:7.1} GB/s | chk={chk} rel={rel:.3e} | {}", if rel < 2e-2 { "PASS" } else { "FAIL" });
    unsafe {
        dev.destroy_query_pool(qp, None); dev.destroy_descriptor_pool(dp, None); dev.destroy_pipeline(pipe, None); dev.destroy_shader_module(sm, None);
        dev.destroy_pipeline_layout(pl, None); dev.destroy_descriptor_set_layout(dsl, None);
        for (b, mm) in [(bst, mst), (bsr, msr), (bxq, mxq), (bxs, mxs), (bxqs, mxqs), (by, my), (byh, myh)] { dev.destroy_buffer(b, None); dev.free_memory(mm, None); }
        dev.destroy_command_pool(pool, None); dev.destroy_device(None); inst.destroy_instance(None);
    }
}
