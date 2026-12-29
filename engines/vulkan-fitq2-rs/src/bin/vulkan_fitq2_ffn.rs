// End-to-End Zero-CPU-Roundtrip Vulkan 1.3 FITQ 2.0 FFN Prefill Benchmark (NemoChonk L0: w1 -> relu2 -> w2)
// Chains 5 compute dispatches inside ONE Vulkan command buffer with compute-compute memory barriers:
//   1) fwht128_q8_row (K=3072)   -> x_q8, x_scale, x_qsum
//   2) INT8 WMMA w1 [12288,3072] -> h1 [M, 12288]
//   3) relu2                     -> h1 [M, 12288]
//   4) fwht128_q8_row (K=12288)  -> h_q8, h_scale, h_qsum
//   5) INT8 WMMA w2 [3072,12288] -> y [M, 3072]
use ash::{vk, Entry};
use std::ffi::CStr;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[repr(C)]
#[derive(Clone, Copy)]
struct FwhtPC { m: u32, k: u32, use_signs: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct GemmPC { m: u32, n: u32, k: u32, s_row_is_f32: u32, unit: f32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct ReluPC { total: u32 }

fn find_st(path: &str, target: &str) -> Vec<u8> {
    let mut f = File::open(path).unwrap();
    let mut lb = [0u8; 8]; f.read_exact(&mut lb).unwrap();
    let hl = u64::from_le_bytes(lb); let mut hb = vec![0u8; hl as usize]; f.read_exact(&mut hb).unwrap();
    let h = String::from_utf8_lossy(&hb);
    let pos = h.find(&format!("\"{target}\":")).unwrap(); let end = h[pos..].find('}').unwrap() + pos;
    let rec = &h[pos..=end]; let op = rec.find("\"data_offsets\":[").unwrap() + 16;
    let cm = rec[op..].find(',').unwrap() + op; let cl = rec[cm..].find(']').unwrap() + cm;
    let o0: u64 = rec[op..cm].trim().parse().unwrap(); let o1: u64 = rec[cm + 1..cl].trim().parse().unwrap();
    let mut d = vec![0u8; (o1 - o0) as usize]; f.seek(SeekFrom::Start(8 + hl + o0)).unwrap(); f.read_exact(&mut d).unwrap(); d
}
fn find_mt(mp: &vk::PhysicalDeviceMemoryProperties, bits: u32, fl: vk::MemoryPropertyFlags) -> u32 {
    (0..mp.memory_type_count).find(|&i| (bits & (1 << i)) != 0 && (mp.memory_types[i as usize].property_flags & fl) == fl).unwrap()
}
fn mk_buf(dev: &ash::Device, mp: &vk::PhysicalDeviceMemoryProperties, sz: u64, u: vk::BufferUsageFlags, fl: vk::MemoryPropertyFlags) -> (vk::Buffer, vk::DeviceMemory) {
    let b = unsafe { dev.create_buffer(&vk::BufferCreateInfo::default().size(sz).usage(u).sharing_mode(vk::SharingMode::EXCLUSIVE), None).unwrap() };
    let r = unsafe { dev.get_buffer_memory_requirements(b) };
    let m = unsafe { dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(find_mt(mp, r.memory_type_bits, fl)), None).unwrap() };
    unsafe { dev.bind_buffer_memory(b, m, 0).unwrap() }; (b, m)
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
        dev.queue_wait_idle(q).unwrap(); dev.destroy_buffer(s, None); dev.free_memory(sm, None);
    }
    (d, dm)
}
fn load_spv(dev: &ash::Device, path: &str) -> vk::ShaderModule {
    let raw = std::fs::read(path).unwrap();
    let w: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&w), None).unwrap() }
}
fn mk_dsl(dev: &ash::Device, n_binds: u32) -> vk::DescriptorSetLayout {
    let bs: Vec<_> = (0..n_binds).map(|b| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
    unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bs), None).unwrap() }
}
fn mk_pipe(dev: &ash::Device, dsl: vk::DescriptorSetLayout, pc_sz: u32, sm: vk::ShaderModule, req32: bool) -> (vk::PipelineLayout, vk::Pipeline) {
    let pl = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&[vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(pc_sz)]), None).unwrap() };
    let mut rsg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(CStr::from_bytes_with_nul(b"main\0").unwrap());
    if req32 { stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut rsg); }
    let pipe = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl)], None).unwrap()[0] };
    (pl, pipe)
}
fn bind_ds(dev: &ash::Device, ds: vk::DescriptorSet, bufs: &[(vk::Buffer, u64)]) {
    let bis: Vec<_> = bufs.iter().map(|&(b, sz)| [vk::DescriptorBufferInfo::default().buffer(b).range(sz)]).collect();
    let wrs: Vec<_> = (0..bufs.len()).map(|i| vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bis[i])).collect();
    unsafe { dev.update_descriptor_sets(&wrs, &[]) };
}
fn c_barrier(dev: &ash::Device, cmd: vk::CommandBuffer) {
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)],
            &[], &[],
        );
    }
}
fn as_bytes<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("Usage: {} <gpu> <shard_l0> <spv_dir> <wmma1_spv_name> <M> <m_wg1> <n_wg1> [wmma2_spv_name] [m_wg2] [n_wg2]", a[0]);
        std::process::exit(2);
    }
    let gpu: usize = a[1].parse().unwrap();
    let shard = &a[2];
    let spv_dir = &a[3];
    let wmma_name = &a[4];
    let m: u32 = a[5].parse().unwrap();
    let m_wg: u32 = a[6].parse().unwrap();
    let n_wg: u32 = a[7].parse().unwrap();
    let wmma2_name = if a.len() > 8 { &a[8] } else { wmma_name };
    let m_wg2: u32 = if a.len() > 9 { a[9].parse().unwrap() } else { m_wg };
    let n_wg2: u32 = if a.len() > 10 { a[10].parse().unwrap() } else { n_wg };
    let (d_model, d_ff): (u32, u32) = (3072, 12288);

    // Load real NemoChonk L0 FFN fq6 weights (w1 [12288,3072] + w2 [3072,12288])
    let w1_st = find_st(shard, "model.language_model.layers.0.ffn.w1.pre_mask.streams");
    let w1_sr = find_st(shard, "model.language_model.layers.0.ffn.w1.pre_mask.s_row");
    let w1_sg = find_st(shard, "model.language_model.layers.0.ffn.w1.pre_mask.out_signs");
    let w2_st = find_st(shard, "model.language_model.layers.0.ffn.w2.streams");
    let w2_sr = find_st(shard, "model.language_model.layers.0.ffn.w2.s_row");
    let w2_sg = find_st(shard, "model.language_model.layers.0.ffn.w2.out_signs");
    let w_mb = (w1_st.len() + w1_sr.len() + w2_st.len() + w2_sr.len()) as f64 / 1e6;

    // Input activations [M, 3072]
    let mut x = vec![0.0f32; (m as usize) * (d_model as usize)];
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for v in &mut x { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1); *v = (((rng >> 40) & 0xFFFFFF) as f32) / 8388608.0 - 1.0; }
    let x_b: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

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
    let exts = [vk::KHR_COOPERATIVE_MATRIX_NAME.as_ptr()];
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(true).shader_int8(true).vulkan_memory_model(true);
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true);
    let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let dev = unsafe { inst.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&[vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prios)]).enabled_extension_names(&exts).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13).push_next(&mut fcm), None).unwrap() };
    let q = unsafe { dev.get_device_queue(qfam, 0) };
    let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).unwrap() };
    let cmd = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap()[0] };
    let qp = unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(6), None).unwrap() };

    let st_u = vk::BufferUsageFlags::STORAGE_BUFFER;
    let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let (bw1, _) = up_buf(&dev, &mp, cmd, q, &w1_st);
    let (bs1, _) = up_buf(&dev, &mp, cmd, q, &w1_sr);
    let (bg1, _) = up_buf(&dev, &mp, cmd, q, &w1_sg);
    let (bw2, _) = up_buf(&dev, &mp, cmd, q, &w2_st);
    let (bs2, _) = up_buf(&dev, &mp, cmd, q, &w2_sr);
    let (bg2, _) = up_buf(&dev, &mp, cmd, q, &w2_sg);
    let (bx, _)  = up_buf(&dev, &mp, cmd, q, &x_b);

    let sz_h1 = (m as u64) * (d_ff as u64) * 4;
    let sz_y  = (m as u64) * (d_model as u64) * 4;
    let sz_xq8 = (m as u64) * (d_model as u64);
    let sz_hq8 = (m as u64) * (d_ff as u64);
    let sz_sc  = (m as u64) * 4;
    let (bh1, _)  = mk_buf(&dev, &mp, sz_h1, st_u, dl);
    let (by, _)   = mk_buf(&dev, &mp, sz_y, st_u | vk::BufferUsageFlags::TRANSFER_SRC, dl);
    let (byh, myh)= mk_buf(&dev, &mp, sz_y, vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT);
    let (bxq, _)  = mk_buf(&dev, &mp, sz_xq8, st_u, dl);
    let (bhq, _)  = mk_buf(&dev, &mp, sz_hq8, st_u, dl);
    let (bxs, _)  = mk_buf(&dev, &mp, sz_sc, st_u, dl);
    let (bxu, _)  = mk_buf(&dev, &mp, sz_sc, st_u, dl);
    let (bhs, _)  = mk_buf(&dev, &mp, sz_sc, st_u, dl);
    let (bhu, _)  = mk_buf(&dev, &mp, sz_sc, st_u, dl);
    let (bxrt, _) = mk_buf(&dev, &mp, sz_h1, st_u, dl); // scratch fits both M*3072 and M*12288

    let sm_fw = load_spv(&dev, &format!("{spv_dir}/fwht128_q8_row.spv"));
    let sm_r2 = load_spv(&dev, &format!("{spv_dir}/relu2.spv"));
    let sm_wm = load_spv(&dev, &format!("{spv_dir}/{wmma_name}"));
    let sm_wm2 = load_spv(&dev, &format!("{spv_dir}/{wmma2_name}"));

    let dsl_fw = mk_dsl(&dev, 6);
    let dsl_r2 = mk_dsl(&dev, 2);
    let dsl_wm = mk_dsl(&dev, 6);
    let (pl_fw, p_fw) = mk_pipe(&dev, dsl_fw, 12, sm_fw, true);
    let (pl_r2, p_r2) = mk_pipe(&dev, dsl_r2, 4,  sm_r2, false);
    let (pl_wm, p_wm) = mk_pipe(&dev, dsl_wm, 20, sm_wm, true);
    let (pl_wm2, p_wm2) = mk_pipe(&dev, dsl_wm, 20, sm_wm2, true);

    let dp = unsafe { dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().pool_sizes(&[vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(30)]).max_sets(5), None).unwrap() };
    let sets = unsafe { dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dp).set_layouts(&[dsl_fw, dsl_wm, dsl_r2, dsl_fw, dsl_wm])).unwrap() };
    bind_ds(&dev, sets[0], &[(bx, sz_y), (bg1, w1_sg.len() as u64), (bxq, sz_xq8), (bxs, sz_sc), (bxu, sz_sc), (bxrt, sz_h1)]);
    bind_ds(&dev, sets[1], &[(bw1, w1_st.len() as u64), (bs1, w1_sr.len() as u64), (bxq, sz_xq8), (bxs, sz_sc), (bxu, sz_sc), (bh1, sz_h1)]);
    bind_ds(&dev, sets[2], &[(bh1, sz_h1), (bh1, sz_h1)]);
    bind_ds(&dev, sets[3], &[(bh1, sz_h1), (bg2, w2_sg.len() as u64), (bhq, sz_hq8), (bhs, sz_sc), (bhu, sz_sc), (bxrt, sz_h1)]);
    bind_ds(&dev, sets[4], &[(bw2, w2_st.len() as u64), (bs2, w2_sr.len() as u64), (bhq, sz_hq8), (bhs, sz_sc), (bhu, sz_sc), (by, sz_y)]);

    let fw1_pc = FwhtPC { m, k: d_model, use_signs: 0 };
    let gm1_pc = GemmPC { m, n: d_ff, k: d_model, s_row_is_f32: 1, unit: 0.0354977548122406 };
    let rl_pc  = ReluPC { total: m * d_ff };
    let fw2_pc = FwhtPC { m, k: d_ff, use_signs: 0 };
    let gm2_pc = GemmPC { m, n: d_model, k: d_ff, s_row_is_f32: 1, unit: 0.0354977548122406 };

    let gy = (m + m_wg - 1) / m_wg;
    let gy2 = (m + m_wg2 - 1) / m_wg2;
    let gx1 = (d_ff + n_wg - 1) / n_wg;
    let gx2 = (d_model + n_wg2 - 1) / n_wg2;
    let gr = (m * d_ff + 255) / 256;

    // Warmup + sanity finite check
    let rec_chain = |dev: &ash::Device, cmd: vk::CommandBuffer, stamp: bool| unsafe {
        if stamp { dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0); }
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_fw);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_fw, 0, &[sets[0]], &[]);
        dev.cmd_push_constants(cmd, pl_fw, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&fw1_pc));
        dev.cmd_dispatch(cmd, m, 1, 1);
        c_barrier(dev, cmd);
        if stamp { dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1); }

        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_wm);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_wm, 0, &[sets[1]], &[]);
        dev.cmd_push_constants(cmd, pl_wm, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&gm1_pc));
        dev.cmd_dispatch(cmd, gx1, gy, 1);
        c_barrier(dev, cmd);
        if stamp { dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 2); }

        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_r2);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_r2, 0, &[sets[2]], &[]);
        dev.cmd_push_constants(cmd, pl_r2, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&rl_pc));
        dev.cmd_dispatch(cmd, gr, 1, 1);
        c_barrier(dev, cmd);
        if stamp { dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 3); }

        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_fw);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_fw, 0, &[sets[3]], &[]);
        dev.cmd_push_constants(cmd, pl_fw, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&fw2_pc));
        dev.cmd_dispatch(cmd, m, 1, 1);
        c_barrier(dev, cmd);
        if stamp { dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 4); }

        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_wm2);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_wm2, 0, &[sets[4]], &[]);
        dev.cmd_push_constants(cmd, pl_wm2, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&gm2_pc));
        dev.cmd_dispatch(cmd, gx2, gy2, 1);
        if stamp { dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 5); }
    };

    // Warmup + copy back for finiteness check
    unsafe {
        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        for _ in 0..3 { rec_chain(&dev, cmd, false); c_barrier(&dev, cmd); }
        dev.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)], &[], &[]);
        dev.cmd_copy_buffer(cmd, by, byh, &[vk::BufferCopy::default().size(sz_y)]);
        dev.end_command_buffer(cmd).unwrap();
        dev.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null()).unwrap();
        dev.queue_wait_idle(q).unwrap();
    }
    let y_ok = unsafe {
        let p = dev.map_memory(myh, 0, sz_y, vk::MemoryMapFlags::empty()).unwrap() as *const f32;
        let sl = std::slice::from_raw_parts(p, (m * d_model) as usize);
        let finite = sl.iter().all(|v| v.is_finite());
        let l2: f64 = sl.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        dev.unmap_memory(myh);
        (finite, l2)
    };

    // Measure 20 chained back-to-back iterations + 1 stage-stamped run
    let mut ts = [0u64; 6];
    let mut stage_us = [0.0f64; 5];
    let iters = 20usize;
    for _ in 0..iters {
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            dev.cmd_reset_query_pool(cmd, qp, 0, 6);
            rec_chain(&dev, cmd, true);
            dev.end_command_buffer(cmd).unwrap();
            dev.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null()).unwrap();
            dev.queue_wait_idle(q).unwrap();
            dev.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
        }
        for s in 0..5 { stage_us[s] += (ts[s + 1].wrapping_sub(ts[s]) as f64) * tsp / 1000.0; }
    }
    for s in 0..5 { stage_us[s] /= iters as f64; }
    let tot_us: f64 = stage_us.iter().sum();
    let tot_ops = 4.0 * (m as f64) * (d_model as f64) * (d_ff as f64);
    let tops = (tot_ops / 1e12) / (tot_us / 1e6);
    println!(
        "[VK FFN L0] {gname} | M={m:3} wg1={m_wg}x{n_wg} wg2={m_wg2}x{n_wg2} W={w_mb:.1}MB | fw1={:.1} w1={:.1} relu2={:.1} fw2={:.1} w2={:.1} | TOTAL={tot_us:.1} us ({tops:.2} TOP/s, {:.0} tok/s-eq 1L) | finite={} l2={:.2}",
        stage_us[0], stage_us[1], stage_us[2], stage_us[3], stage_us[4],
        (m as f64) / (tot_us / 1e6), y_ok.0, y_ok.1
    );
    unsafe { dev.destroy_device(None); inst.destroy_instance(None); }
}
