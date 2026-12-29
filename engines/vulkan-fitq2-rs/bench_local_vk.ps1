$exe = "$PSScriptRoot\target\release\vulkan-fitq2-rs.exe"
$spv = "$PSScriptRoot\shaders\spv"
$gpu = 0

Write-Host "=== DENSE SINGLE-MATRIX (SYNTHETIC, COLD >=340MB RING) ==="
& $exe $gpu "$spv\fq2p5_f32.spv"   --synthetic - - 3072  1536  7  0 0.130255 1
& $exe $gpu "$spv\fq2p5_dot4.spv"  --synthetic - - 3072  1536  7  0 0.130255 1 --dot4
& $exe $gpu "$spv\fq3_f32.spv"     --synthetic - - 1536  1536  8  0 0.149048 1
& $exe $gpu "$spv\fq3_dot4.spv"    --synthetic - - 1536  1536  8  0 0.149048 1 --dot4
& $exe $gpu "$spv\fq3p5_f32.spv"   --synthetic - - 1536  1536  9  0 0.145465 1
& $exe $gpu "$spv\fq3p5_dot4.spv"  --synthetic - - 1536  1536  9  0 0.145465 1 --dot4
& $exe $gpu "$spv\fq4_f32.spv"     --synthetic - - 3072  13824 10 0 0.120199 1
& $exe $gpu "$spv\fq4_dot4.spv"    --synthetic - - 3072  13824 10 0 0.120199 1 --dot4
& $exe $gpu "$spv\fq4_dot4_u2.spv" --synthetic - - 3072  13824 10 0 0.120199 1 --dot4
& $exe $gpu "$spv\fq5_f32.spv"     --synthetic - - 3072  8192  12 0 0.033017 1
& $exe $gpu "$spv\fq5_dot4.spv"    --synthetic - - 3072  8192  12 0 0.033017 1 --dot4
& $exe $gpu "$spv\fq6_f32.spv"     --synthetic - - 12288 3072  14 1 0.035498 4
& $exe $gpu "$spv\fq6_dot4.spv"    --synthetic - - 12288 3072  14 1 0.035498 4 --dot4
& $exe $gpu "$spv\fq6_dot4_u2.spv" --synthetic - - 12288 3072  14 1 0.035498 4 --dot4

Write-Host "=== GROUPED k=8 MoE VIA VULKAN 1.3 BDA (1 DISPATCH FOR 8 EXPERTS) ==="
& $exe $gpu "$spv\moe_fq2p5_f32.spv"  --synthetic - - 3072 1536 7 0 0.130255 --moe-k8 --pool 128
& $exe $gpu "$spv\moe_fq2p5_dot4.spv" --synthetic - - 3072 1536 7 0 0.130255 --dot4 --moe-k8 --pool 128
& $exe $gpu "$spv\moe_fq3_f32.spv"    --synthetic - - 1536 1536 8 0 0.149048 --moe-k8 --pool 128
& $exe $gpu "$spv\moe_fq3_dot4.spv"   --synthetic - - 1536 1536 8 0 0.149048 --dot4 --moe-k8 --pool 128
& $exe $gpu "$spv\moe_fq3p5_f32.spv"  --synthetic - - 1536 1536 9 0 0.145465 --moe-k8 --pool 128
& $exe $gpu "$spv\moe_fq3p5_dot4.spv" --synthetic - - 1536 1536 9 0 0.145465 --dot4 --moe-k8 --pool 128
