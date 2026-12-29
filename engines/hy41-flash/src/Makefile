HIPCC ?= /opt/rocm/bin/hipcc
ARCHS ?= gfx1100;gfx1101
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra

all: hy41-tiered-probe hy41-real-parity fitq2_dequant_gfx1100.hsaco fitq2_dequant_gfx1101.hsaco

hy41-tiered-probe: hy41_engine_main.cpp hy41_tiered_loader.hpp
	$(HIPCC) $(CXXFLAGS) -x hip hy41_engine_main.cpp -o $@

hy41-real-parity: hy41_real_parity_test.cpp
	$(HIPCC) $(CXXFLAGS) -x hip hy41_real_parity_test.cpp -o $@

fitq2_dequant_gfx1100.hsaco: ../fitq2_dequant_rdna3.hip
	$(HIPCC) --genco --offload-arch=gfx1100 --rocm-device-lib-path=/opt/rocm/amdgcn/bitcode -O3 -std=c++17 $< -o $@

fitq2_dequant_gfx1101.hsaco: ../fitq2_dequant_rdna3.hip
	$(HIPCC) --genco --offload-arch=gfx1101 --rocm-device-lib-path=/opt/rocm/amdgcn/bitcode -O3 -std=c++17 $< -o $@

clean:
	rm -f hy41-tiered-probe hy41-real-parity *.hsaco
