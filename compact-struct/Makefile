PYTHON ?= python3
CC ?= cc
CXX ?= c++
NVCC ?= nvcc
CUDA_ARCH ?= sm_86
CUDA_MP_ARCH ?= 86
SERVER ?= binyu@server
REMOTE_DIR ?= /home/binyu/compact_struct
SIBLING_PYTHONPATH ?= ../decomposition/scripts
VITIS_HLS ?= /data2/Xilinx/Vitis/2020.1/bin/vitis_hls
VPLUSPLUS ?= /data2/Xilinx/Vitis/2020.1/bin/v++
U50LV_PLATFORM ?= xilinx_u50lv_gen3x4_xdma_base_2
FF_H ?= 1142
FF_SECRET ?= 796
EC_ORDER ?= 541

.PHONY: all cuda cuda-mp cuda-mp-check cuda-mp8 cuda-mp8-check cuda-mp16 cuda-mp16-check cuda-mp32 cuda-mp32-check cuda-mp64 cuda-mp64-check cuda-mp128 cuda-mp128-check cuda-mp256 cuda-mp256-check cuda-mp256-library cuda-mp256-library-check cuda-mp128-library cuda-mp128-library-check cuda-mp64-library cuda-mp64-library-check cuda-mp32-library cuda-mp32-library-check cuda-mp16-library cuda-mp16-library-check cuda-mp8-library cuda-mp8-library-check cuda-mp-library cuda-mp-library-check scheduler-mp256-check scheduler-mp128-check scheduler-mp128-solve-check scheduler-mp128-adaptive-check scheduler-mp64-check scheduler-mp64-solve-check scheduler-mp64-adaptive-check scheduler-mp32-check scheduler-mp32-solve-check scheduler-mp32-adaptive-check scheduler-mp16-check scheduler-mp16-solve-check scheduler-mp16-adaptive-check scheduler-mp8-check scheduler-mp-check scheduler-mp-solve-check scheduler-mp-adaptive-check cofactor-pair-check cofactor-gcd-check large-prime-check viz viz-check singleton-filter-check singleton-filter-mp64-check singleton-filter-mp128-check native-arena native-arena-check native-krylov native-krylov-check pinned-view-check pinned-views-check native-scheduler-check wiedemann-check csr-krylov-check block-wiedemann-check matrix-wiedemann-check prime-power-check factorization-check ecm-check cuda-library c-engine mp-c-engine mp8-c-engine mp8-c-check mp16-c-engine mp16-c-check mp32-c-engine mp32-c-check mp64-c-engine mp64-c-check mp128-c-engine mp128-c-check mp256-c-engine mp256-c-check mp512-c-engine mp512-c-check factor-base-wide-check remote-cuda remote-c-engine c-check mp-check mp-c-check dag-check ff-check ecdlp-check fpga-synth fpga-runner \
        fpga-platform bench-cuda bench-c-p2311 bench-c-large bench-ladder bench-full bench-ecdlp bench-dag server-sync check clean

all: cuda cuda-library c-engine fpga-synth

c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -o build/dlp_engine c/dlp_engine.c

mp-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp c/dlp_engine_mp.c

mp8-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp8 c/dlp_engine_mp8.c

mp16-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp16 c/dlp_engine_mp16.c

mp32-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp32 c/dlp_engine_mp32.c

mp64-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp64 c/dlp_engine_mp64.c

mp128-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp128 c/dlp_engine_mp128.c

mp256-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp256 c/dlp_engine_mp256.c

mp512-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp512 c/dlp_engine_mp512.c

remote-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -o build/dlp_engine c/dlp_engine.c
	scp -o BatchMode=yes c/dlp_engine.c $(SERVER):$(REMOTE_DIR)/c/
	ssh $(SERVER) "cd $(REMOTE_DIR) && mkdir -p build c && cc -O3 -march=native -Wall -o build/dlp_engine c/dlp_engine.c"

cuda:
	mkdir -p build
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -o build/dlp_collect cuda/dlp_collect.cu

cuda-mp:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -Xcompiler -Wall,-Wextra -o build/dlp_collect_mp cuda/dlp_collect_mp.cu

cuda-mp-check: cuda-mp
	$(PYTHON) check_cuda_mp.py build/dlp_collect_mp

cuda-mp8:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -Xcompiler -Wall,-Wextra -o build/dlp_collect_mp8 cuda/dlp_collect_mp8.cu

cuda-mp8-check: cuda-mp8
	$(PYTHON) check_cuda_mp8.py build/dlp_collect_mp8

cuda-mp16:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -Xcompiler -Wall,-Wextra -o build/dlp_collect_mp16 cuda/dlp_collect_mp16.cu

cuda-mp16-check: cuda-mp16
	$(PYTHON) check_cuda_mp16.py build/dlp_collect_mp16

cuda-mp32:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -Xcompiler -Wall,-Wextra -o build/dlp_collect_mp32 cuda/dlp_collect_mp32.cu

cuda-mp32-check: cuda-mp32
	$(PYTHON) check_cuda_mp32.py build/dlp_collect_mp32

cuda-mp64:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -Xcompiler -Wall,-Wextra -o build/dlp_collect_mp64 cuda/dlp_collect_mp64.cu

cuda-mp64-check: cuda-mp64
	$(PYTHON) check_cuda_mp64.py build/dlp_collect_mp64

cuda-mp128:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -Xcompiler -Wall,-Wextra -o build/dlp_collect_mp128 cuda/dlp_collect_mp128.cu

cuda-mp128-check: cuda-mp128
	$(PYTHON) check_cuda_mp128.py build/dlp_collect_mp128

cuda-mp256:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -Xcompiler -Wall,-Wextra -o build/dlp_collect_mp256 cuda/dlp_collect_mp256.cu

cuda-mp256-check: cuda-mp256
	$(PYTHON) check_cuda_mp256.py build/dlp_collect_mp256

cuda-mp256-library:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -shared -Xcompiler -fPIC,-Wall,-Wextra \
	  -o build/libdlp_collect_mp256.so cuda/dlp_library_mp256.cu

cuda-mp256-library-check: cuda-mp256-library
	$(PYTHON) check_cuda_mp256_library.py build/libdlp_collect_mp256.so

scheduler-mp256-check: cuda-mp256-library
	$(PYTHON) check_scheduler_mp256.py build/libdlp_collect_mp256.so

cuda-mp128-library:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -shared -Xcompiler -fPIC,-Wall,-Wextra \
	  -o build/libdlp_collect_mp128.so cuda/dlp_library_mp128.cu

cuda-mp128-library-check: cuda-mp128-library
	$(PYTHON) check_cuda_mp128_library.py build/libdlp_collect_mp128.so

scheduler-mp128-check: cuda-mp128-library
	$(PYTHON) check_scheduler_mp128.py build/libdlp_collect_mp128.so

scheduler-mp128-solve-check: cuda-mp128-library
	$(PYTHON) check_scheduler_mp_solve.py build/libdlp_collect_mp128.so --cuda-mp128-library 6144,8192 64

scheduler-mp128-adaptive-check: cuda-mp128-library
	$(PYTHON) check_scheduler_mp_adaptive.py build/libdlp_collect_mp128.so --cuda-mp128-library 6144,8192 64

singleton-filter-mp128-check: cuda-mp128-library
	$(PYTHON) check_singleton_filter.py build/libdlp_collect_mp128.so --cuda-mp128-library 6144,8192 4096

cuda-mp64-library:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -shared -Xcompiler -fPIC,-Wall,-Wextra \
	  -o build/libdlp_collect_mp64.so cuda/dlp_library_mp64.cu

cuda-mp64-library-check: cuda-mp64-library
	$(PYTHON) check_cuda_mp64_library.py build/libdlp_collect_mp64.so

scheduler-mp64-check: cuda-mp64-library
	$(PYTHON) check_scheduler_mp64.py build/libdlp_collect_mp64.so

scheduler-mp64-solve-check: cuda-mp64-library
	$(PYTHON) check_scheduler_mp_solve.py build/libdlp_collect_mp64.so --cuda-mp64-library 3072,4096

scheduler-mp64-adaptive-check: cuda-mp64-library
	$(PYTHON) check_scheduler_mp_adaptive.py build/libdlp_collect_mp64.so --cuda-mp64-library 3072,4096

singleton-filter-mp64-check: cuda-mp64-library
	$(PYTHON) check_singleton_filter.py build/libdlp_collect_mp64.so --cuda-mp64-library 3072,4096 4096

cuda-mp32-library:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -shared -Xcompiler -fPIC,-Wall,-Wextra \
	  -o build/libdlp_collect_mp32.so cuda/dlp_library_mp32.cu

cuda-mp32-library-check: cuda-mp32-library
	$(PYTHON) check_cuda_mp32_library.py build/libdlp_collect_mp32.so

scheduler-mp32-check: cuda-mp32-library
	$(PYTHON) check_scheduler_mp32.py build/libdlp_collect_mp32.so

scheduler-mp32-solve-check: cuda-mp32-library
	$(PYTHON) check_scheduler_mp_solve.py build/libdlp_collect_mp32.so --cuda-mp32-library 1536,2048

scheduler-mp32-adaptive-check: cuda-mp32-library
	$(PYTHON) check_scheduler_mp_adaptive.py build/libdlp_collect_mp32.so --cuda-mp32-library 1536,2048

singleton-filter-check: cuda-mp32-library
	$(PYTHON) check_singleton_filter.py build/libdlp_collect_mp32.so

cuda-mp16-library:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -shared -Xcompiler -fPIC,-Wall,-Wextra \
	  -o build/libdlp_collect_mp16.so cuda/dlp_library_mp16.cu

cuda-mp16-library-check: cuda-mp16-library
	$(PYTHON) check_cuda_mp16_library.py build/libdlp_collect_mp16.so

scheduler-mp16-check: cuda-mp16-library
	$(PYTHON) check_scheduler_mp16.py build/libdlp_collect_mp16.so

scheduler-mp16-solve-check: cuda-mp16-library
	$(PYTHON) check_scheduler_mp_solve.py build/libdlp_collect_mp16.so --cuda-mp16-library 768,1024

scheduler-mp16-adaptive-check: cuda-mp16-library
	$(PYTHON) check_scheduler_mp_adaptive.py build/libdlp_collect_mp16.so --cuda-mp16-library 768,1024

cuda-mp8-library:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -shared -Xcompiler -fPIC,-Wall,-Wextra \
	  -o build/libdlp_collect_mp8.so cuda/dlp_library_mp8.cu

cuda-mp8-library-check: cuda-mp8-library
	$(PYTHON) check_cuda_mp8_library.py build/libdlp_collect_mp8.so

scheduler-mp8-check: cuda-mp8-library
	$(PYTHON) check_scheduler_mp8.py build/libdlp_collect_mp8.so

cuda-mp-library:
	mkdir -p build
	$(NVCC) -O3 -gencode arch=compute_$(CUDA_MP_ARCH),code=sm_$(CUDA_MP_ARCH) \
	  -gencode arch=compute_$(CUDA_MP_ARCH),code=compute_$(CUDA_MP_ARCH) \
	  -shared -Xcompiler -fPIC,-Wall,-Wextra \
	  -o build/libdlp_collect_mp.so cuda/dlp_library_mp.cu

cuda-mp-library-check: cuda-mp-library
	$(PYTHON) check_cuda_mp_library.py build/libdlp_collect_mp.so

scheduler-mp-check: cuda-mp-library
	$(PYTHON) check_scheduler_mp.py build/libdlp_collect_mp.so

scheduler-mp-solve-check: cuda-mp-library
	$(PYTHON) check_scheduler_mp_solve.py build/libdlp_collect_mp.so

scheduler-mp-adaptive-check: cuda-mp-library
	$(PYTHON) check_scheduler_mp_adaptive.py build/libdlp_collect_mp.so

cofactor-pair-check: cuda-mp-library
	$(PYTHON) check_cofactor_pair_closure.py build/libdlp_collect_mp.so

cofactor-gcd-check: cuda-mp-library
	$(PYTHON) check_cofactor_gcd_closure.py build/libdlp_collect_mp.so

large-prime-check:
	PYTHONPATH=$(SIBLING_PYTHONPATH):. $(PYTHON) check_large_prime_closure.py

viz:
	$(PYTHON) viz_server.py

viz-check: cuda-mp-library native-arena
	$(PYTHON) check_viz.py

native-arena:
	mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra -shared -fPIC \
	  -o build/libcofactor_arena.so c/cofactor_arena.cpp

native-arena-check: native-arena
	$(PYTHON) check_native_arena.py

native-krylov:
	mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra -shared -fPIC \
	  -o build/libcsr_krylov.so c/csr_krylov.cpp

native-krylov-check: native-krylov
	DLP_NATIVE_CSR_MATVEC=1 $(PYTHON) check_native_krylov.py

pinned-view-check: cuda-mp-library native-arena
	$(PYTHON) check_pinned_view.py build/libdlp_collect_mp.so

pinned-views-check: cuda-mp-library cuda-mp8-library cuda-mp16-library cuda-mp32-library cuda-mp64-library cuda-mp128-library cuda-mp256-library native-arena
	$(PYTHON) check_pinned_views.py

native-scheduler-check: cuda-mp-library native-arena
	$(PYTHON) check_native_scheduler.py build/libdlp_collect_mp.so

wiedemann-check: cuda-mp-library
	$(PYTHON) check_wiedemann.py build/libdlp_collect_mp.so

csr-krylov-check: cuda-mp-library native-arena native-krylov
	DLP_NATIVE_CSR_MATVEC=1 $(PYTHON) check_csr_krylov.py build/libdlp_collect_mp.so

block-wiedemann-check: cuda-mp-library
	$(PYTHON) check_block_wiedemann.py build/libdlp_collect_mp.so

matrix-wiedemann-check: cuda-mp-library
	$(PYTHON) check_matrix_wiedemann.py build/libdlp_collect_mp.so

prime-power-check: cuda-mp-library
	$(PYTHON) check_prime_power.py build/libdlp_collect_mp.so

factorization-check: cuda-mp-library
	$(PYTHON) check_factorization.py build/libdlp_collect_mp.so

ecm-check: cuda-mp-library
	$(PYTHON) check_ecm.py build/libdlp_collect_mp.so

cuda-library:
	mkdir -p build
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -shared -Xcompiler -fPIC \
	  -o build/libdlp_collect.so cuda/dlp_library.cu

remote-cuda:
	mkdir -p build
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -o build/dlp_collect cuda/dlp_collect.cu
	scp -o BatchMode=yes cuda/dlp_collect.cu cuda/dlp_library.cu $(SERVER):$(REMOTE_DIR)/
	ssh $(SERVER) "source /opt/xilinx/xrt/setup.sh >/dev/null; cd $(REMOTE_DIR) && mkdir -p build && nvcc -O3 -arch=$(CUDA_ARCH) -o dlp_collect dlp_collect.cu && nvcc -O3 -arch=$(CUDA_ARCH) -shared -Xcompiler -fPIC -o build/libdlp_collect.so dlp_library.cu"

c-check: c-engine
	$(PYTHON) check_c_engine.py build/dlp_engine

mp-check: mp-c-check mp8-c-check mp16-c-check mp32-c-check mp64-c-check mp128-c-check mp256-c-check mp512-c-check
	$(PYTHON) check_mp_engine.py

mp-c-check: mp-c-engine
	$(PYTHON) check_mp_c_engine.py build/dlp_engine_mp

mp8-c-check: mp8-c-engine
	$(PYTHON) check_mp8_c_engine.py build/dlp_engine_mp8

mp16-c-check: mp16-c-engine
	$(PYTHON) check_mp16_c_engine.py build/dlp_engine_mp16

mp32-c-check: mp32-c-engine
	$(PYTHON) check_mp32_c_engine.py build/dlp_engine_mp32

mp64-c-check: mp64-c-engine
	$(PYTHON) check_mp64_c_engine.py build/dlp_engine_mp64

mp128-c-check: mp128-c-engine
	$(PYTHON) check_mp128_c_engine.py build/dlp_engine_mp128

mp256-c-check: mp256-c-engine
	$(PYTHON) check_mp256_c_engine.py build/dlp_engine_mp256

mp512-c-check: mp512-c-engine
	$(PYTHON) check_mp512_c_engine.py build/dlp_engine_mp512

factor-base-wide-check: mp-c-engine mp8-c-engine mp16-c-engine mp32-c-engine mp64-c-engine mp128-c-engine mp256-c-engine mp512-c-engine cuda-mp cuda-mp8 cuda-mp16 cuda-mp32 cuda-mp64 cuda-mp128 cuda-mp256 cuda-mp-library cuda-mp8-library cuda-mp16-library cuda-mp32-library cuda-mp64-library cuda-mp128-library cuda-mp256-library
	$(PYTHON) check_factor_base_boundary.py \
	  --c-engine build/dlp_engine_mp --c-engine build/dlp_engine_mp8 \
	  --c-engine build/dlp_engine_mp16 --c-engine build/dlp_engine_mp32 \
	  --c-engine build/dlp_engine_mp64 --c-engine build/dlp_engine_mp128 \
	  --c-engine build/dlp_engine_mp256 --c-engine build/dlp_engine_mp512 \
	  --cuda-engine build/dlp_collect_mp --cuda-engine build/dlp_collect_mp8 \
	  --cuda-engine build/dlp_collect_mp16 --cuda-engine build/dlp_collect_mp32 \
	  --cuda-engine build/dlp_collect_mp64 --cuda-engine build/dlp_collect_mp128 \
	  --cuda-engine build/dlp_collect_mp256 \
	  --cuda-library build/libdlp_collect_mp.so --cuda-library build/libdlp_collect_mp8.so \
	  --cuda-library build/libdlp_collect_mp16.so --cuda-library build/libdlp_collect_mp32.so \
	  --cuda-library build/libdlp_collect_mp64.so --cuda-library build/libdlp_collect_mp128.so \
	  --cuda-library build/libdlp_collect_mp256.so

dag-check:
	$(PYTHON) dag.py

ff-check:
	PYTHONPATH=$(SIBLING_PYTHONPATH):. $(PYTHON) finder.py --self-check

ecdlp-check:
	PYTHONPATH=$(SIBLING_PYTHONPATH):. $(PYTHON) scheduler.py --mode ecdlp --p 509 --g 1 --h 1 --a 3 --b 3 --order $(EC_ORDER) --gx 2 --gy 148 --secret 37 --candidates 5000 --expected-size 2 --max-unknowns 2 --query-ms 10000 --output data/local/ecdlp_order541_check.json

fpga-synth:
	make -C fpga synth

fpga-runner:
	make -C fpga host-runner

fpga-platform:
	make -C fpga platform-check

bench-cuda:
	ssh $(SERVER) "cd $(REMOTE_DIR) && /home/binyu/compact-venv/bin/python benchmark_cuda.py --h $(FF_H) --secret $(FF_SECRET) --candidates 262144 --trials 10 --cuda-bin ./dlp_collect --cuda-library build/libdlp_collect.so --output benchmark_library10.json"

bench-c-p2311:
	ssh $(SERVER) "cd $(REMOTE_DIR) && /home/binyu/compact-venv/bin/python benchmark_cuda.py --p 2311 --g 3 --h 796 --secret 796 --bound 13 --candidates 262144 --trials 10 --c-bin build/dlp_engine --cuda-bin ./dlp_collect --cuda-library build/libdlp_collect.so --output benchmark_c_p2311.json"

bench-c-large:
	ssh $(SERVER) "cd $(REMOTE_DIR) && /home/binyu/compact-venv/bin/python benchmark_cuda.py --p 1000003 --g 2 --h 679540 --secret 123456 --bound 100 --candidates 100000 --trials 5 --c-bin build/dlp_engine --cuda-bin ./dlp_collect --cuda-library build/libdlp_collect.so --output benchmark_c_large.json"

bench-ladder:
	ssh $(SERVER) "cd $(REMOTE_DIR) && /home/binyu/compact-venv/bin/python benchmark_ladder.py --sizes 40,48,56 --trials 3 --extra-columns 4096 --c-bin build/dlp_engine --cuda-bin ./dlp_collect --cuda-library build/libdlp_collect.so --output benchmark_ladder.json"

bench-full:
	ssh $(SERVER) "cd $(REMOTE_DIR) && python3 benchmark_full.py --candidates 32768 --trials 5 --cuda-bin ./dlp_collect --output benchmark_full_pinned.json"

bench-ecdlp:
	PYTHONPATH=$(SIBLING_PYTHONPATH):. $(PYTHON) benchmark_ecdlp.py --p 509 --a 3 --b 3 --order $(EC_ORDER) --gx 2 --gy 148 --secret 37 --trials 5 --output data/local/benchmark_ecdlp_order541.json

bench-dag:
	$(PYTHON) benchmark_dag.py --h $(FF_H) --candidates 32768 --trials 5 --output data/local/benchmark_dag_compiled_32k.json

server-sync:
	mkdir -p build c
	$(CC) -O3 -march=native -Wall -o build/dlp_engine c/dlp_engine.c
	scp -o BatchMode=yes finder.py cuda_harness.py cuda_library.py cpu_engine.py binary_format.py sparse.py scheduler.py ecdlp_engine.py baselines.py benchmark_cuda.py benchmark_full.py benchmark_ecdlp.py benchmark_cache.py benchmark_dag.py benchmark_ladder.py dag.py check_c_engine.py mp_engine.py check_mp_engine.py check_mp_c_engine.py check_mp8_c_engine.py check_mp16_c_engine.py check_mp32_c_engine.py check_mp64_c_engine.py check_mp128_c_engine.py check_mp256_c_engine.py check_mp512_c_engine.py check_cuda_mp.py check_cuda_mp8.py check_cuda_mp16.py check_cuda_mp32.py check_cuda_mp64.py check_cuda_mp128.py check_cuda_mp256.py check_cuda_mp_library.py check_cuda_mp8_library.py check_cuda_mp16_library.py check_cuda_mp32_library.py check_cuda_mp64_library.py check_cuda_mp128_library.py check_cuda_mp256_library.py check_scheduler_mp.py check_scheduler_mp8.py check_scheduler_mp16.py check_scheduler_mp32.py check_scheduler_mp64.py check_scheduler_mp128.py check_scheduler_mp256.py check_scheduler_mp_solve.py check_scheduler_mp_adaptive.py check_cofactor_pair_closure.py check_cofactor_gcd_closure.py large_prime.py check_large_prime_closure.py benchmark_large_prime.py check_singleton_filter.py check_factor_base_boundary.py native_arena.py check_native_arena.py check_pinned_view.py check_pinned_views.py check_native_scheduler.py check_wiedemann.py check_csr_krylov.py check_block_wiedemann.py check_prime_power.py factorint.py check_factorization.py check_ecm.py viz_events.py viz_server.py check_viz.py native_krylov.py check_native_krylov.py check_matrix_wiedemann.py $(SERVER):$(REMOTE_DIR)/
	scp -o BatchMode=yes c/dlp_engine.c c/dlp_engine_mp.c c/dlp_engine_mp8.c c/dlp_engine_mp16.c c/dlp_engine_mp32.c c/dlp_engine_mp64.c c/dlp_engine_mp128.c c/dlp_engine_mp256.c c/dlp_engine_mp512.c c/cofactor_arena.cpp c/csr_krylov.cpp $(SERVER):$(REMOTE_DIR)/c/
	scp -o BatchMode=yes cuda/dlp_collect.cu cuda/dlp_collect_mp.cu cuda/dlp_collect_mp8.cu cuda/dlp_collect_mp16.cu cuda/dlp_collect_mp32.cu cuda/dlp_collect_mp64.cu cuda/dlp_collect_mp128.cu cuda/dlp_collect_mp256.cu cuda/dlp_library.cu cuda/dlp_library_mp.cu cuda/dlp_library_mp8.cu cuda/dlp_library_mp16.cu cuda/dlp_library_mp32.cu cuda/dlp_library_mp64.cu cuda/dlp_library_mp128.cu cuda/dlp_library_mp256.cu $(SERVER):$(REMOTE_DIR)/cuda/
	scp -o BatchMode=yes build/dlp_engine $(SERVER):$(REMOTE_DIR)/build/
	scp -o BatchMode=yes fpga/host/xrt_runner.cpp fpga/host/walk.h $(SERVER):$(REMOTE_DIR)/fpga/host/
	scp -o BatchMode=yes fpga/src/sieve.cpp $(SERVER):$(REMOTE_DIR)/fpga/src/
	scp -o BatchMode=yes fpga/test/tb_sieve.cpp $(SERVER):$(REMOTE_DIR)/fpga/test/
	scp -o BatchMode=yes ../viz.html $(SERVER):$(REMOTE_DIR)/../viz.html

check: c-check mp-check dag-check ff-check ecdlp-check
	cd fpga && $(VITIS_HLS) -f hls.tcl

clean:
	rm -rf build __pycache__ data/local/* data/server/*
	make -C fpga clean
