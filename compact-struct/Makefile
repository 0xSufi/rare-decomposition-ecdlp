PYTHON ?= python3
CC ?= cc
NVCC ?= nvcc
CUDA_ARCH ?= sm_86
SERVER ?= binyu@server
REMOTE_DIR ?= /home/binyu/compact_struct
SIBLING_PYTHONPATH ?= ../decomposition/scripts
VITIS_HLS ?= /data2/Xilinx/Vitis/2020.1/bin/vitis_hls
VPLUSPLUS ?= /data2/Xilinx/Vitis/2020.1/bin/v++
U50LV_PLATFORM ?= xilinx_u50lv_gen3x4_xdma_base_2
FF_H ?= 1142
FF_SECRET ?= 796
EC_ORDER ?= 541

.PHONY: all cuda cuda-library c-engine mp-c-engine remote-cuda remote-c-engine c-check mp-check mp-c-check dag-check ff-check ecdlp-check fpga-synth fpga-runner \
        fpga-platform bench-cuda bench-c-p2311 bench-c-large bench-ladder bench-full bench-ecdlp bench-dag server-sync check clean

all: cuda cuda-library c-engine fpga-synth

c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -o build/dlp_engine c/dlp_engine.c

mp-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -Wextra -o build/dlp_engine_mp c/dlp_engine_mp.c

remote-c-engine:
	mkdir -p build
	$(CC) -O3 -march=native -Wall -o build/dlp_engine c/dlp_engine.c
	scp -o BatchMode=yes c/dlp_engine.c $(SERVER):$(REMOTE_DIR)/c/
	ssh $(SERVER) "cd $(REMOTE_DIR) && mkdir -p build c && cc -O3 -march=native -Wall -o build/dlp_engine c/dlp_engine.c"

cuda:
	mkdir -p build
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -o build/dlp_collect cuda/dlp_collect.cu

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

mp-check: mp-c-check
	$(PYTHON) check_mp_engine.py

mp-c-check: mp-c-engine
	$(PYTHON) check_mp_c_engine.py build/dlp_engine_mp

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
	scp -o BatchMode=yes finder.py cuda_harness.py cuda_library.py cpu_engine.py binary_format.py sparse.py scheduler.py ecdlp_engine.py baselines.py benchmark_cuda.py benchmark_full.py benchmark_ecdlp.py benchmark_cache.py benchmark_dag.py benchmark_ladder.py dag.py check_c_engine.py mp_engine.py check_mp_engine.py check_mp_c_engine.py $(SERVER):$(REMOTE_DIR)/
	scp -o BatchMode=yes c/dlp_engine.c c/dlp_engine_mp.c $(SERVER):$(REMOTE_DIR)/c/
	scp -o BatchMode=yes cuda/dlp_collect.cu cuda/dlp_library.cu $(SERVER):$(REMOTE_DIR)/cuda/
	scp -o BatchMode=yes build/dlp_engine $(SERVER):$(REMOTE_DIR)/build/
	scp -o BatchMode=yes fpga/host/xrt_runner.cpp $(SERVER):$(REMOTE_DIR)/fpga/host/

check: c-check mp-check dag-check ff-check ecdlp-check
	cd fpga && $(VITIS_HLS) -f hls.tcl

clean:
	rm -rf build __pycache__ data/local/* data/server/*
	make -C fpga clean
