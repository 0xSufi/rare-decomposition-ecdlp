VITIS_HLS ?= /data2/Xilinx/Vitis/2020.1/bin/vitis_hls
VPLUSPLUS ?= /data2/Xilinx/Vitis/2020.1/bin/v++
PART ?= xcu50-fsvh2104-2LV-e
PLATFORM ?= xilinx_u50lv_gen3x4_xdma_base_2
TARGET ?= hw
KERNEL ?= compact_sieve
SRC ?= src/sieve.cpp
TB ?= test/tb_sieve.cpp
BUILD ?= build

XRT_ROOT ?= /opt/xilinx/xrt
.PHONY: all sim synth host-runner platform-check clean
all: synth

sim:
	mkdir -p $(BUILD)
	g++ -std=c++17 -O2 -o $(BUILD)/sieve_tb $(SRC) $(TB)
	$(BUILD)/sieve_tb

synth:
	$(VITIS_HLS) -f hls.tcl
	cp sieve_prj/solution/syn/report/compact_sieve_csynth.rpt $(BUILD)/compact_sieve_csynth.rpt || true

host-runner:
	mkdir -p $(BUILD)
	g++ -std=c++17 -O2 -I$(XRT_ROOT)/include -L$(XRT_ROOT)/lib \
	  -o $(BUILD)/fpga_runner host/xrt_runner.cpp -lxrt_coreutil -luuid -pthread

platform-check:
	mkdir -p $(BUILD)
	$(VPLUSPLUS) -c -t $(TARGET) --platform $(PLATFORM) -k $(KERNEL) $(SRC) -o $(BUILD)/$(KERNEL).xo > $(BUILD)/platform-check.log 2>&1 || true
	tail -40 $(BUILD)/platform-check.log

clean:
	rm -rf $(BUILD) sieve_prj
