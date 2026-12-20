HOST_XU_ROOT ?= $(abspath ../xu)
HOST_XU_BIN := $(HOST_XU_ROOT)/bin/xu
ifeq ($(origin XU), undefined)
ifneq ($(wildcard $(HOST_XU_BIN)),)
XU := $(HOST_XU_BIN)
export XU_ROOT := $(HOST_XU_ROOT)
export XU_STDLIB_ROOT := $(HOST_XU_ROOT)/src
export XUPATH := $(HOST_XU_ROOT)/src
else
XU := xu
endif
endif

MODEL ?=

.PHONY: all check build build-strict test test-gpu bench-llamacpp bench-cpp clean

all: build

check:
	$(XU) check main.xu

build:
	@mkdir -p build
	$(XU) build --tensor-fusion --tensor-fast-math main.xu -o build/xllm

build-strict:
	@mkdir -p build
	$(XU) build --tensor-fusion main.xu -o build/xllm-strict

test:
	python3 scripts/test_xllm.py --compiler $(XU)

test-gpu: build
	python3 scripts/test_metal_gpu.py --exe build/xllm

bench-llamacpp:
	@if [ -z "$(MODEL)" ]; then echo "usage: make bench-llamacpp MODEL=/path/to/model.gguf" >&2; exit 2; fi
	python3 scripts/bench_vs_llamacpp.py --compiler $(XU) --model "$(MODEL)"

bench-cpp:
	python3 scripts/bench_vs_cpp.py --compiler $(XU)

clean:
	rm -rf build a.out
