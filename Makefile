# --- Cross-platform toolchain detection ---
# Linux  : GNU binutils (ld, objcopy) supports all ELF and linker-script flags natively.
# macOS  : Apple ld/objcopy only targets Mach-O; use LLVM (ld.lld, llvm-objcopy) or mold.
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LLVM_BIN := $(firstword \
    $(wildcard /opt/homebrew/opt/llvm/bin) \
    $(wildcard /usr/local/opt/llvm/bin) \
    $(wildcard /opt/local/libexec/llvm-devel/bin) \
    $(wildcard /opt/local/libexec/llvm-21/bin) \
    $(wildcard /opt/local/libexec/llvm-19/bin) \
    $(wildcard /opt/local/libexec/llvm-18/bin) \
    $(wildcard /opt/local/libexec/llvm-17/bin) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  OS_LD   := $(if $(LLVM_BIN),$(LLVM_BIN)/ld.lld,ld.lld)
  OBJCOPY := $(if $(LLVM_BIN),$(LLVM_BIN)/llvm-objcopy,llvm-objcopy)
  LD      := $(if $(shell command -v mold 2>/dev/null),mold,$(OS_LD))
else
  LD      := ld
  OBJCOPY := objcopy
  OS_LD   := ld
endif

NASM := nasm

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=

# Stamp file tracks FAST_Q8 compile-time toggle so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.fast_q8_$(FAST_Q8)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (12 KB static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/transformer.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o $(BUILD)/serve.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

# --- Phase 2: Bare-Metal Bootable LLM OS (22 KB Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
OS_BUILD   := $(BUILD)/os
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os.elf
OS_ISO     := $(BUILD)/asm-llm-os.iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/ -I$(P2_DIR)/
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (32 KB ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

PHONY_GPU := gpu gpu-kv16 gpu-kv8 gpu-pdl gpu-test
.PHONY: $(PHONY_GPU) all inference test-math check os os-check os-iso os-run train train-check check-all clean

all: inference $(TEST) os train

# --- GPU build: pure NASM host + hand-written PTX, dynamically linked to libcuda.so.1 ---
GPU_BUILD   := $(BUILD)/gpu
GPU_TARGET  := $(BUILD)/asm-llm-gpu
GPU_AFLAGS  := $(AFLAGS) -DGPU
CUDA_LIBDIR ?= /usr/lib/wsl/lib
GPU_LDFLAGS := --gc-sections -s -z noexecstack -dynamic-linker /lib64/ld-linux-x86-64.so.2 -L$(CUDA_LIBDIR) -l:libcuda.so.1
GPU_OBJS    := $(addprefix $(GPU_BUILD)/,syscalls.o math.o matmul.o threads.o tokenizer.o transformer.o gpu.o main.o serve.o)

gpu: $(GPU_TARGET)

$(GPU_BUILD):
	mkdir -p $(GPU_BUILD)

$(GPU_BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc | $(GPU_BUILD)
	$(NASM) $(GPU_AFLAGS) $< -o $@

$(GPU_BUILD)/gpu.o: $(SHARED_DIR)/gpu.asm $(SHARED_DIR)/kernels.ptx $(SHARED_DIR)/kernels_t2.ptx.inc $(SHARED_DIR)/constants.inc | $(GPU_BUILD)
	$(NASM) $(GPU_AFLAGS) $< -o $@

$(GPU_BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc | $(GPU_BUILD)
	$(NASM) $(GPU_AFLAGS) $< -o $@

$(GPU_BUILD)/serve.o: $(P1_DIR)/serve.asm $(SHARED_DIR)/constants.inc | $(GPU_BUILD)
	$(NASM) $(GPU_AFLAGS) $< -o $@

$(GPU_TARGET): $(GPU_OBJS)
	$(LD) $(GPU_OBJS) $(GPU_LDFLAGS) -o $@
	@ls -l $@

# Variant with an FP16 KV cache (less attention traffic, slightly less accurate)
gpu-kv16: $(GPU_TARGET)
	mkdir -p $(GPU_BUILD)-kv16
	$(NASM) $(GPU_AFLAGS) -DKV16 $(SHARED_DIR)/gpu.asm -o $(GPU_BUILD)-kv16/gpu.o
	$(LD) $(filter-out $(GPU_BUILD)/gpu.o,$(GPU_OBJS)) $(GPU_BUILD)-kv16/gpu.o $(GPU_LDFLAGS) -o $(BUILD)/asm-llm-gpu-kv16
	@ls -l $(BUILD)/asm-llm-gpu-kv16

# Variant with an int8 KV cache (one scale per row: 4x less KV memory, faster long-context decode)
gpu-kv8: $(GPU_TARGET)
	mkdir -p $(GPU_BUILD)-kv8
	$(NASM) $(GPU_AFLAGS) -DKV8 $(SHARED_DIR)/gpu.asm -o $(GPU_BUILD)-kv8/gpu.o
	$(LD) $(filter-out $(GPU_BUILD)/gpu.o,$(GPU_OBJS)) $(GPU_BUILD)-kv8/gpu.o $(GPU_LDFLAGS) -o $(BUILD)/asm-llm-gpu-kv8
	@ls -l $(BUILD)/asm-llm-gpu-kv8

# Variant with Programmatic Dependent Launch (sm_90+): each kernel is dispatched while the
# previous one drains; matvecs prefetch their weights into L2 before griddepcontrol.wait
gpu-pdl: $(GPU_TARGET)
	mkdir -p $(GPU_BUILD)-pdl
	PDL=1 python3 scripts/gen_t2_ptx.py > $(GPU_BUILD)-pdl/kernels_t2_pdl.inc
	python3 scripts/pdl_ptx.py $(SHARED_DIR)/kernels.ptx $(GPU_BUILD)-pdl/kernels_t2_pdl.inc > $(GPU_BUILD)-pdl/kernels_pdl.ptx
	$(NASM) $(GPU_AFLAGS) -DPDL -I$(GPU_BUILD)-pdl/ $(SHARED_DIR)/gpu.asm -o $(GPU_BUILD)-pdl/gpu.o
	$(LD) $(filter-out $(GPU_BUILD)/gpu.o,$(GPU_OBJS)) $(GPU_BUILD)-pdl/gpu.o $(GPU_LDFLAGS) -o $(BUILD)/asm-llm-gpu-pdl
	@ls -l $(BUILD)/asm-llm-gpu-pdl

gpu-test:
	python3 scripts/test_ptx.py

# --- Phase 1 Targets ---
inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.fast_q8_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/serve.o: $(P1_DIR)/serve.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/matmul.asm $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(OS_LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

clean:
	rm -rf $(BUILD)
