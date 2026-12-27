CC = clang
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -Wconversion -Wshadow
CPPFLAGS ?=
ARCH_CFLAGS ?=
LDFLAGS ?=
TARGET = a53reason
LOOPED = a53loop
DIFFUSION = a53diff
TRANSFORMER_SRC = src/agent_transformer.c

# The primary runtime is a looped Transformer with a trainable tool-action head.
# The legacy RNN implementation is intentionally not part of any build target.
all: $(TARGET) $(LOOPED) $(DIFFUSION)
	@if command -v termux-elf-cleaner >/dev/null 2>&1; then termux-elf-cleaner --api-level 24 $(TARGET) $(LOOPED) $(DIFFUSION); else echo "termux-elf-cleaner not installed; skipping ELF cleanup"; fi

$(TARGET): $(TRANSFORMER_SRC)
	$(CC) $(CFLAGS) $(ARCH_CFLAGS) -DA53_DIFFUSION=0 -DA53_AGENT=1 $< -o $@ $(LDFLAGS) -lm

$(LOOPED): src/experimental_v3.c
	$(CC) $(CFLAGS) $(ARCH_CFLAGS) -DA53_DIFFUSION=0 $< -o $@ $(LDFLAGS) -lm

$(DIFFUSION): src/experimental_v3.c
	$(CC) $(CFLAGS) $(ARCH_CFLAGS) -DA53_DIFFUSION=1 $< -o $@ $(LDFLAGS) -lm

clean:
	rm -f $(TARGET) $(LOOPED) $(DIFFUSION) a53train model.a53r a53reason.ckpt agent-v1.a53x agent-v1.a53x.best

.PHONY: all clean
