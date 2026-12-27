CC = clang
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -Wconversion -Wshadow
CPPFLAGS ?= -Iinclude
ARCH_CFLAGS ?=
LDFLAGS ?=
TARGET = a53reason
TRAINER = a53train
LOOPED = a53loop
DIFFUSION = a53diff
SRC = src/main.c src/model.c src/rnn.c src/agent.c

all: $(TARGET) $(TRAINER) $(LOOPED) $(DIFFUSION)
	@if command -v termux-elf-cleaner >/dev/null 2>&1; then termux-elf-cleaner --api-level 24 $(TARGET) $(TRAINER) $(LOOPED) $(DIFFUSION); else echo "termux-elf-cleaner not installed; skipping ELF cleanup"; fi

$(TARGET): $(SRC) include/a53r.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_CFLAGS) $(SRC) -o $@ $(LDFLAGS) -lm

$(TRAINER): src/train_tui.c src/optimizer.c include/a53r.h include/optimizer.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_CFLAGS) -pthread src/train_tui.c src/model.c src/optimizer.c -o $@ $(LDFLAGS) -lm -lncurses -pthread

$(LOOPED): src/experimental_v3.c
	$(CC) $(CFLAGS) $(ARCH_CFLAGS) -DA53_DIFFUSION=0 $< -o $@ $(LDFLAGS) -lm

$(DIFFUSION): src/experimental_v3.c
	$(CC) $(CFLAGS) $(ARCH_CFLAGS) -DA53_DIFFUSION=1 $< -o $@ $(LDFLAGS) -lm

clean:
	rm -f $(TARGET) $(TRAINER) $(LOOPED) $(DIFFUSION) model.a53r a53reason.ckpt

.PHONY: all clean
