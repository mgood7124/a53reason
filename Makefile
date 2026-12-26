CC = clang
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -Wconversion -Wshadow
CPPFLAGS ?= -Iinclude
ARCH_CFLAGS ?=
LDFLAGS ?=
TARGET = a53reason
TRAINER = a53train
SRC = src/main.c src/model.c src/rnn.c

all: $(TARGET) $(TRAINER)

$(TARGET): $(SRC) include/a53r.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_CFLAGS) $(SRC) -o $@ $(LDFLAGS) -lm

$(TRAINER): src/train_tui.c include/a53r.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(ARCH_CFLAGS) src/train_tui.c src/model.c -o $@ $(LDFLAGS) -lm -lncurses

clean:
	rm -f $(TARGET) $(TRAINER) model.a53r a53reason.ckpt

.PHONY: all clean
