CC        := gcc
CXX       ?= g++
PKG_CONFIG ?= pkg-config

TARGET    := build/vision_transformer
SOURCES   := test.cpp
TENSOR_OBJECTS := build/tensor.o build/initializer.o build/patch_embedding.o build/cls_token.o build/position_embedding.o build/layer_norm.o build/softmax.o build/multi_head_attention.o build/mlp.o build/transformer_encoder.o build/vision_transformer.o build/cross_entropy.o build/profiler.o build/resource_monitor.o
DATASET_OBJECTS := build/cifar10_dataset.o
DATASET_TEST := build/test_cifar10
TRAIN_TEST := build/train_cifar10
PATCH_TEST := build/test_patch_embedding
INFERENCE_TEST := build/inference

CPPFLAGS  += $(shell $(PKG_CONFIG) --cflags opencv4 2>/dev/null)
CFLAGS    ?= -O2
OMPFLAGS  ?= -fopenmp -pthread
CXXFLAGS  += -std=c++17 -O2 -Wall -Wextra $(OMPFLAGS)
LDLIBS    += $(shell $(PKG_CONFIG) --libs opencv4 2>/dev/null)

.PHONY: all run test-patches test-cifar10 train-cifar10 inference metrics-from-log clean help

VALIDATION_CSV ?= runs/validation_metrics.csv
LOG_FILE       ?= log

all: $(TARGET)

$(TARGET): $(SOURCES)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

run: $(TARGET)
	./$(TARGET)

metrics-from-log:
	./scripts/log_to_csv.sh $(LOG_FILE) $(VALIDATION_CSV)

build/tensor.o: src/tensor.c include/tensor.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/initializer.o: src/initializer.c include/initializer.h include/tensor.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/cross_entropy.o: src/cross_entropy.c include/cross_entropy.h include/tensor.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/patch_embedding.o: src/patch_embedding.c include/patch_embedding.h include/tensor.h include/initializer.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/cls_token.o: src/cls_token.c include/cls_token.h include/tensor.h include/initializer.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/position_embedding.o: src/position_embedding.c include/position_embedding.h include/tensor.h include/initializer.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/layer_norm.o: src/layer_norm.c include/layer_norm.h include/tensor.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/softmax.o: src/softmax.c include/softmax.h include/tensor.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/multi_head_attention.o: src/multi_head_attention.c include/multi_head_attention.h include/tensor.h include/initializer.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/mlp.o: src/mlp.c include/mlp.h include/tensor.h include/initializer.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/transformer_encoder.o: src/transformer_encoder.c include/transformer_encoder.h include/tensor.h include/layer_norm.h include/mlp.h include/multi_head_attention.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/profiler.o: src/profiler.c include/profiler.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/resource_monitor.o: src/resource_monitor.c include/resource_monitor.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

build/vision_transformer.o: src/vision_transformer.c include/vision_transformer.h include/tensor.h include/initializer.h include/patch_embedding.h include/cls_token.h include/position_embedding.h include/transformer_encoder.h include/cross_entropy.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OMPFLAGS) -std=c11 -Wall -Wextra -Wpedantic -Iinclude -c $< -o $@

$(PATCH_TEST): test_patch_embedding.cpp $(TENSOR_OBJECTS)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $^ $(LDFLAGS) $(LDLIBS) -o $@

test-patches: $(PATCH_TEST)
	./$(PATCH_TEST)

build/cifar10_dataset.o: src/cifar10_dataset.cpp include/cifar10_dataset.hpp include/tensor.h
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude -c $< -o $@

$(DATASET_TEST): test_cifar10.cpp $(DATASET_OBJECTS) build/tensor.o
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $^ $(LDFLAGS) $(LDLIBS) -o $@

test-cifar10: $(DATASET_TEST)
	./$(DATASET_TEST)

$(TRAIN_TEST): train_cifar10.cpp $(DATASET_OBJECTS) $(TENSOR_OBJECTS)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $^ $(LDFLAGS) $(LDLIBS) -o $@

train-cifar10: $(TRAIN_TEST)
	./$(TRAIN_TEST)

$(INFERENCE_TEST): inference.cpp $(TENSOR_OBJECTS)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) -std=c++17 -O2 -Wall -Wextra $(OMPFLAGS) -Iinclude $^ $(LDFLAGS) $(LDLIBS) -o $@

inference: $(INFERENCE_TEST)
	./$(INFERENCE_TEST) $(IMAGE) $(WEIGHTS)

clean:
	rm -rf build

help:
	@echo "Available commands:"
	@echo "  make        - Build the program"
	@echo "  make run    - Build and run the program"
	@echo "  make train-cifar10  - Train on CIFAR-10"
	@echo "  make metrics-from-log - Parse 'log' into runs/validation_metrics.csv"
	@echo "  make clean  - Remove build files"
