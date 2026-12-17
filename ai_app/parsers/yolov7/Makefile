# Builds libnvdsinfer_custom_impl_yolov7.so inside the DeepStream container.
CUDA_VER ?= 12.2
DS_ROOT  ?= /opt/nvidia/deepstream/deepstream

CXX      := g++
CXXFLAGS := -Wall -std=c++14 -shared -fPIC -O2 \
            -I$(DS_ROOT)/sources/includes -I/usr/local/cuda-$(CUDA_VER)/include
LDFLAGS  := -lnvinfer -lnvparsers -L/usr/local/cuda-$(CUDA_VER)/lib64 -lcudart

TARGET   := libnvdsinfer_custom_impl_yolov7.so
SRCS     := nvdsparsebbox_yolov7.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(TARGET)
