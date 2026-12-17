/*
 * nvinfer custom bbox parser for the official YOLOv7 ONNX export
 * (export.py --grid, no --end2end/NMS):
 *
 *   output: [batch, num_boxes(25200), 5 + num_classes]
 *           per row: cx, cy, w, h (network-input pixels), objectness, class scores...
 *
 * Boxes are returned in network-input coordinates; nvinfer rescales them to the
 * frame (honouring maintain-aspect-ratio / symmetric-padding) and runs NMS
 * (cluster-mode=2) afterwards.
 */
#include <algorithm>
#include <cstring>
#include <iostream>
#include <vector>

#include "nvdsinfer_custom_impl.h"

static inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(v, hi)); }

extern "C" bool NvDsInferParseCustomYoloV7(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
    NvDsInferNetworkInfo const &networkInfo,
    NvDsInferParseDetectionParams const &detectionParams,
    std::vector<NvDsInferParseObjectInfo> &objectList)
{
    if (outputLayersInfo.empty()) {
        std::cerr << "[yolov7 parser] no output layer" << std::endl;
        return false;
    }
    const NvDsInferLayerInfo &layer = outputLayersInfo[0];
    const NvDsInferDims &dims = layer.inferDims;  // [num_boxes, 5 + classes]
    if (dims.numDims < 2) {
        std::cerr << "[yolov7 parser] unexpected output dims" << std::endl;
        return false;
    }
    const int numBoxes = dims.d[dims.numDims - 2];
    const int stride = dims.d[dims.numDims - 1];
    const int numClasses = stride - 5;
    if (numClasses <= 0) {
        std::cerr << "[yolov7 parser] bad row size " << stride << std::endl;
        return false;
    }
    if ((unsigned)numClasses != detectionParams.numClassesConfigured) {
        static bool warned = false;
        if (!warned) {
            std::cerr << "[yolov7 parser] model has " << numClasses << " classes, config says "
                      << detectionParams.numClassesConfigured << std::endl;
            warned = true;
        }
    }

    const float *data = static_cast<const float *>(layer.buffer);
    const float netW = static_cast<float>(networkInfo.width);
    const float netH = static_cast<float>(networkInfo.height);
    const auto &thresholds = detectionParams.perClassPreclusterThreshold;

    // cheapest global gate first: smallest per-class threshold
    float minThr = 1.0f;
    for (float t : thresholds) minThr = std::min(minThr, t);

    for (int i = 0; i < numBoxes; ++i) {
        const float *row = data + (size_t)i * stride;
        const float obj = row[4];
        if (obj < minThr) continue;

        int bestCls = 0;
        float bestScore = row[5];
        for (int c = 1; c < numClasses; ++c) {
            if (row[5 + c] > bestScore) {
                bestScore = row[5 + c];
                bestCls = c;
            }
        }
        const float conf = obj * bestScore;
        const float thr = bestCls < (int)thresholds.size() ? thresholds[bestCls] : minThr;
        if (conf < thr) continue;

        const float cx = row[0], cy = row[1], w = row[2], h = row[3];
        const float x1 = clampf(cx - w * 0.5f, 0.f, netW);
        const float y1 = clampf(cy - h * 0.5f, 0.f, netH);
        const float x2 = clampf(cx + w * 0.5f, 0.f, netW);
        const float y2 = clampf(cy + h * 0.5f, 0.f, netH);
        if (x2 - x1 < 1.f || y2 - y1 < 1.f) continue;

        NvDsInferParseObjectInfo o;
        o.classId = bestCls;
        o.detectionConfidence = conf;
        o.left = x1;
        o.top = y1;
        o.width = x2 - x1;
        o.height = y2 - y1;
        objectList.push_back(o);
    }
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseCustomYoloV7);
