/*
 * nvinfer custom bbox parser for D-FINE exported with tools/export_dfine_onnx.py:
 *
 *   output: [batch, 300, 6]  per row: x1, y1, x2, y2 (network-input pixels), score, label
 *
 * D-FINE is NMS-free (set cluster-mode=4 in the nvinfer config). The postprocessor
 * (sigmoid + top-k) already ran inside the engine; this only thresholds per class
 * and clamps. nvinfer rescales boxes from network to frame coordinates.
 */
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "nvdsinfer_custom_impl.h"

static inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(v, hi)); }

extern "C" bool NvDsInferParseCustomDFINE(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
    NvDsInferNetworkInfo const &networkInfo,
    NvDsInferParseDetectionParams const &detectionParams,
    std::vector<NvDsInferParseObjectInfo> &objectList)
{
    if (outputLayersInfo.empty()) {
        std::cerr << "[dfine parser] no output layer" << std::endl;
        return false;
    }
    const NvDsInferLayerInfo &layer = outputLayersInfo[0];
    const NvDsInferDims &dims = layer.inferDims;  // [num_queries, 6]
    if (dims.numDims < 2 || dims.d[dims.numDims - 1] != 6) {
        std::cerr << "[dfine parser] expected output [N,6] (x1,y1,x2,y2,score,label)" << std::endl;
        return false;
    }
    const int numDet = dims.d[dims.numDims - 2];
    const float *data = static_cast<const float *>(layer.buffer);
    const float netW = static_cast<float>(networkInfo.width);
    const float netH = static_cast<float>(networkInfo.height);
    const auto &thresholds = detectionParams.perClassPreclusterThreshold;
    const int numClasses = static_cast<int>(detectionParams.numClassesConfigured);

    for (int i = 0; i < numDet; ++i) {
        const float *row = data + (size_t)i * 6;
        const float score = row[4];
        const int cls = static_cast<int>(std::lround(row[5]));
        if (cls < 0 || cls >= numClasses) continue;
        const float thr = cls < (int)thresholds.size() ? thresholds[cls] : 0.5f;
        if (score < thr) continue;

        const float x1 = clampf(row[0], 0.f, netW);
        const float y1 = clampf(row[1], 0.f, netH);
        const float x2 = clampf(row[2], 0.f, netW);
        const float y2 = clampf(row[3], 0.f, netH);
        if (x2 - x1 < 1.f || y2 - y1 < 1.f) continue;

        NvDsInferParseObjectInfo o;
        o.classId = cls;
        o.detectionConfidence = score;
        o.left = x1;
        o.top = y1;
        o.width = x2 - x1;
        o.height = y2 - y1;
        objectList.push_back(o);
    }
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseCustomDFINE);
