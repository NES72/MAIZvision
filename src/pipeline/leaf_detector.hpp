#pragma once
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>
#include <array>
#include <cmath>
#include <optional>

namespace maizvision::pipeline {
// Single-class YOLO11n, static square float input, raw xywh + leaf score
// [1,5,N]. Only the best leaf is needed for the close-up camera workflow.
class LeafDetector {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"leaf-detector"};
    Ort::Session session{nullptr};
    int side;
    std::string input, output;
public:
    explicit LeafDetector(const std::string& path) {
        Ort::SessionOptions opts; opts.SetIntraOpNumThreads(1); opts.SetInterOpNumThreads(1);
        session = Ort::Session(env,path.c_str(),opts);
        auto dims = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (dims.size()!=4 || dims[0]!=1 || dims[1]!=3 || dims[2]!=dims[3] || dims[2]<32 || dims[2]>1024)
            throw std::runtime_error("unsupported detector input");
        side = int(dims[2]); Ort::AllocatorWithDefaultOptions a;
        input = session.GetInputNameAllocated(0,a).get(); output = session.GetOutputNameAllocated(0,a).get();
    }
    std::optional<cv::Rect> detect(const cv::Mat& rgb,float threshold,float& maxScore) {
        double scale = double(side)/std::max(rgb.cols,rgb.rows);
        cv::Mat resized; cv::resize(rgb,resized,{std::max(1,int(std::round(rgb.cols*scale))),std::max(1,int(std::round(rgb.rows*scale)))});
        int x=(side-resized.cols)/2,y=(side-resized.rows)/2;
        cv::Mat padded(side,side,CV_8UC3,cv::Scalar(114,114,114)); resized.copyTo(padded(cv::Rect(x,y,resized.cols,resized.rows)));
        cv::Mat f; padded.convertTo(f,CV_32F,1./255);
        std::vector<float> chw(3*side*side); std::vector<cv::Mat> channels;
        for(int c=0;c<3;c++) channels.emplace_back(side,side,CV_32F,chw.data()+c*side*side);
        cv::split(f,channels);
        std::array<int64_t,4> shape{1,3,side,side}; auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto tensor=Ort::Value::CreateTensor<float>(mem,chw.data(),chw.size(),shape.data(),4);
        const char* in=input.c_str(); const char* out=output.c_str();
        auto outputs=session.Run(Ort::RunOptions{nullptr},&in,&tensor,1,&out,1);
        auto info=outputs[0].GetTensorTypeAndShapeInfo(); auto d=info.GetShape();
        if (info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || d.size()!=3 || d[0]!=1 || d[1]!=5 || d[2]<1) throw std::runtime_error("unsupported detector output");
        auto p=outputs[0].GetTensorData<float>(); auto n=d[2]; float best=threshold; std::optional<cv::Rect> box;
        for (int64_t i=0;i<n;++i) {
            float score=p[4*n+i]; if (score>=0 && score<=1) maxScore=std::max(maxScore,score);
            if (!(score>=best && score<=1)) continue;
            cv::Rect2d r((p[i]-p[2*n+i]/2-x)/scale,(p[n+i]-p[3*n+i]/2-y)/scale,p[2*n+i]/scale,p[3*n+i]/scale);
            if (!std::isfinite(r.x+r.y+r.width+r.height)) continue;
            auto clipped=r & cv::Rect2d(0,0,rgb.cols,rgb.rows); cv::Rect pixel=clipped;
            pixel &= cv::Rect(0,0,rgb.cols,rgb.rows);
            // Operational guard: do not upscale a few pixels into a 224px diagnosis.
            if (pixel.width >= 16 && pixel.height >= 16) { box=pixel; best=score; }
        }
        return box;
    }
};
}
