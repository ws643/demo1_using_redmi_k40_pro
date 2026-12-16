#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace feichu {

/**
 * White-box C++17 implementation of NanoTrack V2 (ShuffleNetV2 Backbone + BAN Depthwise Correlation Head).
 *
 * Architecture & tensor contract:
 *  - Exemplar template crop: 127 x 127 BGR -> backbone -> zf [1, 48, 8, 8]
 *  - Search region crop:     255 x 255 BGR -> backbone -> xf [1, 48, 16, 16]
 *  - Correlation head:       (input1=zf, input2=xf) ->
 *      output1 (cls logits) [1, 2, 16, 16]
 *      output2 (ltrb distances in 255-px search coordinates) [1, 4, 16, 16]
 */
class NanoTrackV2Explicit {
public:
    struct Config {
        int exemplar_size = 127;
        int instance_size = 255;
        int score_size = 16;
        int total_stride = 16;
        float context_amount = 0.50f;
        float penalty_k = 0.148f;
        float window_influence = 0.455f;
        float scale_lr = 0.34f;
    };

    NanoTrackV2Explicit() = default;

    void loadModels(const std::string& backbone_onnx, const std::string& head_onnx) {
        backbone_ = cv::dnn::readNetFromONNX(backbone_onnx);
        head_ = cv::dnn::readNetFromONNX(head_onnx);
        if (backbone_.empty() || head_.empty()) {
            throw std::runtime_error("Failed to load NanoTrack V2 ONNX models.");
        }
        backbone_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        backbone_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        head_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        head_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        buildWindowAndGrid();
        loaded_ = true;
    }

    void init(const cv::Mat& frame, const cv::Rect& roi) {
        if (!loaded_) {
            throw std::runtime_error("NanoTrackV2Explicit::loadModels() must be called before init().");
        }
        cx_ = roi.x + roi.width * 0.5f;
        cy_ = roi.y + roi.height * 0.5f;
        w_ = std::max(8.0f, static_cast<float>(roi.width));
        h_ = std::max(8.0f, static_cast<float>(roi.height));

        ch_avg_ = cv::mean(frame);

        const float wc_z = w_ + cfg_.context_amount * (w_ + h_);
        const float hc_z = h_ + cfg_.context_amount * (w_ + h_);
        const float s_z = std::round(std::sqrt(wc_z * hc_z));

        cv::Mat z_crop = getSubwindow(frame, cv::Point2f(cx_, cy_), cfg_.exemplar_size,
                                      std::max(8, static_cast<int>(s_z)), ch_avg_);
        cv::Mat z_blob = cv::dnn::blobFromImage(z_crop, 1.0,
                                                cv::Size(cfg_.exemplar_size, cfg_.exemplar_size),
                                                cv::Scalar(), /*swapRB=*/false, /*crop=*/false, CV_32F);
        backbone_.setInput(z_blob);
        zf_ = backbone_.forward().clone();
        last_score_ = 1.0f;
        initialized_ = true;
    }

    bool update(const cv::Mat& frame, cv::Rect& out_bbox) {
        if (!initialized_ || frame.empty()) {
            return false;
        }

        const float wc_z = w_ + cfg_.context_amount * (w_ + h_);
        const float hc_z = h_ + cfg_.context_amount * (w_ + h_);
        const float s_z = std::sqrt(wc_z * hc_z);
        const float scale_z = static_cast<float>(cfg_.exemplar_size) / std::max(1.0f, s_z);
        const float s_x = s_z * (static_cast<float>(cfg_.instance_size) / static_cast<float>(cfg_.exemplar_size));

        cv::Mat x_crop = getSubwindow(frame, cv::Point2f(cx_, cy_), cfg_.instance_size,
                                      std::max(16, static_cast<int>(std::round(s_x))), ch_avg_);
        cv::Mat x_blob = cv::dnn::blobFromImage(x_crop, 1.0,
                                                cv::Size(cfg_.instance_size, cfg_.instance_size),
                                                cv::Scalar(), /*swapRB=*/false, /*crop=*/false, CV_32F);
        backbone_.setInput(x_blob);
        cv::Mat xf = backbone_.forward();

        head_.setInput(zf_, "input1");
        head_.setInput(xf, "input2");
        std::vector<cv::Mat> outs;
        head_.forward(outs, std::vector<std::string>{"output1", "output2"});

        const cv::Mat& cls_out = outs[0]; // [1, 2, S, S] (S=16 for V1/V2, S=15 for V3)
        const cv::Mat& reg_out = outs[1]; // [1, 4, S, S]

        const int S = cls_out.size[2];
        if (S != cfg_.score_size) {
            cfg_.score_size = S;
            buildWindowAndGrid();
        }
        const int N = S * S;
        const float* cls_bg = cls_out.ptr<float>(0, 0);
        const float* cls_fg = cls_out.ptr<float>(0, 1);
        const float* reg_l = reg_out.ptr<float>(0, 0);
        const float* reg_t = reg_out.ptr<float>(0, 1);
        const float* reg_r = reg_out.ptr<float>(0, 2);
        const float* reg_b = reg_out.ptr<float>(0, 3);

        // NanoTrack V3 outputs stride-normalized ltrb (<8), whereas V1/V2 output 255-px search ltrb
        const float center_span = reg_l[N / 2] + reg_r[N / 2];
        const float reg_mul = (center_span < 8.0f) ? static_cast<float>(cfg_.total_stride) : 1.0f;

        const float target_w_in_x = w_ * scale_z;
        const float target_h_in_x = h_ * scale_z;

        auto sz_fun = [](float bw, float bh) -> float {
            const float pad = (bw + bh) * 0.5f;
            return std::sqrt(std::max(1e-4f, (bw + pad) * (bh + pad)));
        };
        auto change_fun = [](float r) -> float {
            const float safe_r = std::max(1e-4f, r);
            return std::max(safe_r, 1.0f / safe_r);
        };

        const float target_sz = sz_fun(target_w_in_x, target_h_in_x);
        const float target_ratio = target_w_in_x / std::max(1e-4f, target_h_in_x);

        int best_idx = 0;
        float best_pscore = -1.0f;
        float best_cls = 0.0f;
        float best_penalty = 1.0f;

        std::vector<float> pred_cx(N), pred_cy(N), pred_w(N), pred_h(N);

        for (int i = 0; i < N; ++i) {
            // 2-class softmax foreground probability
            const float m = std::max(cls_bg[i], cls_fg[i]);
            const float e0 = std::exp(cls_bg[i] - m);
            const float e1 = std::exp(cls_fg[i] - m);
            const float score = e1 / (e0 + e1);

            const float x1 = grid_x_[i] - reg_l[i] * reg_mul;
            const float y1 = grid_y_[i] - reg_t[i] * reg_mul;
            const float x2 = grid_x_[i] + reg_r[i] * reg_mul;
            const float y2 = grid_y_[i] + reg_b[i] * reg_mul;

            const float pw = std::max(4.0f, x2 - x1);
            const float ph = std::max(4.0f, y2 - y1);
            pred_cx[i] = 0.5f * (x1 + x2);
            pred_cy[i] = 0.5f * (y1 + y2);
            pred_w[i] = pw;
            pred_h[i] = ph;

            const float s_c = change_fun(sz_fun(pw, ph) / target_sz);
            const float r_c = change_fun(target_ratio / (pw / ph));
            const float penalty = std::exp(-(r_c * s_c - 1.0f) * cfg_.penalty_k);
            const float pscore = penalty * score * (1.0f - cfg_.window_influence) +
                                 window_[i] * cfg_.window_influence;

            if (pscore > best_pscore) {
                best_pscore = pscore;
                best_idx = i;
                best_cls = score;
                best_penalty = penalty;
            }
        }

        const float lr = best_penalty * best_cls * cfg_.scale_lr;
        const float dx_real = pred_cx[best_idx] / scale_z;
        const float dy_real = pred_cy[best_idx] / scale_z;
        const float pw_real = pred_w[best_idx] / scale_z;
        const float ph_real = pred_h[best_idx] / scale_z;

        cx_ += dx_real;
        cy_ += dy_real;
        w_ = w_ * (1.0f - lr) + pw_real * lr;
        h_ = h_ * (1.0f - lr) + ph_real * lr;

        cx_ = std::clamp(cx_, 0.0f, static_cast<float>(frame.cols - 1));
        cy_ = std::clamp(cy_, 0.0f, static_cast<float>(frame.rows - 1));
        w_ = std::clamp(w_, 10.0f, static_cast<float>(frame.cols));
        h_ = std::clamp(h_, 10.0f, static_cast<float>(frame.rows));

        int rx = static_cast<int>(std::round(cx_ - w_ * 0.5f));
        int ry = static_cast<int>(std::round(cy_ - h_ * 0.5f));
        int rw = static_cast<int>(std::round(w_));
        int rh = static_cast<int>(std::round(h_));

        rx = std::clamp(rx, 0, std::max(0, frame.cols - 8));
        ry = std::clamp(ry, 0, std::max(0, frame.rows - 8));
        rw = std::clamp(rw, 8, frame.cols - rx);
        rh = std::clamp(rh, 8, frame.rows - ry);

        out_bbox = cv::Rect(rx, ry, rw, rh);
        last_score_ = best_cls;
        return true;
    }

    float getTrackingScore() const { return last_score_; }

private:
    void buildWindowAndGrid() {
        const int S = cfg_.score_size;
        std::vector<float> hann1d(S);
        constexpr float kPi = 3.14159265358979323846f;
        for (int i = 0; i < S; ++i) {
            hann1d[i] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(S - 1)));
        }
        window_.resize(S * S);
        grid_x_.resize(S * S);
        grid_y_.resize(S * S);

        const float ori = -static_cast<float>(S / 2) * static_cast<float>(cfg_.total_stride);
        for (int r = 0; r < S; ++r) {
            for (int c = 0; c < S; ++c) {
                const int idx = r * S + c;
                window_[idx] = hann1d[r] * hann1d[c];
                grid_x_[idx] = ori + static_cast<float>(c * cfg_.total_stride);
                grid_y_[idx] = ori + static_cast<float>(r * cfg_.total_stride);
            }
        }
    }

    static cv::Mat getSubwindow(const cv::Mat& im, const cv::Point2f& pos,
                                int model_sz, int original_sz, const cv::Scalar& avg_chans) {
        const float c = (static_cast<float>(original_sz) + 1.0f) * 0.5f;
        int context_xmin = static_cast<int>(std::floor(pos.x - c + 0.5f));
        int context_xmax = context_xmin + original_sz - 1;
        int context_ymin = static_cast<int>(std::floor(pos.y - c + 0.5f));
        int context_ymax = context_ymin + original_sz - 1;

        const int left_pad = std::max(0, -context_xmin);
        const int top_pad = std::max(0, -context_ymin);
        const int right_pad = std::max(0, context_xmax - im.cols + 1);
        const int bottom_pad = std::max(0, context_ymax - im.rows + 1);

        context_xmin += left_pad;
        context_xmax += left_pad;
        context_ymin += top_pad;
        context_ymax += top_pad;

        cv::Mat padded;
        if (left_pad > 0 || top_pad > 0 || right_pad > 0 || bottom_pad > 0) {
            cv::copyMakeBorder(im, padded, top_pad, bottom_pad, left_pad, right_pad,
                               cv::BORDER_CONSTANT, avg_chans);
        } else {
            padded = im;
        }

        cv::Rect roi(context_xmin, context_ymin,
                     std::min(original_sz, padded.cols - context_xmin),
                     std::min(original_sz, padded.rows - context_ymin));
        cv::Mat patch = padded(roi);
        if (patch.cols != model_sz || patch.rows != model_sz) {
            cv::Mat resized;
            cv::resize(patch, resized, cv::Size(model_sz, model_sz), 0, 0, cv::INTER_LINEAR);
            return resized;
        }
        return patch.clone();
    }

    Config cfg_;
    cv::dnn::Net backbone_;
    cv::dnn::Net head_;
    cv::Mat zf_;
    cv::Scalar ch_avg_;
    std::vector<float> window_;
    std::vector<float> grid_x_;
    std::vector<float> grid_y_;
    float cx_ = 0.0f;
    float cy_ = 0.0f;
    float w_ = 32.0f;
    float h_ = 32.0f;
    float last_score_ = 0.0f;
    bool loaded_ = false;
    bool initialized_ = false;
};

} // namespace feichu
