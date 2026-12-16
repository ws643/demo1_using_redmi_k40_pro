#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace feichu {

/**
 * Optional C++ CIE-Lab outer-perimeter foreground box detector (OFF by default;
 * default mode strictly uses manual user target selection to match Zhou Minghao's current milestone,
 * while providing a drop-in C++ module when enabling `--auto-init`).
 */
inline cv::Rect proposeTightProductBoxCpp(const cv::Mat& bgr) {
    const int h = bgr.rows;
    const int w = bgr.cols;
    cv::Mat work;
    float scale = 1.0f;
    if (w > 640) {
        scale = static_cast<float>(w) / 640.0f;
        int nh = std::max(36, static_cast<int>(std::round(h / scale)));
        cv::resize(bgr, work, cv::Size(640, nh), 0, 0, cv::INTER_AREA);
    } else {
        work = bgr;
    }

    cv::Mat lab;
    cv::cvtColor(work, lab, cv::COLOR_BGR2Lab);

    const int ww = lab.cols;
    const int wh = lab.rows;
    const int mx = std::max(6, static_cast<int>(ww * 0.04f));
    const int my = std::max(6, static_cast<int>(wh * 0.04f));

    std::vector<float> ls, as, bs;
    auto pushRing = [&](int y0, int y1, int x0, int x1) {
        for (int y = y0; y < y1; ++y) {
            const cv::Vec3b* row = lab.ptr<cv::Vec3b>(y);
            for (int x = x0; x < x1; ++x) {
                ls.push_back(static_cast<float>(row[x][0]));
                as.push_back(static_cast<float>(row[x][1]));
                bs.push_back(static_cast<float>(row[x][2]));
            }
        }
    };
    pushRing(0, my, 0, ww);
    pushRing(wh - my, wh, 0, ww);
    pushRing(my, wh - my, 0, mx);
    pushRing(my, wh - my, ww - mx, ww);

    auto percentile = [](std::vector<float> v, float q) -> float {
        if (v.empty()) return 128.0f;
        size_t idx = std::min(v.size() - 1, static_cast<size_t>(q * v.size()));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return v[idx];
    };

    const float medL = percentile(ls, 0.50f);
    const float medA = percentile(as, 0.50f);
    const float medB = percentile(bs, 0.50f);

    cv::Mat score_map(wh, ww, CV_32F);
    std::vector<float> all_scores;
    all_scores.reserve(ww * wh);

    for (int y = 0; y < wh; ++y) {
        const cv::Vec3b* row = lab.ptr<cv::Vec3b>(y);
        float* srow = score_map.ptr<float>(y);
        for (int x = 0; x < ww; ++x) {
            const float dl = static_cast<float>(row[x][0]) - medL;
            const float da = static_cast<float>(row[x][1]) - medA;
            const float db = static_cast<float>(row[x][2]) - medB;
            const float dist = std::sqrt(dl * dl + da * da + db * db);
            const float chroma = std::hypot(static_cast<float>(row[x][1]) - 128.0f,
                                            static_cast<float>(row[x][2]) - 128.0f);
            const float s = std::max(dist, chroma * 0.90f);
            srow[x] = s;
            all_scores.push_back(s);
        }
    }

    const float thr = std::max(20.0f, percentile(all_scores, 0.52f));
    cv::Mat mask(wh, ww, CV_8U);
    for (int y = 0; y < wh; ++y) {
        const float* srow = score_map.ptr<float>(y);
        uchar* mrow = mask.ptr<uchar>(y);
        for (int x = 0; x < ww; ++x) {
            mrow[x] = (srow[x] >= thr) ? 255 : 0;
        }
    }

    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(19, 19)));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9)));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    cv::Rect best(static_cast<int>(ww * 0.25f), static_cast<int>(wh * 0.20f),
                  static_cast<int>(ww * 0.50f), static_cast<int>(wh * 0.60f));
    double best_val = -1.0;
    const float scx = ww * 0.5f;
    const float scy = wh * 0.5f;

    for (const auto& c : contours) {
        const double area = cv::contourArea(c);
        if (area < ww * wh * 0.015 || area > ww * wh * 0.92) continue;
        cv::Rect r = cv::boundingRect(c);
        const float cx = r.x + r.width * 0.5f;
        const float cy = r.y + r.height * 0.5f;
        const double cw = 1.0 / (1.0 + std::hypot(cx - scx, cy - scy) / (ww * 0.35));
        if (area * cw > best_val) {
            best_val = area * cw;
            best = r;
        }
    }

    int rx = std::clamp(static_cast<int>(std::round(best.x * scale)), 0, w - 16);
    int ry = std::clamp(static_cast<int>(std::round(best.y * scale)), 0, h - 16);
    int rw = std::clamp(static_cast<int>(std::round(best.width * scale)), 16, w - rx);
    int rh = std::clamp(static_cast<int>(std::round(best.height * scale)), 16, h - ry);
    return cv::Rect(rx, ry, rw, rh);
}

/**
 * Inner-box Laplacian sharpness + specular overexposure ratio (matches W1 QA criteria).
 */
inline double computeInnerBoxSharpness(const cv::Mat& bgr, const cv::Rect& box, double& out_overexp_ratio) {
    cv::Rect safe = box & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (safe.width < 8 || safe.height < 8) {
        out_overexp_ratio = 0.0;
        return 0.0;
    }
    // Inset 12% margin to avoid background edge bias
    int ix = safe.x + static_cast<int>(safe.width * 0.12);
    int iy = safe.y + static_cast<int>(safe.height * 0.12);
    int iw = std::max(6, static_cast<int>(safe.width * 0.76));
    int ih = std::max(6, static_cast<int>(safe.height * 0.76));
    cv::Rect inner = cv::Rect(ix, iy, iw, ih) & cv::Rect(0, 0, bgr.cols, bgr.rows);

    cv::Mat gray;
    cv::cvtColor(bgr(inner), gray, cv::COLOR_BGR2GRAY);

    int bright = cv::countNonZero(gray >= 245);
    out_overexp_ratio = static_cast<double>(bright) / static_cast<double>(gray.total());

    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);
    return stddev[0] * stddev[0];
}

} // namespace feichu
