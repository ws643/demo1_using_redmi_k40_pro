#include "auto_box_initializer.hpp"
#include "nanotrack_v2_explicit.hpp"
#include "u2netp_auto_init.hpp"

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/tracking.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/videoio.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct CliOptions {
    std::string video_path;
    std::string frames_dir;
    int camera_id = 0;
    bool use_camera = false;
    std::string backend = "opencv"; // opencv | explicit | nanotrack_v1 | nanotrack_v3 | vittrack | csrt | kcf | mil
    std::string backbone_path = "models/nanotrack_backbone_sim.onnx";
    std::string head_path = "models/nanotrack_head_sim.onnx";
    std::string v1_backbone_path = "models_zoo/nanotrack_v1_backbone.onnx";
    std::string v1_head_path = "models_zoo/nanotrack_v1_head.onnx";
    std::string v3_backbone_path = "models_zoo/nanotrack_v3_backbone.onnx";
    std::string v3_head_path = "models_zoo/nanotrack_v3_head.onnx";
    std::string vit_path = "models/object_tracking_vittrack_2023sep.onnx";
    std::string u2net_path = "models_zoo/u2netp.onnx";
    bool has_manual_roi = false;
    cv::Rect manual_roi;
    bool auto_init = false;
    bool auto_u2net = false;
    int start_frame = 0;
    int max_frames = 0;
    float score_thresh = 0.45f;
    bool headless = false;
    bool no_loop = false;
    std::string save_video;
    std::string save_keyframes_dir;
    std::string save_csv;
    std::string save_json;
    std::string udp_target;
};

struct LiveDragState {
    bool dragging = false;
    bool has_new_roi = false;
    cv::Point p0;
    cv::Point p1;
    cv::Rect committed;
};

void onMouseCallback(int event, int x, int y, int /*flags*/, void* userdata) {
    auto* st = static_cast<LiveDragState*>(userdata);
    if (!st) return;
    if (event == cv::EVENT_LBUTTONDOWN) {
        st->dragging = true;
        st->p0 = cv::Point(x, y);
        st->p1 = st->p0;
    } else if (event == cv::EVENT_MOUSEMOVE && st->dragging) {
        st->p1 = cv::Point(x, y);
    } else if (event == cv::EVENT_LBUTTONUP && st->dragging) {
        st->dragging = false;
        st->p1 = cv::Point(x, y);
        int rx = std::min(st->p0.x, st->p1.x);
        int ry = std::min(st->p0.y, st->p1.y);
        int rw = std::abs(st->p1.x - st->p0.x);
        int rh = std::abs(st->p1.y - st->p0.y);
        if (rw >= 14 && rh >= 14) {
            st->committed = cv::Rect(rx, ry, rw, rh);
            st->has_new_roi = true;
        }
    }
}

bool parseRectCsv(const std::string& s, cv::Rect& out) {
    std::stringstream ss(s);
    std::string tok;
    std::vector<int> vals;
    while (std::getline(ss, tok, ',')) {
        vals.push_back(std::stoi(tok));
    }
    if (vals.size() != 4 || vals[2] <= 4 || vals[3] <= 4) return false;
    out = cv::Rect(vals[0], vals[1], vals[2], vals[3]);
    return true;
}

void printUsage(const char* prog) {
    std::cout
        << "NanoTrack V2 C++17 Manual-Target & Live Phone Camera Auto-Tracker\n"
        << "Usage:\n"
        << "  " << prog << " [options]\n\n"
        << "Input options:\n"
        << "  --camera <id>           Open PC camera <id>, OR auto-bridge USB Redmi phone rear camera (0=back, 1=front)\n"
        << "  --video <path_or_url>   Open video file (.mp4/.avi) or scrcpy/RTSP stream\n"
        << "  --frames <dir>          Read ordered image sequence (.jpg/.png) from directory\n"
        << "  --start-frame <N>       Skip initial N frames (default: 0)\n"
        << "  --max-frames <N>        Maximum frames to process (0 = unlimited/all)\n"
        << "  --no-loop               Stop at end of video file instead of looping in interactive GUI mode\n\n"
        << "Target designation options:\n"
        << "  (default GUI mode)      Live window opens immediately: drag Left Mouse Button anytime to lock target!\n"
        << "                          Press [A] for C++ auto-detection, [B] to hot-swap NanoTrackV2 / VitTrack,\n"
        << "                          [SPACE] to pause/resume frame, [C] to clear box, [Q]/[ESC] to quit.\n"
        << "  --roi <x,y,w,h>         Specify manual target bounding box via CLI coordinates\n"
        << "  --auto-u2net            Zero-click neural salient foreground box detection via U2-Netp ONNX\n"
        << "  --auto-init             Auto-detect tight foreground product box via classical CIE-Lab rule\n\n"
        << "Tracker backend & model options:\n"
        << "  --backend <name>        opencv (NanoTrackV2) | explicit | nanotrack_v1 | nanotrack_v3 | vittrack | csrt | kcf | mil\n"
        << "  --score-thresh <f>      Visibility confidence threshold (default: 0.45)\n\n"
        << "Output & integration options:\n"
        << "  --headless              Disable GUI window (requires --roi or --auto-init)\n"
        << "  --save-video <out.avi>  Export annotated tracking video (MJPG .avi)\n"
        << "  --save-keyframes <dir>  Save annotated PNG keyframes across sequence\n"
        << "  --save-csv <out.csv>    Export frame-by-frame tracking telemetry CSV\n"
        << "  --save-json <out.json>  Export P50/P95 latency & accuracy benchmark JSON\n"
        << "  --udp <ip:port>         Emit real-time 30Hz UDP servo_delta JSON packets\n";
}

class UnifiedCppTracker {
public:
    void configure(const CliOptions& opt) { opt_ = opt; }

    void init(const cv::Mat& frame, const cv::Rect& roi) {
        cv::Rect safe = roi & cv::Rect(0, 0, frame.cols, frame.rows);
        if (safe.width < 8 || safe.height < 8) {
            safe = cv::Rect(frame.cols / 4, frame.rows / 4, frame.cols / 2, frame.rows / 2);
        }
        backend_ = opt_.backend;
        generic_cv_.release();
        if (backend_ == "opencv") {
            cv::TrackerNano::Params params;
            params.backbone = opt_.backbone_path;
            params.neckhead = opt_.head_path;
            nano_cv_ = cv::TrackerNano::create(params);
            nano_cv_->init(frame, safe);
        } else if (backend_ == "explicit") {
            nano_exp_.loadModels(opt_.backbone_path, opt_.head_path);
            nano_exp_.init(frame, safe);
        } else if (backend_ == "nanotrack_v1") {
            nano_exp_.loadModels(opt_.v1_backbone_path, opt_.v1_head_path);
            nano_exp_.init(frame, safe);
        } else if (backend_ == "nanotrack_v3") {
            nano_exp_.loadModels(opt_.v3_backbone_path, opt_.v3_head_path);
            nano_exp_.init(frame, safe);
        } else if (backend_ == "vittrack") {
            cv::TrackerVit::Params params;
            params.net = opt_.vit_path;
            vit_cv_ = cv::TrackerVit::create(params);
            vit_cv_->init(frame, safe);
        } else if (backend_ == "csrt") {
            generic_cv_ = cv::TrackerCSRT::create();
            generic_cv_->init(frame, safe);
        } else if (backend_ == "kcf") {
            generic_cv_ = cv::TrackerKCF::create();
            generic_cv_->init(frame, safe);
        } else if (backend_ == "mil") {
            generic_cv_ = cv::TrackerMIL::create();
            generic_cv_->init(frame, safe);
        } else {
            throw std::runtime_error("Unknown --backend: " + backend_);
        }
        last_box_ = safe;
        active_ = true;
    }

    void clear() { active_ = false; }
    bool isActive() const { return active_; }

    bool update(const cv::Mat& frame, cv::Rect& out_box, float& out_score) {
        if (!active_) return false;
        bool ok = false;
        cv::Rect box = last_box_;
        if (backend_ == "opencv") {
            ok = nano_cv_->update(frame, box);
            out_score = nano_cv_->getTrackingScore();
        } else if (backend_ == "explicit" || backend_ == "nanotrack_v1" || backend_ == "nanotrack_v3") {
            ok = nano_exp_.update(frame, box);
            out_score = nano_exp_.getTrackingScore();
        } else if (backend_ == "vittrack") {
            ok = vit_cv_->update(frame, box);
            out_score = vit_cv_->getTrackingScore();
        } else if (generic_cv_) {
            ok = generic_cv_->update(frame, box);
            out_score = ok ? 1.0f : 0.0f;
            if (ok) {
                box &= cv::Rect(0, 0, frame.cols, frame.rows);
                if (box.width >= 6 && box.height >= 6) last_box_ = box;
            }
            out_box = last_box_;
            return ok;
        }
        if (ok) {
            box &= cv::Rect(0, 0, frame.cols, frame.rows);
            if (box.width >= 6 && box.height >= 6) {
                last_box_ = box;
            }
        }
        out_box = last_box_;
        return ok && (out_score >= opt_.score_thresh);
    }

    const std::string& backendName() const { return backend_; }
    const cv::Rect& lastBox() const { return last_box_; }

private:
    CliOptions opt_;
    std::string backend_ = "opencv";
    cv::Ptr<cv::TrackerNano> nano_cv_;
    feichu::NanoTrackV2Explicit nano_exp_;
    cv::Ptr<cv::TrackerVit> vit_cv_;
    cv::Ptr<cv::Tracker> generic_cv_;
    cv::Rect last_box_;
    bool active_ = false;
};

#ifdef _WIN32
/**
 * Automatic USB ADB + scrcpy-server H.264 camera bridge so `--camera 0` works seamlessly
 * on desktop PCs using the plugged-in Redmi phone's 1280x720@30fps rear camera!
 */
class AdbPhoneCameraBridge {
public:
    bool start(int camera_id, std::string& out_tcp_url) {
        const char* local_app = std::getenv("LOCALAPPDATA");
        if (!local_app) return false;
        fs::path base(local_app);
        fs::path adb = base / "Android" / "platform-tools" / "adb.exe";
        fs::path srv = base / "Android" / "scrcpy" / "scrcpy-win64-v5.1" / "scrcpy-server";

        if (!fs::exists(adb) || !fs::exists(srv)) {
            // Also check WinGet Genymobile.scrcpy packages
            fs::path winget = base / "Microsoft" / "WinGet" / "Packages";
            if (fs::exists(winget)) {
                for (const auto& d : fs::directory_iterator(winget)) {
                    if (d.path().filename().string().find("Genymobile.scrcpy") != std::string::npos) {
                        for (const auto& f : fs::recursive_directory_iterator(d.path())) {
                            if (!fs::exists(adb) && f.path().filename() == "adb.exe") adb = f.path();
                            if (!fs::exists(srv) && f.path().filename() == "scrcpy-server") srv = f.path();
                        }
                    }
                }
            }
        }
        if (!fs::exists(adb) || !fs::exists(srv)) return false;
        adb_exe_ = adb.string();

        // Check if an authorized Android device is connected
        std::string dev_out = runCapture("\"" + adb_exe_ + "\" devices");
        std::istringstream iss(dev_out);
        std::string line;
        std::getline(iss, line); // header
        while (std::getline(iss, line)) {
            std::istringstream ls(line);
            std::string ser, state;
            if ((ls >> ser >> state) && state == "device") {
                serial_ = ser;
                break;
            }
        }
        if (serial_.empty()) return false;

        std::cout << "[ADB-CAMERA] No PC webcam detected -> bridging USB Android phone ("
                  << serial_ << ", camera_id=" << camera_id << ", 1280x720@30fps H.264)...\n";

        runCapture("\"" + adb_exe_ + "\" -s " + serial_ + " shell pkill -f com.genymobile.scrcpy.Server");
        runCapture("\"" + adb_exe_ + "\" -s " + serial_ + " push \"" + srv.string() + "\" /data/local/tmp/scrcpy-server.jar");
        runCapture("\"" + adb_exe_ + "\" -s " + serial_ + " forward --remove tcp:" + std::to_string(port_));
        runCapture("\"" + adb_exe_ + "\" -s " + serial_ + " forward tcp:" + std::to_string(port_) + " localabstract:scrcpy");

        // Determine scrcpy version
        std::string ver = "5.1";
        fs::path scrcpy_exe = srv.parent_path() / "scrcpy.exe";
        if (fs::exists(scrcpy_exe)) {
            std::string vout = runCapture("\"" + scrcpy_exe.string() + "\" --version");
            std::istringstream vs(vout);
            std::string w1, w2;
            if ((vs >> w1 >> w2) && !w2.empty()) ver = w2;
        }

        std::string cmd = "\"" + adb_exe_ + "\" -s " + serial_ +
                          " shell CLASSPATH=/data/local/tmp/scrcpy-server.jar app_process / com.genymobile.scrcpy.Server " +
                          ver + " tunnel_forward=true video_source=camera camera_id=" + std::to_string(camera_id) +
                          " camera_size=1280x720 camera_fps=30 video_codec=h264 video_bit_rate=4000000 audio=false control=false raw_stream=true";

        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        std::vector<char> mutable_cmd(cmd.begin(), cmd.end());
        mutable_cmd.push_back('\0');

        if (!CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE,
                            CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi_)) {
            return false;
        }
        running_ = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1350));
        out_tcp_url = "tcp://127.0.0.1:" + std::to_string(port_);
        return true;
    }

    void stop() {
        if (!running_) return;
        running_ = false;
        TerminateProcess(pi_.hProcess, 0);
        CloseHandle(pi_.hProcess);
        CloseHandle(pi_.hThread);
        if (!adb_exe_.empty() && !serial_.empty()) {
            runCapture("\"" + adb_exe_ + "\" -s " + serial_ + " forward --remove tcp:" + std::to_string(port_));
            runCapture("\"" + adb_exe_ + "\" -s " + serial_ + " shell pkill -f com.genymobile.scrcpy.Server");
        }
    }

    ~AdbPhoneCameraBridge() { stop(); }

private:
    static std::string runCapture(const std::string& cmd) {
        std::string result;
        std::string wrapped = "\"" + cmd + "\" 2>&1";
        FILE* pipe = _popen(wrapped.c_str(), "r");
        if (!pipe) return result;
        char buffer[256];
        while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
            result += buffer;
        }
        _pclose(pipe);
        return result;
    }

    std::string adb_exe_;
    std::string serial_;
    int port_ = 27191;
    PROCESS_INFORMATION pi_{};
    bool running_ = false;
};
#endif

class FrameSource {
public:
    bool open(const CliOptions& opt) {
        if (!opt.frames_dir.empty()) {
            if (!fs::exists(opt.frames_dir)) return false;
            for (const auto& entry : fs::directory_iterator(opt.frames_dir)) {
                if (!entry.is_regular_file()) continue;
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                    frame_files_.push_back(entry.path().string());
                }
            }
            std::sort(frame_files_.begin(), frame_files_.end());
            use_files_ = true;
            is_file_source_ = true;
            return !frame_files_.empty();
        }
        if (!opt.video_path.empty()) {
            video_path_ = opt.video_path;
            is_file_source_ = (video_path_.find("://") == std::string::npos);
            return cap_.open(video_path_);
        }
        // Try local PC camera first (DirectShow then ANY)
        if (cap_.open(opt.camera_id, cv::CAP_DSHOW) || cap_.open(opt.camera_id, cv::CAP_ANY)) {
            is_live_camera_ = true;
            return true;
        }
#ifdef _WIN32
        // Automatically fall back to USB-connected Redmi phone rear camera via ADB scrcpy-server!
        std::string tcp_url;
        if (adb_cam_.start(opt.camera_id, tcp_url)) {
            if (cap_.open(tcp_url, cv::CAP_FFMPEG)) {
                cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);
                is_live_camera_ = true;
                is_adb_phone_ = true;
                return true;
            }
        }
#endif
        return false;
    }

    bool read(cv::Mat& out, bool loop_on_eof = false) {
        if (use_files_) {
            if (file_idx_ >= frame_files_.size()) {
                if (!loop_on_eof || frame_files_.empty()) return false;
                file_idx_ = 0;
            }
            out = cv::imread(frame_files_[file_idx_++], cv::IMREAD_COLOR);
            return !out.empty();
        }
        if (cap_.read(out) && !out.empty()) {
            return true;
        }
        if (loop_on_eof && is_file_source_ && !video_path_.empty()) {
            cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (cap_.read(out) && !out.empty()) return true;
            cap_.release();
            if (cap_.open(video_path_) && cap_.read(out) && !out.empty()) return true;
        }
        return false;
    }

    double fps() const {
        if (!use_files_ && cap_.isOpened()) {
            double f = cap_.get(cv::CAP_PROP_FPS);
            if (f > 1.0 && f < 240.0) return f;
        }
        return 30.0;
    }

    int totalFramesHint() const {
        if (use_files_) return static_cast<int>(frame_files_.size());
        if (cap_.isOpened() && is_file_source_) return static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_COUNT));
        return 0;
    }

    bool isLiveCamera() const { return is_live_camera_; }
    bool isAdbPhone() const { return is_adb_phone_; }
    bool isFileSource() const { return is_file_source_; }

private:
    bool use_files_ = false;
    bool is_file_source_ = false;
    bool is_live_camera_ = false;
    bool is_adb_phone_ = false;
    std::string video_path_;
    std::vector<std::string> frame_files_;
    size_t file_idx_ = 0;
    cv::VideoCapture cap_;
#ifdef _WIN32
    AdbPhoneCameraBridge adb_cam_;
#endif
};

class UdpGimbalSender {
public:
    bool open(const std::string& target) {
        if (target.empty()) return false;
        const auto pos = target.find(':');
        if (pos == std::string::npos) return false;
        std::string host = target.substr(0, pos);
        int port = std::stoi(target.substr(pos + 1));
#ifdef _WIN32
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
        sock_ = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (sock_ == INVALID_SOCKET) return false;
        addr_.sin_family = AF_INET;
        addr_.sin_port = htons(static_cast<u_short>(port));
        inet_pton(AF_INET, host.c_str(), &addr_.sin_addr);
        active_ = true;
        return true;
#else
        (void)host;
        (void)port;
        return false;
#endif
    }

    void sendServoDelta(int seq, double dx, double dy, float score, bool visible) {
        if (!active_) return;
        const double yaw_delta = -dx * 18.0;
        const double pitch_delta = -dy * 14.0;
        char buf[256];
        int n = std::snprintf(
            buf, sizeof(buf),
            "{\"cmd\":\"servo_delta\",\"seq\":%d,\"visible\":%s,\"score\":%.4f,\"yaw_delta\":%.3f,\"pitch_delta\":%.3f}\n",
            seq, visible ? "true" : "false", score, yaw_delta, pitch_delta);
#ifdef _WIN32
        if (n > 0) {
            sendto(sock_, buf, n, 0, reinterpret_cast<const sockaddr*>(&addr_), sizeof(addr_));
        }
#endif
    }

    ~UdpGimbalSender() {
#ifdef _WIN32
        if (active_ && sock_ != INVALID_SOCKET) {
            closesocket(sock_);
            WSACleanup();
        }
#endif
    }

private:
    bool active_ = false;
#ifdef _WIN32
    SOCKET sock_ = INVALID_SOCKET;
    sockaddr_in addr_{};
#endif
};

void drawDashedRect(cv::Mat& img, const cv::Rect& r, const cv::Scalar& color, int thickness = 1, int dash = 12) {
    auto drawSeg = [&](cv::Point a, cv::Point b) {
        const double dist = cv::norm(b - a);
        if (dist < 1.0) return;
        const cv::Point2d dir((b.x - a.x) / dist, (b.y - a.y) / dist);
        for (double t = 0; t < dist; t += dash * 2) {
            double t1 = std::min(dist, t + dash);
            cv::Point p0(static_cast<int>(a.x + dir.x * t), static_cast<int>(a.y + dir.y * t));
            cv::Point p1(static_cast<int>(a.x + dir.x * t1), static_cast<int>(a.y + dir.y * t1));
            cv::line(img, p0, p1, color, thickness, cv::LINE_AA);
        }
    };
    cv::Point tl(r.x, r.y), tr(r.x + r.width, r.y), br(r.x + r.width, r.y + r.height), bl(r.x, r.y + r.height);
    drawSeg(tl, tr);
    drawSeg(tr, br);
    drawSeg(br, bl);
    drawSeg(bl, tl);
}

double percentileVec(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::round(q * (v.size() - 1))));
    return v[idx];
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextArg = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value after " + a);
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (a == "--camera") {
            opt.camera_id = std::stoi(nextArg());
            opt.use_camera = true;
        } else if (a == "--video") {
            opt.video_path = nextArg();
        } else if (a == "--frames") {
            opt.frames_dir = nextArg();
        } else if (a == "--backend") {
            opt.backend = nextArg();
        } else if (a == "--backbone") {
            opt.backbone_path = nextArg();
        } else if (a == "--head") {
            opt.head_path = nextArg();
        } else if (a == "--vit") {
            opt.vit_path = nextArg();
        } else if (a == "--roi") {
            if (!parseRectCsv(nextArg(), opt.manual_roi)) {
                std::cerr << "[ERROR] Invalid --roi format, expected x,y,w,h\n";
                return 1;
            }
            opt.has_manual_roi = true;
        } else if (a == "--auto-init") {
            opt.auto_init = true;
        } else if (a == "--auto-u2net") {
            opt.auto_u2net = true;
        } else if (a == "--u2net") {
            opt.u2net_path = nextArg();
        } else if (a == "--start-frame") {
            opt.start_frame = std::max(0, std::stoi(nextArg()));
        } else if (a == "--max-frames") {
            opt.max_frames = std::max(0, std::stoi(nextArg()));
        } else if (a == "--score-thresh") {
            opt.score_thresh = std::stof(nextArg());
        } else if (a == "--headless") {
            opt.headless = true;
        } else if (a == "--no-loop") {
            opt.no_loop = true;
        } else if (a == "--save-video") {
            opt.save_video = nextArg();
        } else if (a == "--save-keyframes") {
            opt.save_keyframes_dir = nextArg();
        } else if (a == "--save-csv") {
            opt.save_csv = nextArg();
        } else if (a == "--save-json") {
            opt.save_json = nextArg();
        } else if (a == "--udp") {
            opt.udp_target = nextArg();
        } else if (opt.video_path.empty() && fs::exists(a)) {
            opt.video_path = a;
        }
    }

    fs::path exe_dir = fs::absolute(fs::path(argv[0])).parent_path();
    auto resolveModel = [&](std::string& p) {
        if (!fs::exists(p)) {
            fs::path cand1 = exe_dir / p;
            fs::path cand2 = exe_dir.parent_path() / p;
            if (fs::exists(cand1)) p = cand1.string();
            else if (fs::exists(cand2)) p = cand2.string();
        }
    };
    resolveModel(opt.backbone_path);
    resolveModel(opt.head_path);
    resolveModel(opt.v1_backbone_path);
    resolveModel(opt.v1_head_path);
    resolveModel(opt.v3_backbone_path);
    resolveModel(opt.v3_head_path);
    resolveModel(opt.vit_path);
    resolveModel(opt.u2net_path);
    if (!fs::exists(opt.u2net_path)) {
        std::string alt_u2 = "models/u2netp.onnx";
        resolveModel(alt_u2);
        if (fs::exists(alt_u2)) opt.u2net_path = alt_u2;
    }

    feichu::U2NetpNeuralAutoInitializer u2net;
    if (fs::exists(opt.u2net_path)) {
        u2net.load(opt.u2net_path);
    }

    FrameSource src;
    if (!src.open(opt)) {
        std::cerr << "[ERROR] Failed to open input source (no PC webcam or USB ADB Android device found).\n";
        return 1;
    }

    cv::Mat first_frame;
    int skipped = 0;
    while (skipped <= opt.start_frame) {
        if (!src.read(first_frame, false)) {
            std::cerr << "[ERROR] Input ended before start-frame " << opt.start_frame << "\n";
            return 1;
        }
        if (skipped == opt.start_frame) break;
        ++skipped;
    }

    UnifiedCppTracker tracker;
    tracker.configure(opt);
    cv::Rect init_roi;
    std::string init_mode = "live_mouse_drag";

    if (opt.has_manual_roi) {
        init_roi = opt.manual_roi & cv::Rect(0, 0, first_frame.cols, first_frame.rows);
        init_mode = "manual_cli_roi";
        tracker.init(first_frame, init_roi);
    } else if (opt.auto_u2net && u2net.isLoaded()) {
        init_roi = u2net.detectForegroundBox(first_frame);
        init_mode = "auto_u2netp_neural_saliency";
        tracker.init(first_frame, init_roi);
    } else if (opt.auto_init) {
        init_roi = u2net.isLoaded() ? u2net.detectForegroundBox(first_frame) : feichu::proposeTightProductBoxCpp(first_frame);
        init_mode = u2net.isLoaded() ? "auto_u2netp_neural_saliency" : "auto_lab_perimeter";
        tracker.init(first_frame, init_roi);
    } else if (opt.headless) {
        std::cerr << "[ERROR] --headless requires --roi x,y,w,h or --auto-init.\n";
        return 1;
    }

    const std::string win_name = src.isAdbPhone()
                                     ? "C++ NanoTrack V2 / VitTrack - Redmi USB Live Camera (Drag Mouse to Track!)"
                                     : "C++ NanoTrack V2 / VitTrack - Live Interactive Tracker (Drag Mouse to Track!)";

    if (tracker.isActive()) {
        std::cout << "[INIT] Backend=" << tracker.backendName()
                  << " | Mode=" << init_mode
                  << " | Frame=" << first_frame.cols << "x" << first_frame.rows
                  << " | ROI=(" << init_roi.x << "," << init_roi.y << ","
                  << init_roi.width << "," << init_roi.height << ")\n";
    } else {
        std::cout << "[LIVE] Window opened (" << first_frame.cols << "x" << first_frame.rows
                  << (src.isAdbPhone() ? ", Redmi USB Rear Camera 720p@30fps" : "")
                  << ") -> Drag Left Mouse Button around any object to start tracking!\n"
                  << "       Keys: [Drag Mouse]=Select Target | [A]=Auto-Detect | [B]=Switch NanoTrackV2/VitTrack | [SPACE]=Pause | [Q]=Quit\n";
    }

    cv::VideoWriter writer;
    if (!opt.save_video.empty()) {
        fs::create_directories(fs::absolute(fs::path(opt.save_video)).parent_path());
        writer.open(opt.save_video, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                    src.fps(), first_frame.size(), true);
    }
    if (!opt.save_keyframes_dir.empty()) {
        fs::create_directories(opt.save_keyframes_dir);
    }

    std::ofstream csv_file;
    if (!opt.save_csv.empty()) {
        fs::create_directories(fs::absolute(fs::path(opt.save_csv)).parent_path());
        csv_file.open(opt.save_csv);
        csv_file << "frame_idx,timestamp_ms,backend,x,y,w,h,score,visible,center_ok,dx,dy,sharpness_lap,overexp_ratio,infer_ms\n";
    }

    UdpGimbalSender udp;
    udp.open(opt.udp_target);

    LiveDragState drag_state;
    if (!opt.headless) {
        cv::namedWindow(win_name, cv::WINDOW_NORMAL);
        cv::resizeWindow(win_name, std::min(1280, first_frame.cols), std::min(720, first_frame.rows));
        cv::setMouseCallback(win_name, onMouseCallback, &drag_state);
    }

    std::vector<double> infer_times_ms;
    std::vector<double> scores;
    std::vector<double> sharpness_vals;
    int locked_frames = 0;
    int tracked_frames = 0;
    int center_hit_frames = 0;
    int processed = 0;
    const int total_hint = std::max(1, src.totalFramesHint() - opt.start_frame);
    const bool loop_video = (!opt.headless) && src.isFileSource() && (!opt.no_loop) && (opt.max_frames == 0);

    cv::Mat frame = first_frame;
    bool first_iter = true;
    bool paused = false;

    while (true) {
        if (!first_iter && !paused) {
            if (!src.read(frame, loop_video)) break;
        }
        first_iter = false;

        if (!opt.headless && drag_state.has_new_roi) {
            init_roi = drag_state.committed & cv::Rect(0, 0, frame.cols, frame.rows);
            tracker.configure(opt);
            tracker.init(frame, init_roi);
            drag_state.has_new_roi = false;
            std::cout << "[MANUAL-LOCK] Backend=" << opt.backend << " | ROI=("
                      << init_roi.x << "," << init_roi.y << ","
                      << init_roi.width << "," << init_roi.height << ")\n";
        }

        cv::Rect box = tracker.lastBox();
        float score = 0.0f;
        bool visible = false;
        double infer_ms = 0.0;

        if (tracker.isActive()) {
            const auto t0 = std::chrono::steady_clock::now();
            if (tracked_frames == 0 && opt.has_manual_roi && processed == 0) {
                box = init_roi;
                score = 1.0f;
                visible = true;
            } else if (!paused) {
                visible = tracker.update(frame, box, score);
            } else {
                box = tracker.lastBox();
                score = 1.0f;
                visible = true;
            }
            const auto t1 = std::chrono::steady_clock::now();
            infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            if (!paused) {
                if (tracked_frames > 0) infer_times_ms.push_back(infer_ms);
                scores.push_back(score);
                if (visible) ++locked_frames;
                ++tracked_frames;
            }
        }

        const double cx = box.x + box.width * 0.5;
        const double cy = box.y + box.height * 0.5;
        const double ux = cx / static_cast<double>(frame.cols);
        const double uy = cy / static_cast<double>(frame.rows);
        const double dx = ux - 0.5;
        const double dy = uy - 0.5;
        const bool center_ok = visible && (ux >= 0.20 && ux <= 0.80 && uy >= 0.20 && uy <= 0.80);
        if (tracker.isActive() && !paused && center_ok) ++center_hit_frames;

        double overexp = 0.0;
        const double sharp = tracker.isActive() ? feichu::computeInnerBoxSharpness(frame, box, overexp) : 0.0;
        if (tracker.isActive() && !paused) sharpness_vals.push_back(sharp);

        const int global_idx = opt.start_frame + processed;
        const double ts_ms = (1000.0 * global_idx) / src.fps();

        if (csv_file.is_open() && tracker.isActive() && !paused) {
            csv_file << global_idx << ","
                     << std::fixed << std::setprecision(2) << ts_ms << ","
                     << tracker.backendName() << ","
                     << box.x << "," << box.y << "," << box.width << "," << box.height << ","
                     << std::setprecision(4) << score << ","
                     << (visible ? 1 : 0) << ","
                     << (center_ok ? 1 : 0) << ","
                     << dx << "," << dy << ","
                     << std::setprecision(2) << sharp << ","
                     << std::setprecision(4) << overexp << ","
                     << std::setprecision(3) << infer_ms << "\n";
        }

        if (tracker.isActive() && !paused) {
            udp.sendServoDelta(global_idx, dx, dy, score, visible);
        }

        const bool need_draw = (!opt.headless) || writer.isOpened() || (!opt.save_keyframes_dir.empty());
        if (need_draw) {
            cv::Mat vis = frame.clone();
            cv::Rect safe_zone(static_cast<int>(vis.cols * 0.20), static_cast<int>(vis.rows * 0.20),
                               static_cast<int>(vis.cols * 0.60), static_cast<int>(vis.rows * 0.60));
            drawDashedRect(vis, safe_zone, cv::Scalar(210, 195, 40), 1, 12);

            if (tracker.isActive()) {
                const cv::Scalar box_col = visible ? cv::Scalar(50, 225, 70) : cv::Scalar(0, 110, 255);
                cv::rectangle(vis, box, box_col, 3, cv::LINE_AA);
                cv::circle(vis, cv::Point(static_cast<int>(cx), static_cast<int>(cy)), 5, cv::Scalar(0, 60, 255), cv::FILLED, cv::LINE_AA);
                cv::circle(vis, cv::Point(static_cast<int>(cx), static_cast<int>(cy)), 8, box_col, 2, cv::LINE_AA);
            }

            if (drag_state.dragging) {
                cv::rectangle(vis, drag_state.p0, drag_state.p1, cv::Scalar(0, 230, 255), 2, cv::LINE_AA);
            }

            cv::rectangle(vis, cv::Rect(0, 0, vis.cols, 44), cv::Scalar(18, 24, 34), cv::FILLED);
            char hud[300];
            if (tracker.isActive()) {
                const double inst_fps = (infer_ms > 0.05) ? (1000.0 / infer_ms) : 999.9;
                std::snprintf(hud, sizeof(hud),
                              "C++ [%s] | F#%03d | Score:%.3f | %.2fms (%.1fFPS) | Sharp:%.1f | Center:%s | Drag=Relock [A]Auto [B]Switch [Q]Quit",
                              tracker.backendName().c_str(), global_idx, score, infer_ms, inst_fps, sharp,
                              center_ok ? "OK" : "OUT");
            } else {
                std::snprintf(hud, sizeof(hud),
                              "[READY - %s] Drag Left Mouse Button around target to track!  [A]=Auto-Detect  [B]=Backend(%s)  [SPACE]=Pause  [Q]=Quit",
                              src.isAdbPhone() ? "Redmi Live Camera" : "Video Preview", opt.backend.c_str());
            }
            cv::putText(vis, hud, cv::Point(14, 28), cv::FONT_HERSHEY_SIMPLEX, 0.54,
                        tracker.isActive() ? cv::Scalar(240, 248, 255) : cv::Scalar(80, 240, 175), 2, cv::LINE_AA);

            if (writer.isOpened() && !paused) {
                writer.write(vis);
            }

            if (!opt.save_keyframes_dir.empty() && !paused) {
                const int step = std::max(1, total_hint / 4);
                if (processed == 0 || (processed % step == 0) || processed == total_hint - 1) {
                    char fn[64];
                    std::snprintf(fn, sizeof(fn), "frame_%04d.png", global_idx);
                    cv::imwrite((fs::path(opt.save_keyframes_dir) / fn).string(), vis);
                }
            }

            if (!opt.headless) {
                cv::imshow(win_name, vis);
                // Pace file playback at ~30 FPS in interactive mode; 1ms wait for live camera
                int delay_ms = src.isFileSource() ? std::max(1, 30 - static_cast<int>(infer_ms)) : 1;
                int key = cv::waitKey(delay_ms) & 0xFF;
                if (cv::getWindowProperty(win_name, cv::WND_PROP_VISIBLE) < 1.0) {
                    break;
                }
                if (key == 27 || key == 'q' || key == 'Q') {
                    break;
                } else if (key == ' ') {
                    paused = !paused;
                } else if (key == 'c' || key == 'C') {
                    tracker.clear();
                } else if (key == 'a' || key == 'A' || key == 'r' || key == 'R' || key == 'u' || key == 'U') {
                    init_roi = u2net.isLoaded() ? u2net.detectForegroundBox(frame) : feichu::proposeTightProductBoxCpp(frame);
                    tracker.configure(opt);
                    tracker.init(frame, init_roi);
                    std::cout << "[AUTO-LOCK " << (u2net.isLoaded() ? "U2Netp-Neural" : "CIE-Lab")
                              << "] Backend=" << opt.backend << " | ROI=("
                              << init_roi.x << "," << init_roi.y << ","
                              << init_roi.width << "," << init_roi.height << ")\n";
                } else if (key == 'b' || key == 'B') {
                    static const std::vector<std::string> kBackends = {
                        "opencv", "vittrack", "nanotrack_v3", "nanotrack_v1", "explicit", "csrt", "kcf", "mil"
                    };
                    auto it = std::find(kBackends.begin(), kBackends.end(), opt.backend);
                    if (it == kBackends.end() || (it + 1) == kBackends.end()) opt.backend = kBackends.front();
                    else opt.backend = *(it + 1);
                    tracker.configure(opt);
                    if (tracker.isActive()) {
                        tracker.init(frame, box);
                    }
                    std::cout << "[SWITCH] Backend -> " << opt.backend << "\n";
                }
            }
        }

        if (!paused) {
            ++processed;
            if (opt.max_frames > 0 && processed >= opt.max_frames) {
                break;
            }
        }
    }

    const int denom = std::max(1, tracked_frames);
    const double p50_ms = percentileVec(infer_times_ms, 0.50);
    const double p95_ms = percentileVec(infer_times_ms, 0.95);
    const double mean_ms = infer_times_ms.empty()
                               ? 0.0
                               : std::accumulate(infer_times_ms.begin(), infer_times_ms.end(), 0.0) /
                                     static_cast<double>(infer_times_ms.size());
    const double p50_fps = (p50_ms > 1e-3) ? (1000.0 / p50_ms) : 0.0;
    const double p50_score = percentileVec(scores, 0.50);
    const double p50_sharp = percentileVec(sharpness_vals, 0.50);
    const double lock_ratio = (tracked_frames > 0) ? (static_cast<double>(locked_frames) / denom) : 0.0;
    const double center_ratio = (tracked_frames > 0) ? (static_cast<double>(center_hit_frames) / denom) : 0.0;

    std::cout << std::fixed << std::setprecision(3)
              << "[DONE] Frames=" << processed
              << " | Backend=" << opt.backend
              << " | P50=" << p50_ms << " ms (" << std::setprecision(1) << p50_fps << " FPS)"
              << std::setprecision(3) << " | P95=" << p95_ms << " ms"
              << " | LockRate=" << (lock_ratio * 100.0) << "%"
              << " | CenterHit=" << (center_ratio * 100.0) << "%"
              << " | ScoreP50=" << p50_score
              << " | SharpP50=" << std::setprecision(2) << p50_sharp << "\n";

    if (!opt.save_json.empty()) {
        fs::create_directories(fs::absolute(fs::path(opt.save_json)).parent_path());
        std::ofstream jf(opt.save_json);
        jf << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"backend\": \"" << opt.backend << "\",\n"
           << "  \"init_mode\": \"" << init_mode << "\",\n"
           << "  \"initial_roi\": [" << init_roi.x << ", " << init_roi.y << ", "
           << init_roi.width << ", " << init_roi.height << "],\n"
           << "  \"frames_processed\": " << processed << ",\n"
           << "  \"locked_frames\": " << locked_frames << ",\n"
           << "  \"lock_rate\": " << lock_ratio << ",\n"
           << "  \"center_hit_rate\": " << center_ratio << ",\n"
           << "  \"latency_p50_ms\": " << p50_ms << ",\n"
           << "  \"latency_p95_ms\": " << p95_ms << ",\n"
           << "  \"latency_mean_ms\": " << mean_ms << ",\n"
           << "  \"fps_p50\": " << p50_fps << ",\n"
           << "  \"score_p50\": " << p50_score << ",\n"
           << "  \"sharpness_p50\": " << p50_sharp << "\n"
           << "}\n";
    }

    return 0;
}
