#pragma once
#include "types.hpp"
#include "math_utils.hpp"
#include <limits>

class QuadTracker {
    std::vector<Point2f> history;
    int missing_frames = 0;
    const int MAX_MISSING = 5;      
    const float ALPHA = 0.5f;       

public:
    std::vector<std::pair<float, float>> update(const std::vector<std::pair<float, float>>& candidate) {
        std::vector<Point2f> detected;
        for(auto& p : candidate) {
            if (!std::isfinite(p.first) || !std::isfinite(p.second)) return {};
            detected.push_back({p.first, p.second});
        }
        if (!detected.empty()) {
            missing_frames = 0;
            if (history.empty()) {
                history = detected;
            } else {
                float min_dist = std::numeric_limits<float>::max();
                std::vector<Point2f> best_sorted = detected;
                for(int offset=0; offset<4; ++offset) {
                    float d = 0;
                    for(int i=0; i<4; ++i) d += dist_sq(history[i], detected[(i+offset)%4]);
                    if(d < min_dist) {
                        min_dist = d;
                        for(int i=0; i<4; ++i) best_sorted[i] = detected[(i+offset)%4];
                    }
                }
                detected = best_sorted;
                for(int i=0; i<4; ++i) {
                    history[i].x = history[i].x * (1.0f - ALPHA) + detected[i].x * ALPHA;
                    history[i].y = history[i].y * (1.0f - ALPHA) + detected[i].y * ALPHA;
                }
            }
        } else if (++missing_frames > MAX_MISSING) {
            history.clear();
        }
        std::vector<std::pair<float, float>> out;
        for(auto& p : history) out.push_back({p.x, p.y});
        return out;
    }
};