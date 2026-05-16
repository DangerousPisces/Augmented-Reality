#pragma once
#include "types.hpp"
#include <cmath>
#include <vector>
#include <numeric>

inline float dist_sq(Point2f a, Point2f b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return dx*dx + dy*dy;
}

inline float dist_sq_corners(const std::vector<Point2f>& a, const std::vector<Point2f>& b) {
    if(a.size() != 4 || b.size() != 4) return 1e9f;
    
    float min_d = 1e9f;
    for(int offset=0; offset<4; ++offset) {
        float d = 0;
        for(int i=0; i<4; ++i) d += dist_sq(a[i], b[(i+offset)%4]);
        if(d < min_d) min_d = d;
    }
    return min_d;
}

inline long long cross_product(Point O, Point A, Point B) {
    return (long long)(A.x - O.x) * (B.y - O.y) - (long long)(A.y - O.y) * (B.x - O.x);
}

inline float point_line_dist(Point p, Point p1, Point p2) {
    float dx = (float)(p2.x - p1.x);
    float dy = (float)(p2.y - p1.y);
    if (std::abs(dx) < 1e-4f && std::abs(dy) < 1e-4f) {
        float pdx = (float)(p.x - p1.x);
        float pdy = (float)(p.y - p1.y);
        return std::sqrt(pdx*pdx + pdy*pdy);
    }
    return std::abs(dy * p.x - dx * p.y + p2.x * p1.y - p2.y * p1.x) / std::sqrt(dy * dy + dx * dx);
}

inline std::vector<float> get_square_to_quad_transform(const std::vector<std::pair<float,float>>& pts) {
    if(pts.size() != 4) return {};
    float x0 = pts[0].first, y0 = pts[0].second;
    float x1 = pts[1].first, y1 = pts[1].second;
    float x2 = pts[2].first, y2 = pts[2].second;
    float x3 = pts[3].first, y3 = pts[3].second;

    float dx1 = x1 - x2, dy1 = y1 - y2;
    float dx2 = x3 - x2, dy2 = y3 - y2;
    float sx = x0 - x1 + x2 - x3;
    float sy = y0 - y1 + y2 - y3;

    float g, h, a, b, c, d, e, f;

    if (std::abs(sx) < 1e-4f && std::abs(sy) < 1e-4f) {
        a = x1 - x0; b = x2 - x1; c = x0;
        d = y1 - y0; e = y2 - y1; f = y0;
        g = 0; h = 0;
    } else {
        float det = dx1 * dy2 - dx2 * dy1;
        if(std::abs(det) < 1e-5f) return {};
        g = (sx * dy2 - sy * dx2) / det;
        h = (sy * dx1 - sx * dy1) / det;
        a = x1 - x0 + g * x1;
        b = x3 - x0 + h * x3;
        c = x0;
        d = y1 - y0 + g * y1;
        e = y3 - y0 + h * y3;
        f = y0;
    }
    return {a, b, c, d, e, f, g, h, 1.0f};
}