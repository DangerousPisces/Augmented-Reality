#pragma once

#include "types.hpp"
#include "math_utils.hpp"
#include <algorithm>

inline void rdp(const std::vector<Point>& points, int start, int end, float eps, std::vector<int>& out) {
    float dmax = 0.0f;
    int idx = -1;
    for (int i = start + 1; i < end; ++i) {
        float d = point_line_dist(points[i], points[start], points[end]);
        if (d > dmax) { idx = i; dmax = d; }
    }
    if (dmax > eps && idx != -1) {
        rdp(points, start, idx, eps, out);
        if (!out.empty()) out.pop_back();
        rdp(points, idx, end, eps, out);
    } else {
        out.push_back(start);
        out.push_back(end);
    }
}

inline std::vector<Point> force_four_corners(std::vector<Point> poly) {
    while (poly.size() > 4) {
        float max_cos = -2.0f;
        int remove_idx = -1;
        for (size_t i = 0; i < poly.size(); ++i) {
            Point p_prev = poly[(i - 1 + poly.size()) % poly.size()];
            Point p_curr = poly[i];
            Point p_next = poly[(i + 1) % poly.size()];
            float ax = (float)(p_curr.x - p_prev.x), ay = (float)(p_curr.y - p_prev.y);
            float bx = (float)(p_next.x - p_curr.x), by = (float)(p_next.y - p_curr.y);
            float mag_a = std::sqrt(ax*ax + ay*ay), mag_b = std::sqrt(bx*bx + by*by);
            if (mag_a < 1.0f || mag_b < 1.0f) { remove_idx = (int)i; break; }
            float dot = ax*bx + ay*by;
            float cos_theta = dot / (mag_a * mag_b);
            if (cos_theta > max_cos) { max_cos = cos_theta; remove_idx = (int)i; }
        }
        if (remove_idx != -1) poly.erase(poly.begin() + remove_idx);
        else break;
    }
    return poly;
}

inline std::vector<Point> rdp_simplify(const std::vector<Point>& contour, float epsilon = 5.0f) {
    if (contour.size() < 4) return contour;
    int split = (int)contour.size() / 2;
    std::vector<int> i1, i2;
    rdp(contour, 0, split, epsilon, i1);
    rdp(contour, split, (int)contour.size()-1, epsilon, i2);
    std::vector<int> indices = i1;
    if (!i2.empty()) indices.insert(indices.end(), i2.begin() + 1, i2.end());
    std::vector<Point> simp;
    for(int idx : indices) simp.push_back(contour[idx]);
    if (simp.size() > 4) {
        std::sort(simp.begin(), simp.end(), [](Point a, Point b){ return a.x < b.x || (a.x==b.x && a.y<b.y); });
        std::vector<Point> hull;
        for (const auto& p : simp) {
            while (hull.size() >= 2 && cross_product(hull[hull.size()-2], hull[hull.size()-1], p) <= 0) hull.pop_back();
            hull.push_back(p);
        }
        size_t lower = hull.size();
        for (int i = (int)simp.size()-2; i >= 0; --i) {
            while (hull.size() > lower && cross_product(hull[hull.size()-2], hull[hull.size()-1], simp[i]) <= 0) hull.pop_back();
            hull.push_back(simp[i]);
        }
        if (!hull.empty()) hull.pop_back();
        simp = hull;
    }
    if (simp.size() > 4) simp = force_four_corners(simp);
    return simp;
}

inline Contour trace_contour(const std::vector<uint8_t>& img, int w, int h, int sx, int sy, std::vector<bool>& vis) {
    Contour c; c.start_point = {sx,sy}; c.points.push_back({sx,sy});
    c.x_min=sx; c.x_max=sx; c.y_min=sy; c.y_max=sy;
    int dx[] = {-1,-1,0,1,1,1,0,-1}, dy[] = {0,-1,-1,-1,0,1,1,1};
    int cx=sx, cy=sy, dir=6, iter=0;
    vis[sy*w+sx] = true;
    do {
        bool found = false;
        for(int i=0; i<8; ++i) {
            int d = (dir+i)%8;
            int nx=cx+dx[d], ny=cy+dy[d];
            if(nx>=0 && nx<w && ny>=0 && ny<h && img[ny*w+nx]==0) {
                cx=nx; cy=ny;
                c.points.push_back({cx,cy});
                vis[ny*w+nx] = true;
                c.x_min = std::min(c.x_min, cx); c.x_max = std::max(c.x_max, cx);
                c.y_min = std::min(c.y_min, cy); c.y_max = std::max(c.y_max, cy);
                dir=(d+6)%8; found=true; break;
            }
        }
        if(!found) break;
    } while((cx!=sx || cy!=sy) && ++iter < 200000);
    return c;
}