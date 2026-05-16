#pragma once
#include "types.hpp"
#include <cmath>
#include <vector>
#include <cstdint>

inline float get_pixel_f(const uint8_t* data, int w, int h, float x, float y) {
    int ix=(int)x, iy=(int)y;
    if(ix<0 || ix>=w-1 || iy<0 || iy>=h-1) return 0.0f;
    float dx=x-ix, dy=y-iy;
    const uint8_t* p = data + iy*w + ix;
    return (1.0f-dy)*((1.0f-dx)*p[0] + dx*p[1]) + dy*((1.0f-dx)*p[w] + dx*p[w+1]);
}

inline bool scan_edge_centroid(const uint8_t* gray_ptr, int w, int h, Point2f start, Point2f normal, Point2f& out_point) {
    float sum_mass = 0.0f, sum_moment = 0.0f;
    for (int k = -4; k <= 4; ++k) {
        float px = start.x + normal.x * k, py = start.y + normal.y * k;
        
        // Pass the pointer, not the vector
        float val_plus = get_pixel_f(gray_ptr, w, h, px + normal.x, py + normal.y);
        float val_minus = get_pixel_f(gray_ptr, w, h, px - normal.x, py - normal.y);
        
        float grad = std::abs(val_plus - val_minus);
        grad = grad * grad; 
        sum_mass += grad;
        sum_moment += k * grad;
    }
    if (sum_mass < 50.0f) return false;
    float offset = sum_moment / sum_mass;
    out_point.x = start.x + normal.x * offset;
    out_point.y = start.y + normal.y * offset;
    return true;
}

inline Line fit_line_robust(const std::vector<Point2f>& pts) {
    if (pts.size() < 2) return {0,0,0,0};
    float mx=0, my=0;
    for(auto& p: pts) { mx+=p.x; my+=p.y; }
    mx/=pts.size(); my/=pts.size();
    float uxx=0, uxy=0, uyy=0;
    for(auto& p: pts) {
        float dx=p.x-mx, dy=p.y-my;
        uxx+=dx*dx; uxy+=dx*dy; uyy+=dy*dy;
    }
    float theta = 0.5f * std::atan2(2*uxy, uxx-uyy);
    return {mx, my, std::cos(theta), std::sin(theta)};
}

inline bool intersect(Line l1, Line l2, float& ix, float& iy) {
    float det = l1.vx*l2.vy - l1.vy*l2.vx;
    if(std::abs(det)<1e-4f) return false;
    float t = ((l2.px-l1.px)*l2.vy - (l2.py-l1.py)*l2.vx)/det;
    ix = l1.px + t*l1.vx;
    iy = l1.py + t*l1.vy;
    return true;
}