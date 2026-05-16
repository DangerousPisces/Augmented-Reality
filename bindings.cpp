#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <vector>

#include "include/types.hpp"
#include "include/image_proc.hpp"
#include "include/contour_proc.hpp"
#include "include/subpixel.hpp"

namespace py = pybind11;

// Buffers kept alive between calls to avoid allocation overhead
thread_local std::vector<uint8_t> g_gray_buf;
thread_local std::vector<uint8_t> g_binary_buf;
thread_local std::vector<uint8_t> g_dilated_buf;
thread_local std::vector<bool>    g_visited_buf;
thread_local std::vector<Contour> g_contour_pool; 

// Struct to store data for pairwise depth comparison
struct QuadCand {
    std::vector<Point2f> corners;
    Contour contour;
};

// Check if point p is inside convex quad q (Standard cross-product method)
inline bool is_inside(Point2f p, const std::vector<Point2f>& q) {
    auto cross = [](Point2f a, Point2f b, Point2f c) {
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    };
    bool pos = false, neg = false;
    for (int i = 0; i < 4; i++) {
        float d = cross(q[i], q[(i + 1) % 4], p);
        if (d > 0) pos = true; if (d < 0) neg = true;
        if (pos && neg) return false;
    }
    return true;
}

std::vector<std::pair<float,float>> refine_quad_iterative(const std::vector<Point2f>& corners, const uint8_t* gray_ptr, int w, int h) {
    std::vector<std::pair<float,float>> result;
    std::vector<Line> lines;
    for(int i=0; i<4; ++i) {
        Point2f p1 = corners[i], p2 = corners[(i+1)%4];
        float dx=p2.x-p1.x, dy=p2.y-p1.y, len=std::sqrt(dx*dx+dy*dy);
        if (len < 1e-4f) return {}; 
        Point2f dir = {dx/len, dy/len}, normal = {-dir.y, dir.x};
        std::vector<Point2f> samples;
        samples.reserve(50);
        int margin = std::max(3, (int)(len*0.15f));
        for(int k=margin; k<len-margin; k+=2) {
            Point2f probe = {p1.x+dir.x*k, p1.y+dir.y*k}, hit;
            if(scan_edge_centroid(gray_ptr, w, h, probe, normal, hit)) samples.push_back(hit);
        }
        if(samples.size()>4) lines.push_back(fit_line_robust(samples));
        else lines.push_back({p1.x, p1.y, dir.x, dir.y});
    }
    if(lines.size()==4) {
        for(int i=0; i<4; ++i) {
            float ix, iy;
            if(intersect(lines[i], lines[(i+1)%4], ix, iy)) result.push_back({ix, iy});
        }
    }
    return result;
}

py::tuple detect_tags(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> input, int threshold) {
    auto buf = input.request();
    int height = (int)buf.shape[0], width = (int)buf.shape[1];
    uint8_t* ptr = (uint8_t*)buf.ptr;

    g_contour_pool.clear();

    {
        py::gil_scoped_release release;
        bgr_to_gray(ptr, width, height, g_gray_buf);
        threshold_image(g_gray_buf, threshold, g_binary_buf);
        dilate_simple(g_binary_buf, width, height, g_dilated_buf);
        
        g_visited_buf.assign(width*height, false);
        for(int y=1; y<height-1; ++y) {
            for(int x=1; x<width-1; ++x) {
                if(g_dilated_buf[y*width+x]==0 && g_dilated_buf[y*width+x-1]==255 && !g_visited_buf[y*width+x]) {
                    Contour c = trace_contour(g_dilated_buf, width, height, x, y, g_visited_buf);
                    if(c.points.size()>20) g_contour_pool.push_back(std::move(c));
                }
            }
        }
    }

    std::vector<QuadCand> candidates;
    const uint8_t* gray_ptr = g_gray_buf.data();

    for (const auto& c : g_contour_pool) {
        auto simplified = rdp_simplify(c.points, 10.0f);
        if (simplified.size() == 4) {
            std::vector<Point2f> current(4);
            for(int i=0; i<4; ++i) current[i] = {(float)simplified[i].x, (float)simplified[i].y};
            auto refined = refine_quad_iterative(current, gray_ptr, width, height);
            
            if (!refined.empty() && refined.size() == 4) {
                std::vector<Point2f> rf_pts(4);
                for(int i=0; i<4; i++) rf_pts[i] = {refined[i].first, refined[i].second};
                candidates.push_back({rf_pts, c});
            }
        }
    }

    py::list contour_list, corner_list, refined_list;
    for (size_t i = 0; i < candidates.size(); ++i) {
        
        // --- DEPTH LOGIC ---
        int depth = 0;
        for (size_t j = 0; j < candidates.size(); ++j) {
            if (i != j && is_inside(candidates[i].corners[0], candidates[j].corners)) depth++;
        }

        // Only return depth 1 (Comment out to disable filter)
        // if (depth != 1) continue; 

        const auto& cand = candidates[i];
        
        // Shape definitions to satisfy clang compiler
        std::vector<ssize_t> contour_shape = {(ssize_t)cand.contour.points.size(), 1, 2};
        std::vector<ssize_t> corner_shape = {4, 1, 2};

        // A. Contour Array
        py::array_t<int32_t> py_c(contour_shape);
        auto r = py_c.mutable_unchecked<3>();
        for(size_t k=0; k<cand.contour.points.size(); ++k) { 
            r(k,0,0)=cand.contour.points[k].x; 
            r(k,0,1)=cand.contour.points[k].y; 
        }
        contour_list.append(py_c);

        // B. Refined Corners Array
        py::array_t<float> py_r(corner_shape);
        auto rr = py_r.mutable_unchecked<3>();
        // C. Integer Corners Array
        py::array_t<int32_t> py_corners(corner_shape);
        auto rc = py_corners.mutable_unchecked<3>();

        for(int k=0; k<4; ++k) { 
            rr(k,0,0)=cand.corners[k].x; rr(k,0,1)=cand.corners[k].y; 
            rc(k,0,0)=(int)cand.corners[k].x; rc(k,0,1)=(int)cand.corners[k].y;
        }
        refined_list.append(py_r);
        corner_list.append(py_corners);
    }

    return py::make_tuple(contour_list, corner_list, refined_list);
}

PYBIND11_MODULE(cv_utils, m) {
    m.def("detect_depth2_contours", &detect_tags, "Highly optimized sub-pixel tag detector", py::arg("input"), py::arg("threshold") = 150);
    m.def("warp_perspective", [](py::array_t<uint8_t> src, std::vector<float> H_inv, int out_w, int out_h) {
        auto buf = src.request();
        int h = buf.shape[0];
        int w = buf.shape[1];
        int c = buf.shape[2];
        
        // Allocate output
        py::array_t<uint8_t> result({out_h, out_w, 3});
        auto res_buf = result.request();
        
        uint8_t* ptr_src = static_cast<uint8_t*>(buf.ptr);
        uint8_t* ptr_dst = static_cast<uint8_t*>(res_buf.ptr);
        
        warp_perspective_linear(ptr_src, w, h, w*3, H_inv, out_w, out_h, ptr_dst);
        
        return result;
    }, "Warp Image using Homography");

    m.def("apply_clahe_gray", [](py::array_t<uint8_t> src, int w, int h, float clip, int tx, int ty, py::array_t<uint8_t> dst){
        auto buf_src = src.request();
        auto buf_dst = dst.request();
        apply_clahe_gray((uint8_t*)buf_src.ptr, w, h, clip, tx, ty, (uint8_t*)buf_dst.ptr);
    }, "Apply CLAHE");

    m.def("get_otsu_threshold", [](py::array_t<uint8_t> src, int w, int h){
        auto buf = src.request();
        return get_otsu_threshold((uint8_t*)buf.ptr, w, h);
    }, "Get Otsu Threshold");

    m.def("find_largest_bbox", [](py::array_t<uint8_t> src, int w, int h){
        auto buf = src.request();
        int bbox[4];
        find_largest_bbox((uint8_t*)buf.ptr, w, h, bbox);
        return py::make_tuple(bbox[0], bbox[1], bbox[2], bbox[3]);
    }, "Find largest bbox");
}