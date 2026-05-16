#pragma once
#include <vector>
#include <algorithm>
#include <cstdint>

inline void bgr_to_gray(const uint8_t* bgr_img, int width, int height, std::vector<uint8_t>& gray) {
    gray.resize(width * height);
    for (int i = 0; i < width * height; ++i) {
        int idx = i * 3;
        gray[i] = static_cast<uint8_t>((29 * bgr_img[idx] + 150 * bgr_img[idx + 1] + 77 * bgr_img[idx + 2]) >> 8);
    }
}

inline void threshold_image(const std::vector<uint8_t>& gray_img, uint8_t thresh, std::vector<uint8_t>& binary) {
    binary.resize(gray_img.size());
    for (size_t i = 0; i < gray_img.size(); ++i)
        binary[i] = (gray_img[i] > thresh) ? 0 : 255;
}

inline void dilate_simple(const std::vector<uint8_t>& src, int w, int h, std::vector<uint8_t>& dst) {
    dst = src; 
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            if (src[y * w + x] == 255) {
                dst[(y - 1) * w + x] = 255;
                dst[(y + 1) * w + x] = 255;
                dst[y * w + (x - 1)] = 255;
                dst[y * w + (x + 1)] = 255;
            }
        }
    }
}

inline void warp_perspective_linear(const uint8_t* src, int sw, int sh, int stride_src,
                                    const std::vector<float>& H_inv, 
                                    int dw, int dh, 
                                    uint8_t* dst) {
    
    // Safety: Initialize destination to black (0) first
    // This handles the "black border" implicitly and safely
    std::fill(dst, dst + (dw * dh * 3), 0);

    // H_inv maps Dest(x,y) -> Src(u,v)
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            
            // Matrix multiplication: z = H[6]*x + H[7]*y + H[8]
            float z = H_inv[6]*x + H_inv[7]*y + H_inv[8];
            
            // Avoid division by zero or extremely small z
            if (std::abs(z) < 1e-6) continue;
            
            float inv_z = 1.0f / z;
            float u = (H_inv[0]*x + H_inv[1]*y + H_inv[2]) * inv_z;
            float v = (H_inv[3]*x + H_inv[4]*y + H_inv[5]) * inv_z;
            
            // Check boundaries using FLOATS first to avoid Integer Overflow on bad H
            if (u < 0 || u > sw - 1.001f || v < 0 || v > sh - 1.001f) {
                continue; // Outside source image, keep black
            }

            // Bilinear Interpolation
            int x0 = (int)u;
            int y0 = (int)v;
            int x1 = x0 + 1;
            int y1 = y0 + 1;
            
            // Ensure integer coordinates are strictly valid (Double check)
            if (x0 >= 0 && x1 < sw && y0 >= 0 && y1 < sh) {
                float dx = u - x0;
                float dy = v - y0;
                float w00 = (1 - dx) * (1 - dy);
                float w01 = (1 - dx) * dy;
                float w10 = dx * (1 - dy);
                float w11 = dx * dy;
                
                int idx_dst = (y * dw + x) * 3;
                
                // Calculate source indices safely
                int idx00 = (y0 * stride_src) + (x0 * 3);
                int idx01 = (y1 * stride_src) + (x0 * 3); // y1, x0
                int idx10 = (y0 * stride_src) + (x1 * 3); // y0, x1
                int idx11 = (y1 * stride_src) + (x1 * 3); // y1, x1
                
                for (int c = 0; c < 3; ++c) {
                    float val = w00 * src[idx00 + c] + w01 * src[idx01 + c] +
                                w10 * src[idx10 + c] + w11 * src[idx11 + c];
                    dst[idx_dst + c] = (uint8_t)val;
                }
            }
        }
    }
}
// 1. OTSU THRESHOLDING
inline int get_otsu_threshold(const uint8_t* src, int width, int height) {
    int hist[256] = {0};
    int total = width * height;
    for (int i = 0; i < total; i++) hist[src[i]]++;

    float sum = 0;
    for (int i = 0; i < 256; i++) sum += i * hist[i];

    float sumB = 0, varMax = 0;
    int wB = 0, threshold = 0;

    for (int t = 0; t < 256; t++) {
        wB += hist[t];
        if (wB == 0) continue;
        int wF = total - wB;
        if (wF == 0) break;

        sumB += (float)(t * hist[t]);
        float mB = sumB / wB;
        float mF = (sum - sumB) / wF;
        float varBetween = (float)wB * (float)wF * (mB - mF) * (mB - mF);

        if (varBetween > varMax) {
            varMax = varBetween;
            threshold = t;
        }
    }
    return threshold;
}

// 2. TILE-BASED CLAHE (Simplified)
inline void apply_clahe_gray(const uint8_t* src, int width, int height, float clip_limit, int tiles_x, int tiles_y, uint8_t* dst) {
    int tile_w = width / tiles_x;
    int tile_h = height / tiles_y;
    int bin_limit = (int)(clip_limit * (tile_w * tile_h) / 256.0f);
    
    for (int ty = 0; ty < tiles_y; ty++) {
        for (int tx = 0; tx < tiles_x; tx++) {
            int hist[256] = {0};
            int start_x = tx * tile_w;
            int start_y = ty * tile_h;
            
            for (int y = 0; y < tile_h; y++) {
                for (int x = 0; x < tile_w; x++) {
                    hist[src[(start_y + y) * width + (start_x + x)]]++;
                }
            }
            
            int excess = 0;
            for (int i = 0; i < 256; i++) {
                if (hist[i] > bin_limit) {
                    excess += (hist[i] - bin_limit);
                    hist[i] = bin_limit;
                }
            }
            
            int inc = excess / 256;
            for (int i = 0; i < 256; i++) hist[i] += inc;
            
            int cdf[256], sum = 0, total = tile_w * tile_h;
            for (int i = 0; i < 256; i++) {
                sum += hist[i];
                cdf[i] = (sum * 255) / total;
                if(cdf[i] > 255) cdf[i] = 255;
            }
            
            for (int y = 0; y < tile_h; y++) {
                for (int x = 0; x < tile_w; x++) {
                    int idx = (start_y + y) * width + (start_x + x);
                    dst[idx] = (uint8_t)cdf[src[idx]];
                }
            }
        }
    }
}

// 3. FIND LARGEST BOUNDING BOX (BFS)
inline void find_largest_bbox(const uint8_t* src, int width, int height, int* out_bbox) {
    std::vector<bool> visited(width * height, false);
    int max_area = 0;
    int best[4] = {0, 0, 0, 0};
    int dx[] = {1, -1, 0, 0};
    int dy[] = {0, 0, 1, -1};

    // Need #include <stack> at top of file
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            if (src[idx] > 0 && !visited[idx]) {
                int min_x = x, max_x = x, min_y = y, max_y = y, area = 0;
                std::stack<std::pair<int, int>> stack;
                stack.push({x, y});
                visited[idx] = true;
                
                while (!stack.empty()) {
                    auto p = stack.top(); stack.pop();
                    area++;
                    if (p.first < min_x) min_x = p.first;
                    if (p.first > max_x) max_x = p.first;
                    if (p.second < min_y) min_y = p.second;
                    if (p.second > max_y) max_y = p.second;
                    
                    for (int i = 0; i < 4; i++) {
                        int nx = p.first + dx[i], ny = p.second + dy[i];
                        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                            int nidx = ny * width + nx;
                            if (src[nidx] > 0 && !visited[nidx]) {
                                visited[nidx] = true;
                                stack.push({nx, ny});
                            }
                        }
                    }
                }
                if (area > max_area) {
                    max_area = area;
                    best[0] = min_x; best[1] = min_y;
                    best[2] = max_x - min_x + 1; best[3] = max_y - min_y + 1;
                }
            }
        }
    }
    if (max_area == 0) out_bbox[0] = -1;
    else { out_bbox[0] = best[0]; out_bbox[1] = best[1]; out_bbox[2] = best[2]; out_bbox[3] = best[3]; }
}