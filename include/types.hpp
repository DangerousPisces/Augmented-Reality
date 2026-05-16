#pragma once
#include <vector>

struct Point { int x, y; };
struct Point2f { float x, y; };

struct Contour {
    std::vector<Point> points;
    int x_min, x_max, y_min, y_max;
    Point start_point;
};

struct Line { float px, py, vx, vy; };