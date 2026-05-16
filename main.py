import cv2
import argparse
import numpy as np
from utils import *
import cv_utils

SHOW_REJECTED = False
TAG_SIZE = 160
RESCUE_THRESH = 100.0 
HISTORY_LEN = 5

try:
    overlay_raw = cv2.imread("assets/iitd_logo_template.jpg")
    if overlay_raw is None:
        print("Warning: Overlay image not found. Projection will be skipped.")
        overlay_img = None
    else:
        overlay_img = custom_resize(overlay_raw, (160, 160))
except Exception as e:
    overlay_img = None
    print(f"Error loading overlay: {e}")

K1 = np.array([[1406.08415449821,    2.206797873085990,      1014.136434174160],
              [0,                   1417.99930662800,       566.347754321696],
              [0,                   0,                       1]])

K2 = np.array([[1449.17972, 0.00000,    962.15847],
                [0.00000,    1447.09235, 484.54537],
                [0.00000,    0.00000,    1.00000]])

def render_2d_overlay(frame, src_corners, orientation, overlay_img, tag_size):
    if overlay_img is None: return frame

    # 1. Rotate
    overlay_rotated = custom_rotate_image(overlay_img, orientation)
    overlay_rotated = np.ascontiguousarray(overlay_rotated, dtype=np.uint8)
    
    # 2. Compute Homography (Frame -> Overlay)
    dst_flat = np.array([[0,0], [tag_size-1,0], [tag_size-1,tag_size-1], [0,tag_size-1]], dtype="float32")
    H_matrix = compute_homography(src_corners, dst_flat)
    H_flat = H_matrix.flatten().tolist()
    
    # 3. Warp Overlay (Just ONCE)
    h, w = frame.shape[:2]
    warped_ov = cv_utils.warp_perspective(overlay_rotated, H_flat, w, h)
    
    # 4. Blend (Create mask from the warped image itself instead of warping again)
    mask_indices = np.any(warped_ov > 0, axis=2)
    frame[mask_indices] = warped_ov[mask_indices]
    
    return frame

def render_3d_overlay(frame, src_corners, K_matrix, model_path, tag_size, orientation):
    # 1. Define 3D World Coordinates for the Tag
    half_size = tag_size / 2.0
    object_points = np.array([
        [-half_size, -half_size, 0],  # TL
        [ half_size, -half_size, 0],  # TR
        [ half_size,  half_size, 0],  # BR
        [-half_size,  half_size, 0]   # BL
    ], dtype="float32")

    # Ensure image points are float32
    image_points = src_corners.astype("float32")
    orientation = (orientation + 1) % 4
    if orientation != 0:
        image_points = np.roll(image_points, orientation, axis=0)

    # --------- Custom pure-NumPy solvePnP replacement ----------
    def rodrigues_rvec_to_R(rvec):
        """Convert rotation vector (axis-angle) to rotation matrix (3x3)."""
        r = np.asarray(rvec, dtype=np.float64).reshape(3)
        theta = np.linalg.norm(r)
        if theta < 1e-16:
            return np.eye(3, dtype=np.float64)
        k = r / theta
        K = np.array([[0, -k[2], k[1]],
                      [k[2], 0, -k[0]],
                      [-k[1], k[0], 0]], dtype=np.float64)
        R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
        return R

    def rodrigues_R_to_rvec(R):
        """Convert rotation matrix to rotation vector (axis-angle)."""
        R = np.asarray(R, dtype=np.float64)
        trace = np.trace(R)
        cos_theta = (trace - 1.0) / 2.0
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        theta = np.arccos(cos_theta)
        if theta < 1e-12:
            return np.zeros((3, 1), dtype=np.float64)
        if abs(np.pi - theta) < 1e-6:
            R_plus = (R + np.eye(3)) / 2.0
            axis = np.array([np.sqrt(max(R_plus[0,0], 0)),
                           np.sqrt(max(R_plus[1,1], 0)),
                           np.sqrt(max(R_plus[2,2], 0))], dtype=np.float64)
            axis[0] = np.copysign(axis[0], R[2,1] - R[1,2])
            axis[1] = np.copysign(axis[1], R[0,2] - R[2,0])
            axis[2] = np.copysign(axis[2], R[1,0] - R[0,1])
            return (axis * theta).reshape(3,1)
        denom = 2.0 * np.sin(theta)
        rx = (R[2,1] - R[1,2]) / denom
        ry = (R[0,2] - R[2,0]) / denom
        rz = (R[1,0] - R[0,1]) / denom
        return (np.array([rx, ry, rz], dtype=np.float64) * theta).reshape(3,1)

    def linear_pnp(object_pts, image_pts, K):
        obj = np.asarray(object_pts, dtype=np.float64)
        img = np.asarray(image_pts, dtype=np.float64)
        N = obj.shape[0]
        A = np.zeros((2*N, 12), dtype=np.float64)
        for i in range(N):
            X, Y, Z = obj[i, 0], obj[i, 1], obj[i, 2]
            u, v = img[i, 0], img[i, 1]
            A[2*i] = [X, Y, Z, 1, 0, 0, 0, 0, -u*X, -u*Y, -u*Z, -u]
            A[2*i+1] = [0, 0, 0, 0, X, Y, Z, 1, -v*X, -v*Y, -v*Z, -v]
        U, S, Vt = np.linalg.svd(A)
        h = Vt[-1, :]
        P = h.reshape(3, 4)
        K = np.asarray(K, dtype=np.float64)
        Kinv = np.linalg.inv(K)
        Hc = Kinv @ P
        h1 = Hc[:, 0]
        h2 = Hc[:, 1]
        norm1 = np.linalg.norm(h1)
        norm2 = np.linalg.norm(h2)
        lam = 1.0 / ((norm1 + norm2) / 2.0)
        if (lam * Hc[2, 3]) < 0:
            lam = -lam
        r1 = lam * h1
        r2 = lam * h2
        t = lam * Hc[:, 3].reshape(3,1)
        r3 = np.cross(r1, r2)
        R_approx = np.column_stack((r1, r2, r3))
        U_r, S_r, Vt_r = np.linalg.svd(R_approx)
        R = U_r @ Vt_r
        if np.linalg.det(R) < 0:
            U_r[:, -1] *= -1
            R = U_r @ Vt_r
        return R.astype(np.float64), t.astype(np.float64)

    def project_points(obj_pts, rvec, tvec, K):
        R = rodrigues_rvec_to_R(rvec.reshape(3))
        obj = np.asarray(obj_pts, dtype=np.float64)
        pts_cam = (R @ obj.T) + tvec.reshape(3,1)
        xs = pts_cam[0, :] / pts_cam[2, :]
        ys = pts_cam[1, :] / pts_cam[2, :]
        fx = K[0,0]; fy = K[1,1]; cx = K[0,2]; cy = K[1,2]
        u = fx * xs + cx
        v = fy * ys + cy
        return np.stack((u, v), axis=1)

    def refine_pose_gauss_newton(rvec, tvec, object_pts, image_pts, K, max_iters=100):
        obj = np.asarray(object_pts, dtype=np.float64)
        img = np.asarray(image_pts, dtype=np.float64)
        params = np.hstack((rvec.reshape(3), tvec.reshape(3)))
        lam = 1e-3
        for it in range(max_iters):
            r = params[0:3].reshape(3,1)
            t = params[3:6].reshape(3,1)
            proj = project_points(obj, r, t, K)
            res = (proj - img).ravel()
            err = np.linalg.norm(res)
            eps = 1e-7
            J = np.zeros((res.size, 6), dtype=np.float64)
            for i in range(6):
                p2 = params.copy()
                p2[i] += eps
                r2 = p2[0:3].reshape(3,1)
                t2 = p2[3:6].reshape(3,1)
                proj2 = project_points(obj, r2, t2, K)
                res2 = (proj2 - img).ravel()
                J[:, i] = (res2 - res) / eps
            A = J.T @ J + lam * np.eye(6)
            g = J.T @ res
            try:
                dp = -np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                break
            params_new = params + dp
            r_new = params_new[0:3].reshape(3,1)
            t_new = params_new[3:6].reshape(3,1)
            proj_new = project_points(obj, r_new, t_new, K)
            res_new = (proj_new - img).ravel()
            if np.linalg.norm(res_new) < err:
                params = params_new
                lam *= 0.8
            else:
                lam *= 2.0
            if np.linalg.norm(dp) < 1e-10:
                break
        r_final = params[0:3].reshape(3,1)
        t_final = params[3:6].reshape(3,1)
        return r_final, t_final

    def solvePnP_custom(object_pts, image_pts, K):
        try:
            R_init, t_init = linear_pnp(object_pts, image_pts, K)
        except Exception as e:
            return False, None, None
        rvec_init = rodrigues_R_to_rvec(R_init)
        try:
            rvec_refined, t_refined = refine_pose_gauss_newton(rvec_init, t_init, object_pts, image_pts, K)
        except Exception:
            rvec_refined, t_refined = rvec_init, t_init
        return True, rvec_refined.astype(np.float32), t_refined.astype(np.float32)

    success, rvec, tvec = solvePnP_custom(object_points.astype(np.float64),
                                          image_points.astype(np.float64),
                                          K_matrix.astype(np.float64))
    if not success:
        return frame

    R = rodrigues_rvec_to_R(rvec.reshape(3))

    # Check if Z-axis points away from the tag surface (upward in camera space)
    # Z-axis Y component should be negative (pointing away from camera/up)
    z_axis = R[:, 2]
    
    if z_axis[1] < 0:  # Y component negative means pointing away - WRONG, need to flip
        # Flip the entire rotation 180 degrees around X-axis
        flip_matrix = np.array([
            [1,  0,  0],
            [0, -1,  0],
            [0,  0, -1]
        ], dtype=np.float64)
        R = R @ flip_matrix

    extrinsic_matrix = np.hstack((R, tvec))
    projection_matrix = K_matrix @ extrinsic_matrix

    # --- ADDED: DRAW AXES ---
    # draw_axis(frame, projection_matrix)
    # ------------------------

    try:
        if isinstance(model_path, str):
            obj = OBJ(model_path, swapyz=True)
        else:
            obj = model_path
        dummy_model = np.zeros((tag_size, tag_size), dtype=np.uint8)
        # Pass 0 for orientation because we already handled rotation via corner alignment
        frame = render(frame, obj, projection_matrix, dummy_model, 0, color=False)
    except Exception as e:
        print(f"Error rendering 3D model: {e}")

    return frame

def order_points(pts):
    pts = pts.reshape(4, 2).astype("float32")
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    sorted_indices = np.argsort(angles)
    pts = pts[sorted_indices]
    s = pts.sum(axis=1)
    tl_idx = np.argmin(s)
    pts = np.roll(pts, -tl_idx, axis=0)
    
    return pts

def get_min_corner_dist(src, target):
    min_dist = float('inf')
    for i in range(4):
        shifted = np.roll(src, i, axis=0)
        
        total_dist = np.sum(np.linalg.norm(shifted - target, axis=1))
        
        if total_dist < min_dist:
            min_dist = total_dist
    return min_dist

def decode_tag_debug(tag_img, tag_size):
    if len(tag_img.shape) == 3:
        gray = to_grayscale(tag_img)
    else:
        gray = tag_img.copy()

    h, w = gray.shape
    gray_clahe = np.zeros_like(gray)
    cv_utils.apply_clahe_gray(gray, w, h, 3.0, 4, 4, gray_clahe)
    
    thresh_val = cv_utils.get_otsu_threshold(gray_clahe, w, h)
    thresh = (gray_clahe > thresh_val).astype(np.uint8) * 255
    
    # debug_img = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    
    mask = np.zeros_like(thresh)
    m = 2 
    mask[m:tag_size-m, m:tag_size-m] = 255
    inner_region = np.bitwise_and(thresh, mask)
    bbox = cv_utils.find_largest_bbox(inner_region, w, h)
    
    if bbox[0] == -1:
        return None, -1, None, None, "ERR_NO_CONTENT"
        
    bx, by, bw, bh = bbox
    
    # cv2.rectangle(debug_img, (bx, by), (bx+bw, by+bh), (0, 255, 255), 1)

    # Gates
    GAP = 10
    if (bx < GAP) or (by < GAP) or \
       (bx + bw > tag_size - GAP) or (by + bh > tag_size - GAP):
        return None, -1, None, None, f"ERR_NO_BLACK_BORDER(Gap<{GAP})"

    if bw < 20 or bh < 20:
        return None, -1, None, None, "ERR_TOO_SMALL"

    sea_mask = np.zeros_like(thresh)
    ox1, oy1 = max(0, bx - 5), max(0, by - 5)
    ox2 = min(tag_size, bx + bw + 5)
    oy2 = min(tag_size, by + bh + 5)
    sea_mask[oy1:oy2, ox1:ox2] = 255
    sea_mask[by:by+bh, bx:bx+bw] = 0
    ring_pixels = np.bitwise_and(thresh, sea_mask)
    white_noise_pixels = np.count_nonzero(ring_pixels)
    if white_noise_pixels > 10: 
        return None, -1, None, None, f"ERR_BORDER_NOT_BLACK({white_noise_pixels}px)"

    # Centering Check
    img_cx, img_cy = tag_size / 2, tag_size / 2
    box_cx = bx + (bw / 2)
    box_cy = by + (bh / 2)
    dev_x = abs(box_cx - img_cx)
    dev_y = abs(box_cy - img_cy)
    if dev_x > tag_size * 0.10 or dev_y > tag_size * 0.10:
        return None, -1, None, None, f"ERR_OFF_CENTER"

    # Relative Sampling
    step_x = bw / 4.0
    step_y = bh / 4.0
    half_step_x = step_x / 2.0
    half_step_y = step_y / 2.0
    
    sample_pts = [
        (by + half_step_y,              bx + half_step_x),                  # TL (idx 0)
        (by + half_step_y,              bx + (3 * step_x) + half_step_x),   # TR (idx 1)
        (by + (3 * step_y) + half_step_y, bx + (3 * step_x) + half_step_x), # BR (idx 2)
        (by + (3 * step_y) + half_step_y, bx + half_step_x)                 # BL (idx 3)
    ]
    
    pixel_vals = []
    # Corners are large, use 10px radius (20x20 box) for robustness
    corner_rad = 10 
    box_coords = []

    for r, c in sample_pts:
        y1 = max(0, int(r - corner_rad))
        y2 = min(h, int(r + corner_rad))
        x1 = max(0, int(c - corner_rad))
        x2 = min(w, int(c + corner_rad))
        box_coords.append((x1, y1, x2, y2))

        region = thresh[y1:y2, x1:x2]
        val = np.mean(region) if region.size > 0 else 0
        pixel_vals.append(val)

    max_val = max(pixel_vals)
    max_idx = np.argmax(pixel_vals)
    
    # Draw Marker Box Green, others Red
    # for i, (x1, y1, x2, y2) in enumerate(box_coords):
        # color = (0, 255, 0) if i == max_idx else (0, 0, 255)
        # cv2.rectangle(debug_img, (x1, y1), (x2, y2), color, 1)
    
    if max_val < 127: 
        return None, -1, None, None, "ERR_TOO_DARK"
    
    others = pixel_vals.copy()
    others.pop(max_idx)
    if max(others) > 127: 
        return None, -1, None, None, "ERR_AMBIGUOUS"

    rot_map = {2: 0, 1: 1, 0: 2, 3: 3} 
    orientation = rot_map[max_idx]

    def get_val_rel_avg(r_idx, c_idx):
        cy = by + (r_idx * step_y) + half_step_y
        cx = bx + (c_idx * step_x) + half_step_x
        
        # Slicing from center-2 to center+3 gives exactly 5 pixels width
        y1 = max(0, int(cy) - 2)
        y2 = min(h, int(cy) + 3)
        x1 = max(0, int(cx) - 2)
        x2 = min(w, int(cx) + 3)
        
        region = thresh[y1:y2, x1:x2]
        mean_val = np.mean(region) if region.size > 0 else 0
        bit_val = 1 if mean_val > 127 else 0
        
        # Draw sampling box (Cyan)
        # cv2.rectangle(debug_img, (x1, y1), (x2, y2), (255, 255, 0), 1)
        # Draw text
        # cv2.putText(debug_img, str(bit_val), (int(cx)-4, int(cy)+4), 
                    #cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 100, 255), 1)
        
        return bit_val

    b_tl = get_val_rel_avg(1, 1)
    b_tr = get_val_rel_avg(1, 2)
    b_br = get_val_rel_avg(2, 2)
    b_bl = get_val_rel_avg(2, 1)
    
    raw_bits = [b_tl, b_tr, b_br, b_bl]
    aligned = np.roll(raw_bits, orientation)
    
    tag_id = (aligned[0] * 1) + \
             (aligned[1] * 2) + \
             (aligned[2] * 4) + \
             (aligned[3] * 8) 
      
    return tag_id, orientation, None, None, "OK"

def get_predicted_corners(history):
    if not history: return None
    if len(history) < 2: return history[-1]
    
    avg_velocity = np.zeros((4, 2), dtype="float32")
    count = 0
    limit = min(3, len(history) - 1)
    for k in range(limit):
        velocity = history[-(k+1)] - history[-(k+2)]
        avg_velocity += velocity
        count += 1
    
    if count > 0:
        avg_velocity /= count
    
    predicted = history[-1] + avg_velocity
    return predicted.astype("float32")

def get_quad_area(corners):
    pts = np.array(corners).reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    
    return area
                           
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--part", type=int, default=1, choices=[1, 2, 3], 
                        help="1: Detect (Red), 2: 2D Overlay, 3: 3D Overlay")
    parser.add_argument("--threshold", type=int, default=150, 
                        help="Threshold value for binarization (0-255)")
    parser.add_argument("--output", type=str, default=None, 
                        help="Path to save the output video (e.g., output.mp4)")
    args = parser.parse_args()
    
    # Destination points for Warp (Frame -> Tag View)
    dst_tag = np.array([[0,0], [TAG_SIZE-1,0], [TAG_SIZE-1,TAG_SIZE-1], [0,TAG_SIZE-1]], dtype="float32")
    
    last_valid_tags = [] 
    
    try:
        overlay_raw = cv2.imread("assets/iitd_logo_template.jpg")
        if overlay_raw is None:
            print("Warning: Overlay image not found. Projection will be skipped.")
            overlay_img = None
        else:
            overlay_img = custom_resize(overlay_raw, (160, 160))
    except Exception as e:
        overlay_img = None
        print(f"Error loading overlay: {e}")

    cap = cv2.VideoCapture(args.video if args.video else 0)
    out_writer = None
    if args.output:
        # Get input video properties
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Safety check for webcam FPS (sometimes returns 0 or NaN)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
            
        # Define codec (mp4v is generally compatible)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out_writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))
        print(f"Saving video to {args.output} at {w}x{h} @ {fps} FPS")
    # ------------------------------------

    cnt = 0
    not_found = 0
    
    while True:
        found = False
        ret, frame = cap.read()
        if not ret: break
        
        clean_frame = frame.copy() 
        contours, _, refined_corners = cv_utils.detect_depth2_contours(clean_frame, args.threshold)
        
        # cv2.drawContours(frame, contours, -1, (0, 255, 0), 4)

        active_tags = []
        matched_indices = set() 
        candidates = []

        debug_panels_top = []
        debug_panels_bottom = []
        debug_panels_raw = [] 

        for i, quad in enumerate(refined_corners):
            area = get_quad_area(quad)

            if area < 500: 
                continue

            raw_pts = quad.reshape(4, 2).astype("float32")
            src_4 = order_points(raw_pts)
            
            x_raw, y_raw, w_raw, h_raw = custom_bounding_rect(src_4)
            y1, y2 = max(0, y_raw), min(clean_frame.shape[0], y_raw + h_raw)
            x1, x2 = max(0, x_raw), min(clean_frame.shape[1], x_raw + w_raw)
            crop = clean_frame[y1:y2, x1:x2].copy()
            
            if crop.size > 0:
                mask = np.zeros(crop.shape[:2], dtype=np.uint8)
                pts_relative = src_4 - np.array([x1, y1], dtype="float32")
                custom_fill_poly(mask, pts_relative, 255)
                white_bg = np.ones_like(crop) * 255
                masked_crop = np.where(mask[:, :, None] == 255, crop, white_bg)
                h_crop, w_crop = masked_crop.shape[:2]
                scale = TAG_SIZE / max(h_crop, w_crop)
                new_w = max(1, int(w_crop * scale))  # Force minimum width of 1
                new_h = max(1, int(h_crop * scale))  # Force minimum height of 1
                resized_masked_crop = custom_resize(masked_crop, (new_w, new_h))
                raw_panel = np.ones((TAG_SIZE, TAG_SIZE, 3), dtype=np.uint8) * 255
                x_offset = (TAG_SIZE - new_w) // 2
                y_offset = (TAG_SIZE - new_h) // 2
                raw_panel[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_masked_crop
            else:
                raw_panel = np.ones((TAG_SIZE, TAG_SIZE, 3), dtype=np.uint8) * 255

            # 1. Compute Matrix: Tag (dst_tag) -> Frame (src_4)
            H_tag_to_frame = compute_homography(dst_tag, src_4)
            H_flat = H_tag_to_frame.flatten().tolist()
            
            # 2. C++ Warp
            # Extracts the tag into a 160x160 image
            try:
                warped = cv_utils.warp_perspective(clean_frame, H_flat, TAG_SIZE, TAG_SIZE)
                
                tid, orientation, dimg, gray_img, _ = decode_tag_debug(warped, TAG_SIZE)
                
                if tid is not None:
                    debug_panels_top.append(dimg)
                    debug_panels_bottom.append(gray_img)
                    debug_panels_raw.append(raw_panel)

                candidates.append({
                    'corners': src_4,
                    'tid': tid,
                    'orientation': orientation
                })
            except Exception:
                pass

        # --- PASS 1: CLAIM CONFIRMED TAGS ---
        for cand in candidates:
            if cand['tid'] is not None:
                best_idx = -1
                best_dist = float('inf')
                
                for idx, known_tag in enumerate(last_valid_tags):
                     predicted_pos = get_predicted_corners(known_tag['history'])
                     dist = get_min_corner_dist(cand['corners'], predicted_pos)
                     
                     if dist < best_dist:
                         best_dist = dist
                         best_idx = idx
                
                entry = {
                    'id': cand['tid'],
                    'missed_frames': 0,
                    'orientation': cand['orientation'],
                    'corners': cand['corners'] 
                }
                
                if best_idx != -1 and best_dist < RESCUE_THRESH:
                    matched_indices.add(best_idx)
                    old_hist = last_valid_tags[best_idx]['history']
                    entry['history'] = old_hist[-HISTORY_LEN:] + [cand['corners']]
                else:
                    entry['history'] = [cand['corners']]
                
                active_tags.append(entry)

        # --- PASS 2: RESCUE BLURRY CANDIDATES ---
        possible_rescues = []

        for c_idx, cand in enumerate(candidates):
            if cand['tid'] is None:
                for t_idx, known_tag in enumerate(last_valid_tags):
                    if t_idx in matched_indices: continue
                    
                    predicted_pos = get_predicted_corners(known_tag['history'])
                    area_cand = get_quad_area(cand['corners'])
                    area_hist = get_quad_area(predicted_pos)

                    if area_hist > 0:
                        ratio = area_cand / area_hist
                        if ratio > 2.0 or ratio < 0.5: continue
                            
                    dist = get_min_corner_dist(cand['corners'], predicted_pos)
                    
                    if dist < RESCUE_THRESH:
                        possible_rescues.append((dist, c_idx, t_idx))

        possible_rescues.sort(key=lambda x: x[0])
        used_candidates = set()

        for dist, c_idx, t_idx in possible_rescues:
            if c_idx in used_candidates or t_idx in matched_indices: continue
            
            cand = candidates[c_idx]
            known_tag = last_valid_tags[t_idx]
            
            new_hist = known_tag['history'][-HISTORY_LEN:] + [cand['corners']]
            
            active_tags.append({
                'id': known_tag['id'],
                'corners': cand['corners'], 
                'history': new_hist,
                'missed_frames': 0,
                'orientation': known_tag['orientation']
            })
            
            matched_indices.add(t_idx)
            used_candidates.add(c_idx)

        # --- RENDER STEP (Modified for Parts) ---
        for tag_data in active_tags:
            found = True
            corners = tag_data['corners']
            orient = tag_data['orientation']
            tid = tag_data['id']
            
            # PART 1: Detection (Implicitly falls through to drawing polylines below)
            # PART 2: 2D Overlay
            if args.part == 2:
                frame = render_2d_overlay(frame, corners, orient, overlay_img, TAG_SIZE)
            
            # PART 3: 3D Overlay
            elif args.part == 3:
                if args.model is not None:
                    frame = render_3d_overlay(frame, corners, K1, args.model, TAG_SIZE, orient)

            # ONLY DRAW BOXES AND TEXT FOR PART 1
            if args.part == 1:
                pts = corners.reshape((-1, 1, 2)).astype(np.int32)
                cv2.polylines(frame, [pts], True, (0, 0, 255), 2)
                
                corner_colors = [(0, 0, 255), (0, 0, 255), (0, 0, 255), (0, 0, 255)]
                for k in range(4):
                    pt = (int(corners[k][0]), int(corners[k][1]))
                    cv2.circle(frame, pt, 8, corner_colors[k], -1)

                # Calculate exact angle
                aligned_corners = np.roll(corners, orient, axis=0)
                
                pt_tl = aligned_corners[0] # Semantic Top-Left
                pt_tr = aligned_corners[1] # Semantic Top-Right
                
                # 2. Calculate the vector of the Top Edge
                dx = pt_tr[0] - pt_tl[0]
                dy = pt_tr[1] - pt_tl[1]
                
                angle_deg = np.degrees(np.arctan2(dy, dx))
                
                # 4. Normalize to 0-360 range
                if angle_deg < 0: 
                    angle_deg += 360
                
                label = f"ID:{tid} {angle_deg:.1f}deg"
                
                label = f"ID:{tid} {angle_deg:.1f}deg"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8
                thickness = 2
                
                # 1. Get size of the text box
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                
                # 2. Coordinates for background box
                # Text origin is bottom-left of text
                x_text = int(corners[0][0])
                y_text = int(corners[0][1]) - 10
                
                box_coords = (
                    (x_text - 2, y_text - text_h - 2),          # Top-Left
                    (x_text + text_w + 2, y_text + baseline + 2) # Bottom-Right
                )
                
                # 3. Draw White Background (Filled)
                cv2.rectangle(frame, box_coords[0], box_coords[1], (255, 255, 255), -1)
                
                # 4. Draw Text (Blue or Black for contrast)
                cv2.putText(frame, label, (x_text, y_text), 
                            font, font_scale, (255, 0, 0), thickness) # (255,0,0) is Blue in OpenCV

        last_valid_tags = active_tags

        '''
        # --- DEBUGGER DISPLAY ---
        if debug_panels_top:
            top_row = np.hstack(debug_panels_top[:5])
            bottom_row = np.hstack(debug_panels_bottom[:5])
            raw_row = np.hstack(debug_panels_raw[:5])
            spacer = np.zeros((20, top_row.shape[1], 3), dtype=np.uint8)
            debugger_view = np.vstack((top_row, spacer, bottom_row, spacer, raw_row))
            cv2.imshow("Debugger", debugger_view)
        '''
        # --- NEW: Write frame to file ---
        if out_writer is not None:
            out_writer.write(frame)
        # --------------------------------

        cv2.imshow("Final Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('p'): cv2.waitKey(0) 

        if not found:
            cnt += 1
            # print(cnt)
        else:
            cnt = 0
        
        # print(active_tags)

        # if len(active_tags) != 3:
            # print("yes")
            
    cap.release()
    # --- NEW: Release Writer ---
    if out_writer is not None:
        out_writer.release()
        print("Video saved successfully.")
    # ---------------------------
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    main()