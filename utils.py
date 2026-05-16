import cv2
import numpy as np
import math

def generate_tag(cell_size=50, tag_id=0):
    """
    Generate an AR tag image with the specified ID.
    """
    # Initialize an 8x8 black grid (0 = black)
    # The 2-cell outer border is already black by default
    grid = np.zeros((8, 8), dtype=np.uint8)
    
    # Define the internal 4x4 grid (Indices 2 to 5)
    # Row 2
    grid[2, 2] = 0
    grid[2, 3] = 255
    grid[2, 4] = 255
    grid[2, 5] = 0
    
    # Row 3
    grid[3, 2] = 255
    grid[3, 3] = 255  # ID Bit 1
    grid[3, 4] = 0  # ID Bit 2
    grid[3, 5] = 255
    
    # Row 4
    grid[4, 2] = 255
    grid[4, 3] = 255  # ID Bit 4
    grid[4, 4] = 255  # ID Bit 3
    grid[4, 5] = 255
    
    # Row 5
    grid[5, 2] = 255
    grid[5, 3] = 255
    grid[5, 4] = 255
    grid[5, 5] = 0

    # Scale the 8x8 grid to a visible image size
    tag_image = np.repeat(np.repeat(grid, cell_size, axis=0), cell_size, axis=1)
    
    cv2.imwrite(f"Tag{tag_id}.png", tag_image)

    return tag_image

class OBJ:
    def __init__(self, filename, swapyz=False):
        """Loads a Wavefront OBJ file. """
        self.vertices = []
        self.normals = []
        self.texcoords = []
        self.faces = []
        material = None
        for line in open(filename, "r"):
            if line.startswith('#'): continue
            values = line.split()
            if not values: continue
            if values[0] == 'v':
                v = list(map(float, values[1:4]))
                if swapyz:
                    v = v[0], v[2], v[1]
                self.vertices.append(v)
            elif values[0] == 'vn':
                v = list(map(float, values[1:4]))
                if swapyz:
                    v = v[0], v[2], v[1]
                self.normals.append(v)
            elif values[0] == 'vt':
                self.texcoords.append(list(map(float, values[1:3])))
            elif values[0] == 'f':
                face = []
                texcoords = []
                norms = []
                for v in values[1:]:
                    w = v.split('/')
                    face.append(int(w[0]))
                    if len(w) >= 2 and len(w[1]) > 0:
                        texcoords.append(int(w[1]))
                    else:
                        texcoords.append(0)
                    if len(w) >= 3 and len(w[2]) > 0:
                        norms.append(int(w[2]))
                    else:
                        norms.append(0)
                self.faces.append((face, norms, texcoords))

def hex_to_rgb(hex_color):
    """
    Helper function to convert hex strings to RGB
    """
    hex_color = hex_color.lstrip('#')
    h_len = len(hex_color)
    return tuple(int(hex_color[i:i + h_len // 3], 16) for i in range(0, h_len, h_len // 3))

def render(img, obj, projection, model, orientation, color=False):
    DEFAULT_COLOR = (0, 0, 0)
    vertices = obj.vertices
    
    verts_arr = np.array(vertices)
    min_v = np.min(verts_arr, axis=0)
    max_v = np.max(verts_arr, axis=0)
    
    center = (min_v + max_v) / 2
    center[2] = min_v[2] 

    object_size = np.max(max_v - min_v)

    h, w = model.shape
    scale_factor = (min(h, w) * 2.0 / object_size) if object_size > 0 else 1.0
    scale_matrix = np.eye(3) * scale_factor

    for face in obj.faces:
        face_vertices = face[0]
        points = np.array([vertices[vertex - 1] for vertex in face_vertices])
        
        # 1. Center and Scale
        points = points - center
        points = np.dot(points, scale_matrix)

        # 2. Apply Orientation
        x = points[:, 0].copy()
        y = points[:, 1].copy()
        
        if orientation == 1:   # 90 deg CCW
            points[:, 0] = -y
            points[:, 1] = x
        elif orientation == 2: # 180 deg
            points[:, 0] = -x
            points[:, 1] = -y
        elif orientation == 3: # 270 deg CCW
            points[:, 0] = y
            points[:, 1] = -x
        
        # 3. Align to World Coordinates (Center-Aligned)
        points = np.array([[p[0], -p[1], -p[2]] for p in points])
        
        # 4. Project using OpenCV (Faster)
        dst = cv2.perspectiveTransform(points.reshape(-1, 1, 3), projection)
        imgpts = np.int32(dst)
        
        # 5. Draw
        if color is False:
            cv2.fillConvexPoly(img, imgpts, DEFAULT_COLOR)
        else:
            try:
                c_val = face[-1]
                if isinstance(c_val, str):
                    rgb = hex_to_rgb(c_val)
                    color_val = rgb[::-1] # RGB to BGR
                else:
                    color_val = DEFAULT_COLOR
                cv2.fillConvexPoly(img, imgpts, color_val)
            except:
                cv2.fillConvexPoly(img, imgpts, DEFAULT_COLOR)
    return img

def to_grayscale(img):
    B = img[:, :, 0]
    G = img[:, :, 1]
    R = img[:, :, 2]

    grayscale = 0.299 * R + 0.587 * G + 0.114 * B

    return grayscale.astype(np.uint8)

def custom_resize(img, size):
    """Nearest neighbor resize."""
    new_w, new_h = size
    h, w = img.shape[:2]
    
    x_ratio = w / new_w
    y_ratio = h / new_h
    
    # Generate indices
    y_indices = (np.arange(new_h) * y_ratio).astype(int)
    x_indices = (np.arange(new_w) * x_ratio).astype(int)
    
    # Clip to bounds
    y_indices = np.clip(y_indices, 0, h - 1)
    x_indices = np.clip(x_indices, 0, w - 1)
    
    # Broadcast to form grid
    return img[y_indices[:, None], x_indices]

def custom_bounding_rect(pts):
    pts = pts.astype(int)
    x_min = np.min(pts[:, 0])
    x_max = np.max(pts[:, 0])
    y_min = np.min(pts[:, 1])
    y_max = np.max(pts[:, 1])
    return x_min, y_min, (x_max - x_min), (y_max - y_min)

def custom_fill_poly(img, pts, color_val):
    pts = pts.astype(int).reshape(-1, 2)
    h, w = img.shape[:2]
    
    min_y = max(0, np.min(pts[:, 1]))
    max_y = min(h, np.max(pts[:, 1]))
    
    # Scanline algorithm
    for y in range(min_y, max_y):
        nodes = []
        j = len(pts) - 1
        for i in range(len(pts)):
            p1 = pts[i]
            p2 = pts[j]
            if (p1[1] < y and p2[1] >= y) or (p2[1] < y and p1[1] >= y):
                # Intersect x
                if p2[1] != p1[1]:
                    nodes.append(int(p1[0] + (y - p1[1]) / (p2[1] - p1[1]) * (p2[0] - p1[0])))
            j = i
        
        nodes.sort()
        for i in range(0, len(nodes), 2):
            if i + 1 < len(nodes):
                x1 = max(0, nodes[i])
                x2 = min(w, nodes[i+1])
                if x2 > x1:
                    img[y, x1:x2] = color_val
                    
def threshold_image(img, threshold_value):
    binary_image = np.where(img > threshold_value, 255, 0)

    return binary_image.astype(np.uint8)

def get_extrinsic(H, K):
    h_normalized = np.linalg.inv(K) @ H

    col_1 = h_normalized[:, 0]
    col_2 = h_normalized[:, 1]
    col_3 = h_normalized[:, 2]

    # Compute scale from first two columns (average norm)
    scale = (np.linalg.norm(col_1) + np.linalg.norm(col_2)) / 2.0
    if scale == 0:
        scale = 1.0

    r1 = col_1 / scale
    r2 = col_2 / scale
    t = col_3 / scale

    # initial r3
    r3 = np.cross(r1, r2)
    Q = np.column_stack((r1, r2, r3))

    # SVD -> nearest rotation
    U, _, Vt = np.linalg.svd(Q)
    R = U @ Vt

    # If reflection, fix by flipping last column of U (standard fix)
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    if t[2] < 0:
        r1 = -r1
        r2 = -r2
        r3 = -r3
        t = -t
        Q = np.column_stack((r1, r2, r3))
        U, _, Vt = np.linalg.svd(Q)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt

    extrinsic = np.hstack([R, t.reshape(3, 1)])
    return extrinsic

def compute_homography(src_pts, dst_pts):
    src_pts = src_pts.reshape(-1, 2)
    dst_pts = dst_pts.reshape(-1, 2)

    def get_norm_matrix(pts):
        centroid = np.mean(pts, axis=0)
        shifted = pts - centroid
        
        avg_dist = np.mean(np.sqrt(np.sum(shifted**2, axis=1)))
        
        if avg_dist == 0: scale = 1.0
        else: scale = np.sqrt(2) / avg_dist
        T = np.array([
            [scale, 0, -scale * centroid[0]],
            [0, scale, -scale * centroid[1]],
            [0, 0, 1]
        ])
        return T

    T_src = get_norm_matrix(src_pts)
    T_dst = get_norm_matrix(dst_pts)
    ones = np.ones((src_pts.shape[0], 1))
    
    src_h = np.hstack((src_pts, ones)).T # (3, N)
    dst_h = np.hstack((dst_pts, ones)).T # (3, N)
    
    src_norm = np.dot(T_src, src_h).T # (N, 3)
    dst_norm = np.dot(T_dst, dst_h).T # (N, 3)

    A = []
    for i in range(len(src_pts)):
        x, y = src_norm[i, 0], src_norm[i, 1]
        u, v = dst_norm[i, 0], dst_norm[i, 1]
        A.append([-x, -y, -1, 0, 0, 0, x*u, y*u, u])
        A.append([0, 0, 0, -x, -y, -1, x*v, y*v, v])
    
    A = np.array(A)
    U, S, Vh = np.linalg.svd(A)
    H_norm = Vh[-1, :].reshape(3, 3)

    H = np.dot(np.linalg.inv(T_dst), np.dot(H_norm, T_src))
    if H[2, 2] != 0:
        H = H / H[2, 2]

    return H

def custom_rotate_image(img, k):
    if k == 0: 
        return img
    return np.rot90(img, k=k)

