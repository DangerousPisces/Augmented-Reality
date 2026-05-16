import cv2
import numpy as np

CHECKERBOARD = (7, 10)  # Inner corners
SQUARE_SIZE = 15        # mm
TARGET_FRAMES = 15      # Frames to capture

def main():
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2) * SQUARE_SIZE

    objpoints, imgpoints = [], [] 
    cap = cv2.VideoCapture(0)

    print(f"Press 'c' to capture. Need {TARGET_FRAMES} frames.")

    while len(objpoints) < TARGET_FRAMES:
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD)

        if found:
            cv2.drawChessboardCorners(frame, CHECKERBOARD, corners, found)
            
            if cv2.waitKey(1) & 0xFF == ord('c'):
                refined = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), 
                                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                objpoints.append(objp)
                imgpoints.append(refined)
                print(f"Captured: {len(objpoints)}/{TARGET_FRAMES}")

        cv2.imshow('Calibration', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

    if len(objpoints) > 0:
        print("\nCalculating...")
        ret, mtx, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
        
        print(f"Error: {ret:.4f}")
        print("K = np.array(" + np.array2string(mtx, separator=', ') + ")")
        print(f"dist = {list(dist.ravel())}")

if __name__ == "__main__":
    main()