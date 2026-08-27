import json
from pathlib import Path
import cv2
import numpy as np
print(cv2.__version__)
print(hasattr(cv2, "calibrateHandEye"))
def load_robotAcamera_info():
    """讀 calibrateData.json,沒檔回 None。"""
    if not Path( "Robot_calibrateData.json").exists():
        return None
    with open("Robot_calibrateData.json", "r", encoding="utf-8") as f:
        return json.load(f)
def calCam2g():
    camARobot = load_robotAcamera_info()
    cam_r = camARobot['cam_r']
    cam_t = camARobot['cam_t']
    robot_r = camARobot['robot_r']
    robot_t = camARobot['robot_t']

    R_target2cam = []

    for rvec in cam_r:
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)

        R, _ = cv2.Rodrigues(rvec)
        R_target2cam.append(R)
    R_gripper2base = []

    for rvec in robot_r:
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)

        R, _ = cv2.Rodrigues(rvec)
        R_gripper2base.append(R)

    t_target2cam = [
       np.asarray(t, dtype=np.float64).reshape(3, 1)
        for t in cam_t
    ]

    t_gripper2base = [
        np.asarray(t, dtype=np.float64).reshape(3, 1)
        for t in robot_t
    ]
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
    R_gripper2base,
    t_gripper2base,
    R_target2cam,
    t_target2cam,
    method=cv2.CALIB_HAND_EYE_TSAI
)
    # print(R_cam2gripper, t_cam2gripper)

    P_camera = np.array([0.0, 0.0, 0.0])


    with open( "Cam2g.json", "w", encoding="utf-8") as f:
        data = {'R_cam2g':[np.asarray(t).tolist() for t in R_cam2gripper],'T_cam2g':[np.asarray(t).tolist() for t in t_cam2gripper]}
        json.dump(data, f, indent=2, ensure_ascii=False)

def load_cam2g():
    """讀 calibrateData.json,沒檔回 None。"""
    if not Path( "Cam2g.json").exists():
        return None
    with open("Cam2g.json", "r", encoding="utf-8") as f:
        return json.load(f)

if __name__ == '__main__':
    calCam2g()