import os
import time

import cv2
from datetime import datetime
import json

from pathlib import Path
import numpy as np
import robot as rb


DEFAULT_CHESSBOARD_INNER_CORNERS = (13,9)  # OpenCV 慣例 (cols, rows)
DEFAULT_SQUARE_SIZE_MM = 5  # 印 A4 後實量,先預設 25mm
PROJECT_ROOT = Path(__file__).parent
INTRINSIC_SAMPLES_DIR = PROJECT_ROOT / "capture"

CHARUCO_X = 9        # 欄數 (X方向的方塊數量)
CHARUCO_Y = 12          # 列數 (Y方向的方塊數量)
SQUARE_LENGTH = 0.020   # 棋盤格方塊的實際邊長 (單位：公尺)
MARKER_LENGTH = 0.016   # ArUco 標記的實際邊長 (單位：公尺)

intrinsicconfig = None
obj_one_3d_single = None


# for i in range(10):
#     print(i)

#     if cap.isOpened():
#         print(f"找到 Camera: {i}")
#         cap.release()

#     else:
#         print(f"Fail")
#         cap.release()

cv2.destroyAllWindows()
def streamshow(cam_frame):
    show_frame = cam_frame.copy()#cv2.imread("./12x8.tif")
    h, w = show_frame.shape[:2]
    new_width = 768
    new_height = int(h * new_width / w)

    # ④ Resize
    ret, corners, _ = detect_chessboard_corners(show_frame,DEFAULT_CHESSBOARD_INNER_CORNERS)

    cx,cy = DEFAULT_CHESSBOARD_INNER_CORNERS
    if corners is not None and corners.shape[0]==obj_one_3d.shape[0]:


        scale = 0.5

        # 2. 呼叫內建函數繪製
        cv2.drawChessboardCorners(show_frame, DEFAULT_CHESSBOARD_INNER_CORNERS, corners, ret)
        if intrinsicconfig is not None:
        
            np_k = np.array(intrinsicconfig['K'])
            np_dist = np.array(intrinsicconfig['dist'])

            pts = corners.reshape(-1, 2)


            # 同一排中找 X 最大
            top_indices = np.argsort(pts[:, 1])[:DEFAULT_CHESSBOARD_INNER_CORNERS[0]]

            right_top_idx = top_indices[
                np.argmin(pts[top_indices, 0])
            ]
            right_top_3d = obj_one_3d[right_top_idx].reshape(3, 1)



            success, rvec, tvec = cv2.solvePnP(
                obj_one_3d_single,
                corners.astype(np.float32),
                np_k,
                np_dist
            )
            
            if success:
                R, _ = cv2.Rodrigues(rvec)
                S = np.diag([-1, 1, -1])

                R_new = R @ S
                rvec_new, _ = cv2.Rodrigues(R_new)

                tvec_origin = (
                    tvec.reshape(3, 1)
                    + R @ right_top_3d
                )

                # 投影 XYZ
                axes = np.float32([
                    [0, 0, 0],
                    [50, 0, 0],
                    [0, 50, 0],
                    [0, 0, 50]
                ])

                image_points, _ = cv2.projectPoints(
                    axes,
                    rvec,
                    tvec_origin,
                    np_k,
                    np_dist
                )
                print(corners[0],rvec_new,tvec_origin)
                cv2.putText(
            show_frame,
            f"{rvec_new},{tvec_origin} ",
            (20, 1000),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            1,
        )
                image_points = image_points.reshape(-1, 2)
                cv2.drawFrameAxes(
                show_frame, np_k, np_dist, rvec_new, tvec_origin, 200  # 座標軸長度，例如 50 mm
            )
        # 3. 縮回原大小（此時線條會因為點陣內插變粗或模糊一點點）
        # large_img = cv2.resize(show_frame, (0,0), fx=scale, fy=scale)
        # final_img = cv2.resize(large_img, (new_width, new_height), interpolation=cv2.INTER_AREA)

        # cv2.drawChessboardCorners(show_frame, DEFAULT_CHESSBOARD_INNER_CORNERS, corners, True) RMS={rms}
        cv2.putText(
            show_frame,
            f"FOUND Board ",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            2,
        )
        if cv2.waitKey(1) & 0xFF == ord('z'):
            capture(cam_frame)

        real_world_axisa(corners)
    else:
        show_frame = show_frame
    #     final_img = cv2.resize(show_frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    # current_frame = grab.m_latestFrame.copy()


    show_frame = cv2.resize(show_frame,(960,540))
    return  show_frame

def strea_archuo_mshow(cam_frame):
    global shot_frame,shot_ids,shot_points,shot_rvec,shot_tvec
    intrinsicconfig = load_intrinsic()

    show_frame = cam_frame.copy()#cv2.imread("./12x8.tif")
    h, w = show_frame.shape[:2]

    obj_one_3d_single =None
    # ④ Resize
    corners,cornerids,_ = detect_archuo_chess_corners(show_frame)
    if corners is not None and corners.shape[0]>10:
        obj_pts, img_pts = board.matchImagePoints(corners, cornerids)
        np_k = np.array(intrinsicconfig['K'])
        np_dist = np.array(intrinsicconfig['dist'])
        success, rvec, tvec = cv2.solvePnP(
            obj_pts,
            img_pts,
            np_k,
            np_dist
        )
        obj_one_3d_single = obj_pts
        charuco_corners = corners.reshape(-1,1,2)
        charuco_ids = cornerids.reshape(-1,1)

        cv2.aruco.drawDetectedCornersCharuco(show_frame, charuco_corners, charuco_ids, (0, 0, 255))

        scale = 0.5

        # 2. 呼叫內建函數繪製
        if intrinsicconfig is not None:

            if shot_frame is None and corners.shape[0]>(CHARUCO_X-1)*(CHARUCO_Y-1)*0.9 :
                shot_frame = frame.copy()
                shot_points = corners.copy()
                shot_ids = cornerids.copy()
                success, rvec, tvec = cv2.solvePnP(
                    obj_pts,
                    img_pts,
                    np_k,
                    np_dist
                )
 
                if shot_rvec is None and success:
                    shot_rvec = rvec.copy()
                    shot_tvec = tvec.copy()
            elif shot_frame is not None:
            #先找兩個 frame 共同存在的 ID：
                shot_map = {
                    int(id_): corner
                    for id_, corner in zip(shot_ids.ravel(), shot_points)
                }

                current_map = {
                    int(id_): corner
                    for id_, corner in zip(cornerids.ravel(), corners)
                }

                common_ids = sorted(
                    set(shot_map.keys()) & set(current_map.keys())
                )
                if len(common_ids) > 10:
                    # success, rvec, tvec = cv2.solvePnP(
                    #     obj_pts,
                    #     img_pts,
                    #     np_k,
                    #     np_dist
                    # )

                    if success and shot_rvec is not None:

                        R0, _ = cv2.Rodrigues(shot_rvec)
                        R1, _ = cv2.Rodrigues(rvec)

                        # Shot → Current
                        R_delta = R1 @ R0.T

                        # 位置差
                        t_delta = tvec - R_delta @ shot_tvec

                        dx = t_delta[0, 0]
                        dy = t_delta[1, 0]
                        dz = t_delta[2, 0]

                        # 旋轉差
                        rvec_delta, _ = cv2.Rodrigues(R_delta)

                        Rx = np.degrees(rvec_delta[0, 0])
                        Ry = np.degrees(rvec_delta[1, 0])
                        Rz = np.degrees(rvec_delta[2, 0])
                        
                        # print(
                        #     f"X={dx:.3f}, "
                        #     f"Y={dy:.3f}, "
                        #     f"Z={dz:.3f}, "
                        #     f"Rx={Rx:.3f}, "
                        #     f"Ry={Ry:.3f}, "
                        #     f"Rz={Rz:.3f}"
                        # )
                cv2.drawFrameAxes(
                            show_frame, np_k, np_dist, rvec, tvec, 100/1000 ) # 座標軸長度，例如 50 mm        
            if cv2.waitKey(1) & 0xFF == ord('r'):
                pose = rb.get_robot_pose()
                captureARobot_record(cam_frame,pose,rvec,tvec)
                real_world_axis_foraucho(corners,obj_one_3d_single)
                print('RECORD')

                
            if len(clicked_points)>0:
                pose = rb.get_robot_pose()
                P_board = pixel_to_board_point(clicked_points[-1],np_k,np_dist,rvec,tvec)
                P_board = np.asarray(P_board, dtype=np.float64).reshape(3, 1)
                R, _ = cv2.Rodrigues(rvec)

                P_camera = R@ P_board + tvec
                # print(
                #     f'k={np_k}\n'
                #     f'np_dist={np_dist}\n'
                #     f'rvec={rvec}\n'
                #     f'tvec={tvec}\n'
                #     f'urpose={pose}\n'
                #     f'P_camera={P_camera}\n'
                # )
                print('10')
                rb.cal_URPose(P_camera,pose[3:],pose[:3])
                print('10')
                rb.cal_URPose(P_camera,pose[3:],pose[:3])
            else:
                pose = rb.get_robot_pose()
                rb.cal_URPose([0,0,0],pose[3:],pose[:3])
# large_img = cv2.resize(show_frame, (0,0), fx=scale, fy=scale)
        # final_img = cv2.resize(large_img, (new_width, new_height), interpolation=cv2.INTER_AREA)

        # cv2.drawChessboardCorners(show_frame, DEFAULT_CHESSBOARD_INNER_CORNERS, corners, True) RMS={rms}
            # rb.get_robot_pose()
            cv2.putText(
                show_frame,
                f"FOUND Board ",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                2,
            )
            # cv2.calibrateHandEye()  
            for px,py in clicked_points:
                cv2.circle(show_frame, (px, py), 5, (0, 0, 255), -1)
                rx,ry = pixel_to_board_point((px,py),np_k,np_dist,rvec,tvec)[:2]*1000
            # 在圓點旁邊補上文字標籤
                cv2.putText(
                show_frame,
                f"({px},{py})",
                (px + 10, py - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                1,
            )
                cv2.putText(
                show_frame,
                f"({rx:.3f},{ry:.3f})",
                (px + 30, py - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 255),
                1,
            )
        if cv2.waitKey(1) & 0xFF == ord('z'):
            capture(cam_frame)
        
        # real_world_axis_foraucho(corners,obj_one_3d_single)
    else:
        show_frame = show_frame
    #     final_img = cv2.resize(show_frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    # current_frame = grab.m_latestFrame.copy()


    show_frame = cv2.resize(show_frame,(int(960),int(540)))
    return  show_frame
def detect_archuo_chess_corners(image:np.ndarray):

    # 儲存所有影像檢測到的角點與 ID
    all_charuco_corners = []
    all_charuco_ids = []
    image_size = None

    info = {
        "image_size": (image.shape[1], image.shape[0]),
        "expected_corners": CHARUCO_X * CHARUCO_Y,
    }

    if len(image.shape) == 3 and image.shape[2] != 1:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 3 and image.shape[2] == 1:
        gray =image.squeeze()

    else:
        gray = image

    # aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)

    # marker_ids = np.arange(100,170,dtype=np.int32)

    # board = cv2.aruco.CharucoBoard(inner_corners, SQUARE_LENGTH, MARKER_LENGTH, aruco_dict,marker_ids)
    charuco_detector = cv2.aruco.CharucoDetector(board)

    charuco_corners, charuco_ids, marker_corners, marker_ids = charuco_detector.detectBoard(gray)
    # cv2.imshow("charuco_gray",gray)
    # cv2.waitKey(0)
    # 如果偵測到足夠的角點（通常至少需要 4 個點）
    # gray = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    if charuco_corners is not None and len(charuco_corners) > 4:
        # charuco_corners = charuco_corners.reshape(-1,1,2)
        # charuco_ids = charuco_ids.reshape(-1,1)

        # cv2.aruco.drawDetectedCornersCharuco(gray, charuco_corners, charuco_ids, (0, 0, 255))
        # cv2.imwrite(f"./charuco_gray{cx}.jpg",gray)
                # 繪製偵測結果並顯示
                # 
                # cv2.imshow("charuco_gray",cv2.resize(gray,(800,600)))
                # cv2.waitKey(0)
        return charuco_corners,charuco_ids, info
    return None,None, info
def captureARobot_record(current_frame,pose,cam_r,cam_t):
     
    # ret, corners, _ = detect_chessboard_corners(current_frame,DEFAULT_CHESSBOARD_INNER_CORNERS)
    if current_frame is None:
        return 
    preview = current_frame.copy()

    # aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    # marker_ids = np.arange(100,170,dtype=np.int32)
    # board = cv2.aruco.CharucoBoard(DEFAULT_CHESSBOARD_INNER_CORNERS, SQUARE_LENGTH, MARKER_LENGTH, aruco_dict,marker_ids)

    # ④ Resize


    datasetdir = f"Robotcapture/"
    os.makedirs(datasetdir, exist_ok=True)

    filename = f"frame{int(time.time())}_{.555:.2f}.jpg"
    # nowframe = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
    cv2.imwrite(f"{datasetdir}/{filename}", current_frame)
    fnlist.append(filename)
    cam_rlist.append([np.asarray(r).tolist() for r in cam_r])
    cam_tlist.append([np.asarray(t).tolist() for t in cam_t] )
    robot_rlist.append(pose[3:])
    robot_tlist.append(pose[:3])
    print(pose)
    if len(fnlist)>=1:
        imginfo = {
            'fnames':fnlist,
            'cam_r':cam_rlist,
            'cam_t':cam_tlist,
            'robot_r':robot_rlist,
            'robot_t':robot_tlist
        }

        with open( "Robot_calibrateData.json", "w", encoding="utf-8") as f:
            json.dump(imginfo, f, indent=2, ensure_ascii=False)
    return 
def capture(current_frame):
     
    # ret, corners, _ = detect_chessboard_corners(current_frame,DEFAULT_CHESSBOARD_INNER_CORNERS)
    if current_frame is None:
        return 
    preview = current_frame.copy()

    # aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    # marker_ids = np.arange(100,170,dtype=np.int32)
    # board = cv2.aruco.CharucoBoard(DEFAULT_CHESSBOARD_INNER_CORNERS, SQUARE_LENGTH, MARKER_LENGTH, aruco_dict,marker_ids)

    # ④ Resize
    ret, corners, _ = detect_chessboard_corners(preview,DEFAULT_CHESSBOARD_INNER_CORNERS)

    cx,cy = DEFAULT_CHESSBOARD_INNER_CORNERS
    if corners is not None:


        datasetdir = f"capture/"
        os.makedirs(datasetdir, exist_ok=True)

        filename = f"frame{int(time.time())}_{.555:.2f}.jpg"
        # nowframe = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
        cv2.imwrite(f"{datasetdir}/{filename}", current_frame)
    else:
        return 
    return 

def list_intrinsic_samples():
    """列出目前內參標定樣本池內所有照片。"""
    now_capturedir = INTRINSIC_SAMPLES_DIR 
    if not now_capturedir.exists():
        return []
    return sorted([str(p) for p in now_capturedir.glob("*.jpg")])

def detect_chessboard_corners(
    image: np.ndarray,
    inner_corners: tuple = DEFAULT_CHESSBOARD_INNER_CORNERS,
) -> tuple[bool, np.ndarray | None, dict]:
    """
    偵測棋盤格內角點。

    回傳:
      (success, corners_subpix, info_dict)
        corners_subpix: shape (N, 1, 2),N = cols * rows,單位 px
        info_dict: 偵錯資訊(影像大小、幾個角點、用了哪種 flag)
    """
    info = {
        "image_size": (image.shape[1], image.shape[0]),
        "expected_corners": inner_corners[0] * inner_corners[1],
    }

    if len(image.shape) == 3 and image.shape[2] != 1:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 3 and image.shape[2] == 1:
        gray =image.squeeze()

    else:
        gray = image

    # gray_balanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)

    # _, gray_balanced = cv2.threshold(
    #     gray_balanced,
    #     100,
    #     255,
    #     cv2.THRESH_BINARY + cv2.THRESH_OTSU
    # )
    # cv2.imshow("Debug:gray", gray)
    # 先試新版 SB 演算法(對歪斜、模糊更穩),失敗再 fallback 舊版
    try:
        ret, corners = cv2.findChessboardCornersSB(
            gray,
            inner_corners,
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE,
        )
        info["method"] = "findChessboardCornersSB"
    except (cv2.error, AttributeError):
        ret, corners = False, None

    if not ret:
        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )
        ret, corners = cv2.findChessboardCorners(gray, inner_corners, flags)
        info["method"] = "findChessboardCorners (fallback)"

        # 找到了再做 sub-pixel 精修
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    info["found"] = bool(ret)
    info["found_corners"] = int(corners.shape[0]) if ret else 0
    return ret, corners, info



def build_world_points(
    inner_corners: tuple = DEFAULT_CHESSBOARD_INNER_CORNERS,
    square_size_mm: float = DEFAULT_SQUARE_SIZE_MM,
) -> np.ndarray:
    """
    產生棋盤格的世界座標(mm)。

    座標約定(對應 19-coordinate-and-arm-spec.md):
      - 原點 = 左下內角點(LF 那一角)
      - X+ 往右
      - Y+ 往上(影像中往遠方,即 LB 方向)
      - Z = 0(平面)

    回傳:shape (N, 1, 2),float32
    """
    cols, rows = inner_corners
    pts = np.zeros((cols * rows, 2), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            pts[idx, 0] = c * square_size_mm
            # 注意:OpenCV 影像 Y 往下,但我們要的世界 Y 往上(往遠方)
            # 偵測到的角點順序是「上→下」(因為影像 Y 往下),
            # 所以世界座標也要對應「行索引大 = Y 小」才能對得上順序
            pts[idx, 1] = (rows - 1 - r) * square_size_mm
    return pts.reshape(-1, 1, 2)

def load_intrinsic():
    """讀 calibrateData.json,沒檔回 None。"""
    if not Path( "calibrateData.json").exists():
        return None
    with open("calibrateData.json", "r", encoding="utf-8") as f:
        return json.load(f)



def load_robotAcamera_info():
    """讀 calibrateData.json,沒檔回 None。"""
    if not Path( "Robot_calibrateData.json").exists():
        return None
    with open("calibrateData.json", "r", encoding="utf-8") as f:
        return json.load(f)

def real_world_axis_foraucho(corners,obj_pt):
    # if len(corners)<70:
    #     return
    global intrinsicconfig
    intrinsicconfig = load_intrinsic()
    if intrinsicconfig is None:
        return
    np_k = np.array(intrinsicconfig['K'])
    np_dist = np.array(intrinsicconfig['dist'])


    pts = corners.reshape(-1, 2)


    # 同一排中找 X 最大
    top_indices = np.argsort(pts[:, 1])[:DEFAULT_CHESSBOARD_INNER_CORNERS[0]]

    right_top_idx = top_indices[
        np.argmin(pts[top_indices, 0])
    ]
    right_top_3d = obj_one_3d[right_top_idx].reshape(3, 1)



    success, rvec, tvec = cv2.solvePnP(
        obj_pt,
        corners.astype(np.float32),
        np_k,
        np_dist
    )
    
    if success:
        R, _ = cv2.Rodrigues(rvec)
        S = np.diag([-1, 1, -1])

        R_new = R @ S
        rvec_new, _ = cv2.Rodrigues(R_new)

        tvec_origin = (
            tvec.reshape(3, 1)
            + R @ right_top_3d
        )


        R, _ = cv2.Rodrigues(rvec)

        t = tvec  # tvec_origin.reshape(3)

    camera_position = -R.T @ t *1000
    cx = camera_position[0]
    cy = camera_position[1]
    cz = camera_position[2]
    print(f'x:{cx}mm\ny:{cy}mm\nz:{cz}mm')

def real_world_axisa(corners):
    if len(corners)<70:
        return
    global intrinsicconfig
    intrinsicconfig = load_intrinsic()
    if intrinsicconfig is None:
        return
    np_k = np.array(intrinsicconfig['K'])
    np_dist = np.array(intrinsicconfig['dist'])


    pts = corners.reshape(-1, 2)


    # 同一排中找 X 最大
    top_indices = np.argsort(pts[:, 1])[:DEFAULT_CHESSBOARD_INNER_CORNERS[0]]

    right_top_idx = top_indices[
        np.argmin(pts[top_indices, 0])
    ]
    right_top_3d = obj_one_3d[right_top_idx].reshape(3, 1)



    success, rvec, tvec = cv2.solvePnP(
        obj_one_3d_single,
        corners.astype(np.float32),
        np_k,
        np_dist
    )
    
    if success:
        R, _ = cv2.Rodrigues(rvec)
        S = np.diag([-1, 1, -1])

        R_new = R @ S
        rvec_new, _ = cv2.Rodrigues(R_new)

        tvec_origin = (
            tvec.reshape(3, 1)
            + R @ right_top_3d
        )


        # R, _ = cv2.Rodrigues(rvec)

        t = tvec_origin.reshape(3)

    camera_position = -R.T @ t
    cx = camera_position[0]
    cy = camera_position[1]
    cz = camera_position[2]
    print(f'x:{cx}mm\ny:{cy}mm\nz:{cz}mm')

def compute_intrinsic(
    inner_corners=DEFAULT_CHESSBOARD_INNER_CORNERS,
    square_size_mm=DEFAULT_SQUARE_SIZE_MM,
    min_samples=8,
):
    """
    從樣本池內所有影像解算鏡頭內參。
    """
    samples = list_intrinsic_samples()
    eachrms,objpoints, imgpoints = [],[],[]
    base = {
        "calibrated_at": datetime.now().isoformat(timespec="seconds"),
        "n_samples": len(samples),
        "inner_corners": list(inner_corners),
        "square_size_mm": float(square_size_mm),
    }
    
    if len(samples) < min_samples:
        return {
            **base,
            "success": False,
            "fail_reason": f"樣本不足({len(samples)} / 至少 {min_samples} 張)",
        }
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    marker_ids = np.arange(100,170,dtype=np.int32)
    # board = cv2.aruco.CharucoBoard(DEFAULT_CHESSBOARD_INNER_CORNERS, SQUARE_LENGTH, MARKER_LENGTH, aruco_dict,marker_ids)
    eachrms = []
    objpoints, imgpoints = [], []
    obj_one = build_world_points(inner_corners, square_size_mm).reshape(-1, 2)
    obj_one_3d = np.hstack([obj_one, np.zeros((obj_one.shape[0], 1), dtype=np.float32)])

    for path in samples:
        img = cv2.imread(path)
        image_size = img.shape[:2]

        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # ④ Resize
        ret, corners, _ = detect_chessboard_corners(img,DEFAULT_CHESSBOARD_INNER_CORNERS)
        # corners,cornerids,_ = detect_archuo_chess_corners(img)

        cx,cy = DEFAULT_CHESSBOARD_INNER_CORNERS
        if corners is not None:

            criteria = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            100,
            1e-4
                )


        imgpoints.append(corners)
        objpoints.append(obj_one_3d)
    if len(imgpoints) < min_samples:
        return
    
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    return {
        "RMS": rms,
        "K": K.tolist(),
        "dist": dist.tolist(),
        "rvecs":  [np.asarray(r).tolist() for r in rvecs],
        "tvecs":  [np.asarray(r).tolist() for r in tvecs],    }
    # success, rvec, tvec = cv2.solvePnP(
    #     obj_one_3d, imgpoints[eachrms.index(min(eachrms))], cameraMatrix=np.array(K), distCoeffs=np.array(dist)
    # )
def pixel_to_board_point(pixel, K, dist, rvec, tvec):

    # pixel -> normalized ray

    undist = cv2.undistortPoints(np.array([[pixel]], dtype=np.float32), K, dist)

    x, y = undist[0][0]

    ray_cam = np.array([x, y, 1], dtype=np.float64)

    # rotation

    R, _ = cv2.Rodrigues(rvec)

    # camera position in board frame

    cam_pos = -R.T @ tvec.reshape(3)

    # ray to board frame

    ray_world = R.T @ ray_cam

    # intersect Z=0

    s = -cam_pos[2] / ray_world[2]

    point = cam_pos + s * ray_world

    return point

# def draw_show(event, x, y, flags, param):
    


def mouse_callback(event, x, y, flags, param):
    global clicked_points

    # 偵測滑鼠左鍵按下事件
    if event == cv2.EVENT_LBUTTONDOWN:
        # 將座標 (x, y) 加入
        x = x* 2
        y= y* 2
        clicked_points.append((x, y))
        print(f"點擊座標: X={x}, Y={y}")

        # 在當前畫面上畫出一個紅色的圓點標記 (半徑 5, 顏色 BGR, 填滿 -1)
        cv2.circle(now_frame, (x, y), 5, (0, 0, 255), -1)
        # 在圓點旁邊補上文字標籤
        cv2.putText(
            now_frame,
            f"({x},{y})",
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
        )
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
marker_ids = np.arange(0,54,dtype=np.int32)
board = cv2.aruco.CharucoBoard((CHARUCO_X, CHARUCO_Y), SQUARE_LENGTH, MARKER_LENGTH, aruco_dict,marker_ids)


shot_frame = None
shot_points = None
shot_ids = None
shot_rvec = None
shot_tvec = None
cam_rlist = []
cam_tlist = []
robot_rlist =[]
robot_tlist =[]
fnlist = []
obj_one = build_world_points(DEFAULT_CHESSBOARD_INNER_CORNERS, DEFAULT_SQUARE_SIZE_MM).reshape(-1, 2)
obj_one_3d = np.hstack([obj_one, np.zeros((obj_one.shape[0], 1), dtype=np.float32)])
clicked_points =[]
obj_one_3d_single = obj_one_3d.reshape(1,9*13,-1)
now_frame =None
if __name__ == '__main__':

    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    w,h = 1920,1080
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    rw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    rh = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if rw == w and rh == h:
        print('{} x {}: OK'.format(w, h))
    if not cap.isOpened():
        print("無法開啟 USB Camera")
        exit()

    while True:
        ret, frame = cap.read()
        now_frame = frame
        if not ret:
            print("無法讀取畫面")
            break   
        
        # frame = streamshow(frame)
        now_frame = strea_archuo_mshow(now_frame)

        if cv2.waitKey(1) & 0xFF == ord('c'):
            jsdata = compute_intrinsic()
            with open( "calibrateData.json", "w", encoding="utf-8") as f:
                json.dump(jsdata, f, indent=2, ensure_ascii=False)
        cv2.imshow("USB Camera", now_frame)
        cv2.setMouseCallback("USB Camera", mouse_callback)

        # 按 q 離開
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()