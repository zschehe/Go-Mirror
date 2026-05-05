import cv2
import numpy as np
import base64
import json
import time

class DigitalGoRecorder:
    def __init__(self):
        self.BOARD_SIZE = 19
        self.OUTPUT_SIZE = 800
        self.THRESH_BLACK_MAX = 60
        self.THRESH_WHITE_MIN = 210
        self.board_corners = []
        self.is_calibrated = False
        self.M = None
        self.move_list = []
        self.current_state = np.zeros((19, 19), dtype=int)
        self.prev_state = np.zeros((19, 19), dtype=int)
        self.stable_counter = 0
        self.STABLE_FRAMES = 3 
        self.temp_state = None
        self.current_player = 1

    def calibrate(self):
        if len(self.board_corners) != 4: return False
        pts_src = np.array(self.board_corners, dtype="float32")
        rect = np.zeros((4, 2), dtype="float32")
        s = pts_src.sum(axis=1)
        rect[0] = pts_src[np.argmin(s)]
        rect[2] = pts_src[np.argmax(s)]
        diff = np.diff(pts_src, axis=1)
        rect[1] = pts_src[np.argmin(diff)]
        rect[3] = pts_src[np.argmax(diff)]
        pts_dst = np.array([[0, 0], [self.OUTPUT_SIZE - 1, 0], [self.OUTPUT_SIZE - 1, self.OUTPUT_SIZE - 1], [0, self.OUTPUT_SIZE - 1]], dtype="float32")
        self.M = cv2.getPerspectiveTransform(rect, pts_dst)
        self.is_calibrated = True
        return True

    def analyze_frame(self, frame):
        if not self.is_calibrated: return frame, None
        warped = cv2.warpPerspective(frame, self.M, (self.OUTPUT_SIZE, self.OUTPUT_SIZE))
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        detected_state = np.zeros((19, 19), dtype=int)
        debug_img = warped.copy()
        grid_points = np.linspace(0, self.OUTPUT_SIZE-1, 19)
        
        for r in range(19):
            for c in range(19):
                cx, cy = int(grid_points[c]), int(grid_points[r])
                sample_radius = 4
                y_min, y_max = max(0, cy - sample_radius), min(self.OUTPUT_SIZE, cy + sample_radius)
                x_min, x_max = max(0, cx - sample_radius), min(self.OUTPUT_SIZE, cx + sample_radius)
                roi = gray[y_min:y_max, x_min:x_max]
                if roi.size == 0: continue
                
                mean_val = np.mean(roi)
                color = None
                if mean_val < self.THRESH_BLACK_MAX:
                    detected_state[r][c] = 1
                    color = (0, 0, 255)
                elif mean_val > self.THRESH_WHITE_MIN:
                    detected_state[r][c] = 2
                    color = (0, 255, 0)
                
                if color: cv2.circle(debug_img, (cx, cy), 12, color, 2)
                else: cv2.circle(debug_img, (cx, cy), 2, (100, 100, 100), -1)
        return debug_img, detected_state

    def update_game_logic(self, new_state):
        if new_state is None: return
        if self.temp_state is not None and np.array_equal(self.temp_state, new_state):
            self.stable_counter += 1
        else:
            self.temp_state = new_state
            self.stable_counter = 0
            return
        if self.stable_counter < self.STABLE_FRAMES: return
        
        diff = new_state - self.prev_state
        added_black = np.argwhere(diff == 1)
        added_white = np.argwhere(diff == 2)
        removed = np.argwhere(diff < 0)
        
        move = None
        if len(added_black) == 1 and len(added_white) == 0: move = (added_black[0][0], added_black[0][1], 1)
        elif len(added_white) == 1 and len(added_black) == 0: move = (added_white[0][0], added_white[0][1], 2)
            
        if move:
            self.record_move(*move)
            self.prev_state = new_state.copy()
            self.stable_counter = 0
        elif len(removed) > 0 and not move:
            self.prev_state = new_state.copy()
            self.stable_counter = 0

    def record_move(self, r, c, color):
        self.move_list.append((int(r), int(c), int(color)))
        self.current_player = 3 - color


def process_video_stream(video_path, corners_list):
    recorder = DigitalGoRecorder()
    recorder.board_corners = corners_list
    
    if not recorder.calibrate():
        yield json.dumps({"status": "error", "message": "校准失败，角点不正确"}) + "\n"
        return

    # 发送初始消息，表示处理开始
    yield json.dumps({"status": "processing", "message": "视频处理开始", "moves_count": 0}) + "\n"

    cap = cv2.VideoCapture(video_path)
    
    # 【新增】获取原视频的帧率，用于控制推流速度
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps): fps = 30
    # 强制让视频以约 3 倍速向前端推送，加快识别速度
    frame_delay = (1.0 / fps) / 3.0

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1

        old_moves = len(recorder.move_list)
        debug_img, state = recorder.analyze_frame(frame)
        recorder.update_game_logic(state)

        # 每 2 帧推送一次画面
        if frame_count % 2 == 0 or len(recorder.move_list) > old_moves:
            b64_img = ""
            if debug_img is not None:
                small_img = cv2.resize(debug_img, (400, 400))
                _, buffer = cv2.imencode('.jpg', small_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
                b64_img = base64.b64encode(buffer).decode('utf-8')

            msg = {
                "status": "processing",
                "image": b64_img,
                "moves_count": len(recorder.move_list)
            }
            
            if len(recorder.move_list) > old_moves:
                last_move = recorder.move_list[-1]
                msg["new_move"] = {"r": last_move[0], "c": last_move[1], "color": last_move[2]}

            yield json.dumps(msg) + "\n"
            
            # 控制推流速度
            time.sleep(frame_delay) 

    cap.release()

    # 无论是否检测到落子，都返回成功（可能是一个空棋谱）
    content = "(;GM[1]SZ[19]PB[Black]PW[White]\n"
    for r, c, p in recorder.move_list:
        sc = chr(ord('a') + c)
        sr = chr(ord('a') + r)
        content += f";{'B' if p == 1 else 'W'}[{sc}{sr}]"
    content += ")"
    
    yield json.dumps({"status": "success", "sgf": content}) + "\n"