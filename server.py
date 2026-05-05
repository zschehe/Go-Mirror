from flask import Flask, request, Response, jsonify
from flask_cors import CORS
import tempfile
import os
import json
from go_recorder import process_video_stream

app = Flask(__name__)

# 允许跨域，方便本地直接打开 HTML 测试
CORS(app)

@app.route("/")
def index():
    return jsonify({
        "status": "ok",
        "message": "Go Recorder API Server is running",
        "endpoints": [
            "/api/recognize (POST) - 视频识别接口"
        ]
    })

@app.route("/api/recognize", methods=["POST"])
def recognize_video():
    video = request.files["video"]
    corners = request.form["corners"]
    corners_list = json.loads(corners)
    
    # 暂存视频文件
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp_file.write(video.read())
    tmp_file.close()

    def generate():
        try:
            # 迭代获取 go_recorder 吐出的数据流，实时发给前端
            for chunk in process_video_stream(tmp_file.name, corners_list):
                yield chunk
        finally:
            # 无论成功失败，处理完都删除临时视频
            if os.path.exists(tmp_file.name):
                os.remove(tmp_file.name)

    return Response(generate(), mimetype="application/x-ndjson")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8003, debug=True)