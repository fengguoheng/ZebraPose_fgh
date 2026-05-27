# ------------- ZebraPose 预测 + 旋转矩阵转欧拉角 -------------
from zebrapose_f import zebra
import cv2
import numpy as np
import json
import torch
import sys
from scipy.spatial.transform import Rotation as R

# ===================== APE 模型配置 =====================
obj_dict = {
    'ape': (1, 0),
}

obj_name = 'ape'
K = [572.4114, 0.0, 325.2611, 0.0, 573.57043, 242.04899, 0.0, 0.0, 1.0]

def prj_marker2img(point,R,T,K):
    point_cam = np.matmul(R, point) + T
    point_pix = np.matmul(K, point_cam)
    point_pix = point_pix / point_pix[2]
    return point_pix[:2].astype(int)

def load_dims(model_id):
    with open('./models_info.json', 'r') as f:
        model_info = json.load(f)
    info = model_info[str(model_id)]
    dims = [info['size_x'], info['size_y'], info['size_z']]
    return dims

dims = load_dims(obj_dict[obj_name][0])
zebra = zebra(obj_name, obj_dict[obj_name][0], K)

# 加载模型
zebra.zebra_net.load_state_dict(
    torch.load("/home/fengguoheng/ZebraPose_hyx-main/checkpoints/ape_1402/best.pth", map_location="cpu")['net_state_dict']
)
zebra.zebra_net.eval()

# ==================== 选择图片 ====================
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.withdraw()
img_path = filedialog.askopenfilename(title="选择图片", filetypes=[("Images", "*.png *.jpg *.jpeg")])

if not img_path:
    print("未选择图片")
    exit()

img = cv2.imread(img_path)
clone = img.copy()

# ==================== 手动框选 =====================
roi = cv2.selectROI("manual select", img, showCrosshair=True)
cv2.destroyAllWindows()
cv2.waitKey(1)

x1, y1, w, h = roi
bbox = np.array([x1 + w//2, y1 + h//2, w, h])

# ==================== 预测 ====================
with torch.no_grad():
    r_predict, t_predict, success = zebra.predict(clone, bbox, debug=False)

if success:
    rot_mat = r_predict
    point_center = t_predict[:, 0]
    K_mat = np.array(K).reshape(3, 3)

    print("=" * 50)
    print("✅ 预测成功！")
    print("旋转矩阵 R：")
    print(np.round(rot_mat, 4))
    print("平移 T：", np.round(point_center, 4))
    print("=" * 50)

    # ===================== 🔥 自动计算欧拉角 rx ry rz =====================
    r = R.from_matrix(rot_mat)
    rx, ry, rz = r.as_euler('xyz', degrees=True)
    print("🔥 旋转角度：")
    print(f"rx = {rx:.2f} 度")
    print(f"ry = {ry:.2f} 度")
    print(f"rz = {rz:.2f} 度")
    print("=" * 50)

    # 绘制 3D 框
    pts_3d = [
        [dims[0]/2, dims[1]/2, dims[2]/2],
        [-dims[0]/2, dims[1]/2, dims[2]/2],
        [dims[0]/2, -dims[1]/2, dims[2]/2],
        [-dims[0]/2, -dims[1]/2, dims[2]/2],
        [dims[0]/2, dims[1]/2, -dims[2]/2],
        [-dims[0]/2, dims[1]/2, -dims[2]/2],
        [dims[0]/2, -dims[1]/2, -dims[2]/2],
        [-dims[0]/2, -dims[1]/2, -dims[2]/2],
    ]

    img_pts = [prj_marker2img(np.array(p), rot_mat, point_center, K_mat) for p in pts_3d]
    edges = [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),(0,4),(1,5),(2,6),(3,7)]

    for a,b in edges:
        cv2.line(clone, tuple(img_pts[a]), tuple(img_pts[b]), (0,255,255), 2)

# ==================== 显示结果 ====================
cv2.imshow("result", clone)
try:
    while True:
        key = cv2.waitKey(100)
        if key != -1:
            break
except KeyboardInterrupt:
    print("\n🛑 程序已安全退出")

cv2.destroyAllWindows()
cv2.waitKey(1)
sys.exit()

