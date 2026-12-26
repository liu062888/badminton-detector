import numpy as np, cv2, onnxruntime as ort
def letterbox(img, H=544, W=960):
    h, w = img.shape[:2]; r = min(H / h, W / w); nw, nh = round(w * r), round(h * r)
    out = np.full((H, W, 3), 114, np.uint8); dx, dy = (W - nw) / 2, (H - nh) / 2
    out[int(round(dy - .1)):int(round(dy - .1)) + nh, int(round(dx - .1)):int(round(dx - .1)) + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, int(round(dx - .1)), int(round(dy - .1))
def nms(b, s, iou=0.7):
    o = np.argsort(-s); keep = []
    while len(o):
        i = o[0]; keep.append(i)
        xx1 = np.maximum(b[i, 0], b[o[1:], 0]); yy1 = np.maximum(b[i, 1], b[o[1:], 1]); xx2 = np.minimum(b[i, 2], b[o[1:], 2]); yy2 = np.minimum(b[i, 3], b[o[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1]); a2 = (b[o[1:], 2] - b[o[1:], 0]) * (b[o[1:], 3] - b[o[1:], 1])
        o = o[1:][inter / (a + a2 - inter + 1e-9) <= iou]
    return keep
def pose(sess, img, conf=0.25):
    lb, r, dx, dy = letterbox(img); x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    y = sess.run(None, {"images": x})[0][0].T   # (N,56)
    y = y[y[:, 4] > conf]
    if not len(y): return np.zeros((0, 4)), np.zeros((0, 17, 3))
    b = np.c_[y[:, 0] - y[:, 2] / 2, y[:, 1] - y[:, 3] / 2, y[:, 0] + y[:, 2] / 2, y[:, 1] + y[:, 3] / 2]
    k = nms(b, y[:, 4]); b, kp = b[k], y[k, 5:].reshape(-1, 17, 3)
    b[:, [0, 2]] = (b[:, [0, 2]] - dx) / r; b[:, [1, 3]] = (b[:, [1, 3]] - dy) / r
    kp = kp.copy(); kp[..., 0] = (kp[..., 0] - dx) / r; kp[..., 1] = (kp[..., 1] - dy) / r
    return b, kp
if __name__ == "__main__":
    from ultralytics import YOLO
    cap = cv2.VideoCapture("clip31.mp4"); cap.set(1, 300); ok, img = cap.read()
    s = ort.InferenceSession("pose_w16.onnx"); b, kp = pose(s, img)
    r = YOLO("yolo11m-pose.pt").predict(img, imgsz=960, conf=0.25, verbose=False)[0]
    B = r.boxes.xyxy.numpy(); K = r.keypoints.data.numpy()
    print("ours", len(b), "ultra", len(B))
    for i in range(len(B)):
        j = np.argmin(np.abs(b[:, :2] - B[i, :2]).sum(1)); print(np.round(B[i]), np.round(b[j]), "kp max diff px", np.abs(K[i, :, :2] - kp[j, :, :2]).max().round(2), "conf diff", np.abs(K[i, :, 2] - kp[j, :, 2]).max().round(3))
