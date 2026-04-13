import os
import sys

# 设置 PyTorch 模型缓存目录（必须在导入 torch 之前）
# 使用 get_resource_path 获取打包后的资源路径
def get_resource_path(relative_path):
    """获取资源的绝对路径，兼容开发环境和 PyInstaller 打包后的环境"""
    if hasattr(sys, '_MEIPASS'):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)

# 将 TORCH_HOME 设置为项目中的 torch_cache 目录
torch_cache_dir = get_resource_path("torch_cache")
os.environ['TORCH_HOME'] = torch_cache_dir

# 创建目录（如果不存在）
os.makedirs(torch_cache_dir, exist_ok=True)

import os
import sys
os.environ['TQDM_DISABLE'] = '1'
import shutil
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from torchvision import transforms
from trainer import Trainer
import warnings
from utils import FFDataset, get_dataset

import sys
import os
from pathlib import Path



warnings.filterwarnings('ignore')

SCRIPT_DIR = Path(__file__).resolve().parent
RESULT_CACHE_DIR = SCRIPT_DIR / "cache" / "result_images"
RESULT_CACHE_LIMIT = 50


def _configure_output_streams():
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _prune_result_cache(cache_dir: Path, keep_limit: int = RESULT_CACHE_LIMIT):
    if not cache_dir.exists():
        return

    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    cached_images = [
        path for path in cache_dir.iterdir()
        if path.is_file() and path.suffix.lower() in image_suffixes
    ]

    if len(cached_images) <= keep_limit:
        return

    cached_images.sort(key=lambda path: (path.stat().st_mtime, path.name))
    for old_path in cached_images[:-keep_limit]:
        try:
            old_path.unlink()
        except Exception:
            pass


def _save_result_image(image, file_name: str) -> str:
    RESULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULT_CACHE_DIR / file_name
    cv2.imwrite(str(output_path), image)
    _prune_result_cache(RESULT_CACHE_DIR)
    return str(output_path)


_configure_output_streams()

# ------------------------------
# 1. 提取等间隔帧函数（保持不变）
# ------------------------------
def extract_key_frames(video_path, output_dir, video_name, num=20, frame_format="jpg"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= num:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = np.linspace(0, total_frames - 1, num=num, dtype=int).tolist()

    saved_cnt = 0
    saved_frames_info = []
    with tqdm(total=len(frame_indices), desc=f"提取帧 {os.path.basename(video_path)}") as pbar:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

            frame_name = f"{video_name}_img_{saved_cnt:01d}.{frame_format}"
            out_path = os.path.join(output_dir, frame_name)
            cv2.imwrite(out_path, frame)
            saved_frames_info.append({
                'path': out_path,
                'name': frame_name,
                'frame': frame
            })
            saved_cnt += 1
            pbar.update(1)

    cap.release()
    print(f"完成 {os.path.basename(video_path)}，共保存 {saved_cnt} 张帧 → {output_dir}")
    return saved_frames_info

# ------------------------------
# 2. 人脸检测与特征提取（聚类用）
# ------------------------------
def detect_and_extract_features(frames_info, mtcnn, resnet, device, margin_ratio=0.05):
    """
    检测所有帧中的人脸，提取特征向量，并保存裁剪后的人脸图片
    返回：
        face_records: 列表，每个元素为字典，包含人脸图片路径、特征、框信息、来源帧路径
    """
    face_records = []
    face_counter = 0

    print("检测人脸并提取特征...")
    for frame_info in tqdm(frames_info, desc="处理帧"):
        frame_path = frame_info['path']
        img = Image.open(frame_path).convert('RGB')
        img_np = np.array(img)

        boxes, probs, landmarks = mtcnn.detect(img_np, landmarks=True)
        if boxes is None or len(boxes) == 0:
            continue

        for box, prob in zip(boxes, probs):
            if prob < 0.9:   # 置信度过滤
                continue

            # 扩大边框
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            margin_w, margin_h = w * margin_ratio, h * margin_ratio
            new_x1 = max(int(x1 - margin_w), 0)
            new_y1 = max(int(y1 - margin_h), 0)
            new_x2 = min(int(x2 + margin_w), img.width)
            new_y2 = min(int(y2 + margin_h), img.height)

            # 裁剪并resize到160x160（InceptionResnetV1要求）
            cropped = img.crop((new_x1, new_y1, new_x2, new_y2))
            face_img = cropped.resize((160, 160), Image.BILINEAR)

            # 转换为Tensor并提取特征
            face_tensor = transforms.ToTensor()(face_img).unsqueeze(0).to(device)
            with torch.no_grad():
                embedding = resnet(face_tensor).cpu().numpy().flatten()

            # 保存人脸图片到临时目录（稍后根据聚类结果移动）
            temp_face_path = f"./tmp_faces_raw/face_{face_counter:06d}.jpg"
            os.makedirs(os.path.dirname(temp_face_path), exist_ok=True)
            face_img.save(temp_face_path)

            face_records.append({
                'temp_path': temp_face_path,
                'embedding': embedding,
                'box': [new_x1, new_y1, new_x2, new_y2],
                'frame_path': frame_path,
                'frame_name': frame_info['name']
            })
            face_counter += 1

    print(f"共检测到 {len(face_records)} 张人脸")
    return face_records

# ------------------------------
# 3. 人脸聚类（基于余弦相似度的贪婪聚类）
# ------------------------------
def cluster_faces(face_records, similarity_threshold=0.55):
    """
    对人脸特征进行聚类，返回每个记录的cluster_id
    """
    from sklearn.metrics.pairwise import cosine_similarity

    if len(face_records) == 0:
        return []

    embeddings = np.array([rec['embedding'] for rec in face_records])
    n = len(embeddings)

    # 计算相似度矩阵
    sim_matrix = cosine_similarity(embeddings)

    cluster_ids = [-1] * n
    current_cluster = 0

    for i in range(n):
        if cluster_ids[i] != -1:
            continue
        # 开始一个新簇
        cluster_ids[i] = current_cluster
        for j in range(i+1, n):
            if cluster_ids[j] == -1 and sim_matrix[i, j] >= similarity_threshold:
                cluster_ids[j] = current_cluster
        current_cluster += 1

    print(f"聚类完成，共 {current_cluster} 个身份")
    return cluster_ids

# ------------------------------
# 4. 按聚类结果整理人脸文件夹
# ------------------------------
def organize_faces_by_cluster(face_records, cluster_ids, output_base_dir):
    """
    将人脸图片按簇ID移动到对应文件夹，返回簇信息列表
    """
    clusters = {}
    for rec, cid in zip(face_records, cluster_ids):
        if cid not in clusters:
            clusters[cid] = []
        clusters[cid].append(rec)

    cluster_info = []
    for cid, records in clusters.items():
        cluster_dir = os.path.join(output_base_dir, f"identity_{cid:03d}")
        os.makedirs(cluster_dir, exist_ok=True)

        # 复制图片并记录框信息
        box_info = []
        for rec in records:
            dst_path = os.path.join(cluster_dir, os.path.basename(rec['temp_path']))
            shutil.copy(rec['temp_path'], dst_path)
            box_info.append({
                'frame_path': rec['frame_path'],
                'box': rec['box'],
                'face_img_path': dst_path
            })

        cluster_info.append({
            'cluster_id': cid,
            'dir': cluster_dir,
            'box_info': box_info,
            'num_faces': len(records)
        })

    print(f"人脸已按身份整理，共 {len(cluster_info)} 个身份文件夹")
    return cluster_info

# ------------------------------
# 5. 对每个身份进行推理
# ------------------------------
def process_identity(identity_dir, model, device, transform):
    """
    处理单个身份文件夹中的所有图片，返回平均概率
    """
    face_images = [f for f in os.listdir(identity_dir) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if not face_images:
        return None

    y_pred = []
    with torch.no_grad():
        for img_name in face_images:
            img_path = os.path.join(identity_dir, img_name)
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            output = model.forward(img_tensor)
            y_pred.append(output.sigmoid().item())

    return np.mean(y_pred)

# ------------------------------
# 6. 标注函数（根据簇结果标注）
# ------------------------------
def annotate_faces_on_frame(frame, cluster_info, identity_results, display_frame_path):
    """
    在帧上标注所有人脸（根据身份结果）
    """
    annotated = frame.copy()
    for cluster in cluster_info:
        cid = cluster['cluster_id']
        if cid not in identity_results:
            continue
        result = identity_results[cid]
        is_fake = result['is_fake']
        prob = result['probability']

        # 找到该身份在当前帧的所有人脸框
        for box_rec in cluster['box_info']:
            if box_rec['frame_path'] == display_frame_path:
                x1, y1, x2, y2 = box_rec['box']
                color = (0, 0, 255) if is_fake else (0, 255, 0)
                label = f"{'FAKE' if is_fake else 'REAL'} ({prob:.2f})"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
                text_y = y1 + 20 if y1 <= 20 else y1 - 10
                cv2.putText(annotated, label, (x1, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return annotated

# ------------------------------
# 7. 主函数（整合聚类逻辑）
# ------------------------------
def detect_video(video_path, checkpoint_path, pretrained_path):
    # 清理临时目录
    for d in ["./tmp_frames/", "./tmp_faces_raw/", "./tmp_faces/"]:
        if os.path.exists(d):
            shutil.rmtree(d)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    frames_dir = f"./tmp_frames/{base_name}"
    faces_raw_dir = "./tmp_faces_raw"
    identities_dir = f"./tmp_faces/{base_name}"

    # 提取帧
    print("正在提取视频帧...")
    frames_info = extract_key_frames(video_path, frames_dir, base_name, num=10)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ----------------- 内部函数：带阈值的检测与特征提取 -----------------
    def detect_and_extract_features_with_threshold(thresholds, margin_ratio=0.05):
        mtcnn = MTCNN(
            image_size=160,
            margin=0,
            thresholds=thresholds,
            post_process=False,
            device=device,
        )
        resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

        face_records = []
        face_counter = 0

        for frame_info in tqdm(frames_info, desc=f"检测人脸 (阈值={thresholds[0]:.2f})"):
            frame_path = frame_info['path']
            img = Image.open(frame_path).convert('RGB')
            img_np = np.array(img)

            boxes, probs, landmarks = mtcnn.detect(img_np, landmarks=True)
            if boxes is None or len(boxes) == 0:
                continue

            for box, prob in zip(boxes, probs):
                if prob < thresholds[0]:
                    continue

                # 扩大边框
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                margin_w, margin_h = w * margin_ratio, h * margin_ratio
                new_x1 = max(int(x1 - margin_w), 0)
                new_y1 = max(int(y1 - margin_h), 0)
                new_x2 = min(int(x2 + margin_w), img.width)
                new_y2 = min(int(y2 + margin_h), img.height)

                cropped = img.crop((new_x1, new_y1, new_x2, new_y2))
                face_img = cropped.resize((160, 160), Image.BILINEAR)

                # 特征提取
                face_tensor = transforms.ToTensor()(face_img).unsqueeze(0).to(device)
                with torch.no_grad():
                    embedding = resnet(face_tensor).cpu().numpy().flatten()

                # 临时保存图片
                temp_path = f"{faces_raw_dir}/face_{face_counter:06d}.jpg"
                os.makedirs(os.path.dirname(temp_path), exist_ok=True)
                face_img.save(temp_path)

                face_records.append({
                    'temp_path': temp_path,
                    'embedding': embedding,
                    'box': [new_x1, new_y1, new_x2, new_y2],
                    'frame_path': frame_path,
                    'frame_name': frame_info['name']
                })
                face_counter += 1

        return face_records

    # 第一次尝试：标准阈值
    print("正在检测人脸（标准阈值）...")
    face_records = detect_and_extract_features_with_threshold([0.75, 0.8, 0.8])

    low_threshold_warning = False

    # 低阈值后备
    if len(face_records) == 0:
        print("\n[WARNING] 未检测到明显人脸，尝试降低检测阈值...")
        print("注意：降低阈值可能导致误检，结果仅供参考")
        face_records = detect_and_extract_features_with_threshold([0.2, 0.25, 0.25])
        low_threshold_warning = True

        if len(face_records) == 0:
            print("无明显可伪造主体")
            if frames_info:
                display_frame = frames_info[0]['frame']
                h, w = display_frame.shape[:2]
                annotated = display_frame.copy()
                cv2.putText(annotated, "No detectable face", (w//4, h//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                cv2.putText(annotated, "No clear forgery subject", (w//4, h//2+50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                out_path = _save_result_image(annotated, f"detection_result_{base_name}_no_face.jpg")
                print(f"结果图片已保存至 {out_path}")
                try:
                    cv2.imshow('No Face', annotated)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                except:
                    pass
            return

    print(f"共检测到 {len(face_records)} 张人脸" + (" (低阈值模式)" if low_threshold_warning else ""))

    # 聚类
    cluster_ids = cluster_faces(face_records, similarity_threshold=0.2)
    cluster_info = organize_faces_by_cluster(face_records, cluster_ids, identities_dir)

    # 加载Deepfake检测模型
    print("加载Deepfake检测模型...")
    model = Trainer(gpu_ids=[0] if torch.cuda.is_available() else [], mode='Mix', pretrained_path=pretrained_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state']

    # 移除键名中的 'module.' 前缀（如果存在）
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k  # 去掉 'module.' 前缀
        new_state_dict[name] = v

    # 加载权重，strict=False 忽略可能的 num_batches_tracked 等细微差异
    model.model.load_state_dict(new_state_dict, strict=False)
    model.model.to(device)
    model.model.eval()

    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # 推理各身份
    print("分析各身份人脸...")
    identity_results = {}
    for cluster in tqdm(cluster_info, desc="推理身份"):
        prob = process_identity(cluster['dir'], model, device, transform)
        if prob is not None:
            identity_results[cluster['cluster_id']] = {
                'probability': prob,
                'is_fake': prob > 0.5
            }

    # 选取一帧展示
    display_frame_info = frames_info[0] if frames_info else None
    if display_frame_info:
        annotated = annotate_faces_on_frame(
            display_frame_info['frame'], cluster_info,
            identity_results, display_frame_info['path']
        )
        if low_threshold_warning:
            h, w = annotated.shape[:2]
            cv2.putText(annotated, "WARNING: Low confidence detection", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        out_img = _save_result_image(annotated, f"detection_result_{base_name}.jpg")
        print(f"标注结果已保存至 {out_img}")
        try:
            cv2.imshow('Result', annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except:
            pass

    # 汇总输出
    total_ids = len(identity_results)
    fake_ids = sum(1 for v in identity_results.values() if v['is_fake'])
    real_ids = total_ids - fake_ids
    print("\n" + "="*50)
    if low_threshold_warning:
        print("[WARNING] 本次检测使用了较低置信度阈值，结果仅供参考")
    print(f"检测到身份数: {total_ids}  真实: {real_ids}  伪造: {fake_ids}")
    for cid, res in identity_results.items():
        status = "FAKE" if res['is_fake'] else "REAL"
        print(f"身份 {cid:03d}: {status} (概率: {res['probability']:.4f})")
    if fake_ids > 0:
        if low_threshold_warning:
            print("检测结论: 疑似存在伪造痕迹，建议人工复核")
        else:
            print("检测结论: 该视频包含伪造人脸")
    else:
        if low_threshold_warning:
            print("检测结论: 未发现明显伪造痕迹，可能存在漏检")
        else:
            print("检测结论: 该视频所有人脸均为真实")
    print("="*50)


def run_detection(video_path: str, checkpoint_path: str = None, pretrained_path: str = None):
    # 如果未提供路径，则使用资源定位函数获取默认路径
    if checkpoint_path is None:
        checkpoint_path = get_resource_path("latest_checkpoint.pth")
    else:
        # 如果传入的是相对路径，也转换为资源路径（兼容开发环境）
        if not os.path.isabs(checkpoint_path):
            checkpoint_path = get_resource_path(checkpoint_path)
    
    if pretrained_path is None:
        pretrained_path = get_resource_path("xception.pth")
    else:
        if not os.path.isabs(pretrained_path):
            pretrained_path = get_resource_path(pretrained_path)
    
    detect_video(video_path, checkpoint_path, pretrained_path)
    
# if __name__ == "__main__":
#     video_path = "./video1_fake.gif"
#     checkpoint_path = "./latest_checkpoint.pth"
#     pretrained_path = "./xception.pth"
#     detect_video(video_path, checkpoint_path, pretrained_path)