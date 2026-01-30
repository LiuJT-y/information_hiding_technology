import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

def embed_watermark_dct(image, watermark, alpha=10):
    """
    使用 DCT 将水印嵌入到图像中
    """
    h, w = image.shape
    watermarked_image = np.float32(image.copy())
    watermark_resized = cv2.resize(watermark, (h // 8, w // 8))

    # 分块嵌入水印
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = watermarked_image[i:i+8, j:j+8]
            dct_block = cv2.dct(block)
            wm_bit = watermark_resized[i // 8, j // 8]
            dct_block[4, 4] += alpha * wm_bit  # 在特定系数中嵌入水印
            watermarked_image[i:i+8, j:j+8] = cv2.idct(dct_block)
    
    return np.uint8(np.clip(watermarked_image, 0, 255))

def extract_watermark_dct(image, watermark_shape, alpha=10):
    """
    从 DCT 中提取水印
    """
    h, w = image.shape
    extracted_watermark = np.zeros(watermark_shape, dtype=np.float32)

    # 分块提取水印
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = image[i:i+8, j:j+8]
            dct_block = cv2.dct(np.float32(block))
            wm_value = dct_block[4, 4] / alpha  # 反向提取
            extracted_watermark[i // 8, j // 8] = wm_value

    # 将提取的水印二值化
    extracted_watermark = (extracted_watermark > 0.5).astype(np.uint8)
    return extracted_watermark

def simulate_watermark_detection(image, watermark, alpha=10, scale_factors=None, num_experiments=10):
    """
    模拟水印提取过程并统计正确率
    """
    watermark_shape = (image.shape[0] // 8, image.shape[1] // 8)
    correct_counts = []

    for exp in range(num_experiments):
        correct_count = 0
        watermarked_image = embed_watermark_dct(image, watermark, alpha)
        
        for scale in scale_factors:
            # 对水印图像进行缩放
            scaled_image = cv2.resize(watermarked_image, (0, 0), fx=scale, fy=scale)
            # 标准化为 128x128
            normalized_image = cv2.resize(scaled_image, (128, 128))
            # 提取水印
            extracted_watermark = extract_watermark_dct(normalized_image, watermark_shape, alpha)
            # 计算正确率
            if np.array_equal(watermark, extracted_watermark):
                correct_count += 1
        
        # 每次实验后记录正确率
        accuracy = correct_count / len(scale_factors) * 100
        correct_counts.append(accuracy)
        print(f"实验 {exp + 1}: 正确率 = {accuracy:.2f}%")
    
    return correct_counts

# 加载 Lena 图像
image = cv2.imread('Lena.bmp', cv2.IMREAD_GRAYSCALE)

# 创建随机水印模板
np.random.seed(42)  # 固定随机种子，确保可重复性
watermark = np.random.randint(0, 2, size=(image.shape[0] // 8, image.shape[1] // 8), dtype=np.uint8)

# 测试不同的缩放比例
scale_factors = [0.5, 2, 0.7, 1.4, 0.2, 5, 0.1, 10]
simulate_watermark_detection(image, watermark, alpha=10, scale_factors=scale_factors, num_experiments=10)
