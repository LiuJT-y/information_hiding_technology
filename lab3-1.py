import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct
import random

# 设置随机种子
random.seed(42)
np.random.seed(42)

def embed_watermark(image_array, watermark_bits, alpha, redundancy):
    """嵌入水印"""
    dct_blocks = np.zeros_like(image_array, dtype=float)
    h, w = image_array.shape
    block_size = 8
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = image_array[i:i+block_size, j:j+block_size]
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            for idx, bit in enumerate(watermark_bits * redundancy):
                x, y = divmod(idx, block_size)
                dct_block[x % block_size, y % block_size] += alpha * (1 if bit else -1)
            dct_blocks[i:i+block_size, j:j+block_size] = dct_block
    return dct_blocks

def extract_watermark(image_array, original_array, alpha, redundancy, data_length):
    """提取水印"""
    extracted_bits = []
    h, w = image_array.shape
    block_size = 8
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = image_array[i:i+block_size, j:j+block_size]
            original_block = original_array[i:i+block_size, j:j+block_size]
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            orig_dct_block = dct(dct(original_block.T, norm='ortho').T, norm='ortho')
            differences = (dct_block - orig_dct_block) / (alpha * redundancy)
            bit = np.mean(differences)
            extracted_bits.append(1 if bit > 0 else 0)
            if len(extracted_bits) >= data_length * redundancy:
                break
    extracted_bits = extracted_bits[:data_length * redundancy]
    extracted_bits = np.mean(np.array(extracted_bits).reshape(-1, redundancy), axis=1)
    return (extracted_bits > 0.5).astype(int)

def find_min_quality_factor(image_path, alpha, redundancy, accuracy_threshold=100):
    """计算嵌入 8 比特数据时，可容忍的最小 JPEG 质量因子"""
    # 读取原始图像
    image = Image.open(image_path).convert("L")
    image_array = np.array(image)
    watermark_bits = np.random.randint(0, 2, size=(8,))  # 随机生成8比特水印

    # 初始化变量
    min_quality_factor = None
    quality_factors = range(10, 91, 1)  # 从10到90逐步测试

    for quality in quality_factors:
        # 嵌入水印
        watermarked_dct = embed_watermark(image_array, watermark_bits, alpha, redundancy)
        watermarked_image = idct(idct(watermarked_dct.T, norm='ortho').T, norm='ortho')
        watermarked_image = np.clip(watermarked_image, 0, 255).astype(np.uint8)

        # 保存为JPEG格式
        compressed_path = f"temp_quality_{quality}.jpg"
        Image.fromarray(watermarked_image).save(compressed_path, "JPEG", quality=quality)
        compressed_image = Image.open(compressed_path).convert("L")
        compressed_array = np.array(compressed_image)

        # 提取水印
        extracted_bits = extract_watermark(
            compressed_array, image_array, alpha, redundancy, len(watermark_bits)
        )
        correct_bits = np.sum(extracted_bits == watermark_bits)
        accuracy = correct_bits / len(watermark_bits) * 100

        print(f"JPEG质量因子: {quality}, 提取正确率: {accuracy:.2f}%")

        # 检查是否达到提取准确率要求
        if accuracy >= accuracy_threshold:
            min_quality_factor = quality
            break

    if min_quality_factor:
        print(f"最小可容忍JPEG质量因子为: {min_quality_factor}")
    else:
        print("未找到满足要求的质量因子，考虑调整参数或降低提取正确率要求。")
    return min_quality_factor

# 实验运行
image_path = "lena.bmp"
alpha = 800
redundancy = 200
find_min_quality_factor(image_path, alpha, redundancy)
