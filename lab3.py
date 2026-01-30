import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct
import random

# 设置实验参数
alpha = 200
redundancy = 20
jpeg_quality_factors = range(10, 91, 10)  # JPEG质量因子从10到90
experiment_iterations = 10  # 实验次数

# 设置随机种子
random.seed(42)
np.random.seed(42)

# 冗余分散嵌入的位置集合
embed_positions = [(1, 2), (2, 3), (1, 3), (3, 2), (2, 2)]  # 分散在多个中低频位置

def embed_watermark(image_array, watermark_bits, alpha, redundancy):
    """嵌入水印"""
    dct_blocks = np.zeros_like(image_array, dtype=float)
    h, w = image_array.shape
    block_size = 8
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = image_array[i:i+block_size, j:j+block_size]
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            for idx, bit in enumerate(watermark_bits):
                for pos_idx in range(redundancy):
                    pos = embed_positions[pos_idx % len(embed_positions)]
                    dct_block[pos] += alpha * (1 if bit else -1)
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
            block_bits = []
            for pos_idx in range(redundancy):
                pos = embed_positions[pos_idx % len(embed_positions)]
                bit = (dct_block[pos] - orig_dct_block[pos]) / alpha
                block_bits.append(bit)
            # 将多个嵌入位置的结果取平均
            extracted_bits.append(np.mean(block_bits))
            if len(extracted_bits) >= data_length:
                break
    extracted_bits = extracted_bits[:data_length]
    return (np.array(extracted_bits) > 0).astype(int)

def experiment():
    # 读取原始图像
    image = Image.open("lena.bmp").convert("L")
    image_array = np.array(image)
    watermark_bits = np.random.randint(0, 2, size=(8,))  # 随机生成8比特水印

    for experiment_idx in range(experiment_iterations):
        print(f"实验第 {experiment_idx + 1} 次:")
        for quality in jpeg_quality_factors:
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
            extracted_bits = extract_watermark(compressed_array, image_array, alpha, redundancy, len(watermark_bits))
            correct_bits = np.sum(extracted_bits == watermark_bits)
            accuracy = correct_bits / len(watermark_bits) * 100

            print(f"  JPEG质量因子: {quality}, 提取正确率: {accuracy:.2f}%")
        print("-" * 50)

experiment()
