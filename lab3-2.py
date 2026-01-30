import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct
import random

# 设置实验参数
alpha = 1000  # 嵌入强度
redundancy = 100  # 冗余倍数
jpeg_quality = 30  # 固定JPEG质量因子
accuracy_threshold = 100  # 提取正确率目标

# 设置随机种子
random.seed(42)
np.random.seed(42)

def embed_watermark(image_array, watermark_bits, alpha, redundancy):
    """嵌入水印"""
    dct_blocks = np.zeros_like(image_array, dtype=float)
    h, w = image_array.shape
    block_size = 8
    positions = [(2, 2), (3, 3), (4, 4)]  # 嵌入位置
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = image_array[i:i+block_size, j:j+block_size]
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            for bit in watermark_bits * redundancy:
                for pos in positions:
                    dct_block[pos] += alpha * (1 if bit else -1)
            dct_blocks[i:i+block_size, j:j+block_size] = dct_block
    return dct_blocks

def extract_watermark(image_array, original_array, alpha, redundancy, data_length):
    """提取水印"""
    extracted_bits = []
    h, w = image_array.shape
    block_size = 8
    positions = [(2, 2), (3, 3), (4, 4)]  # 提取位置
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = image_array[i:i+block_size, j:j+block_size]
            original_block = original_array[i:i+block_size, j:j+block_size]
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            orig_dct_block = dct(dct(original_block.T, norm='ortho').T, norm='ortho')
            bit_values = []
            for pos in positions:
                bit_values.append((dct_block[pos] - orig_dct_block[pos]) / (alpha * redundancy))
            bit = np.mean(bit_values)  # 平均多个位置的结果
            extracted_bits.append(int(np.round(bit)))
            if len(extracted_bits) >= data_length * redundancy:
                break
    extracted_bits = extracted_bits[:data_length * redundancy]
    extracted_bits = np.mean(np.array(extracted_bits).reshape(-1, redundancy), axis=1)
    return (extracted_bits > 0.5).astype(int)

def find_max_data_capacity():
    # 读取原始图像
    image = Image.open("lena.bmp").convert("L")
    image_array = np.array(image)
    max_data_length = 0
    step = 1  # 数据量增长步长

    while True:
        watermark_bits = np.random.randint(0, 2, size=(max_data_length + step,))  # 增加水印长度
        print(f"尝试嵌入数据长度: {len(watermark_bits)} 比特")

        # 嵌入水印
        watermarked_dct = embed_watermark(image_array, watermark_bits, alpha, redundancy)
        watermarked_image = idct(idct(watermarked_dct.T, norm='ortho').T, norm='ortho')
        watermarked_image = np.clip(watermarked_image, 0, 255).astype(np.uint8)

        # 保存为JPEG格式
        compressed_path = f"temp_quality_{jpeg_quality}.jpg"
        Image.fromarray(watermarked_image).save(compressed_path, "JPEG", quality=jpeg_quality)
        compressed_image = Image.open(compressed_path).convert("L")
        compressed_array = np.array(compressed_image)

        # 提取水印
        extracted_bits = extract_watermark(compressed_array, image_array, alpha, redundancy, len(watermark_bits))
        correct_bits = np.sum(extracted_bits == watermark_bits)
        accuracy = correct_bits / len(watermark_bits) * 100

        print(f"  提取正确率: {accuracy:.2f}%")
        if accuracy < accuracy_threshold:
            print(f"最大可嵌入数据量为: {max_data_length} 比特")
            break

        max_data_length += step

find_max_data_capacity()
