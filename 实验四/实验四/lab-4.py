import numpy as np
import cv2
from scipy.fftpack import dct, idct
from skimage.metrics import peak_signal_noise_ratio as psnr
import random

def block_dct(block):
    return dct(dct(block.T, norm='ortho').T, norm='ortho')

def block_idct(block):
    return idct(idct(block.T, norm='ortho').T, norm='ortho')

def divide_blocks(img, block_size=8):
    h, w = img.shape
    return [img[i:i+block_size, j:j+block_size]
            for i in range(0, h, block_size)
            for j in range(0, w, block_size)]

def reconstruct_image(blocks, img_shape, block_size=8):
    h, w = img_shape
    img = np.zeros((h, w))
    idx = 0
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            img[i:i+block_size, j:j+block_size] = blocks[idx]
            idx += 1
    return img

def embed_watermark_multi_blocks(blocks, watermark_bits, alpha, dct_position):
    watermarked_blocks = []
    for i, block in enumerate(blocks):
        dct_block = block_dct(block)
        if i < len(watermark_bits):  # 对需要嵌入水印的块处理
            bit = watermark_bits[i]
            x, y = dct_position
            dct_block[x, y] += alpha if bit == 1 else -alpha
        watermarked_blocks.append(block_idct(dct_block))
    return watermarked_blocks


def extract_watermark_multi_blocks(blocks, watermark_length, alpha, dct_position):
    watermark_bits = []
    for block in blocks[:watermark_length]:
        dct_block = block_dct(block)
        x, y = dct_position
        bit = 1 if dct_block[x, y] > 0 else 0
        watermark_bits.append(bit)
    return watermark_bits


def experiment_optimized():
    img = cv2.imread('Lena.bmp', cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    watermark_length = 512
    block_size = 8
    alpha = 100
    dct_position = (4, 4)

    watermark_bits = [random.randint(0, 1) for _ in range(watermark_length)]

    blocks = divide_blocks(img, block_size)
    watermarked_blocks = embed_watermark_multi_blocks(blocks, watermark_bits, alpha, dct_position)
    watermarked_img = reconstruct_image(watermarked_blocks, img.shape, block_size)

    psnr_value = psnr(img, watermarked_img)

    jpeg_results = {}
    for quality in range(10, 101, 10):
        _, encoded_img = cv2.imencode('.jpg', watermarked_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        decoded_img = cv2.imdecode(encoded_img, cv2.IMREAD_GRAYSCALE)
        decoded_blocks = divide_blocks(decoded_img, block_size)
        extracted_watermark = extract_watermark_multi_blocks(decoded_blocks, watermark_length, alpha, dct_position)
        accuracy = np.mean(np.array(watermark_bits) == np.array(extracted_watermark))
        jpeg_results[quality] = accuracy

    scale_results = {}
    scale_factors = [0.1, 0.2, 0.5, 0.7, 1.4, 2.0, 5.0, 10.0]
    for scale in scale_factors:
        scaled_img = cv2.resize(watermarked_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        scaled_img_resized = cv2.resize(scaled_img, (w, h), interpolation=cv2.INTER_LINEAR)
        scaled_blocks = divide_blocks(scaled_img_resized, block_size)
        extracted_watermark = extract_watermark_multi_blocks(scaled_blocks, watermark_length, alpha, dct_position)
        accuracy = np.mean(np.array(watermark_bits) == np.array(extracted_watermark))
        scale_results[scale] = accuracy

    print("==== 实验结果 ====")
    print(f"嵌入量: {watermark_length} bits")
    print(f"平均PSNR: {psnr_value:.2f} dB")
    print("JPEG压缩提取准确率:")
    for quality, acc in jpeg_results.items():
        print(f"  质量 {quality}: {acc:.2f}")
    print("缩放提取准确率:")
    for scale, acc in scale_results.items():
        print(f"  缩放倍数 {scale}: {acc:.2f}")


if __name__ == '__main__':
    experiment_optimized()
