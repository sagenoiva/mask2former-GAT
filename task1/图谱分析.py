import numpy as np
import rasterio
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_image_mask_pairs(image_dir, mask_dir):
    """加载图像和掩码对"""
    pairs = []
    image_files = list(Path(image_dir).glob("*.tif"))

    for img_path in image_files:
        mask_path = Path(mask_dir) / img_path.name
        if mask_path.exists():
            pairs.append((img_path, mask_path))

    print(f"找到 {len(pairs)} 对有效的图像-掩码文件")
    return pairs


def extract_spectral_samples(pairs, num_classes=13, max_samples_per_class=5000):
    """从图像中提取每个类别的光谱样本"""
    class_spectral_data = defaultdict(list)

    print("开始提取光谱样本...")
    for idx, (img_path, mask_path) in enumerate(pairs, 1):
        try:
            with rasterio.open(img_path) as src:
                image_data = src.read().astype(np.float32)

            mask_img = Image.open(mask_path)
            if mask_img.mode == 'P':
                mask = np.array(mask_img)
            elif mask_img.mode == 'L':
                mask = np.array(mask_img)
            else:
                mask = np.array(mask_img.convert('L'))

            for class_id in range(num_classes):
                class_mask = (mask == class_id)
                if class_mask.sum() > 0:
                    pixels = image_data[:, class_mask].T
                    if len(pixels) > 0:
                        current_count = len(class_spectral_data[class_id])
                        remaining = max_samples_per_class - current_count
                        if remaining > 0:
                            sample = pixels[:remaining]
                            class_spectral_data[class_id].append(sample)

            if idx % 50 == 0:
                print(f"已处理 {idx}/{len(pairs)} 张图像")

        except Exception as e:
            print(f"处理 {img_path.name} 时出错: {e}")

    result = {}
    for class_id in sorted(class_spectral_data.keys()):
        if class_spectral_data[class_id]:
            result[class_id] = np.vstack(class_spectral_data[class_id])
            print(f"类别 {class_id}: {result[class_id].shape[0]} 个样本")

    return result


def plot_spectral_mean_curves(class_spectral_data, save_path='spectral_mean_curves.png'):
    """绘制各类别的光谱均值曲线"""
    num_bands = list(class_spectral_data.values())[0].shape[1]
    wavelengths = np.arange(1, num_bands + 1)

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = plt.cm.tab10(np.linspace(0, 1, len(class_spectral_data)))

    for idx, (class_id, data) in enumerate(sorted(class_spectral_data.items())):
        mean_spectrum = np.mean(data, axis=0)
        std_spectrum = np.std(data, axis=0)

        ax.plot(wavelengths, mean_spectrum, linewidth=2.5, color=colors[idx],
                label=f'类别 {class_id}')
        ax.fill_between(wavelengths,
                        mean_spectrum - std_spectrum,
                        mean_spectrum + std_spectrum,
                        alpha=0.15, color=colors[idx])

    ax.set_xlabel('波段', fontsize=13)
    ax.set_ylabel('反射率', fontsize=13)
    ax.set_title('各类别光谱均值曲线 ± 标准差', fontsize=15, fontweight='bold')
    ax.legend(loc='best', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"光谱均值曲线图已保存: {save_path}")
    plt.close()


def plot_within_class_std(class_spectral_data, save_path='within_class_std.png'):
    """绘制类内标准差柱状图"""
    class_ids = sorted(class_spectral_data.keys())

    avg_stds = []
    for class_id in class_ids:
        data = class_spectral_data[class_id]
        std_per_band = np.std(data, axis=0)
        avg_std = np.mean(std_per_band)
        avg_stds.append(avg_std)

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(class_ids)))
    bars = ax.bar(range(len(class_ids)), avg_stds, color=colors,
                  alpha=0.8, edgecolor='black', linewidth=1.5)

    ax.set_xlabel('类别', fontsize=13)
    ax.set_ylabel('平均标准差', fontsize=13)
    ax.set_title('类内光谱标准差\n(反映类内变异程度，值越大表示类内差异越大)',
                 fontsize=15, fontweight='bold')
    ax.set_xticks(range(len(class_ids)))
    ax.set_xticklabels([str(cid) for cid in class_ids], fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars, avg_stds):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"类内标准差图已保存: {save_path}")
    plt.close()


def compute_spectral_matrices(class_spectral_data, save_path='spectral_matrices.png'):
    """计算并绘制光谱角矩阵和欧式距离矩阵"""
    class_ids = sorted(class_spectral_data.keys())
    num_classes = len(class_ids)

    means = {}
    for class_id in class_ids:
        means[class_id] = np.mean(class_spectral_data[class_id], axis=0)

    euclidean_dist = np.zeros((num_classes, num_classes))
    spectral_angle = np.zeros((num_classes, num_classes))

    for i, id1 in enumerate(class_ids):
        for j, id2 in enumerate(class_ids):
            diff = means[id1] - means[id2]
            euclidean_dist[i, j] = np.sqrt(np.sum(diff ** 2))

            norm1 = np.linalg.norm(means[id1])
            norm2 = np.linalg.norm(means[id2])
            if norm1 > 0 and norm2 > 0:
                cos_angle = np.dot(means[id1], means[id2]) / (norm1 * norm2)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.arccos(cos_angle) * 180 / np.pi
                spectral_angle[i, j] = angle

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    im1 = axes[0].imshow(spectral_angle, cmap='YlGnBu_r', interpolation='nearest')
    axes[0].set_title('光谱角矩阵 (度)\n(角度越小表示光谱越相似，越易混淆)',
                      fontsize=14, fontweight='bold')
    axes[0].set_xlabel('类别', fontsize=12)
    axes[0].set_ylabel('类别', fontsize=12)
    axes[0].set_xticks(range(num_classes))
    axes[0].set_yticks(range(num_classes))
    axes[0].set_xticklabels(class_ids, fontsize=10)
    axes[0].set_yticklabels(class_ids, fontsize=10)
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    for i in range(num_classes):
        for j in range(num_classes):
            text = axes[0].text(j, i, f'{spectral_angle[i, j]:.2f}°',
                                ha="center", va="center", color="black",
                                fontsize=8, fontweight='bold')

    im2 = axes[1].imshow(euclidean_dist, cmap='YlOrRd', interpolation='nearest')
    axes[1].set_title('欧式距离矩阵\n(距离越大表示越容易区分)',
                      fontsize=14, fontweight='bold')
    axes[1].set_xlabel('类别', fontsize=12)
    axes[1].set_ylabel('类别', fontsize=12)
    axes[1].set_xticks(range(num_classes))
    axes[1].set_yticks(range(num_classes))
    axes[1].set_xticklabels(class_ids, fontsize=10)
    axes[1].set_yticklabels(class_ids, fontsize=10)
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    for i in range(num_classes):
        for j in range(num_classes):
            text = axes[1].text(j, i, f'{euclidean_dist[i, j]:.2f}',
                                ha="center", va="center", color="black",
                                fontsize=8, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"光谱矩阵图已保存: {save_path}")
    plt.close()

    most_similar_pairs = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            most_similar_pairs.append({
                'class1': class_ids[i],
                'class2': class_ids[j],
                'euclidean': euclidean_dist[i, j],
                'spectral_angle': spectral_angle[i, j]
            })

    most_similar_pairs.sort(key=lambda x: x['spectral_angle'])

    print("\n最易混淆的类别对（光谱角最小的前10对）:")
    print("=" * 70)
    for pair in most_similar_pairs[:10]:
        print(f"类别 {pair['class1']} vs 类别 {pair['class2']}: "
              f"光谱角={pair['spectral_angle']:.2f}°, 欧式距离={pair['euclidean']:.2f}")


def main():
    image_dir = "F:/桌面/OpenWUSU512/train/images"
    mask_dir = "F:/桌面/OpenWUSU512/train/labels"

    print("=" * 80)
    print("遥感图像分类误差原因分析系统")
    print("=" * 80)

    pairs = load_image_mask_pairs(image_dir, mask_dir)

    class_spectral_data = extract_spectral_samples(pairs, num_classes=13,
                                                   max_samples_per_class=5000)

    if not class_spectral_data:
        print("错误: 未能提取到任何光谱数据！")
        return

    print("\n正在生成分析图表...")

    plot_spectral_mean_curves(class_spectral_data,
                              save_path='spectral_mean_curves.png')

    plot_within_class_std(class_spectral_data,
                          save_path='within_class_std.png')

    compute_spectral_matrices(class_spectral_data,
                              save_path='spectral_matrices.png')

    print("\n" + "=" * 80)
    print("分析完成！生成的图表文件:")
    print("=" * 80)
    print("1. spectral_mean_curves.png - 光谱均值曲线图")
    print("2. within_class_std.png - 类内标准差柱状图")
    print("3. spectral_matrices.png - 光谱角矩阵和欧式距离矩阵")
    print("=" * 80)


if __name__ == "__main__":
    main()
