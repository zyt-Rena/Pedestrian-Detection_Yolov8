import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from config import (
    DATA_DIR, TRAIN_CSV, VAL_CSV, ATTR_MODEL_SAVE_PATH,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, TARGET_COLS, IMG_SIZE,
    NORM_MEAN, NORM_STD
)

# ================= 【修正】属性索引配置 =================
# 根据 train.csv 表头，TARGET_COLS 的真实顺序为: 
# [Female(0), AgeOver60(1), Age18-60(2), AgeLess18(3), Front(4), Side(5), Back(6), Backpack(7)]
BINARY_LABEL_INDICES = [0, 7]                  # Gender, Backpack
MULTI_LABEL_INDICES = [slice(1, 4), slice(4, 7)] # Age(3类), Direction(3类)

# ================= 数据集定义 =================
class PA100KDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, return_id=False):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.return_id = return_id

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['Image'])
        image = Image.open(img_path).convert('RGB')
        labels = torch.tensor([row[col] for col in TARGET_COLS], dtype=torch.float32)
        if self.transform:
            image = self.transform(image)
        return (image, labels, row['Image']) if self.return_id else (image, labels)

# ================= 模型定义 =================
class MultiHeadResNet(nn.Module):
    def __init__(self, num_binary=2, num_multi=6):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()
        self.fc_binary = nn.Linear(512, num_binary)
        self.fc_multi = nn.Linear(512, num_multi)
        
    def forward(self, x):
        feat = self.backbone(x)
        return self.fc_binary(feat), self.fc_multi(feat)

def get_model():
    num_multi = sum(idx.stop - idx.start for idx in MULTI_LABEL_INDICES)
    return MultiHeadResNet(num_binary=len(BINARY_LABEL_INDICES), num_multi=num_multi)

# ================= ASL 损失函数 =================
class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=0, m=0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.m = m

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_pos = torch.clamp(probs - self.m, min=0.0, max=1.0)
        probs_neg = 1.0 - probs
        
        pos_loss = targets * torch.log(torch.clamp(probs_pos, min=1e-8))
        pos_loss = torch.pow(1.0 - probs_pos, self.gamma_pos) * pos_loss
        
        neg_loss = (1.0 - targets) * torch.log(torch.clamp(probs_neg, min=1e-8))
        neg_loss = torch.pow(probs, self.gamma_neg) * neg_loss
        return -(pos_loss + neg_loss).mean()

# ================= 辅助函数 =================
# 【删除】已废弃的手写 get_lr 函数，全面改用官方调度器

def compute_map(y_true, y_score):
    n_classes = y_true.shape[1]
    ap_list = []
    for i in range(n_classes):
        if y_true[:, i].sum() == 0: continue
        ap_list.append(average_precision_score(y_true[:, i], y_score[:, i]))
    return np.mean(ap_list) if ap_list else 0.0

def find_best_threshold(y_true, y_prob):
    best_f1, best_thresh = 0, 0.5
    # 【修复】将搜索下限从 0.2 降到 0.1，防止漏掉真实最优阈值
    for thresh in np.arange(0.1, 0.9, 0.05): 
        f1 = f1_score(y_true, y_prob >= thresh, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, thresh
    return best_thresh

def get_multi_targets(data, indices):
    sub_data = data[:, indices]
    return sub_data.argmax(axis=1) if isinstance(sub_data, np.ndarray) else sub_data.argmax(dim=1)

# ================= 训练逻辑 =================
def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

       # 【修复】剔除 RandomResizedCrop 和 RandomAffine，防止破坏人体完整性
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        # 唯一安全的几何增强：水平翻转。PA-100K 的 Side 不区分左右，翻转不会破坏语义。
        transforms.RandomHorizontalFlip(p=0.5), 
        # 温和的色彩抖动：模拟自然光照，不破坏物体形状。
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD)
    ])

    train_loader = DataLoader(PA100KDataset(TRAIN_CSV, DATA_DIR, train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(PA100KDataset(VAL_CSV, DATA_DIR, val_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = get_model().to(device)
    
    criterion_gender = AsymmetricLoss(gamma_neg=4, gamma_pos=0, m=0.05)
    criterion_backpack = AsymmetricLoss(gamma_neg=2, gamma_pos=0, m=0.05) 
    
    # 【修正】只读取 TARGET_COLS 对应的列，避免包含 Image 列导致 argmax 报错
    df_train = pd.read_csv(TRAIN_CSV)[TARGET_COLS].values
    age_y = get_multi_targets(df_train, MULTI_LABEL_INDICES[0])
    dir_y = get_multi_targets(df_train, MULTI_LABEL_INDICES[1])
    age_w = compute_class_weight('balanced', classes=np.unique(age_y), y=age_y)
    dir_w = compute_class_weight('balanced', classes=np.unique(dir_y), y=dir_y)
    
    criterion_age = nn.CrossEntropyLoss(weight=torch.tensor(age_w, dtype=torch.float32).to(device))
    criterion_dir = nn.CrossEntropyLoss(weight=torch.tensor(dir_w, dtype=torch.float32).to(device))

    # 1. 优化器：AdamW (目前 CV 领域最标准的 Baseline 优化器)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # ================= 【重构】学习率调度器 (官方标准方案) =================
    warmup_epochs, patience = 2, 7
    best_map, patience_counter = 0.0, 0
    min_lr = LEARNING_RATE * 0.01

    # 阶段 1：Warmup (线性预热)，学习率从 base_lr 的 1% 线性增长到 base_lr
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=warmup_epochs
    )
    # 阶段 2：CosineAnnealing (余弦退火)，学习率从 base_lr 衰减到 min_lr
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS - warmup_epochs, eta_min=min_lr
    )
    # 阶段 3：SequentialLR (串联调度器)，在 warmup_epochs 后自动切换
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs]
    )
    # =====================================================================

    for epoch in range(EPOCHS):
        # 【删除】原有的手动计算 lr 和覆盖 param_groups 的代码
        
        # --- 训练阶段 ---
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            bin_out, multi_out = model(imgs)
            
            loss_bin = criterion_gender(bin_out[:, 0], labels[:, BINARY_LABEL_INDICES[0]]) + \
                       criterion_backpack(bin_out[:, 1], labels[:, BINARY_LABEL_INDICES[1]])
            loss_multi = criterion_age(multi_out[:, :3], get_multi_targets(labels, MULTI_LABEL_INDICES[0])) + \
                         criterion_dir(multi_out[:, 3:], get_multi_targets(labels, MULTI_LABEL_INDICES[1]))
            
            loss = loss_bin + loss_multi
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # --- 验证阶段 ---
        model.eval()
        val_loss, all_probs, all_labels = 0.0, [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                bin_out, multi_out = model(imgs)
                
                loss_bin = criterion_gender(bin_out[:, 0], labels[:, BINARY_LABEL_INDICES[0]]) + \
                           criterion_backpack(bin_out[:, 1], labels[:, BINARY_LABEL_INDICES[1]])
                loss_multi = criterion_age(multi_out[:, :3], get_multi_targets(labels, MULTI_LABEL_INDICES[0])) + \
                             criterion_dir(multi_out[:, 3:], get_multi_targets(labels, MULTI_LABEL_INDICES[1]))
                val_loss += (loss_bin + loss_multi).item()
                
                # 【修正】重排概率输出顺序，使其与 TARGET_COLS (CSV顺序) 严格一致: [G, A(3), D(3), B]
                probs = torch.cat([
                    torch.sigmoid(bin_out[:, 0:1]),             # Gender (idx 0)
                    torch.softmax(multi_out[:, :3], dim=1),     # Age (idx 1,2,3)
                    torch.softmax(multi_out[:, 3:], dim=1),     # Direction (idx 4,5,6)
                    torch.sigmoid(bin_out[:, 1:2])              # Backpack (idx 7)
                ], dim=1)
                all_probs.append(probs.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        all_probs, all_labels = np.vstack(all_probs), np.vstack(all_labels)
        val_map = compute_map(all_labels, all_probs)
        
        # 【修正】使用正确的索引搜索阈值 (Gender=0, Backpack=7)
        thresh_g = find_best_threshold(all_labels[:, 0], all_probs[:, 0])
        thresh_b = find_best_threshold(all_labels[:, 7], all_probs[:, 7])
        f1_g = f1_score(all_labels[:, 0], all_probs[:, 0] >= thresh_g, zero_division=0)
        f1_b = f1_score(all_labels[:, 7], all_probs[:, 7] >= thresh_b, zero_division=0)

        # ================= 【新增】标准调度器步进 =================
        # 在每个 epoch 结束时调用 step()，官方调度器会自动更新 optimizer 中的 lr
        scheduler.step()
        # 获取当前真实的学习率用于日志打印
        current_lr = optimizer.param_groups[0]['lr']
        # =========================================================

        avg_train, avg_val = train_loss / len(train_loader), val_loss / len(val_loader)
        # 【修改】打印日志中的 lr 变量名
        print(f"Epoch {epoch+1}/{EPOCHS} | Train: {avg_train:.4f} | Val: {avg_val:.4f} | mAP: {val_map:.4f} | LR: {current_lr:.6f}")
        print(f"  -> 动态阈值: Gender={thresh_g:.2f}(F1:{f1_g:.4f}), Backpack={thresh_b:.2f}(F1:{f1_b:.4f})")

        if val_map > best_map:
            best_map, patience_counter = val_map, 0
            torch.save(model.state_dict(), ATTR_MODEL_SAVE_PATH)
            np.save(ATTR_MODEL_SAVE_PATH.replace('.pth', '_thresholds.npy'), [thresh_g, thresh_b])
            print(f"  ✓ 保存最佳模型 (mAP: {best_map:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  ✗ 早停：连续 {patience} 个 epoch Macro mAP 未提升")
                break

    print(f"\n训练完成！最佳 Macro mAP: {best_map:.4f}")
    print(f"模型已保存至 {ATTR_MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()