import os
import argparse
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from tqdm import tqdm
import timm
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
import matplotlib.pyplot as plt


# ===============================================================
# SEED FIX (REPRODUCIBILITY)
# ===============================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ===============================================================
# DATA TRANSFORMS
# ===============================================================
def get_transforms(img_size=224):
    train_t = transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    val_t = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    return train_t, val_t


# ===============================================================
# DATA LOADING (Oxford 102 auto-download or Folder Dataset)
# ===============================================================
def build_dataloaders(data, img_size, batch_size, num_workers):
    train_t, val_t = get_transforms(img_size)

    # 1) Oxford 102 dataset (auto-download)
    if data == "flowers102":
        try:
            from torchvision.datasets import Flowers102
            print("Loading Oxford 102 Flowers (auto-download)...")
            train = Flowers102(
                root="./data",
                split="train",
                transform=train_t,
                download=True
            )
            val = Flowers102(
                root="./data",
                split="val",
                transform=val_t,
                download=True
            )
            test = Flowers102(
                root="./data",
                split="test",
                transform=val_t,
                download=True
            )
            classes = list(range(102))

            return (
                DataLoader(train, batch_size, shuffle=True, num_workers=num_workers),
                DataLoader(val, batch_size, shuffle=False, num_workers=num_workers),
                DataLoader(test, batch_size, shuffle=False, num_workers=num_workers),
                classes
            )
        except Exception as e:
            print("Oxford dataset failed — please provide custom folder dataset.")
            print("Error:", e)

    # 2) FOLDER-BASED DATASET
    train_path = os.path.join(data, "train")
    val_path = os.path.join(data, "val")
    test_path = os.path.join(data, "test")

    train_ds = datasets.ImageFolder(train_path, train_t)
    val_ds = datasets.ImageFolder(val_path, val_t)
    test_ds = datasets.ImageFolder(test_path, val_t)

    classes = train_ds.classes

    return (
        DataLoader(train_ds, batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_ds, batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
        classes
    )


# ===============================================================
# MODEL CREATION (ResNet / ViT using timm)
# ===============================================================
def create_model(name, num_classes, pretrained=True):
    model = timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=num_classes
    )
    return model


# ===============================================================
# TRAIN ONE EPOCH
# ===============================================================
def train_one_epoch(model, optimizer, criterion, loader, device):
    model.train()
    total_loss, preds_all, labels_all = 0.0, [], []

    for x, y in tqdm(loader, desc="Training", leave=False):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds_all.extend(out.argmax(1).cpu().numpy())
        labels_all.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(labels_all, preds_all)

    return avg_loss, acc


# ===============================================================
# EVALUATION
# ===============================================================
def evaluate(model, criterion, loader, device):
    model.eval()
    total_loss, preds_all, labels_all = 0.0, [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)
            preds_all.extend(out.argmax(1).cpu().numpy())
            labels_all.extend(y.cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)
    p, r, f, _ = precision_recall_fscore_support(
        labels_all,
        preds_all,
        average='weighted',
        zero_division=0
    )
    cm = confusion_matrix(labels_all, preds_all)

    return {
        'loss': total_loss / len(loader.dataset),
        'accuracy': acc,
        'precision': p,
        'recall': r,
        'f1': f,
        'cm': cm,
        'y_true': labels_all,
        'y_pred': preds_all
    }


# ===============================================================
# CHECKPOINT SAVE
# ===============================================================
def save_checkpoint(state, outdir, epoch):
    os.makedirs(outdir, exist_ok=True)
    ckpt_path = os.path.join(outdir, f"checkpoint_epoch_{epoch}.pth")
    torch.save(state, ckpt_path)

    if state.get("is_best", False):
        best_path = os.path.join(outdir, "best_model.pth")
        torch.save(state, best_path)


# ===============================================================
# SINGLE IMAGE PREDICTION
# ===============================================================
def predict_image(model, img_path, classes, img_size, device):
    from PIL import Image

    t = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    img = Image.open(img_path).convert('RGB')
    x = t(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]

    idx = probs.argmax()
    label = classes[idx] if classes else str(idx)
    return label, float(probs[idx])


# ===============================================================
# LOAD SAVED FINAL MODEL
# ===============================================================
def load_final_model(path, model_name, device):
    ck = torch.load(path, map_location=device)
    classes = ck['classes']

    model = create_model(model_name, len(classes), pretrained=False)
    model.load_state_dict(ck['model_state_dict'])
    model.to(device)
    model.eval()

    return model, classes


# ===============================================================
# COMPARE TWO MODELS ON ONE IMAGE
# ===============================================================
def compare_models(image, model1_path, model1_name,
                   model2_path, model2_name, img_size, device):

    m1, c1 = load_final_model(model1_path, model1_name, device)
    m2, c2 = load_final_model(model2_path, model2_name, device)

    l1, p1 = predict_image(m1, image, c1, img_size, device)
    l2, p2 = predict_image(m2, image, c2, img_size, device)

    print(f"Model1 ({model1_name}): {l1}   confidence: {p1:.4f}")
    print(f"Model2 ({model2_name}): {l2}   confidence: {p2:.4f}")

    if p2 > p1:
        print("Better Model: Model2 (higher confidence)")
    else:
        print("Better Model: Model1 (higher confidence)")


# ===============================================================
# MAIN
# ===============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Flower Classification Project (CNN vs ViT)"
    )

    # Training related
    parser.add_argument('--data', type=str, default='flowers102',
                        help='Dataset name or root folder')
    parser.add_argument('--model', type=str, default='resnet50',
                        help='Model name (timm)')
    parser.add_argument('--model-name', type=str, default=None,
                        help='Optional name for saving models')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--output', type=str, default='outputs_resnet')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    # Prediction mode
    parser.add_argument('--predict', type=str, default=None,
                        help='Path to image to predict (single model)')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to final_model_*.pth for prediction')

    # Compare-predict mode
    parser.add_argument('--compare-predict', action='store_true',
                        help='Compare two models on one image')
    parser.add_argument('--image', type=str, default=None,
                        help='Image path for compare-predict')
    parser.add_argument('--other-model-path', type=str, default=None,
                        help='Second model path for comparison')
    parser.add_argument('--other-model-name', type=str, default=None,
                        help='Second model name (timm)')

    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -----------------------------------------------------------
    # PREDICTION ONLY (single model)
    # -----------------------------------------------------------
    if args.predict is not None and args.model_path is not None:
        model_name = args.model_name if args.model_name else args.model
        model, classes = load_final_model(args.model_path, model_name, device)
        label, prob = predict_image(
            model, args.predict, classes, args.img_size, device
        )
        print(f"Predicted: {label}  (confidence: {prob:.4f})")
        return

    # -----------------------------------------------------------
    # COMPARE-PREDICT MODE
    # -----------------------------------------------------------
    if args.compare_predict:
        if (args.image is None or
            args.model_path is None or
            args.other_model_path is None):
            raise ValueError(
                "For --compare-predict, provide --image, "
                "--model-path, and --other-model-path."
            )

        model_name_1 = args.model_name if args.model_name else args.model
        model_name_2 = args.other_model_name if args.other_model_name else args.model

        compare_models(
            image=args.image,
            model1_path=args.model_path,
            model1_name=model_name_1,
            model2_path=args.other_model_path,
            model2_name=model_name_2,
            img_size=args.img_size,
            device=device
        )
        return

    # -----------------------------------------------------------
    # TRAINING / RESUME TRAINING
    # -----------------------------------------------------------
    # Build dataloaders
    train_loader, val_loader, test_loader, classes = build_dataloaders(
        args.data,
        args.img_size,
        args.batch_size,
        args.num_workers
    )

    num_classes = len(classes)
    model_name = args.model_name if args.model_name else args.model

    model = create_model(args.model, num_classes=num_classes, pretrained=True)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    start_epoch = 0
    best_acc = 0.0

    # Resume from checkpoint if provided
    if args.resume is not None and os.path.isfile(args.resume):
        print("Resuming from checkpoint:", args.resume)
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        history = ck.get('history', history)
        start_epoch = ck.get('epoch', 0)
        if len(history['val_acc']) > 0:
            best_acc = max(history['val_acc'])
        print(f"Resumed at epoch {start_epoch}, best_acc={best_acc:.4f}")

    os.makedirs(args.output, exist_ok=True)

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch [{epoch + 1}/{args.epochs}]")

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, optimizer, criterion, train_loader, device
        )
        val_res = evaluate(model, criterion, val_loader, device)
        val_loss, val_acc = val_res['loss'], val_res['accuracy']
        t1 = time.time()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc

        print(f"Train Loss: {train_loss:.4f}  |  Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f}  |  Val   Acc: {val_acc:.4f}")
        print(f"Epoch time: {t1 - t0:.1f}s  |  Best Val Acc: {best_acc:.4f}")

        state = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'classes': classes,
            'history': history,
            'is_best': is_best,
            'model_name': model_name
        }
        save_checkpoint(state, args.output, epoch + 1)

    # -----------------------------------------------------------
    # SAVE FINAL MODEL + HISTORY + PLOTS + RESULT.TXT
    # -----------------------------------------------------------
    final_model_path = os.path.join(
        args.output,
        f"final_model_{model_name}.pth"
    )
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'classes': classes,
            'history': history,
            'model_name': model_name
        },
        final_model_path
    )
    print("Saved final model to:", final_model_path)

    # Plot loss curve
    epochs_range = range(1, len(history['train_loss']) + 1)
    plt.figure()
    plt.plot(epochs_range, history['train_loss'], label='Train Loss')
    plt.plot(epochs_range, history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curve')
    plt.legend()
    plt.savefig(os.path.join(args.output, "loss_curve.png"))
    plt.close()

    # Plot accuracy curve
    plt.figure()
    plt.plot(epochs_range, history['train_acc'], label='Train Acc')
    plt.plot(epochs_range, history['val_acc'], label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Accuracy Curve')
    plt.legend()
    plt.savefig(os.path.join(args.output, "accuracy_curve.png"))
    plt.close()

    # Final evaluation on test set
    test_res = evaluate(model, criterion, test_loader, device)

    # Save results to result.txt
    result_txt = os.path.join(args.output, "result.txt")
    with open(result_txt, "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Best Val Accuracy: {best_acc:.4f}\n")
        f.write(f"Final Train Accuracy: {history['train_acc'][-1]:.4f}\n")
        f.write(f"Final Val Accuracy: {history['val_acc'][-1]:.4f}\n")
        f.write(f"Test Accuracy: {test_res['accuracy']:.4f}\n")
        f.write(f"Test Precision: {test_res['precision']:.4f}\n")
        f.write(f"Test Recall: {test_res['recall']:.4f}\n")
        f.write(f"Test F1-score: {test_res['f1']:.4f}\n")

    print("Training complete. Results saved to:", result_txt)


if __name__ == "__main__":
    main()
