import argparse
import os
import sys

from src.train_eval import run_5fold_cv, train_and_eval_fold, get_device
import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mpox Skin Lesion Classification - 5-Fold Cross Validation"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="regnet_y_800mf",
        choices=["regnet_y_800mf", "convnext_tiny", "custom_cnn", "efficientnet_b0", "all"],
        help="Arsitektur model deep learning (selain baseline Kaggle ResNet50/VGG16) atau 'all' untuk melatih komparasi semua model.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Pilih device eksekusi secara eksplisit (default: otomatis deteksi GPU jika tersedia)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="Data",
        help="Path ke direktori dataset (lokal atau Kaggle)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Jumlah epoch per fold",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size dataloader",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
        help="Learning rate optimizer",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=224,
        help="Resolusi dimensi citra (tinggi dan lebar)",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="Results",
        help="Direktori penyimpanan grafik evaluasi dan ringkasan metrik",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Jumlah worker DataLoader",
    )
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Nonaktifkan bobot pretrained ImageNet jika menggunakan model pretrained",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        choices=[1, 2, 3, 4, 5],
        help="Jalankan hanya 1 fold spesifik (1-5) untuk testing cepat. Kosongkan untuk menjalankan 5-fold CV penuh.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.pretrained = not args.no_pretrained

    # Pastikan folder output ada
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    if args.fold is not None:
        device, _ = get_device(args.device)
        print(f"Menjalankan evaluasi Fold {args.fold}...")
        train_and_eval_fold(args.fold, args, device)
    elif args.model == "all":
        import pandas as pd
        candidate_models = ["regnet_y_800mf", "convnext_tiny", "efficientnet_b0"]
        comparison_records = []

        print("\n" + "#" * 65)
        print("MEMULAI PIPELINE BENCHMARK SEMUA MODEL (5-FOLD CROSS VALIDATION)")
        print(f"Daftar Model: {candidate_models}")
        print("#" * 65)

        for m in candidate_models:
            print(f"\n{'='*25} MELATIH MODEL: {m} {'='*25}")
            args.model = m
            summary_df = run_5fold_cv(args)

            mean_row = summary_df[summary_df["Fold"] == "Mean"].iloc[0]
            std_row = summary_df[summary_df["Fold"] == "Std"].iloc[0]

            comparison_records.append({
                "Model": m,
                "Accuracy": f"{mean_row['Accuracy']:.4f} ± {std_row['Accuracy']:.4f}",
                "Precision (Macro)": f"{mean_row['Precision (Macro)']:.4f} ± {std_row['Precision (Macro)']:.4f}",
                "Recall (Macro)": f"{mean_row['Recall (Macro)']:.4f} ± {std_row['Recall (Macro)']:.4f}",
                "F1-Score (Macro)": f"{mean_row['F1-Score (Macro)']:.4f} ± {std_row['F1-Score (Macro)']:.4f}",
                "ROC-AUC (Macro)": f"{mean_row['ROC-AUC (Macro)']:.4f} ± {std_row['ROC-AUC (Macro)']:.4f}",
            })

        comp_df = pd.DataFrame(comparison_records)
        csv_path = os.path.join(args.results_dir, "model_comparison_summary.csv")
        md_path = os.path.join(args.results_dir, "model_comparison_summary.md")
        comp_df.to_csv(csv_path, index=False)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Ringkasan Komparasi Semua Model (5-Fold CV)\n\n")
            f.write(comp_df.to_markdown(index=False))

        print("\n" + "=" * 65)
        print("RINGKASAN AKHIR KOMPARASI SEMUA MODEL (TEST SET):")
        print("=" * 65)
        print(comp_df.to_string(index=False))
        print(f"\nTersimpan di: {csv_path} dan {md_path}")
    else:
        run_5fold_cv(args)


if __name__ == "__main__":
    main()
