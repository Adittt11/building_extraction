from pathlib import Path
import os
import random
import re
import numpy as np

# Folder proyek: .../ADIT/unet_v3_rgb_resnet152_modal
PROJECT_DIR = Path(__file__).resolve().parent
BASE_DIR = PROJECT_DIR.parent

# Struktur dataset hasil split:
# dataset_split/
#   train/images, train/masks
#   val/images, val/masks
#   test/images, test/masks
#   target/images
DATA_DIR = Path(os.environ.get("DATA_DIR", str(BASE_DIR / "dataset_split")))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_DIR)))

TRAIN_IMAGE_DIR = DATA_DIR / "train" / "images"
TRAIN_MASK_DIR  = DATA_DIR / "train" / "masks"
VAL_IMAGE_DIR   = DATA_DIR / "val" / "images"
VAL_MASK_DIR    = DATA_DIR / "val" / "masks"
TEST_IMAGE_DIR  = DATA_DIR / "test" / "images"
TEST_MASK_DIR   = DATA_DIR / "test" / "masks"
TARGET_IMAGE_DIR = DATA_DIR / "target" / "images"

# Satu citra BPN dipakai sebagai reference FDA untuk seluruh citra Google Earth.
# None = otomatis memilih file pertama secara alfabetis dari train/images.
# Bisa juga diisi path absolut ke citra BPN yang dianggap paling representatif.
FDA_REFERENCE_IMAGE = None

# Ukuran dan kelas
IMAGE_SIZE = 512
NUM_CLASSES = 2                 # 0 background, 1 building
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
SEED = 42

# Model
# [BARU] Pilihan arsitektur:
#   "unet_r152_custom"        U-Net ResNet152 kustom + modifikasi (default; lihat ABLATION)
#   "unet_resnet34"           U-Net ResNet34 kustom lama Anda
#   "unet_resnet50"           U-Net, encoder ResNet50
#   "unet_resnet101"          U-Net, encoder ResNet101
#   "unetpp_resnet34"         UNet++ ResNet34
#   "unetpp_resnet50"         UNet++ ResNet50
#   "unetpp_resnet101"        UNet++ ResNet101
#   "deeplabv3plus_resnet50"  DeepLabV3+ ResNet50
#   "deeplabv3plus_resnet101" DeepLabV3+ ResNet101
#   "segformer_b2"            SegFormer MiT-B2 (transformer; baik untuk domain shift)
#   "segformer_b3"            SegFormer MiT-B3
#   "smp:<Decoder>:<encoder>" format bebas, mis. "smp:Unet:efficientnet-b4"
# Model non-kustom butuh: pip install segmentation-models-pytorch
# Untuk model non-kustom, sangat disarankan ENCODER_WEIGHTS = "imagenet".
MODEL_ARCH = os.environ.get("MODEL_ARCH", "unet_r152_custom")
MODEL_NAME = MODEL_ARCH
BACKBONE = MODEL_ARCH
# None      = ResNet34 dilatih dari awal (sama seperti sebelumnya).
# "imagenet" = encoder memakai bobot pretrained ImageNet (diunduh sekali oleh
#              torchvision, butuh internet). Biasanya jauh lebih baik, khususnya
#              jika data BPN terbatas. RUN_TAG di bawah otomatis mengikuti,
#              jadi hasil tiap percobaan tidak bercampur.
ENCODER_WEIGHTS = "imagenet"

# ------------------------------------------------------------
# [BARU] Modifikasi arsitektur (hanya untuk MODEL_ARCH = "unet_r152_custom")
# ------------------------------------------------------------
# ABLATION memilih kombinasi modifikasi untuk eksperimen:
#   A = baseline (tanpa modifikasi)
#   B = A + Attention Gate
#   C = B + ASPP
#   D = C + Boundary head
#   E = D + MixStyle   (model usulan lengkap)
# Bisa diganti lewat environment variable tanpa mengubah file ini:
#   ABLATION=B python train.py
# ABLATION=none -> pakai saklar manual di bawah.
_ablation_env = os.environ.get("ABLATION", "E").strip().upper()
ABLATION = None if _ablation_env in ("", "NONE") else _ablation_env

# Saklar manual (dipakai jika ABLATION=none)
USE_ATTENTION_GATE = False
USE_ASPP = False
USE_BOUNDARY_HEAD = False
USE_MIXSTYLE = False

_ABLATION_PRESETS = {
    #       attention_gate, aspp, boundary_head, mixstyle
    "A": (False, False, False, False),
    "B": (True,  False, False, False),
    "C": (True,  True,  False, False),
    "D": (True,  True,  True,  False),
    "E": (True,  True,  True,  True),
}

if ABLATION is not None:
    if ABLATION not in _ABLATION_PRESETS:
        raise ValueError(
            f"ABLATION='{ABLATION}' tidak dikenal. Pilih A, B, C, D, E, atau none."
        )
    (
        USE_ATTENTION_GATE, USE_ASPP, USE_BOUNDARY_HEAD, USE_MIXSTYLE
    ) = _ABLATION_PRESETS[ABLATION]

# Parameter modifikasi
ASPP_RATES = (3, 6, 9)           # untuk bottleneck stride 32
MIXSTYLE_P = 0.5                 # peluang MixStyle per batch
MIXSTYLE_ALPHA = 0.1             # parameter distribusi Beta

# ------------------------------------------------------------
# FDA: urutan dan arah penerapan
# ------------------------------------------------------------
# FDA_MODE = "train"  (DEFAULT, SESUAI JURNAL FDA)
#     Saat TRAINING, citra BPN (source) diubah gayanya menjadi mirip Google
#     Earth (target) dengan menukar amplitudo frekuensi rendah, lalu model
#     dilatih pada citra hasil terjemahan itu memakai mask BPN yang sama.
#     Saat evaluasi, citra Google Earth ASLI langsung diprediksi (tanpa FDA).
#     Arah: source -> target (Yang & Soatto 2020; Ismael et al. 2024).
# FDA_MODE = "inference"  (alur lama, sebagai pembanding)
#     Model dilatih pada BPN asli; saat evaluasi, Google Earth diubah ke
#     gaya BPN. Arah: target -> source.
# Bisa diganti lewat environment variable:  FDA_MODE=inference python train.py
FDA_MODE = os.environ.get("FDA_MODE", "train").strip().lower()
if FDA_MODE not in ("train", "inference"):
    raise ValueError("FDA_MODE harus 'train' atau 'inference'.")

# Pengaturan FDA saat training (hanya untuk FDA_MODE="train"):
FDA_TRAIN_P = 1.0                 # peluang tiap citra BPN diterjemahkan (1.0 = semua, seperti jurnal)
FDA_TRAIN_BETA_RANGE = (0.003, 0.02)   # beta diacak log-uniform per batch

# Saat FDA_MODE="train", bandingkan juga FDA gaya lama (Google -> BPN) di
# tahap evaluasi? False = hanya Google Earth asli (sesuai jurnal).
EVAL_COMPARE_INFERENCE_FDA = False

# Pengaturan operasi FDA (dipakai kedua mode)
USE_FDA_TARGET = True
FDA_BETA = 0.01
FDA_ALPHA = 0.7
FDA_MASK_KIND = "gaussian"       # "gaussian" atau "hard"
FDA_KEEP_DC = False

# Training hanya menggunakan citra dan mask BPN.
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING = True
PATIENCE = 7
MIN_DELTA = 1e-4
USE_GRADIENT_CLIPPING = True
GRADIENT_CLIP_VALUE = 1.0

# ------------------------------------------------------------
# [BARU] Loss dan augmentasi training (dipakai train.py / augment.py)
# ------------------------------------------------------------
# Bobot Dice pada loss CE + Dice. 0 = kembali ke Cross-Entropy saja.
DICE_WEIGHT = 1.0

# Loss cabang batas bangunan (aktif jika USE_BOUNDARY_HEAD, yaitu ABLATION D/E)
BOUNDARY_WEIGHT = 0.5            # bobot loss batas terhadap loss utama
BOUNDARY_WIDTH = 2               # ketebalan target batas (piksel tiap sisi)
BOUNDARY_POS_WEIGHT = 5.0        # batas jarang -> beri bobot lebih pada piksel batas

# Augmentasi untuk meniru Google Earth (lebih buram, warna atap beragam).
# False = matikan semua augmentasi baru.
USE_TRAIN_AUGMENT = True
AUG_ROTATE_DEG = 15.0            # rotasi kecil acak (derajat)
AUG_SCALE_RANGE = (0.8, 1.25)    # zoom acak
AUG_P_AFFINE = 0.7               # peluang rotasi/zoom diterapkan
# Target Google Earth sekarang lebih tajam, jadi blur dikurangi: model harus
# terbiasa dengan citra tajam MAUPUN sedikit buram. Naikkan lagi jika target buram.
AUG_P_SOFTEN = 0.5               # peluang blur/downscale diterapkan
AUG_SOFTEN_SCALE = (0.5, 1.0)    # faktor kecilkan lalu besarkan lagi
AUG_BLUR_SIGMA = (0.3, 1.0)      # sigma Gaussian blur
AUG_BRIGHTNESS = (0.7, 1.3)
AUG_CONTRAST = (0.7, 1.3)
AUG_SATURATION = (0.4, 1.4)      # turunkan batas bawah -> atap lebih pucat
AUG_GAMMA = (0.7, 1.4)
AUG_HUE = 0.03                   # kecil agar vegetasi tidak jadi "atap"
AUG_P_GRAY = 0.1
AUG_NOISE_STD = 0.02
AUG_P_NOISE = 0.3

# Ganti warna ATAP saja (memakai mask BPN) agar atap hijau, oren pucat, biru,
# dan merah ikut dikenali tanpa membuat vegetasi dianggap atap.
AUG_P_ROOF_RECOLOR = 0.5         # peluang per citra; 0 = mati
AUG_ROOF_HUE = 0.5               # 0.5 = seluruh rona (maksimum)
AUG_ROOF_SAT = (0.6, 1.5)
AUG_ROOF_VAL = (0.8, 1.25)

# Normalisasi ImageNet setelah preprocessing (juga dipakai saat inferensi)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

# DataLoader
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "0"))
PIN_MEMORY = True

# Prediksi
THRESHOLD = 0.5
OVERLAY_ALPHA = 0.45

# ------------------------------------------------------------
# [BARU] Inferensi (dipakai evaluate.py)
# ------------------------------------------------------------
# TTA: "d4" (8 variasi rotasi+flip), "flip" (4 variasi), atau "none"
TTA_MODE = "d4"

# Post-processing mask (butuh scipy)
POSTPROCESS = True
POST_MIN_AREA = 120              # piksel pada IMAGE_SIZE; komponen lebih kecil dihapus
POST_OPEN_ITER = 1               # 0 = tanpa opening

# Validasi pada tile Google Earth yang SUDAH diberi mask (opsional, sangat
# disarankan: 20-50 tile cukup). Isi dua folder ini untuk mengaktifkan.
# Contoh:
#   GOOGLE_VAL_IMAGE_DIR = DATA_DIR / "target_val" / "images"
#   GOOGLE_VAL_MASK_DIR  = DATA_DIR / "target_val" / "masks"
GOOGLE_VAL_IMAGE_DIR = None
GOOGLE_VAL_MASK_DIR = None
VAL_THRESHOLDS = (0.3, 0.4, 0.5)

# Output
# [BARU] RUN_TAG membuat folder output terpisah supaya hasil lama tidak
# tertimpa dan bisa dibandingkan. Kosongkan ("") untuk memakai nama lama.
# RUN_TAG = None -> otomatis dari MODEL_ARCH dan ENCODER_WEIGHTS, mis.
# "aug_segformer_b2_imn". Kombinasi unet_resnet34 + scratch tetap "aug"
# (sama seperti sebelumnya). Isi manual (string) jika ingin nama sendiri.
RUN_TAG = None

if RUN_TAG is None:
    if MODEL_ARCH == "unet_resnet34" and ENCODER_WEIGHTS is None:
        RUN_TAG = "aug"
    else:
        _weights_tag = (
            "imn" if str(ENCODER_WEIGHTS).lower() == "imagenet" else "scratch"
        )
        _arch_tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", MODEL_ARCH)
        if MODEL_ARCH == "unet_r152_custom":
            if ABLATION is not None:
                _arch_tag = f"{_arch_tag}_{ABLATION}"
            else:
                _mods = [
                    name for name, enabled in (
                        ("ag", USE_ATTENTION_GATE), ("aspp", USE_ASPP),
                        ("bd", USE_BOUNDARY_HEAD), ("ms", USE_MIXSTYLE)
                    ) if enabled
                ]
                _arch_tag = f"{_arch_tag}_{'-'.join(_mods) if _mods else 'base'}"
        RUN_TAG = f"aug_{_arch_tag}_{_weights_tag}"

# Mode FDA training diberi akhiran sendiri agar tidak menimpa hasil alur lama.
if FDA_MODE == "train" and RUN_TAG is not None:
    RUN_TAG = f"{RUN_TAG}_fdatrain"

_SUFFIX = f"_{RUN_TAG}" if RUN_TAG else ""

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
RESULT_DIR = OUTPUT_DIR / "results"
LOG_DIR = OUTPUT_DIR / f"logs{_SUFFIX}"
EVALUATION_DIR = OUTPUT_DIR / f"evaluation{_SUFFIX}"
TARGET_PREDICTION_DIR = OUTPUT_DIR / f"target_predictions{_SUFFIX}"


BEST_MODEL_PATH = CHECKPOINT_DIR / f"best_unet_resnet152_bpn{_SUFFIX}.pth"
FINAL_MODEL_PATH = CHECKPOINT_DIR / f"final_unet_resnet152_bpn{_SUFFIX}.pth"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def check_config():
    print("=" * 65)
    print("CONFIGURATION CHECK")
    print("=" * 65)
    print("Project       :", PROJECT_DIR)
    print("Dataset       :", DATA_DIR)
    print("BPN train img :", TRAIN_IMAGE_DIR, TRAIN_IMAGE_DIR.is_dir())
    print("BPN train mask:", TRAIN_MASK_DIR, TRAIN_MASK_DIR.is_dir())
    print("BPN val img   :", VAL_IMAGE_DIR, VAL_IMAGE_DIR.is_dir())
    print("BPN val mask  :", VAL_MASK_DIR, VAL_MASK_DIR.is_dir())
    print("BPN test img  :", TEST_IMAGE_DIR, TEST_IMAGE_DIR.is_dir())
    print("BPN test mask :", TEST_MASK_DIR, TEST_MASK_DIR.is_dir())
    print("Google target :", TARGET_IMAGE_DIR, TARGET_IMAGE_DIR.is_dir())
    if FDA_MODE == "train":
        print("FDA mode      : train (BPN -> gaya Google Earth saat training)")
        print("FDA train     : p =", FDA_TRAIN_P, "| beta =", FDA_TRAIN_BETA_RANGE, "| color space = RGB")
    else:
        print("FDA mode      : inference (Google Earth -> gaya BPN saat evaluasi)")
    print("FDA alpha/mask:", FDA_ALPHA, FDA_MASK_KIND)
    print("Model         :", MODEL_ARCH, "| encoder weights:", ENCODER_WEIGHTS)
    if MODEL_ARCH == "unet_r152_custom":
        print(
            "Ablation      :", ABLATION,
            "| AG:", USE_ATTENTION_GATE, "| ASPP:", USE_ASPP,
            "| Boundary:", USE_BOUNDARY_HEAD, "| MixStyle:", USE_MIXSTYLE
        )
    print("Run tag       :", RUN_TAG)
    print("Augmentation  :", USE_TRAIN_AUGMENT, "| Dice weight:", DICE_WEIGHT)
    print("TTA / post    :", TTA_MODE, "/", POSTPROCESS)
    print("Checkpoint    :", BEST_MODEL_PATH)
    print("Output        :", TARGET_PREDICTION_DIR)
    print("=" * 65)


if __name__ == "__main__":
    check_config()
