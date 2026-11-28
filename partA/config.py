# config.py — הגדרות מרכזיות, נתיבים והיפר-פרמטרים

NUM_CLASSES = 200
DATA_DIR = "dataset/"
NUM_WORKERS = 2  # מותאם למספר ליבות ה-CPU בסביבת Google Colab

# הגדרות חישוב וחומרה
ACCELERATOR = "auto"
DEVICES = 1
PRECISION = "16-mixed"

# היפר-פרמטרים של שלב ה-Pretraining (Autoencoder / DAE)
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NUM_EPOCHS = 25          # ברירת מחדל לשלב ה-Tuning; הועלה ל-50 עבור המודל הסופי
LATENT_DIM = 256         # מימד הוקטור הלטנטי h בצוואר הבקבוק
NOISE_STD = 0.15         # סטיית התקן של הרעש הגאוסי (0.0 עבור Vanilla AE)
MASK_RATIO = 0.0         # הסתברות למיסוך מרחבי של פיקסלים

# הגדרות הערכה במשימות המשך (Linear Probe / Fine-Tuning)
EVAL_BATCH_SIZE = 128
EVAL_EPOCHS = 15
PROBE_LR = 1e-3
FINETUNE_LR = 3e-4
LABEL_FRACTION = 1.0     # אחוז התוויות לאימון (1.0, 0.1, או 0.01)
TRANSFER_DATASET = None  # None עבור Tiny-ImageNet, או "CIFAR100" עבור Transfer Learning

# נתיב שמירת משקולות המקודד המאומן
ENCODER_PATH = "dae_encoder.pt"
