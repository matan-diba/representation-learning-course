# config.py - default hyper-parameters for Part B (SimCLR on Tiny-ImageNet).
# Every run overrides what it needs through its own JSON file in configs/.

NUM_CLASSES = 200
DATA_DIR = "dataset/"
NUM_WORKERS = 0          # the data is already in RAM; augmentations run on the GPU

# Compute
ACCELERATOR = "auto"
DEVICES = 1
PRECISION = "16-mixed"

# SimCLR pre-training
BATCH_SIZE = 256         # 2N = 512 views per step; the other 510 views are negatives
LEARNING_RATE = 1e-3     # Adam + cosine schedule
WEIGHT_DECAY = 1e-6
NUM_EPOCHS = 30          # proxy setting used for all tuning / ablations
LATENT_DIM = 256         # h = encoder output (same encoder as Part A)
PROJECTOR_DIM = 128      # z = g(h); hidden layer is 4x wider (as in the course SimCLR class)
CONTRASTIVE_LOSS = "nt_xent"   # nt_xent | nt_logistic | dcl | triplet
TEMPERATURE = 0.2
TRIPLET_MARGIN = 0.5
AUGMENTATIONS = "crop,flip,color,gray,blur"   # SimCLR default recipe; "none" = no augmentation

# Evaluation
EVAL_BATCH_SIZE = 128
EVAL_EPOCHS = 15
PROBE_LR = 1e-3
TRANSFER_DATASET = None  # None = Tiny-ImageNet, "CIFAR100" = transfer
ENCODER_PATH = "simclr_encoder.pt"
OUT_DIR = "outputs"      # encoders, TensorBoard logs and results_partB.txt are written here
