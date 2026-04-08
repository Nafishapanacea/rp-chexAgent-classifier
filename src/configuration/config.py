import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DICOM_TEMP_PATH = '/tmp/dicom_uploads'
outputDir = 'outputs'

MODEL_NAME = "StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli"
CHECKPOINT_PATH = "./checkpoints/stage3_best.pt"

IMAGE_SIZE = 512
NUM_LABELS = 18

# same normalization as training
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD  = [0.26862954, 0.26130258, 0.27577711]

LABELS = ["Atelectasis", "Consolidation", "Infiltration", "Pneumothorax", "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia", "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia", "Lung Lesion", "Fracture", "Lung Opacity", "Enlarged Cardiomediastinum"]