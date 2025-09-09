import torch
from PIL import Image
import torchvision.transforms as T
from face_verification import ResNetEmbedding

# Load checkpoint
ckpt = torch.load("resnet_triplet.pth", map_location="cpu")

# Build model with correct channels
in_ch = ckpt.get("in_ch", 3)
model = ResNetEmbedding(in_ch=in_ch)
model.load_state_dict(ckpt["model"])
model.eval()

# Threshold learned during training
sim_threshold = ckpt.get("thr", 0.5)

# Preprocess: match training setup
transform = T.Compose([
    T.Resize((125, 94)),   # match LFW training size
    T.Grayscale() if in_ch == 1 else T.Lambda(lambda x: x),  # grayscale if needed
    T.ToTensor()
])

def load_face(path):
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)  # (1,C,H,W)

def verify(img1_path, img2_path):
    x1, x2 = load_face(img1_path), load_face(img2_path)
    with torch.no_grad():
        z1, z2 = model(x1), model(x2)
        sim = torch.nn.functional.cosine_similarity(z1, z2).item()
    same = sim >= sim_threshold
    return same, sim, sim_threshold

# Example test cases
image1 = "../images/test_image1.jpg"
image2 = "../images/test_image2.jpg"
image3 = "../images/test_image3.jpg"

same, sim, thr = verify(image1, image2)
print(f"Test case 1: Same person? {same} | sim={sim:.3f} | threshold={thr:.3f}")

same, sim, thr = verify(image1, image3)
print(f"Test case 2: Same person? {same} | sim={sim:.3f} | threshold={thr:.3f}")