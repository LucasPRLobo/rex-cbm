import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # helpers -> interventions -> notebooks -> repo root
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "ConceptBottleneck")) 



def get_independent_head_path():
    return DATA / "models" / "IndependentModel_WithVal___Seed1" / "best_model_1.pth"

def get_sequential_head_path():
    return DATA / "models" / "SequentialModel_WithVal__Seed1" / "best_model_1.pth"

def get_concept_model_path():
    return DATA / "models" / "ConceptModel__Seed1" / "best_model_1.pth"

def get_joint_model_path():
    return DATA / "models" / "Joint0.01Model__Seed1" / "best_model_1.pth"


# # Setup CUDA device
# device = "cuda" if torch.cuda.is_available() else "cpu"


# concept_model_path = DATA / "models" / "ConceptModel__Seed1" / "best_model_1.pth"
# concept_model = torch.load(concept_model_path, map_location=torch.device(device), weights_only=False)
# concept_model.eval()

# independent_head_path = DATA / "models" / "IndependentModel_WithVal___Seed1" / "best_model_1.pth"
# independent_head = torch.load(independent_head_path, map_location=torch.device(device), weights_only=False)
# independent_head.eval()

# sequential_head_path = DATA / "models" / "SequentialModel_WithVal__Seed1" / "best_model_1.pth"
# sequential_head = torch.load(sequential_head_path, map_location=torch.device(device), weights_only=False)
# sequential_head.eval()


# def run_model(model_name, img):
#     """
#     Run the model on the image and return the predicted class and concepts.
#     """

#     # Add batch dimension and move to device
#     img = img.unsqueeze(0).to(device)

#     # Run the model
#     with torch.no_grad():
#         if model_name == "joint":
#             out = joint_model(img)
#             raw_concepts = torch.concat(out[1:], dim=1)
#             class_scores = out[0]

#         elif model_name == "independent":
#             raw_concepts = torch.cat(concept_model(img), dim=1)
#             class_scores = independent_head(torch.sigmoid(raw_concepts))

#         elif model_name == "sequential":
#             raw_concepts = torch.cat(concept_model(img), dim=1)      
#             class_scores = sequential_head(raw_concepts)

#         else:
#             raise ValueError(f"Unknown model name: {model_name}")
        
#     class_scores = torch.softmax(class_scores, dim=1)
#     return class_scores, raw_concepts