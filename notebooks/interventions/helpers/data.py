import pickle
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

def get_test_data(data_path):
    # Open Dataset
    test_data = pickle.load(open(data_path / "CUB_processed/test.pkl", "rb"))
    return test_data

def get_concept_names(data_path):
    # Name of the concepts
    concepts_names = open(data_path / "CUB_200_2011/attributes/attributes.txt").read().splitlines()
    print(f"Concpets example: {concepts_names[::15][:5]}")

    return concepts_names

def get_class_names(data_path):
    # Name of the classes
    classes = open(data_path / "CUB_200_2011/classes.txt").read().splitlines()
    print(f"Classes example: {classes[::15][:5]}")

    return classes


def get_used_concepts():
    # The 112 of 312 CUB attributes used by the paper, 0-based (from CUB/generate_new_data.py).
    SELECTED_ATTRIBUTES = [
        1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50, 51, 53, 54, 56, 57, 59, 63, 64,
        69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101, 106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149,
        151, 152, 153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194, 196, 198, 202, 203, 208,
        209, 211, 212, 213, 218, 220, 221, 225, 235, 236, 238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262,
        268, 274, 277, 283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311,
    ]

    return SELECTED_ATTRIBUTES




def get_image_from_index(index, dataset, data_path):
    """
    Get the image from the test dataset given an index.
    """
    img_path = data_path / "CUB_200_2011" / dataset[index]["img_path"].split("CUB_200_2011/")[-1]
    img = Image.open(img_path).convert("RGB")
    return img


def apply_transform_to_image(img, transform):
    """
    Apply the transformation to the image.
    """
    if transform == "test":
        # Test Transformations to image
        resol = 299
        test_transform = transforms.Compose([
            transforms.CenterCrop(resol),
            transforms.ToTensor(), #implicitly divides by 255
            transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [2, 2, 2])
        ])
        
        return test_transform(img)
    
    else:
        raise ValueError(f"Unknown transform: {transform}")
    

def visualise_image(img, transformed=False):
    """
    Visualize the image.
    """

    if transformed:
        visual_img = img * 2 + 0.5
        visual_img = visual_img.permute(1, 2, 0)
        plt.imshow(visual_img)
    else:
        plt.imshow(img)


def get_class_from_index(index, dataset, class_names):
    """
    Get the class from the test dataset given an index.
    """
    return class_names[dataset[index]["class_label"]].strip().split(" ")[1]


def get_concepts_from_index(index, dataset, concepts_names, used_concepts):
    """
    Get the names of the concepts labelled present for a test image, given its index.
    """
    selected_concept_names = [concepts_names[i] for i in used_concepts]
    labels = dataset[index]["attribute_label"]

    present_concepts = []
    for name, label in zip(selected_concept_names, labels):
        if label == 1:
            present_concepts.append(name.split(" ")[1])
    
    return present_concepts

def prepare_img_tensor(t_img, device):
    return t_img.unsqueeze(0).to(device)