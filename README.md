# VTO Studio — AI Fashion Stylist & Virtual Try-On

An AI-powered fashion styling and virtual try-on application combining personalized outfit recommendations, visual garment analysis, fashion catalogue retrieval, human perception and diffusion-based image generation.

VTO Studio allows users to upload a photograph of themselves and a garment, receive personalized outfit suggestions, and generate a virtual try-on image using the CatVTON model.

**Repository:** [Virtual-Try-On](https://github.com/Sagnik-K-WC/Virtual-Try-On)

---

## 1. Project Overview

Traditional online shopping makes it difficult to visualize how a garment might look on an individual before purchasing it.

VTO Studio explores a solution by combining AI-assisted fashion recommendations with image-based Virtual Try-On (VTON).

The application brings together two main workflows:

**AI Fashion Stylist**

The system analyses an uploaded garment, considers the user's preferences and retrieves complementary garments from a fashion catalogue. It produces outfit suggestions based on occasion, style, budget and fit preferences.

**Virtual Try-On**

The system accepts a person photograph and a garment image, prepares the clothing replacement mask and uses CatVTON to generate an image showing the garment on the person.

The project also investigates human pose estimation and semantic segmentation as components of a broader human-perception pipeline.

## 2. Key Features

### Personalized Fashion Recommendations

- Garment image inspection and visual analysis.
- Dominant-colour identification.
- Occasion-based styling.
- User-selected style, budget and fit preferences.
- Outfit pairing suggestions with explanations.
- Fashion catalogue retrieval using a Hugging Face-hosted dataset.
- CLIP-based visual similarity and metadata-based reranking.

### Virtual Try-On with CatVTON

- Upload a person photograph and garment image.
- Select the garment category.
- Generate clothing replacement masks using the CatVTON preprocessing pipeline.
- Run local GPU-based CatVTON inference.
- Optional cloud inference through a third-party CatVTON service.
- Preview and download generated results.
- Configure diffusion inference steps and random seed.

### Additional Perception Tools

- Optional person detection using YOLO.
- Pose estimation diagnostics.
- SCHP human-parsing diagnostics.
- Clothing-region segmentation and mask inspection.

### Experimental Combined Outfit Try-On

The interface includes an experimental workflow intended to combine an uploaded garment with a selected recommendation through two sequential CatVTON inference passes.

This functionality is under development and is not considered a guaranteed demonstration feature.

---

## 3. Application Workflow

```text
                USER
                  |
          Upload Person Photo
                  |
          Upload Garment Photo
                  |
          +-------+--------+
          |                |
      Garment          User Preferences
      Analysis         Occasion / Style
          |            Budget / Fit
          |                |
          +-------+--------+
                  |
          Fashion Stylist
                  |
          Garment Retrieval
                  |
          CLIP Reranking
                  |
          Outfit Recommendations
                  |
          Virtual Fitting Room
                  |
          Select Garment Category
                  |
          Human Parsing / Masking
                  |
               CatVTON
                  |
          Generated Try-On Image
                  |
          Preview / Download
```

The recommendation workflow and virtual try-on workflow are integrated into one Gradio application.

---

## 4. Virtual Try-On Generation

### CatVTON

The project uses CatVTON as its pretrained diffusion-based virtual try-on generation model.

CatVTON generates a new image conditioned on the person's photograph, the target garment and a clothing replacement mask.

The local inference workflow includes:

1. Input image validation and preparation.
2. Image resizing and padding.
3. DensePose and SCHP-based clothing mask generation.
4. Mask processing and validation.
5. Loading the CatVTON pipeline and pretrained checkpoints.
6. GPU-accelerated diffusion inference.
7. Saving the generated result.

The local implementation uses PyTorch and CUDA for GPU acceleration.

The project integrates a pretrained model rather than claiming to train a complete diffusion-based VTO network from scratch.

### Local and Cloud Inference

**Local inference**

Runs CatVTON on a compatible local CUDA environment. The model checkpoints and dependencies must be available.

**Cloud inference**

An optional third-party Hugging Face CatVTON service can be used. Image transmission requires explicit consent. Availability, processing time and usage limits depend on the external service.

---

## 5. Fashion Recommendation System

The fashion recommendation system combines visual garment analysis, user preferences and catalogue retrieval.

### Recommendation Pipeline

1. The user uploads a garment image.
2. The system inspects the garment and extracts visual information, including dominant colour.
3. The user provides occasion, style, budget and fit preferences.
4. The stylist generates complementary outfit ideas.
5. Candidate garments are retrieved from a Hugging Face-hosted fashion catalogue.
6. CLIP-based visual similarity and metadata are used to rerank retrieved candidates.
7. Recommendations are displayed in the Gradio interface.

The recommendation system is a first-stage styling assistant. It does not infer a user's gender or identity from their photograph.

---

## 6. Machine Learning Experiments

The project includes independent experiments in human pose estimation and human parsing.

### 6.1 Human Pose Estimation — YOLO

Pose estimation is used to identify human body keypoints and understand body posture.

Experiments were conducted using Ultralytics YOLO pose models and the COCO Pose dataset.

**Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU.

#### YOLO26n — 5 Epochs

| Metric | Result |
|---|---:|
| Precision | 0.807 |
| Recall | 0.695 |
| mAP50 | 0.745 |
| mAP50-95 | 0.459 |

#### YOLO26s — 5 Epochs

| Metric | Result |
|---|---:|
| Precision | 0.812 |
| Recall | 0.675 |
| mAP50 | 0.729 |
| mAP50-95 | 0.431 |

Additional continuation and fine-tuning experiments were investigated. Further model evaluation is required before selecting the final pose-estimation model.

### 6.2 Human Parsing — SCHP

Human parsing provides pixel-level semantic information about a person's body and clothing.

The project uses **SCHP (Self-Correction for Human Parsing)** with the **LIP (Look Into Person)** dataset.

The model supports semantic categories including upper clothes, pants, dress, coat, arms, legs, face, hair and shoes.

#### LIP Dataset

| Split | Images | Masks |
|---|---:|---:|
| Training | 30,462 | 30,462 |
| Validation | 10,000 | 10,000 |
| Test | 10,000 | — |

Training and validation image-mask correspondence was programmatically verified.

#### Validated SCHP Baseline

The original SCHP evaluation pipeline was reproduced on the complete 10,000-image LIP validation set.

| Metric | Result |
|---|---:|
| Pixel Accuracy | 88.10% |
| Mean Accuracy | 72.76% |
| Mean IoU | **58.62%** |

The pretrained SCHP evaluation is retained as the validated baseline. Experimental fine-tuning results were investigated but were not adopted as the replacement baseline.

Detailed reports:

- [Segmentation Overview](docs/perception/segmentation/README.md)
- [Validated Baseline](docs/perception/segmentation/baseline.md)
- [Segmentation Experiments](docs/perception/segmentation/experiments.md)

---

## 7. Technology Stack

| Area | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Virtual Try-On Model | CatVTON |
| Image Generation | Diffusion Models |
| Visual Similarity | CLIP |
| Person Detection | Ultralytics YOLO |
| Pose Estimation | Ultralytics YOLO Pose |
| Human Parsing | SCHP |
| Human Parsing Dataset | LIP |
| Pose Dataset | COCO Pose |
| Fashion Catalogue | Hugging Face Dataset |
| User Interface | Gradio |
| GPU Acceleration | NVIDIA CUDA |
| Model and Dataset Hosting | Hugging Face |
| Version Control | Git and GitHub |

---

## 8. Repository Structure

```text
Virtual-Try-On/
│
├── frontend/
│   └── ui.py
│
├── recommendations.py
├── garment_retrieval.py
│
├── integration/
│   └── pipeline.py
│
├── perception/
│   ├── pose/
│   └── segmentation/
│
├── vton/
│   ├── inference.py
│   └── catvton_worker.py
│
├── garment/
├── realtime/
├── evaluation/
│
├── docs/
│   ├── architecture/
│   ├── datasets/
│   ├── experiments/
│   ├── perception/
│   │   └── segmentation/
│   ├── setup/
│   └── progress.md
│
├── requirements/
│
├── START_HERE.md
└── README.md
```

### Directory Responsibilities

| Component | Responsibility |
|---|---|
| `frontend/` | Gradio application interface |
| `recommendations.py` | Garment analysis and recommendation logic |
| `garment_retrieval.py` | Fashion catalogue retrieval and reranking |
| `perception/` | Person perception, pose and segmentation |
| `integration/` | Coordination of application workflows |
| `vton/` | CatVTON inference and worker implementation |
| `garment/` | Garment processing components |
| `realtime/` | Future real-time processing development |
| `evaluation/` | Evaluation utilities |
| `docs/` | Technical documentation and development history |
| `requirements/` | Environment and dependency specifications |

---

## 9. Setup and Execution

Start with the project-specific setup guide:

**[START_HERE.md](START_HERE.md)**

It provides the entry point for configuring the environment and running the application.

The project requires a compatible Python environment and the dependencies specified by its setup documentation.

Local CatVTON inference additionally requires:

- A compatible NVIDIA GPU and CUDA-enabled PyTorch environment.
- The required CatVTON model checkpoints.
- The required DensePose and SCHP model assets.
- The configured local inference environment.

Model checkpoints and external datasets may need to be downloaded separately. They are not necessarily distributed with the repository.

---

## 10. Current Development Status

| Component | Status |
|---|---|
| Gradio application | Implemented |
| Garment image analysis | Implemented |
| Personalized styling workflow | Implemented; further validation ongoing |
| Fashion catalogue retrieval | Implemented; further validation ongoing |
| CLIP-based reranking | Implemented |
| Local CatVTON inference | Successfully tested |
| Cloud CatVTON option | Integrated as an optional path |
| YOLO pose experiments | Evaluated; model selection ongoing |
| SCHP human parsing | Validated baseline established |
| Combined outfit try-on | Experimental |
| Real-time webcam try-on | Future development |

The current application brings personalized styling and photo-based virtual try-on into a unified interface. Some advanced components remain experimental or require additional integration and validation.

---

## 11. Limitations and Future Improvements

Current limitations and planned improvements include:

- Improve recommendation refresh consistency and garment compatibility.
- Further validate catalogue retrieval and reranking.
- Stabilize the combined outfit try-on workflow.
- Finalize the pose-estimation model after comparative evaluation.
- Improve integration between pose estimation, human parsing and the VTO pipeline.
- Improve garment preprocessing and alignment.
- Develop a real-time camera-based pipeline.
- Investigate lightweight garment tracking, fitting and occlusion-aware rendering.
- Evaluate the complete system using a larger and more diverse set of test images.

Real-time camera-based and 3D try-on are research directions, not completed capabilities of the current application.

---

## 12. Development History

The repository documents the project's progression from individual ML experiments to an integrated fashion application.

Major milestones include:

- Establishing the initial Virtual Try-On architecture.
- Setting up and successfully testing CatVTON locally.
- Resolving Python dependency and framework compatibility issues.
- Conducting YOLO pose-estimation experiments.
- Preparing and verifying the LIP human-parsing dataset.
- Reproducing the SCHP validation baseline.
- Developing the personalized fashion recommendation workflow.
- Integrating fashion catalogue retrieval and CLIP-based reranking.
- Developing the Gradio application and local CatVTON inference worker.
- Introducing an experimental combined outfit try-on workflow.

For the chronological development record, see [Project Progress](docs/progress.md).

---

## 13. Project Goal

The long-term objective is to develop an integrated AI-powered fashion system that combines personalized styling, human perception and high-quality virtual garment generation.

VTO Studio is the current application built toward this objective, combining fashion recommendations and image-based virtual try-on in one workflow.

**Project Repository:** [Sagnik-K-WC/Virtual-Try-On](https://github.com/Sagnik-K-WC/Virtual-Try-On)
