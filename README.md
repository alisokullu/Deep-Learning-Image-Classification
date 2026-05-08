# Fashion-MNIST Classification Challenge

![Fashion-MNIST](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/doc/img/fashion-mnist-sprite.png)

## Overview
This project focuses on the **Fashion-MNIST Classification Challenge**, a complex computer vision task that involves identifying articles of clothing. Unlike the classic MNIST dataset, Fashion-MNIST presents a more significant challenge with diverse patterns and shapes across 10 fashion categories.

**Achievement:** Reached a top-tier accuracy score of **96%** on the leaderboard.

## Project Description
Built a high-performance CNN-based ensemble model for multi-class image recognition. The implementation optimizes accuracy through advanced techniques including data augmentation, dropout layers, and model ensembling.

## Key Features
- **Ensemble Architecture:** Combines **ResNet34** and **ConvNeXt-Tiny** (pretrained backbones) to leverage different feature extraction strengths.
- **Advanced Training Pipeline:**
    - **5-Fold Stratified Cross-Validation:** Ensures robust evaluation and reduces overfitting.
    - **Data Augmentation:** Utilizes `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomAffine`, and `RandomErasing`.
    - **MixUp:** Implemented to improve generalization.
- **Post-Ensemble Techniques:**
    - **Logit-based Temperature Scaling & Alpha Grid Search:** Fine-tunes the contribution of each model.
    - **Stacking (Logistic Regression):** Uses a meta-model to learn the best combination of base model predictions.
- **TTA (Test Time Augmentation):** Implements horizontal flips and shifts to boost inference accuracy.

## Technologies Used
- Python
- PyTorch
- Torchvision
- Scikit-learn
- Pandas / NumPy
- Matplotlib

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Prepare the dataset (Fashion-MNIST CSV format).
3. Run the training script:
   ```bash
   python main.py
   ```

## CV Snippet
> Built a CNN-based model for multi-class image recognition, optimizing accuracy through data augmentation and dropout layers.
