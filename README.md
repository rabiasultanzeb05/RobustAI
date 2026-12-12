# RobustAI: AI Vulnerability and Robustness Testing

RobustAI tests how easily pretrained image-recognition AI models can be fooled by tiny, almost invisible changes to an image (adversarial attacks), and measures the damage.
![RobustAI demo](demo1.png)
![RobustAI demo](demo2.png)
![RobustAI demo](demo3.png)
![RobustAI demo](demo4.png)
## Features
- Upload an image and attack it with **FGSM** or **PGD** (DeepFool is implemented but not yet evaluated)
- Choose a model: **ResNet-50, MobileNetV2, EfficientNet-B0** (pretrained on ImageNet, never retrained)
- Adjust the perturbation strength (epsilon)
- Side-by-side view: original, adversarial and amplified difference
- Before/after predictions, confidence change and perturbation size
- Model comparison on a labelled dataset: clean accuracy, robust accuracy, attack success rate

## Example results (real runs)
Single image, ResNet-50, epsilon = 8/255:

| Attack | Original | Adversarial |
|---|---|---|
| FGSM | golden retriever (94.9%) | Brittany spaniel (26.2%) |
| PGD | golden retriever (94.9%) | miniature pinscher (99.95%) |

20 Imagenette images, FGSM, epsilon = 8/255:

| Model | Clean accuracy | Robust accuracy | Attack success rate |
|---|---|---|---|
| EfficientNet-B0 | 80.0% | 25.0% | 75.0% |
| ResNet-50 | 75.0% | 10.0% | 93.3% |
| MobileNetV2 | 75.0% | 0.0% | 100.0% |

With only 20 images, these rankings are indicative, not conclusive.

## Metric definitions
- **Clean accuracy:** correct predictions on unmodified images.
- **Robust accuracy:** correct predictions on attacked images.
- **Attack success rate:** of the images the model got right originally, the share whose prediction the attack changed.

## How to run
Requires Python 3.11.

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install adversarial-robustness-toolbox numpy pandas pillow streamlit plotly pytest
pip install -e .
streamlit run app.py
```

The first run downloads the pretrained weights (internet needed).

## Limitations
- White-box, untargeted attacks only
- Three models, small test sets
- Measures vulnerability; it does not defend against attacks

## Future work
Adversarial training, input-preprocessing defences, more attacks and models, larger experiments.

## Tech
Python, PyTorch, torchvision, IBM Adversarial Robustness Toolbox (ART), Streamlit, Plotly
