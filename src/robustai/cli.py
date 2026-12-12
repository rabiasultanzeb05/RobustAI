import argparse
from robustai.data.preprocessing import build_transform, load_image_tensor
from robustai.models.loader import load_model
from robustai.models.registry import MODEL_REGISTRY
from robustai.services.inference_service import predict_top_k


def main() -> None:
    parser = argparse.ArgumentParser(description="RobustAI single-image prediction")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="resnet50", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    lm = load_model(args.model)
    tf = build_transform(lm.resize_size, lm.crop_size, lm.interpolation)
    x = load_image_tensor(args.image, tf)
    print(f"Model: {lm.display_name} | device: {lm.device}")
    for p in predict_top_k(lm.model, x, lm.categories, args.top_k, lm.device):
        print(f"{p.confidence:7.2%}  [{p.class_index:4d}]  {p.label}")


if __name__ == "__main__":
    main()