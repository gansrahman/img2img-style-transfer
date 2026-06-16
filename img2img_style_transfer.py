import argparse
from PIL import Image
import torch
from diffusers import StableDiffusionImg2ImgPipeline

STYLES = {
    "oil": "oil painting, thick brushstrokes, vibrant colors",
    "watercolor": "watercolor painting, soft edges, pastel colors",
    "anime": "anime style, cel shading, vibrant",
    "sketch": "pencil sketch, detailed linework",
    "cyberpunk": "cyberpunk neon style, futuristic, glowing",
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--style", default="oil", choices=list(STYLES.keys()))
    p.add_argument("--strength", type=float, default=0.65)
    p.add_argument("--output", default="styled.png")
    a = p.parse_args()
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained("stabilityai/stable-diffusion-2-1", torch_dtype=torch.float16).to("cuda")
    pipe.enable_attention_slicing()
    img = Image.open(a.input).resize((512, 512))
    result = pipe(prompt=STYLES[a.style], image=img, strength=a.strength, num_inference_steps=30).images[0]
    result.save(a.output)
    print(f"Saved: {a.output}")

if __name__ == "__main__":
    main()
