"""Fridge to Recipe: take a photo of your fridge, get a recipe and a picture of the dish.

Flow:
  1. A vision model (VLM) lists the food it can see in the photo.
  2. A text LLM writes one recipe that uses those ingredients (returned as JSON).
  3. (Optional) An image model draws the finished dish.

All model calls use OpenAI-compatible endpoints. Settings come from environment
variables, so no secret is stored in this code. See .env.example.
"""

import base64
import json
import os

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_BASE = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
API_KEY = os.getenv("NVIDIA_API_KEY", "")
VLM_MODEL = os.getenv("VLM_MODEL", "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16")
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
IMAGE_BASE_URL = os.getenv("IMAGE_BASE_URL", "")  # leave empty to skip picture generation
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "black-forest-labs/FLUX.2-klein-4B")

client = OpenAI(base_url=API_BASE, api_key=API_KEY or "missing-key")


def list_ingredients(image_path: str) -> list[str]:
    """Ask the vision model which food items are visible in the photo."""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    response = client.chat.completions.create(
        model=VLM_MODEL,
        temperature=0,
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    "List the food ingredients you can see in this fridge photo. "
                    "Reply with a JSON array of short strings only, for example "
                    '["eggs", "milk"]. Do not add any other text.'
                )},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
    )
    text = response.choices[0].message.content.strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        items = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    return [str(item).strip() for item in items if str(item).strip()]


def write_recipe(ingredients: list[str]) -> dict:
    """Ask the LLM for one recipe as JSON: title, ingredients, steps, image_prompt."""
    prompt = (
        "Create one simple, healthy recipe that mainly uses these ingredients: "
        f"{', '.join(ingredients)}. You may assume basic pantry items (salt, oil, pepper). "
        "Reply with JSON only, using these keys: "
        '"title" (string), "ingredients" (list of strings with amounts), '
        '"steps" (list of short strings), "image_prompt" (one line describing the finished dish '
        "for an image generator)."
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.7,
        max_tokens=1200,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.choices[0].message.content
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def draw_dish(image_prompt: str):
    """Generate a picture of the dish. Returns a file path or URL, or None if disabled."""
    if not IMAGE_BASE_URL:
        return None
    image_client = OpenAI(base_url=IMAGE_BASE_URL, api_key=API_KEY or "missing-key")
    result = image_client.images.generate(
        model=IMAGE_MODEL, prompt=image_prompt, size="512x512", n=1
    )
    return result.data[0].url


def make_recipe(photo):
    if photo is None:
        return "Please upload a photo first.", "", None
    if not API_KEY:
        return "Missing NVIDIA_API_KEY. Add it to your .env file.", "", None

    ingredients = list_ingredients(photo)
    if not ingredients:
        return "I could not find any food in this photo. Try a clearer picture.", "", None

    recipe = write_recipe(ingredients)
    found = "**Ingredients I found:** " + ", ".join(ingredients)
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(recipe.get("steps", []), start=1))
    recipe_md = (
        f"## {recipe.get('title', 'Your recipe')}\n\n"
        "**You need:**\n" + "\n".join(f"- {x}" for x in recipe.get("ingredients", [])) +
        f"\n\n**Steps:**\n{steps}"
    )
    picture = draw_dish(recipe.get("image_prompt", recipe.get("title", "a healthy dish")))
    return found + "\n\n" + recipe_md, "", picture


with gr.Blocks(title="Fridge to Recipe") as demo:
    gr.Markdown("# Fridge to Recipe\nUpload a photo of your fridge. Get a recipe and a picture of the dish.")
    with gr.Row():
        photo_in = gr.Image(type="filepath", label="Fridge photo")
        with gr.Column():
            go = gr.Button("Make my recipe", variant="primary")
            recipe_out = gr.Markdown()
            dish_out = gr.Image(label="Your dish")
    status = gr.Markdown()
    go.click(make_recipe, inputs=photo_in, outputs=[recipe_out, status, dish_out])

if __name__ == "__main__":
    demo.launch()
