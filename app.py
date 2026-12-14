"""Fridge to Recipe: take a photo of your fridge, get a recipe and a picture of the dish.

Flow:
  1. A vision model (VLM) lists the food it can see in the photo.
  2. A text LLM writes one recipe that uses those ingredients (returned as JSON).
  3. (Optional) An image model draws the finished dish.

All model calls use OpenAI-compatible endpoints. Settings come from environment
variables (or Streamlit secrets), so no secret is stored in this code.
Run with: streamlit run app.py
"""

import base64
import json
import os

import streamlit as st
from dotenv import load_dotenv
from openai import NotFoundError, OpenAI

load_dotenv()

API_BASE = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
API_KEY = os.getenv("NVIDIA_API_KEY", "")
VLM_MODEL = os.getenv("VLM_MODEL", "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16")
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
IMAGE_BASE_URL = os.getenv("IMAGE_BASE_URL", "")  # leave empty to skip picture generation
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "black-forest-labs/FLUX.2-klein-4B")


def get_client(base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=API_KEY or "missing-key")


def extract_json(text: str):
    """Pull the first JSON array or object out of a model reply."""
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None


def list_ingredients(image_bytes: bytes, mime: str) -> list[str]:
    """Ask the vision model which food items are visible in the photo."""
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    response = get_client(API_BASE).chat.completions.create(
        model=VLM_MODEL,
        temperature=0,
        max_tokens=2000,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    "List the food ingredients you can see in this fridge photo. "
                    "Reply with a JSON array of short strings only, for example "
                    '["eggs", "milk"]. Do not add any other text.'
                )},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }],
    )
    items = extract_json(response.choices[0].message.content or "")
    if not isinstance(items, list):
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
    response = get_client(API_BASE).chat.completions.create(
        model=LLM_MODEL,
        temperature=0.7,
        max_tokens=1200,
        messages=[{"role": "user", "content": prompt}],
    )
    recipe = extract_json(response.choices[0].message.content or "")
    return recipe if isinstance(recipe, dict) else {}


def draw_dish(image_prompt: str):
    """Generate a picture of the dish. Returns a file path or URL, or None if disabled."""
    if not IMAGE_BASE_URL:
        return None
    result = get_client(IMAGE_BASE_URL).images.generate(
        model=IMAGE_MODEL, prompt=image_prompt, size="512x512", n=1
    )
    return result.data[0].url


def get_api_key() -> str:
    """Read the key from .env or from Streamlit secrets (never from the code)."""
    if API_KEY:
        return API_KEY
    try:
        return st.secrets.get("NVIDIA_API_KEY", "")
    except Exception:
        return ""


st.set_page_config(page_title="Fridge to Recipe", page_icon="🥗")
st.title("Fridge to Recipe")
st.write("Upload a photo of your fridge. Get a recipe and a picture of the dish.")

API_KEY = get_api_key()

photo = st.file_uploader("Fridge photo", type=["jpg", "jpeg", "png"])
if photo is not None:
    st.image(photo, caption="Your fridge", use_container_width=True)

if st.button("Make my recipe", type="primary"):
    if photo is None:
        st.warning("Please upload a photo first.")
    elif not API_KEY:
        st.error("Missing NVIDIA_API_KEY. Add it to your .env file or Streamlit secrets.")
    else:
        mime = photo.type or "image/jpeg"
        try:
            with st.spinner("Looking at your fridge..."):
                ingredients = list_ingredients(photo.getvalue(), mime)
        except NotFoundError:
            st.error(f"The vision model '{VLM_MODEL}' was not found on this API.")
            try:
                names = [m.id for m in get_client(API_BASE).models.list().data]
                st.info("Models this API key can use:\n\n" + "\n".join(f"- {n}" for n in names[:50]))
            except Exception:
                st.info("Could not list models. Check NVIDIA_BASE_URL and NVIDIA_API_KEY.")
            st.stop()
        if not ingredients:
            st.error("I could not find any food in this photo. Try a clearer picture.")
        else:
            st.markdown("**Ingredients I found:** " + ", ".join(ingredients))
            with st.spinner("Writing your recipe..."):
                recipe = write_recipe(ingredients)
            if not recipe:
                st.error("The recipe could not be read. Please try again.")
            else:
                st.header(recipe.get("title", "Your recipe"))
                st.subheader("You need")
                for item in recipe.get("ingredients", []):
                    st.markdown(f"- {item}")
                st.subheader("Steps")
                for i, step in enumerate(recipe.get("steps", []), start=1):
                    st.markdown(f"{i}. {step}")
                if IMAGE_BASE_URL:
                    with st.spinner("Drawing the dish..."):
                        picture = draw_dish(recipe.get("image_prompt", recipe.get("title", "a healthy dish")))
                    if picture:
                        st.image(picture, caption="Your dish", use_container_width=True)
