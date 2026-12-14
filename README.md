# Fridge to Recipe

Take a photo of what is in your fridge. The app lists the food it sees, writes a simple recipe that uses it, and (optionally) draws a picture of the finished dish.

## How it works

1. **Vision model** looks at the photo and lists the ingredients.
2. **Language model** writes one recipe as structured JSON (title, ingredients, steps, and an image prompt).
3. **Image model** (optional) draws the dish from the image prompt.

Built with the NVIDIA hosted API, OpenAI-compatible clients, and Streamlit.

## Run it

```bash
git clone https://github.com/Jden23/fridge-to-recipe.git
cd fridge-to-recipe
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your real API key in .env
streamlit run app.py
```

Open the link shown in the terminal (usually http://localhost:8501).

## Settings

All settings are in `.env`. See `.env.example`. Never upload your real `.env` file. It is already listed in `.gitignore`.

## Limits

- The app guesses ingredients from the photo, so check the list before cooking.
- Recipes are a starting point. Always check for allergies and food safety.
