"""Lightweight personalized fashion-stylist agent.

This module deliberately uses transparent image features + user preferences; it
never guesses sensitive identity attributes from a person's photo.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from PIL import Image
import gradio as gr

COLOR_NAMES = [
    ((0, 0, 0), "black"), ((255, 255, 255), "white"), ((128, 128, 128), "grey"),
    ((25, 70, 150), "blue"), ((25, 120, 75), "green"), ((170, 35, 45), "red"),
    ((230, 190, 80), "yellow"), ((190, 115, 65), "brown"), ((235, 130, 155), "pink"),
    ((120, 80, 150), "purple"), ((235, 125, 45), "orange"), ((220, 205, 175), "beige"),
]


def _nearest_color(rgb):
    r, g, b = rgb
    # Handle low-saturation neutrals before nearest palette matching.
    mx, mn = max(rgb), min(rgb)
    if mx - mn < 22:
        if mx < 55: return "black"
        if mn > 220: return "white"
        return "grey"
    return min(COLOR_NAMES, key=lambda item: sum((rgb[i] - item[0][i]) ** 2 for i in range(3)))[1]


def inspect_garment(path: str) -> dict:
    if not path or not Path(path).is_file():
        raise ValueError("Upload a garment image first.")
    image = Image.open(path).convert("RGB")
    image.thumbnail((240, 240))
    pixels = [p for p in image.getdata() if max(p) - min(p) > 12 or max(p) < 245]
    if not pixels:
        pixels = list(image.getdata())
    # Quantize to reduce noise, then find dominant representative color.
    quantized = [tuple((v // 32) * 32 + 16 for v in p) for p in pixels]
    common = Counter(quantized).most_common(1)[0][0]
    return {"color": _nearest_color(common), "rgb": common, "size": Image.open(path).size}


PAIRS = {
    "black": [("stone / beige trousers", "A warm neutral balances the dark base."), ("light-wash denim", "A relaxed contrast keeps the look effortless."), ("charcoal tailored pants", "A tonal combination feels polished.")],
    "white": [("navy trousers", "Navy adds structure without overpowering a clean white base."), ("olive chinos", "Olive gives the outfit an understated earthy contrast."), ("mid-blue denim", "A versatile everyday pairing.")],
    "blue": [("beige chinos", "Beige softens blue and creates a smart-casual palette."), ("white trousers", "A crisp high-contrast combination."), ("dark denim", "A tonal blue outfit feels cohesive.")],
    "green": [("cream / ecru trousers", "Cream complements green with a softer neutral."), ("dark denim", "Dark denim makes the color easy to wear."), ("tan chinos", "Tan creates a balanced earthy palette.")],
    "red": [("black trousers", "Black grounds a strong red statement piece."), ("dark indigo denim", "Indigo tones down the brightness for everyday wear."), ("charcoal pants", "Charcoal gives a refined, lower-contrast finish.")],
    "pink": [("cream trousers", "Cream keeps the palette soft and coordinated."), ("grey trousers", "Grey adds a clean neutral contrast."), ("blue denim", "Denim makes the look casual and wearable.")],
    "yellow": [("navy trousers", "Navy balances yellow and keeps the outfit composed."), ("white denim", "White makes a fresh warm-weather combination."), ("brown chinos", "Brown creates a rich, earthy palette.")],
    "brown": [("cream trousers", "Cream lifts brown and adds contrast."), ("black denim", "Black gives the outfit a sharper edge."), ("olive chinos", "Olive and brown create a natural tonal palette.")],
    "grey": [("black trousers", "A monochrome pairing looks sleek."), ("blue denim", "Blue adds color while staying versatile."), ("burgundy / wine trousers", "A deeper accent adds personality.")],
    "beige": [("white trousers", "A light tonal palette feels elevated."), ("navy chinos", "Navy adds definition to beige."), ("dark brown trousers", "A tonal earth palette feels intentional.")],
    "purple": [("black trousers", "Black lets purple remain the focal point."), ("grey trousers", "Grey is a balanced neutral partner."), ("light denim", "Light denim makes the look more relaxed.")],
    "orange": [("navy trousers", "Navy offsets orange with a cool contrast."), ("cream chinos", "Cream keeps the look warm and understated."), ("dark denim", "Dark denim makes a practical casual pairing.")],
}


def recommend_looks(garment_path: str, occasion: str, style: str, budget: str, fit: str):
    info = inspect_garment(garment_path)
    color = info["color"]
    pairings = PAIRS.get(color, PAIRS["grey"])
    if occasion == "Formal / Work":
        labels = ["Polished office look", "Modern business casual", "Minimal formal look"]
        notes = ["Keep accessories minimal; add clean leather shoes.", "Layer with a structured blazer if appropriate.", "Choose tailored proportions and a restrained watch."]
    elif occasion == "Party / Evening":
        labels = ["Evening statement", "Smart night-out", "Minimal party look"]
        notes = ["Add one statement accessory, not several.", "Use a clean jacket layer and sharper footwear.", "Keep the silhouette streamlined."]
    elif occasion == "Wedding / Festive":
        labels = ["Festive refined", "Elevated celebration", "Classic occasion look"]
        notes = ["Add a subtle metallic or textured accessory.", "Choose richer fabrics and polished footwear.", "Keep the color story coordinated."]
    else:
        labels = ["Everyday effortless", "Smart-casual edit", "Relaxed weekend"]
        notes = ["Keep the fit comfortable and the shoes simple.", "Add a clean overshirt or lightweight layer.", "Use casual footwear and minimal accessories."]
    style_note = {
        "Minimal": "Prioritize clean lines, fewer colors, and simple accessories.",
        "Streetwear": "Try relaxed proportions, sneakers, and one layered piece.",
        "Smart casual": "Balance one structured piece with a relaxed basic.",
        "Classic": "Choose timeless cuts and understated accessories.",
        "Trend-led": "Use one current accent while keeping the rest balanced.",
    }.get(style, "Keep the outfit balanced and comfortable.")
    budget_note = {"Under ₹1,500": "Prioritize versatile basics and rewearable pieces.", "₹1,500–₹5,000": "Invest in one quality pairing piece and keep accessories simple.", "₹5,000+": "Consider better fabric, tailoring, and a durable statement piece."}.get(budget, "Choose pieces that work across multiple outfits.")
    fit_note = {"Regular": "A balanced regular fit will keep the proportions versatile.", "Relaxed": "A relaxed fit works best when the other piece is cleaner or more structured.", "Slim": "Keep the silhouette streamlined without making movement restrictive."}.get(fit, "Choose a comfortable fit.")
    cards = []
    for i, (bottom, why) in enumerate(pairings):
        cards.append({"title": labels[i], "pairing": bottom, "why": why, "tip": notes[i]})
    summary = (
        f"### Your fashion brief\n"
        f"- **Detected garment color:** {color.title()}\n"
        f"- **Occasion:** {occasion} · **Style:** {style}\n"
        f"- **Budget:** {budget} · **Fit preference:** {fit}\n\n"
        f"**Stylist's direction:** {style_note} {budget_note} {fit_note}\n\n"
        "### Three personalized outfit directions\n"
    )
    for i, c in enumerate(cards, 1):
        summary += f"**{i}. {c['title']}**\n\nPair it with **{c['pairing']}**. {c['why']} {c['tip']}\n\n"
    summary += "*These are styling suggestions based on the garment's visible dominant color and your preferences—not a body or gender classification.*"
    choices = [c[0] for c in pairings]
    return summary, gr.Dropdown(choices=choices, value=choices[0], interactive=True), f"Detected dominant color: **{color.title()}**"
