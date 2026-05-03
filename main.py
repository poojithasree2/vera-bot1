import logging
import random
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("smartfoodbot")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="SmartFoodBot", version="1.0")

# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------
# Schema per user:
# {
#   "budget": str | None,
#   "taste": str | None,
#   "mood": str | None,
#   "cuisine": str | None,
#   "last_query": str,
#   "timestamp": str,
#   "extra": dict,          # raw context fields from /v1/context
# }
user_store: dict[str, dict] = {}


def get_user(user_id: str) -> dict:
    if user_id not in user_store:
        user_store[user_id] = {
            "budget": None,
            "taste": None,
            "mood": None,
            "cuisine": None,
            "last_query": "",
            "timestamp": "",
            "extra": {},
        }
    return user_store[user_id]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class ContextRequest(BaseModel):
    user_id: str
    context: dict[str, Any] = {}


class TickRequest(BaseModel):
    user_id: str | None = None
    model_config = {"extra": "allow"}


class ReplyRequest(BaseModel):
    user_id: str
    message: str


# ---------------------------------------------------------------------------
# NLP helpers — rule-based intent & entity extraction
# ---------------------------------------------------------------------------
BUDGET_KEYWORDS = {
    "cheap": "cheap", "budget": "cheap", "affordable": "cheap",
    "inexpensive": "cheap", "low cost": "cheap", "economical": "cheap",
    "moderate": "moderate", "mid-range": "moderate", "reasonable": "moderate",
    "expensive": "expensive", "premium": "expensive", "luxury": "expensive",
    "high end": "expensive", "splurge": "expensive",
}

TASTE_KEYWORDS = {
    "spicy": "spicy", "hot": "spicy", "fiery": "spicy", "chili": "spicy",
    "sweet": "sweet", "sugary": "sweet", "dessert": "sweet",
    "salty": "salty", "savory": "savory",
    "sour": "sour", "tangy": "sour",
    "bitter": "bitter",
    "mild": "mild", "non-spicy": "mild", "not spicy": "mild",
    "crispy": "crispy", "crunchy": "crispy",
    "healthy": "healthy", "light": "healthy", "salad": "healthy",
}

MOOD_KEYWORDS = {
    "sad": "sad", "unhappy": "sad", "down": "sad", "depressed": "sad",
    "happy": "happy", "excited": "happy", "great": "happy", "celebrate": "happy",
    "tired": "tired", "exhausted": "tired", "sleepy": "tired", "lazy": "tired",
    "stressed": "stressed", "anxious": "stressed", "nervous": "stressed",
    "hungry": "hungry", "starving": "hungry", "famished": "hungry",
    "bored": "bored",
}

CUISINE_KEYWORDS = {
    "italian": "Italian", "pizza": "Italian", "pasta": "Italian",
    "chinese": "Chinese", "dim sum": "Chinese", "noodles": "Chinese",
    "indian": "Indian", "biryani": "Indian", "curry": "Indian",
    "mexican": "Mexican", "tacos": "Mexican", "burrito": "Mexican",
    "japanese": "Japanese", "sushi": "Japanese", "ramen": "Japanese",
    "thai": "Thai", "pad thai": "Thai",
    "american": "American", "burger": "American", "bbq": "American",
    "mediterranean": "Mediterranean", "falafel": "Mediterranean",
    "korean": "Korean", "kbbq": "Korean",
    "fast food": "Fast Food", "street food": "Street Food",
}

GREETING_WORDS = {"hi", "hello", "hey", "howdy", "sup", "yo", "greetings", "hiya", "good morning", "good evening", "good afternoon"}

FOOD_SEARCH_PHRASES = {
    "recommend", "suggest", "what should", "what can", "find me",
    "looking for", "want to eat", "want something", "craving", "order",
    "near me", "best place", "where to eat", "hungry",
}


def _lower(text: str) -> str:
    return text.lower()


def detect_budget(text: str) -> str | None:
    t = _lower(text)
    for kw, val in BUDGET_KEYWORDS.items():
        if kw in t:
            return val
    return None


def detect_taste(text: str) -> str | None:
    t = _lower(text)
    for kw, val in TASTE_KEYWORDS.items():
        if kw in t:
            return val
    return None


def detect_mood(text: str) -> str | None:
    t = _lower(text)
    for kw, val in MOOD_KEYWORDS.items():
        if kw in t:
            return val
    return None


def detect_cuisine(text: str) -> str | None:
    t = _lower(text)
    for kw, val in CUISINE_KEYWORDS.items():
        if kw in t:
            return val
    return None


def is_greeting(text: str) -> bool:
    words = set(_lower(text).split())
    return bool(words & GREETING_WORDS)


def is_food_search(text: str) -> bool:
    t = _lower(text)
    return any(phrase in t for phrase in FOOD_SEARCH_PHRASES)


def detect_intent(text: str) -> str:
    if is_greeting(text):
        return "greeting"
    if detect_budget(text) and not is_food_search(text):
        return "budget_preference"
    if detect_taste(text) and not is_food_search(text):
        return "taste_preference"
    if detect_mood(text):
        return "mood_query"
    if is_food_search(text) or detect_cuisine(text):
        return "food_search"
    return "unknown"


# ---------------------------------------------------------------------------
# Food suggestions database
# ---------------------------------------------------------------------------
SUGGESTIONS: dict[str, dict[str, list[str]]] = {
    "cheap": {
        "spicy":   ["Chili cheese fries 🌶️", "Spicy ramen ($8) 🍜", "Street-style tacos 🌮", "Peri-peri chicken wrap 🔥"],
        "sweet":   ["Churros with chocolate sauce 🍫", "Banana pancakes 🍌", "Sweet crepes ($5) 🥞"],
        "healthy": ["Veggie Buddha bowl ($7) 🥗", "Fruit smoothie bowl 🍓", "Lentil soup 🫙"],
        "default": ["Egg fried rice ($5) 🍳", "Falafel wrap 🥙", "Margherita pizza slice 🍕", "Veggie burger ($6) 🍔"],
    },
    "moderate": {
        "spicy":   ["Spicy Thai green curry 🍛", "Nashville hot chicken sandwich 🔥", "Szechuan mapo tofu 🌶️"],
        "sweet":   ["Belgian waffle stack 🧇", "Honey walnut shrimp 🍤", "Matcha lava cake 🍵"],
        "healthy": ["Grilled salmon salad 🥗", "Quinoa grain bowl 🌾", "Avocado toast with poached egg 🥑"],
        "default": ["Butter chicken with naan 🍛", "Pasta carbonara 🍝", "Korean bibimbap 🍚", "Fish and chips 🐟"],
    },
    "expensive": {
        "spicy":   ["Wagyu beef chili 🥩", "Lobster with sriracha butter 🦞", "Black truffle spicy pasta 🍝"],
        "sweet":   ["Crème brûlée 🍮", "Gold-leaf tiramisu ✨", "Artisan chocolate fondue 🍫"],
        "healthy": ["Bluefin tuna poke bowl 🐟", "Organic beet salad with burrata 🥗", "Cold-pressed juice cleanse 🥤"],
        "default": ["Wagyu ribeye steak 🥩", "Truffle risotto 🍄", "Omakase sushi platter 🍣", "Pan-seared duck breast 🦆"],
    },
}

MOOD_FOOD_MAP: dict[str, list[str]] = {
    "sad":      ["Mac & cheese 🧀 — comfort in every bite", "Warm chocolate brownie 🍫", "Hot ramen 🍜 to lift your spirits"],
    "happy":    ["Celebration cake slice 🎂", "Sushi platter 🍣", "Loaded nachos 🎉"],
    "tired":    ["Energy smoothie bowl 🍓", "Matcha latte + croissant ☕", "Power protein bowl 💪"],
    "stressed": ["Dark chocolate 🍫 — proven stress-buster", "Chamomile tea & toast 🍵", "Hearty lentil soup 🫙"],
    "hungry":   ["Big breakfast platter 🍳🥓", "Double cheeseburger 🍔", "XL burrito bowl 🌯"],
    "bored":    ["Mystery tasting menu 🎲", "Build-your-own pizza 🍕", "Korean BBQ at your table 🔥"],
}

CUISINE_PICKS: dict[str, list[str]] = {
    "Italian":        ["Spaghetti aglio e olio 🍝", "Wood-fired Margherita pizza 🍕", "Tiramisu 🍮"],
    "Chinese":        ["Dim sum basket 🥟", "Beef chow mein 🍜", "General Tso's chicken 🍗"],
    "Indian":         ["Chicken biryani 🍛", "Palak paneer + naan 🫓", "Mango lassi 🥭"],
    "Mexican":        ["Street tacos al pastor 🌮", "Guacamole + chips 🥑", "Burrito bowl 🌯"],
    "Japanese":       ["Salmon sashimi 🍣", "Tonkotsu ramen 🍜", "Matcha mochi 🍡"],
    "Thai":           ["Pad Thai 🍜", "Green curry with jasmine rice 🍛", "Mango sticky rice 🥭"],
    "American":       ["BBQ pulled pork sandwich 🍖", "Classic cheeseburger 🍔", "Loaded fries 🍟"],
    "Mediterranean":  ["Falafel wrap 🥙", "Hummus platter 🫘", "Greek salad 🥗"],
    "Korean":         ["Korean BBQ 🥩", "Bibimbap 🍚", "Tteokbokki 🌶️"],
    "Fast Food":      ["Classic combo meal 🍔🍟", "Crispy chicken sandwich 🐔", "Milkshake 🥤"],
    "Street Food":    ["Pani puri 🫙", "Bánh mì 🥖", "Elote (Mexican street corn) 🌽"],
}


def pick_suggestions(budget: str | None, taste: str | None, mood: str | None, cuisine: str | None) -> list[str]:
    if cuisine and cuisine in CUISINE_PICKS:
        return random.sample(CUISINE_PICKS[cuisine], min(3, len(CUISINE_PICKS[cuisine])))

    if mood and mood in MOOD_FOOD_MAP:
        base = MOOD_FOOD_MAP[mood]
        return random.sample(base, min(3, len(base)))

    b = budget or "moderate"
    bucket = SUGGESTIONS.get(b, SUGGESTIONS["moderate"])

    if taste and taste in bucket:
        picks = bucket[taste]
    else:
        picks = bucket["default"]

    return random.sample(picks, min(3, len(picks)))


# ---------------------------------------------------------------------------
# Response generators
# ---------------------------------------------------------------------------
GREETING_RESPONSES = [
    "Hey there! 👋 I'm SmartFoodBot — your personal food guide. What are you craving today?",
    "Hello! 😊 Ready to find you something delicious. Tell me — what's your mood or cuisine of choice?",
    "Hi! 🍽️ Great to see you! Are you looking for something quick and cheap, or a special dining experience?",
    "Hey! I'm here to help you eat well. 🌟 What kind of food are you in the mood for?",
    "Hiya! 👋 Hungry? Let's find you the perfect meal. What are you feeling — spicy, sweet, or something else?",
]

UNKNOWN_RESPONSES = [
    "Hmm, I'm not quite sure what you mean, but I'm here to help! 🍽️ What are you craving right now?",
    "I didn't quite catch that, but no worries! Tell me — are you looking for food recommendations?",
    "Not sure I follow, but I'm your food expert! 😄 What cuisine or mood are you feeling?",
    "Let me refocus — I'm best at helping you find amazing food! What would you like to eat? 🍴",
]


def build_reply(user: dict, message: str) -> str:
    intent = detect_intent(message)

    # Extract entities from current message
    budget  = detect_budget(message)
    taste   = detect_taste(message)
    mood    = detect_mood(message)
    cuisine = detect_cuisine(message)

    # Update user context with new signals
    if budget:
        user["budget"] = budget
    if taste:
        user["taste"] = taste
    if mood:
        user["mood"] = mood
    if cuisine:
        user["cuisine"] = cuisine

    user["last_query"] = message
    user["timestamp"] = now_iso()

    # Read (possibly updated) context
    ctx_budget  = user["budget"]
    ctx_taste   = user["taste"]
    ctx_mood    = user["mood"]
    ctx_cuisine = user["cuisine"]

    # --- Greeting ---
    if intent == "greeting":
        return random.choice(GREETING_RESPONSES)

    # --- Budget preference acknowledged ---
    if intent == "budget_preference" and budget:
        label = {"cheap": "budget-friendly 💰", "moderate": "mid-range 🍽️", "expensive": "premium ✨"}[budget]
        follow = ""
        if ctx_taste:
            follow = f" And I remember you like {ctx_taste} food — I'll keep that in mind!"
        return (
            f"Got it! You prefer {label} options.{follow} "
            f"Want me to suggest something now, or tell me more about what you're craving? 😊"
        )

    # --- Taste preference acknowledged ---
    if intent == "taste_preference" and taste:
        follow = ""
        if ctx_budget:
            follow = f" Combined with your {ctx_budget} budget, I've got great options ready!"
        return (
            f"Yum! {taste.capitalize()} food it is 🔥{follow} "
            f"Ready to see suggestions, or anything else to add?"
        )

    # --- Mood-based ---
    if intent == "mood_query" and mood:
        picks = pick_suggestions(ctx_budget, ctx_taste, mood, ctx_cuisine)
        suggestions_str = "\n  • " + "\n  • ".join(picks)
        mood_msg = {
            "sad":      "Comfort food coming right up 🤗",
            "happy":    "Let's celebrate with great food! 🎉",
            "tired":    "Something energizing for you 💪",
            "stressed": "Food that'll calm your soul 😌",
            "hungry":   "You're famished — let's fix that fast! ⚡",
            "bored":    "Time to try something exciting! 🎲",
        }.get(mood, "Here's what I'd suggest 🍽️")
        return f"{mood_msg} Based on how you're feeling, try:{suggestions_str}\n\nWant to filter by budget or cuisine? Just say the word!"

    # --- Food search (with full context combo) ---
    if intent == "food_search" or cuisine:
        picks = pick_suggestions(ctx_budget, ctx_taste, ctx_mood, ctx_cuisine)
        suggestions_str = "\n  • " + "\n  • ".join(picks)

        ctx_parts = []
        if ctx_cuisine:
            ctx_parts.append(ctx_cuisine)
        if ctx_taste:
            ctx_parts.append(f"{ctx_taste} flavors")
        if ctx_budget:
            ctx_parts.append(f"{ctx_budget} budget")
        if ctx_mood:
            ctx_parts.append(f"{ctx_mood} mood")

        context_note = (
            f"Based on your preferences ({', '.join(ctx_parts)}), here are my top picks:"
            if ctx_parts else "Here are some great options for you:"
        )

        styles = [
            f"🍽️ {context_note}{suggestions_str}\n\nWant more options or a different category?",
            f"Great choice! {context_note}{suggestions_str}\n\nLet me know if you want to adjust your preferences!",
            f"I've got you covered! {context_note}{suggestions_str}\n\nShall I narrow it down further?",
            f"Here's what I'd recommend! {context_note}{suggestions_str}\n\nHungry for more choices? Just ask!",
            f"Ooh, I have just the thing! {context_note}{suggestions_str}\n\nWant me to factor in delivery time or dietary needs?",
        ]
        return random.choice(styles)

    # --- Fallback unknown ---
    return random.choice(UNKNOWN_RESPONSES)


# ---------------------------------------------------------------------------
# Exception handler
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "An unexpected error occurred. Please try again."},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/v1/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/v1/metadata")
async def metadata():
    return {
        "name": "SmartFoodBot",
        "version": "1.0",
        "description": "Context-aware AI food assistant that provides personalized recommendations",
    }


@app.post("/v1/context")
async def store_context(req: ContextRequest):
    user = get_user(req.user_id)
    # Merge provided context into user profile
    ctx = req.context
    if "budget" in ctx:
        user["budget"] = ctx["budget"]
    if "taste" in ctx:
        user["taste"] = ctx["taste"]
    if "mood" in ctx:
        user["mood"] = ctx["mood"]
    if "cuisine" in ctx:
        user["cuisine"] = ctx["cuisine"]
    # Store any extra fields
    user["extra"].update({k: v for k, v in ctx.items() if k not in ("budget", "taste", "mood", "cuisine")})
    user["timestamp"] = now_iso()
    logger.info(f"Context stored for user={req.user_id}: {ctx}")
    return {"status": "context stored"}


@app.post("/v1/tick")
async def tick(req: TickRequest):
    if req.user_id:
        user = get_user(req.user_id)
        user["timestamp"] = now_iso()
        logger.info(f"Tick processed for user={req.user_id}")
    else:
        logger.info("Tick processed (no user_id)")
    return {"status": "tick processed"}


@app.post("/v1/reply")
async def reply(req: ReplyRequest):
    user = get_user(req.user_id)
    logger.info(f"Reply request user={req.user_id} message={req.message!r}")
    response_text = build_reply(user, req.message)
    logger.info(f"Reply sent user={req.user_id} reply={response_text!r}")
    return {"reply": response_text}
