"""Shared-input ICL tasks: the same nouns go through 5 different functions.

With k=0 the prompt ("dog ->") is identical for every task, so only the
in-context demonstrations tell the model which function to compute.
"""
import random

# Countable nouns -> Spanish. Avoid mass nouns (plural task) and cognates
# identical to the English word (translation would be a copy).
NOUNS = {
    "dog": "perro", "cat": "gato", "house": "casa", "book": "libro", "tree": "árbol",
    "car": "coche", "apple": "manzana", "bird": "pájaro", "horse": "caballo", "fish": "pez",
    "table": "mesa", "chair": "silla", "door": "puerta", "window": "ventana", "bed": "cama",
    "flower": "flor", "moon": "luna", "star": "estrella", "river": "río", "mountain": "montaña",
    "city": "ciudad", "street": "calle", "school": "escuela", "friend": "amigo", "teacher": "maestro",
    "king": "rey", "queen": "reina", "child": "niño", "woman": "mujer", "man": "hombre",
    "hand": "mano", "foot": "pie", "head": "cabeza", "eye": "ojo", "heart": "corazón",
    "mouth": "boca", "nose": "nariz", "ear": "oreja", "egg": "huevo", "orange": "naranja",
    "banana": "plátano", "lemon": "limón", "grape": "uva", "potato": "patata", "tomato": "tomate",
    "onion": "cebolla", "garden": "jardín", "forest": "bosque", "island": "isla", "beach": "playa",
    "lake": "lago", "cloud": "nube", "stone": "piedra", "ship": "barco", "train": "tren",
    "plane": "avión", "bicycle": "bicicleta", "road": "camino", "bridge": "puente", "church": "iglesia",
    "kitchen": "cocina", "room": "habitación", "wall": "pared", "roof": "techo", "key": "llave",
    "box": "caja", "bag": "bolsa", "shoe": "zapato", "shirt": "camisa", "hat": "sombrero",
    "dress": "vestido", "ring": "anillo", "clock": "reloj", "phone": "teléfono", "letter": "carta",
    "pen": "bolígrafo", "song": "canción", "game": "juego", "ball": "pelota", "toy": "juguete",
    "cow": "vaca", "pig": "cerdo", "sheep": "oveja", "chicken": "pollo", "duck": "pato",
    "mouse": "ratón", "rabbit": "conejo", "lion": "león", "tiger": "tigre", "bear": "oso",
    "wolf": "lobo", "snake": "serpiente", "frog": "rana", "bee": "abeja", "ant": "hormiga",
    "butterfly": "mariposa", "spider": "araña", "night": "noche", "day": "día", "week": "semana",
    "month": "mes", "year": "año", "hour": "hora", "word": "palabra", "name": "nombre",
    "number": "número", "village": "pueblo", "country": "país", "war": "guerra", "dream": "sueño",
    "body": "cuerpo", "bone": "hueso", "tooth": "diente", "knife": "cuchillo", "spoon": "cuchara",
    "fork": "tenedor", "plate": "plato", "cup": "taza", "glass": "vaso", "bottle": "botella",
    "candle": "vela", "lamp": "lámpara", "mirror": "espejo", "bell": "campana", "wheel": "rueda",
    "farmer": "granjero", "soldier": "soldado", "sister": "hermana", "brother": "hermano",
    "mother": "madre", "father": "padre", "daughter": "hija", "son": "hijo", "uncle": "tío",
    "aunt": "tía", "grandmother": "abuela", "baby": "bebé", "girl": "chica", "boy": "chico",
    "nurse": "enfermera", "cook": "cocinero", "thief": "ladrón", "prince": "príncipe", "leaf": "hoja",
    "seed": "semilla", "root": "raíz", "branch": "rama", "field": "campo", "hill": "colina",
    "valley": "valle", "cave": "cueva", "desert": "desierto", "storm": "tormenta", "wave": "ola",
    "shadow": "sombra", "voice": "voz", "cake": "pastel", "carrot": "zanahoria", "sword": "espada",
    "shield": "escudo", "castle": "castillo", "tower": "torre", "prison": "cárcel", "market": "mercado",
    "shop": "tienda", "bank": "banco", "library": "biblioteca", "office": "oficina", "museum": "museo",
    "theater": "teatro", "pillow": "almohada", "blanket": "manta", "towel": "toalla", "door_": None,
}
NOUNS = {k: v for k, v in NOUNS.items() if v is not None}

IRREGULAR = {
    "foot": "feet", "child": "children", "woman": "women", "man": "men", "mouse": "mice",
    "tooth": "teeth", "knife": "knives", "wolf": "wolves", "leaf": "leaves", "sheep": "sheep",
    "fish": "fish", "thief": "thieves", "potato": "potatoes", "tomato": "tomatoes",
}


def plural(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w.endswith(("s", "x", "ch", "sh")):
        return w + "es"
    if w.endswith("y") and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


TASKS = {
    "first_letter": lambda w: w[0],
    "last_letter": lambda w: w[-1],
    "uppercase": lambda w: w.upper(),
    "plural": plural,
    "spanish": lambda w: NOUNS[w],
}

KS = [0, 1, 2, 4, 8, 16]
KMAX = max(KS)


def build_prompts(seed=0):
    """Return list of dicts: task, cond, k, qi, query, answer, prompt.

    Demos are nested across k (first k of a fixed per-(task,query) sample),
    identical for every model. cond='shuf' keeps demo inputs but assigns
    each demo the answer of a different demo (a derangement), so length and
    format match while the input->output mapping is broken.
    """
    words = sorted(NOUNS)
    out = []
    for task, f in TASKS.items():
        for qi, q in enumerate(words):
            rng = random.Random(f"{seed}-{task}-{qi}")
            others = [w for w in words if w != q]
            demos = rng.sample(others, KMAX)
            # derangement of demo answers (for k=1, borrow an answer from a non-demo word)
            extra = rng.choice([w for w in others if w not in demos])
            for k in KS:
                conds = ["true"] if k == 0 else ["true", "shuf"]
                for cond in conds:
                    d_in = demos[:k]
                    if cond == "true":
                        d_out = [f(w) for w in d_in]
                    elif k == 1:
                        d_out = [f(extra)]
                    else:
                        d_out = [f(w) for w in d_in[1:] + d_in[:1]]  # cyclic shift: no fixed points
                    lines = [f"{a} -> {b}" for a, b in zip(d_in, d_out)] + [f"{q} ->"]
                    out.append(dict(task=task, cond=cond, k=k, qi=qi, query=q,
                                    answer=f(q), prompt="\n".join(lines)))
    return out


if __name__ == "__main__":
    P = build_prompts()
    print(len(NOUNS), "nouns,", len(P), "prompts")
    for p in P[:3] + [x for x in P if x["k"] == 4][:2]:
        print("----", p["task"], p["cond"], p["k"], "->", repr(p["answer"]))
        print(p["prompt"])
