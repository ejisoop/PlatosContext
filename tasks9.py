"""9 ICL tasks for the transfer experiment: 5 noun tasks (from data.py) + capital, antonym, past_tense, french.
Each task is capped at 60 items (fixed seed) so tasks are weighted equally."""
import random

from data import NOUNS, TASKS as NOUN_TASKS

CAPITALS = dict(
    France="Paris", Germany="Berlin", Italy="Rome", Spain="Madrid", Japan="Tokyo", China="Beijing",
    Russia="Moscow", Egypt="Cairo", Greece="Athens", Portugal="Lisbon", Poland="Warsaw", Austria="Vienna",
    Hungary="Budapest", Sweden="Stockholm", Norway="Oslo", Finland="Helsinki", Denmark="Copenhagen",
    Ireland="Dublin", Belgium="Brussels", Netherlands="Amsterdam", Thailand="Bangkok", Vietnam="Hanoi",
    Indonesia="Jakarta", Philippines="Manila", Kenya="Nairobi", Ethiopia="Addis Ababa", Peru="Lima",
    Chile="Santiago", Argentina="Buenos Aires", Colombia="Bogotá", Venezuela="Caracas", Cuba="Havana",
    Canada="Ottawa", Iran="Tehran", Iraq="Baghdad", Syria="Damascus", Lebanon="Beirut", Turkey="Ankara",
    Ukraine="Kyiv", Romania="Bucharest", Bulgaria="Sofia", Serbia="Belgrade", Croatia="Zagreb",
    Afghanistan="Kabul", Pakistan="Islamabad", India="New Delhi", Nepal="Kathmandu", Bangladesh="Dhaka",
    Mongolia="Ulaanbaatar", Australia="Canberra", Morocco="Rabat", Nigeria="Abuja", Ghana="Accra",
    Senegal="Dakar", Qatar="Doha", Jordan="Amman", Iceland="Reykjavik", Estonia="Tallinn", Latvia="Riga",
    Lithuania="Vilnius", Uganda="Kampala",
)
ANTONYMS = dict(
    hot="cold", big="small", fast="slow", happy="sad", good="bad", tall="short", rich="poor",
    strong="weak", old="young", early="late", open="closed", full="empty", hard="soft", high="low",
    wet="dry", loud="quiet", thick="thin", heavy="light", clean="dirty", cheap="expensive", deep="shallow",
    wide="narrow", true="false", alive="dead", safe="dangerous", sweet="sour", smooth="rough", love="hate",
    up="down", left="right", inside="outside", before="after", push="pull", win="lose", buy="sell",
    begin="end", accept="reject", remember="forget", give="take", arrive="leave", always="never",
    more="less", first="last", north="south", east="west", black="white", sharp="dull", near="far",
    polite="rude", simple="complex", major="minor", maximum="minimum", positive="negative",
    public="private", increase="decrease", ancient="modern", entrance="exit", victory="defeat",
    guilty="innocent", top="bottom",
)
PAST = dict(
    go="went", see="saw", eat="ate", run="ran", take="took", give="gave", write="wrote", speak="spoke",
    drink="drank", sing="sang", swim="swam", begin="began", come="came", know="knew", think="thought",
    buy="bought", bring="brought", catch="caught", teach="taught", fight="fought", sell="sold",
    tell="told", find="found", make="made", say="said", pay="paid", sleep="slept", keep="kept",
    feel="felt", leave="left", meet="met", send="sent", build="built", spend="spent", lose="lost",
    hold="held", stand="stood", fall="fell", ride="rode", drive="drove", break_="broke", choose="chose",
    wear="wore", forget="forgot", sit="sat", win="won", hear="heard", walk="walked", play="played",
    jump="jumped", talk="talked", cook="cooked", call="called", help="helped", watch="watched",
    dance="danced", smile="smiled", carry="carried", study="studied", stop="stopped", plan="planned",
)
PAST = {k.rstrip("_"): v for k, v in PAST.items()}

FRENCH = dict(
    dog="chien", cat="chat", house="maison", book="livre", tree="arbre", car="voiture", apple="pomme",
    bird="oiseau", horse="cheval", fish="poisson", chair="chaise", door="porte", window="fenêtre",
    bed="lit", flower="fleur", moon="lune", star="étoile", river="rivière", mountain="montagne",
    city="ville", street="rue", school="école", friend="ami", king="roi", queen="reine", child="enfant",
    woman="femme", man="homme", hand="main", foot="pied", head="tête", heart="cœur", mouth="bouche",
    nose="nez", ear="oreille", egg="œuf", lemon="citron", garden="jardin", forest="forêt", island="île",
    beach="plage", lake="lac", cloud="nuage", stone="pierre", boat="bateau", bridge="pont",
    church="église", kitchen="cuisine", wall="mur", key="clé", box="boîte", bag="sac",
    shoe="chaussure", shirt="chemise", hat="chapeau", dress="robe", clock="horloge", pen="stylo",
    song="chanson", game="jeu", cow="vache", pig="cochon", sheep="mouton", duck="canard",
    mouse="souris", rabbit="lapin", bear="ours", wolf="loup", snake="serpent", frog="grenouille",
    bee="abeille", butterfly="papillon", night="nuit", day="jour", week="semaine", word="mot",
    country="pays", war="guerre", dream="rêve", tooth="dent", knife="couteau", spoon="cuillère",
    fork="fourchette", cup="tasse", bottle="bouteille", mirror="miroir", sister="sœur",
    brother="frère", mother="mère", father="père", son="fils", uncle="oncle", aunt="tante", boy="garçon",
)

CAP = 60


def build_tasks(seed=0):
    """-> dict task -> list of (input, answer)"""
    r = random.Random(seed)
    nouns = sorted(NOUNS)
    out = {}
    for t, f in NOUN_TASKS.items():
        items = r.sample(nouns, CAP)
        out[t] = [(w, f(w)) for w in items]
    for t, d in [("capital", CAPITALS), ("antonym", ANTONYMS), ("past_tense", PAST), ("french", FRENCH)]:
        keys = sorted(d)
        out[t] = [(k, d[k]) for k in r.sample(keys, min(CAP, len(keys)))]
    return out


if __name__ == "__main__":
    T = build_tasks()
    for t, items in T.items():
        print(f"{t:13s} {len(items):3d}  {items[:3]}")
