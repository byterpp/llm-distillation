"""What the generator is asked to write about. Held-out topics are never used for training."""

from __future__ import annotations

import random

TOPICS_PL = """kosmos;historia Polski;gotowanie;programowanie w Pythonie;sport;zdrowy sen;rośliny domowe;samochody;
oszczędzanie pieniędzy;podróże po Europie;elektronika;automatyka przemysłowa;zwierzęta;muzyka;filmy;książki;
pogoda i klimat;matematyka;fizyka;chemia w kuchni;biologia człowieka;sieci komputerowe;bezpieczeństwo w internecie;
remont mieszkania;rowery;góry;morze;rolnictwo;energia słoneczna;sztuczna inteligencja;gry planszowe;fotografia;
nauka języków;szukanie pracy;prawo jazdy;psy i koty;architektura;mosty;pociągi;lotnictwo;medycyna;ekologia;
ogród;kawa;pieczenie chleba;wędkarstwo;astronomia;roboty;druk 3D;historia starożytna""".replace("\n", "").split(";")

TOPICS_EN = """space exploration;world history;cooking;Python programming;football;healthy habits;houseplants;cars;
personal finance;travel;electronics;industrial automation;wildlife;music;movies;novels;weather;mathematics;physics;
chemistry;the human body;computer networks;online safety;home repair;cycling;mountains;oceans;farming;solar power;
machine learning;board games;photography;language learning;job interviews;driving;pets;architecture;bridges;trains;
aviation;medicine;recycling;gardening;coffee;bread baking;fishing;astronomy;robotics;3D printing;ancient Rome
""".replace("\n", "").split(";")

HELD_OUT_PL = ["żeglarstwo", "szachy", "wulkany", "pszczelarstwo", "teatr", "giełda", "taniec", "jaskinie"]
HELD_OUT_EN = ["sailing", "chess", "volcanoes", "beekeeping", "theatre", "stock markets", "dancing", "caves"]

ASK_PL = ["Napisz krótki artykuł na temat: {}.", "Wyjaśnij prostymi słowami temat: {}.",
          "Daj kilka praktycznych rad. Temat: {}.", "Jakie są najczęstsze błędy, gdy chodzi o {}?",
          "Napisz opowiadanie, w którym pojawia się {}.", "Zadaj i odpowiedz na trzy pytania. Temat: {}.",
          "Porównaj dwa różne podejścia. Temat: {}.", "Napisz e-mail do znajomego o tym, co nowego: {}.",
          "Wymień ciekawostki. Temat: {}.", "Ułóż plan nauki od zera. Temat: {}."]
ASK_EN = ["Write a short article about {}.", "Explain {} in simple words.", "Give some practical tips about {}.",
          "What are common mistakes with {}?", "Write a short story that involves {}.",
          "Ask and answer three questions about {}.", "Compare two approaches in {}.",
          "Write an email to a friend about {}.", "List interesting facts about {}.",
          "Make a beginner's study plan for {}."]
# Plain continuation, no chat template: keeps the student good at ordinary text too.
OPEN_PL = ["Wczoraj rano", "W dzisiejszych czasach", "Historia tego miejsca", "Aby dobrze zrozumieć",
           "Kiedy byłem mały,", "Naukowcy od dawna", "Na początku warto", "Nikt się nie spodziewał, że"]
OPEN_EN = ["Yesterday morning", "In recent years,", "The history of", "To understand this,", "When I was young,",
           "Scientists have long", "The first step is", "Nobody expected that"]


def jobs(held_out: bool, seed: int):
    """An endless stream of (kind, text): kind is "chat" or "raw"."""
    rng = random.Random(f"{seed}:{held_out}")
    pl, en = (HELD_OUT_PL, HELD_OUT_EN) if held_out else (TOPICS_PL, TOPICS_EN)
    while True:
        polish = rng.random() < 0.5
        topic = rng.choice(pl if polish else en)
        if rng.random() < 0.75:
            yield "chat", rng.choice(ASK_PL if polish else ASK_EN).format(topic)
        else:
            opening = rng.choice(OPEN_PL if polish else OPEN_EN)
            yield "raw", f"{topic.capitalize()}. {opening}"
