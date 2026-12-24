# llm-distillation

[English](README.md)

[![tests](https://github.com/byterpp/llm-distillation/actions/workflows/tests.yml/badge.svg)](https://github.com/byterpp/llm-distillation/actions/workflows/tests.yml)

Qwen3-0.6B z usuniętymi 8 albo 14 z 28 warstw, a potem nauczony na nowo zachowywać się jak oryginał. Mniejsze modele
mają ten sam format plików co oryginał, więc mój własny serwer
[tinfer](https://github.com/byterpp/llm-inference-engine) uruchamia je bez żadnych zmian.

Całość działa na jednej karcie graficznej w zwykłym komputerze (RTX 4070 SUPER, 12 GB), w czystym PyTorchu: bez
`transformers` i bez gotowej biblioteki do treningu.

![Zgodność następnego tokenu z nauczycielem](docs/quality.png)

## Wyniki

**Nauczyciel** to oryginalny model, **uczeń** to jeden z mniejszych. „Ten sam następny token” mówi, jak często
najbardziej prawdopodobny następny token ucznia jest taki sam jak u nauczyciela, na tekstach o tematach, których nie
było w treningu.

| model | warstwy | wagi | ten sam następny token | perplexity na prawdziwym tekście (im mniej, tym lepiej) | quiz EN | quiz PL | tokeny/s: 1 / 16 użytkowników |
|---|---|---|---|---|---|---|---|
| nauczyciel | 28 | 596 M | 100% | 13,5 | 23/25 | 13/25 | 228 / 2085 |
| usunięte warstwy, bez treningu | 20 | 470 M | 51% | 39,8 | 19/25 | 12/25 | 294 / 2791 |
| **po destylacji** | 20 | 470 M | **80%** | **22,1** | **23/25** | 12/25 | 294 / 2734 |
| usunięte warstwy, bez treningu | 14 | 376 M | 21% | 623 | 13/25 | 8/25 | 378 / 3678 |
| trening tylko na tekście (kontrola) | 14 | 376 M | 60% | 95,7 | 22/25 | 12/25 | 374 / 3622 |
| **po destylacji** | 14 | 376 M | **74%** | **40,4** | 20/25 | 10/25 | 370 / 3559 |

- **Samo usunięcie warstw psuje model.** Bez połowy warstw pisze bełkot.
- **Destylacja przywraca większość.** Przy 20 warstwach: 21% mniej wag, 31% więcej tokenów na sekundę przy 16
  użytkownikach i ten sam wynik w angielskim quizie, ale perplexity rośnie z 13,5 do 22,1.
- **Przy 14 warstwach** model ma 37% mniej wag, jest o 71% szybszy i wyraźnie gorszy.
- **Naśladowanie nauczyciela daje więcej niż samo czytanie tekstu**: 74% wobec 60%, perplexity 40 wobec 96, przy tym
  samym punkcie startu, tych samych danych i tej samej liczbie kroków.

**Ważne zastrzeżenia:**
- **Odpowiedzi są gorsze, niż sugeruje tabela.** Przy wybieraniu zawsze najbardziej prawdopodobnego tokenu uczniowie
  często powtarzają w kółko to samo zdanie. [`results/samples.md`](results/samples.md) zawiera odpowiedzi wszystkich
  modeli na sześć pytań, bez poprawek.
- **Quiz nie pokazuje, że destylacja uczy więcej.** Model uczony tylko na tekście wypadł lepiej niż destylowany
  (22 wobec 20 z 25 po angielsku). Przy 25 pytaniach na język różnica jednej czy dwóch odpowiedzi to przypadek. Model
  kontrolny uczył się też na tekście napisanym przez większy model, Qwen3-1.7B.
- **Polski jest słaby już u nauczyciela**: 13 z 25, gdy zgadywanie daje około 6.
- „Ten sam następny token” to miara bliska temu, co destylacja optymalizuje. Perplexity i quiz już nie.
- „Prawdziwy tekst” to opisy zainstalowanych pakietów Pythona: angielskie i techniczne.
- Jeden komputer, jeden trening na model, jedno ziarno losowe. Szybkość to mediana z 3 pomiarów na rozgrzanym silniku.

![Szybkość na silniku](docs/speed.png)

## Jak to działa

1. **Tekst do treningu.** Qwen3-1.7B, uruchomiony na tinferze, pisze 8 milionów tokenów po polsku i angielsku:
   odpowiedzi na prośby i dalsze ciągi rozpoczętych tekstów. Kolejne 290 tysięcy, na inne tematy, zostaje do pomiarów.
2. **Wybór warstw.** Po jednej, zawsze ta, bez której wynik nauczyciela zmienia się najmniej (dywergencja KL).
   Pierwsza warstwa zostaje. Najpierw wylatuje środek: wszystkie 8 warstw usuniętych u ucznia 20-warstwowego leży
   między 7 a 15.
3. **Destylacja.** Uczeń zaczyna jako kopia nauczyciela bez tych warstw. Każdy krok przyciąga go do
   - prawdopodobieństw następnego tokenu u nauczyciela (dywergencja KL),
   - stanu ukrytego tej warstwy nauczyciela, z której skopiowano daną warstwę ucznia (błąd kwadratowy względem
     wielkości).

   Osadzenia słów są zamrożone. 3000 kroków po 16 × 384 tokeny, AdamW, bf16, rozgrzewka i kosinus.
4. **Kontrola.** Ten sam start, dane i liczba kroków, ale tylko zwykły błąd przewidywania następnego tokenu, bez
   nauczyciela.
5. **Pomiary.** Zgodność z nauczycielem na odłożonych tematach, perplexity na prawdziwym tekście, quiz z 50 zdań do
   dokończenia z czterema możliwościami ([`distill/quiz.py`](distill/quiz.py)) i szybkość na tinferze.

![Usuwanie warstw](docs/layers.png)

![Poprawa w trakcie treningu](docs/training.png)

Dwie rzeczy sprawiają, że mieści się to w 12 GB: oceny wszystkich 151 936 tokenów są liczone po 512 pozycji naraz i
przeliczane ponownie w przejściu wstecz, a warstwy używają gradient checkpointing.

Na tej karcie pisanie tekstu trwa około półtorej godziny, a jeden trening od 35 minut (tylko tekst) do dwóch godzin
(20 warstw, przy innych programach używających karty).

## Uruchomienie

Potrzebne: Python 3.10+, PyTorch z CUDA oraz tinfer z wagami Qwen3-0.6B i Qwen3-1.7B (zob.
[jego README](https://github.com/byterpp/llm-inference-engine#quick-start)). Polecenia zakładają, że folder
`llm-inference-engine` leży obok tego.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ../llm-inference-engine
pip install -e ".[dev]"

python -m distill data                              # Qwen3-1.7B pisze tekst do treningu
python -m distill prune                             # wybiera warstwy, zapisuje models/pruned-20 i pruned-14
python -m distill train --layers 20
python -m distill train --layers 14
python -m distill train --layers 14 --mode text     # kontrola
python -m distill eval models/pruned-20 models/pruned-14 models/kd-20 models/kd-14 models/text-14
python -m distill charts

tinfer chat models/kd-20                            # rozmowa z uczniem
pytest
```

Testy używają maleńkiego losowego modelu, więc nie potrzebują wag ani karty graficznej.

## Ograniczenia

- Tylko Qwen3: kod modelu implementuje tę architekturę.
- Warstwy są usuwane, nie zwężane, a osadzenia (156 M wag) zostają, więc połowa warstw to nie połowa rozmiaru.
- Cały tekst do treningu pochodzi z modelu Qwen, nie od ludzi.
- Przerwany trening zaczyna się od początku.
- Porównywać należy wagi, nie rozmiary plików: oryginalny plik trzyma też drugą kopię osadzeń jako warstwę wyjściową.

## Licencja

MIT. Wagi Qwen3 są na licencji Apache 2.0 (Alibaba Cloud). W repozytorium nie ma ani wag, ani wygenerowanego tekstu.
