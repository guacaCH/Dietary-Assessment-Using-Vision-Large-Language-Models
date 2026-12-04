Open-set-Auswertung Qwen3.8-27B / Job 19704328

Die Auswertung der 40 hochgeladenen Antworten ist durchgeführt.
results/baseline und results/cot enthalten jeweils:
- bewertung_mahlzeiten.csv: alle Referenzen, Antworten, Treffer/Fehler und Originalantwort
- bewertung_lebensmittel.csv: Bewertung pro Referenzlebensmittel mit Begründung
- bewertung_vorhersagen.csv: jede einzelne Listenposition mit TP-/FP-Kennzeichnung
- kennzahlen.json: Kennzahlen, Quelldatei-Hashes, alternative Lasagne-Bewertung
- bewertungsregeln_und_zuordnungen.json: nachvollziehbare manuelle Zuordnungen

ERGEBNISSE
Baseline: 44 Referenzen, 48 Vorhersagen, 24 TP, 24 FP, 20 FN.
Precision 50.0%, Recall 54.5%, F1 52.2%, 7/20 Mahlzeiten vollständig richtig.
7 Referenzen zu allgemein beschrieben, 13 falsch/nicht erkannt.
CoT: 44 Referenzen, 48 Vorhersagen, 26 TP, 22 FP, 18 FN.
Precision 54.2%, Recall 59.1%, F1 56.5%, 7/20 Mahlzeiten vollständig richtig.
4 Referenzen zu allgemein beschrieben, 14 falsch/nicht erkannt.
Zu allgemeine Zuordnungen zählen in Precision/Recall/F1 als FP und FN, nicht als Treffer.
Vollständig richtig: alle Referenzen getroffen und keine zusätzlichen Vorhersagen.

REGELN UND GRENZEN
Grundlage: bestehende evaluate_recognition.py/evaluate_open_cot.py aus dem hochgeladenen
Skriptarchiv. Bisherige Regeln bleiben erhalten: Synonyme/Schnittformen, bread roll,
donut ohne Glasurangabe, patty für Hamburger, macaroni für Pasta. Keine automatische
Bewertung allein durch Wortähnlichkeit. Keine Bildneubeurteilung: Vergleich mit Labels.
Neue konkrete Fälle werden offengelegt, nicht als bereits vereinbarte Regeln dargestellt:
- canned tuna -> Tuna: Kategorie korrekt, Konservierungsform nicht separat bewertet.
- lasagna -> Lasagna( with meat ): Kategorie korrekt, Fleischfüllung nicht bestätigt.
- berry pie -> Blueberry pie: zu allgemein, Beerenart unbestimmt.
- cheese -> Cheddar: zu allgemein, Käsesorte unbestimmt.
- bread -> bread roll: zu allgemein, Brötchen nicht benannt.
- chicken / chicken in gravy -> Chicken Curry: zu allgemein.
- einzelne Curry-Zutaten werden nicht zu einem vollständigen Gerichtstreffer kombiniert.
- chili con carne -> Stew (beef/pork): nicht als Synonym akzeptiert, anderes spezifisches Gericht.
- ham -> Pork Tenderloin, beef -> Pork Tenderloin, peanut -> Peanut Butter: falsch.
Doppelte Vorhersagen bleiben erhalten. MEAL01 Baseline nennt scrambled eggs zweimal;
nur eine Nennung trifft die Referenz, die zweite zählt als zusätzliche falsche Vorhersage.

Die neue Lasagne-Entscheidung ist diskutierbar. Deshalb zusätzlich in kennzahlen.json:
Wenn lasagna ohne Fleischangabe nur als zu allgemein zählt, ergeben sich:
Baseline TP23, P47.9%, R52.3%, F1 50.0%, 6/20 vollständige Mahlzeiten.
CoT TP25, P52.1%, R56.8%, F1 54.3%, 6/20 vollständige Mahlzeiten.
Diese Sensitivität ändert keine Originalantworten und ist nicht der Hauptscore.
Die zusätzlichen Regeln müssen für den finalen Modellvergleich mit dem Gemma-Team
abgestimmt und auf alle Modelle gleichermaßen angewendet werden. Auch die früheren
Skripte kennzeichnen die Regeln als Bewertungsvorschlag v1.

QUELLEN
Vorhersagen: qwen38_results_19704328.tar.gz, 01_Recognition_Open/baseline bzw. cot.
Referenzlabels: 03_Nutrition_Image/baseline/inputs_used.json im selben Archiv,
mit allen Referenzen aus dem Closed-set-Vergleichsexport abgeglichen (44 Labels).
Die Labels werden nur bei der Bewertung verwendet; Open-set-Inferenz hatte sie nicht.
Hash-Prüfung schützt gegen versehentliches Bewerten anderer/neuer Modellantworten.
Originalantworten werden nicht überschrieben.

AUF UBELIX SPEICHERN
Archiv nach ~/diabetes-food übertragen, dort entpacken:
  tar -xzf qwen38_open_evaluation_v1.tar.gz
Dann ausführen (nur Python-Standardbibliothek, keine GPU/Pandas nötig):
  python qwen38_open_evaluation_v1/evaluate_open.py
Das Skript verwendet standardmäßig:
  ~/diabetes-food/results/Qwen3.8-27B/19704328/01_Recognition_Open
und schreibt in baseline/evaluation_open_review_v1 und cot/evaluation_open_review_v1.
Bei Symlinks werden die Ergebnisse im zugehörigen Original-Laufordner gespeichert.
Eine Wiederholung überschreibt ausschließlich die gleichnamigen Auswertungsdateien.
Andere Ergebnisordner können über --root angegeben werden; die SHA256-Prüfung erwartet
aber genau die 40 bereits geprüften Antworten dieses Jobs.
