Qwen3.8-27B: verbleibende Nährwertversuche
Stand: 24.10.2026

UMFANG GEMÄSS AUFGABENBLATT
Abschnitt 3.2: Erkennung getrennt von Nährwertschätzung. Bei Bild-Nährwerten
werden korrekte Lebensmittelbezeichnungen gegeben, keine Referenzgewichte/-summen.
Abschnitt 3.3: Baseline, CoT, CoT+RAG; USDA-Einträge für Nährwertberechnungen.
Abschnitt 3.4: MAE/MAPE getrennt für kcal, Kohlenhydrate, Protein und Fett.
Erkennung und Bild-Nutrition Baseline/CoT liegen bereits im Lauf 19704328 vor.
Dieses Paket ergänzt genau vier Läufe:
- 03_Nutrition_Image/cot_rag: 20 Bilder
- 04_Nutrition_Text/baseline: 50 Fragen
- 04_Nutrition_Text/cot: 50 Fragen
- 04_Nutrition_Text/cot_rag: 50 Fragen
170 Antworten. Modell wird einmal geladen, Aufgaben nacheinander auf einer H100.
Die 50 tatsächlich gelieferten Fragen werden verwendet. Abschnitt 2 des Blatts
nennt ebenfalls 50; die Einleitung nennt abweichend 100. Keine 50 Fragen erfunden.
RAG wird hier entsprechend der Formulierung für Nährwertberechnungen eingesetzt.
Falls die Lehrperson zusätzlich Recognition+RAG beabsichtigt, muss dessen konkrete
Eingabe/Ausgabe geklärt werden; dieses Paket behauptet nicht, dies durchgeführt zu haben.

START AUF UBELIX
cd ~/diabetes-food
module load Python/3.11.3-GCCcore-12.3.0
tar -xzf qwen38_remaining_v1.tar.gz
.venv-qwen38/bin/python qwen38_remaining_v1/submit.py

submit.py prüft die Eingaben, erstellt eine getrennte Kopie der Skripte/Prompts,
bereitet Daten auf der CPU vor und reicht EINEN Slurm-Auftrag ein.
Kein neuer Modelldownload und keine Paketinstallation.
Nach 'Submitted batch job ...' kann die SSH-Verbindung beendet werden.
Warteschlange, Fehler und GPU-Laufzeit verhindern eine Garantie für eine feste Uhrzeit.
Vor dem Start wurden Syntax, Datenvorbereitung und Auswertung lokal getestet,
NICHT die neue Modellinferenz auf einer GPU. Diese erfolgt auf UBELIX.

ORDNER
results/Qwen3.8-27B/Ergaenzung_<UTC-Zeit>/
  00_status.json
  03_Nutrition_Image/cot_rag/
  04_Nutrition_Text/baseline/
  04_Nutrition_Text/cot/
  04_Nutrition_Text/cot_rag/

Jeder Versuchsordner enthält:
  antworten/        eine JSON je MEALxx oder Q001..Q050
  vergleich.csv     eine Zeile pro Bild/Frage, Referenz/Schätzung/Fehler je Nährwert
  kennzahlen.json   MAE/MAPE, gültige Fälle, JSON-Quote, ausgeschlossene Fälle
  _details/         Konfiguration, Quellen/Treffer und Fehleranalyse
Die gemeinsamen Eingaben, Referenzen, Quelleinträge, Versionen und Skripte liegen
im zentralen _details/-Ordner. Nur Referenzdateien werden vom Evaluator gelesen.
Das Modellskript liest nur inference_inputs.json und die RAG-Kandidaten.
Die neuen Ordner sind echte Ordner und können direkt heruntergeladen werden.
Die bisherige Serie 19704328 bleibt unverändert.
Letzter Auftrag/Pfad: qwen38_remaining_v1/last_submission.json
Logs: logs/qwen38-rest-<Job-ID>.out und .err
Status: squeue -j <Job-ID>
Abschluss: sacct -j <Job-ID> --format=JobID,State,ExitCode,Elapsed

PROMPTS UND VERGLEICHBARKEIT
protocol.json enthält die verbindlichen Prompts und Einstellungen vor dem Lauf.
CoT bleibt: Think step by step before producing your final answer.
Eingebauter Thinking-Modus in allen Bedingungen deaktiviert, wie in Serie 19704328.
Der Bild-Basisprompt ist wortgleich aus dem vorhandenen Baseline-Skript übernommen.
Text bekommt eine separate textgeeignete Vorlage, Originalfrage unverändert angehängt.
RAG ergänzt denselben Prompt um gefundene USDA-Werte pro 100 g.
Kein Finetuning, keine nachträgliche Promptoptimierung anhand der Ergebnisgüte.
BF16, SDPA, greedy decoding, 256 Ausgabetokens, modellnativer Bildprozessor wie zuvor.
JSON-only wird angefordert; es wird keine neue grammatikbeschränkte Decodierung
hinzugefügt. Jede rohe Antwort wird geprüft. Markdown-bereinigte Antworten zählen
als auslesbar, NICHT als direkt formatkonform. 00_status.json weist die rohe
JSON-Formaterfüllung gesondert aus. Ein erfolgreicher Batch-Lauf ist allein kein
Nachweis, dass alle Format-/Qualitätsanforderungen erfüllt wurden.

RAG UND QUELLEN
Original: FDC_USDA_subset.csv mit 140 Zeilen, 139 eindeutigen IDs.
Doppelter Pasta-Datensatz 2708357 hat identische Werte und wird einmal geführt.
Ergänzung: 10 relevante fehlende IDs aus offizieller USDA-API und ein per Namenssuche
gefundener Eintrag 'Pancakes, plain', FDC 2708304. Gesamt: 150 eindeutige Einträge.
Quellen, Werte, Abrufzeit und Herkunft: usda_supplement.json.
Offizielle Rohantworten inklusive des problematischen Popcorn-Eintrags nur zur
Dokumentation: usda_source_responses.json. Popcorn wird NICHT ins Modellkorpus übernommen.
API: https://fdc.nal.usda.gov/api-guide/
Öffentliches DEMO_KEY nur für den einmaligen Quellenabruf während der Vorbereitung;
auf UBELIX wird keinerlei API-Schlüssel oder Online-Zugriff benötigt.
Die Auswahl der Ergänzungen nutzt fehlende IDs aus Referenzmetadaten. Dies wird
transparent dokumentiert; sie enthält ausschließlich öffentliche Beschreibungen und
Nährwerte pro 100 g, keine portionsbezogenen Referenzantworten. Alle Fälle suchen
im SELBEN erweiterten Korpus über Namen, niemals über ihre jeweilige GT-FDC-ID.
Retrieval: Wortabdeckung, dann BM25; bis drei Treffer pro Lebensmittelbezeichnung.
Bild-Queries basieren ausschließlich auf den erlaubten korrekten Lebensmittellabels.
Text-Queries werden zwischen den in den Fragen vorhandenen Grammangaben getrennt.
Keine Referenz-Nährwertspalte fließt in die Suche ein.
Generische Schreibweisen/Synonyme stehen offen in common.py/ALIASES.
Die Treffer sind Kandidaten. Gleiche oder ähnliche Namen beweisen keine identische
Rezeptur. Gespeicherte Kandidaten beweisen auch nicht, welche Quelle das Modell
letztlich verwendet hat. Fehleranalyse muss Retrieval und Modellfehler berücksichtigen.
Baseline/CoT fordern USDA-Bezug per Prompt, haben aber keine externe Datenabfrage;
allein aus ihren Gesamtschätzungen lässt sich die USDA-Quellentreue nicht beweisen.

REFERENZPROBLEME
MEAL13 Chicken Curry: bestehende dokumentierte Korrektur 654 -> 6.54 g Kohlenhydrate
pro 100 g wird wieder ausschließlich bei der Auswertung angewandt. Excel unverändert.
NEU: MEAL08 Pancake-FDC-ID 2708234 bezeichnet laut offizieller USDA-API 'Popcorn,
ready-to-eat, low sodium'. Der separat gesuchte Kandidat 2708304 'Pancakes, plain'
hat ähnliche per-100g-Werte wie die gelieferten Pancake-Referenzen. Das beweist nicht,
welche ID ursprünglich gemeint war. GT-Nährwertsummen bleiben unverändert; den
Metadatenfehler bitte der Lehrperson melden und beim Gemma-Vergleich dokumentieren.
Weitere bekannte Referenzfragen (z.B. Hamburger vs. reines Patty) bleiben sichtbar
als mögliche Grenzen; es werden nicht eigenmächtig weitere Referenzen geändert.

AUSWERTUNG
MAE und MAPE für jeden der vier Nährwerte; gleiche Kriterien in allen Bedingungen.
Nullreferenzen bleiben im MAE und werden aus MAPE mit ID/N-Zahl ausgeschlossen.
Ungültige, fehlende oder abgeschnittene Antworten werden ausdrücklich aufgeführt.
Kennzahlen auf verbleibenden Fällen sind als TEILAUSWERTUNG gekennzeichnet und dürfen
nicht unbemerkt mit vollständigen Läufen verglichen werden. Der Job endet dann mit
Fehlerstatus, während alle bereits gespeicherten Antworten erhalten bleiben.
Positive mittlere vorzeichenbehaftete Fehler bedeuten Überschätzung, negative
Unterschätzung. Größte Einzelfehler stehen gesammelt in _details/error_analysis.json.
Das Modell berechnet die vier Gesamtschätzungen; Python berechnet nur Auswertungsfehler,
keine nachträgliche 'Korrektur' der Modellantworten und keine Ersatzschätzungen.
Bei einem Inferenzfehler werden vorhandene Antworten ausgewertet, fehlende markiert.
Bei hartem Zeitlimit/Abbruch kann die Auswertung später mit evaluate.py --root PFAD
nachgeholt werden. Keine GPU erforderlich.

GEMMA UND ABSCHLUSS
Dem Gemma-Kollegen protocol.json, common.py (Retrieval-Regeln), usda_supplement.json
und denselben Original-USDA-Auszug geben. Für den saubersten Vergleich dieselben
vorbereiteten retrieval.json-Kontexte verwenden. Modelladapter separat an Gemma anpassen.
Nach erfolgreichem Lauf sind die bisher offenen Qwen-Nährwertbedingungen bearbeitet.
Gemeinsamer Modellvergleich, Interpretation, offene Datenfragen und Abschlussbericht
bleiben Projektaufgaben. Gemma-Ergebnisse werden durch dieses Paket nicht erzeugt.
