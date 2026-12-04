Qwen3.8-27B: Wiederholung der sechs bisherigen Versuche
Stand: 23.10.2026

Modell: https://huggingface.co/Qwen/Qwen3.8-27B
Revision: 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
Offizielle Modellkonfiguration: Qwen3_5ForConditionalGeneration (auch bei Qwen3.8 korrekt).
Rund 27.78 Milliarden gespeicherte Parameter inklusive Vision-Komponenten.
BF16-Gewichte ca. 55.6 GB dezimal, zusätzlicher Laufzeitspeicher erforderlich.
Ein kurzer GPU-Test wird im Batch-Auftrag vor den vollständigen Läufen ausgeführt.
Diese Dateien wurden lokal syntaktisch und auf Prompt-Gleichheit geprüft.
Ein realer GPU-Lauf ist erst auf deinem UBELIX-Zugang möglich und wurde hier nicht ausgeführt.

INSTALLATION
1. Archiv nach ~/diabetes-food übertragen und dort entpacken.
2. module load Python/3.11.3-GCCcore-12.3.0
3. bash qwen38_replay_v1/setup.sh
   Separate .venv-qwen38, Torch 2.8.0/cu128, Transformers 5.20.2.
   Pakete installieren, Import prüfen, Environment einfrieren, Modell herunterladen.
   Während Installation/Download Terminal offen lassen.
4. mkdir -p logs results
5. sbatch qwen38_replay_v1/overnight.sbatch
   Nach 'Submitted batch job ...' kann die SSH-Verbindung beendet werden.

UMFANG
Open baseline, Closed baseline, Open CoT minimal, Closed CoT minimal,
Nutrition baseline, Nutrition CoT minimal; jeweils 20 Bilder und Einzel-JSONs.
Keine RAG-/Textversuche. Referenzwerte werden nur vom Auswertungsskript eingelesen.
Bei Nutrition sind richtige Lebensmittelbezeichnungen gegeben, keine Referenzmengen/Nährwerte.
Die alten Skripte, alte .venv und Qwen2.5-Ergebnisse werden nicht überschrieben.

METHODIK
Prompts wortgleich aus dem hochgeladenen Archiv übernommen; siehe source_manifest.json.
CoT = bisheriger Zusatz 'Think step by step before producing your final answer.'
Der zusätzliche native Thinking-Modus ist in ALLEN Läufen ausgeschaltet.
Dies testet den bisherigen Prompt-Zusatz, NICHT den nativen Thinking-Modus.
Weiterhin greedy decoding, 256 Ausgabetokens, BF16, SDPA.
Das ist eine Wiederholung des bisherigen Protokolls, kein Benchmark mit den
vom Hersteller empfohlenen Sampling-Einstellungen oder maximalem Reasoning-Budget.
Neuer modellnativer FAST-Bildprozessor; Bildflächenbudget wie zuvor ca. 0.2 bis 1 MP.
Patchgröße und Normalisierung unterscheiden sich modellbedingt; Pixelbudget ist
nicht gleich Visual-Tokenbudget. Größenrundung erfolgt modellnativ.
Transformers-Version unterscheidet sich. Deshalb kein reiner Gewichts-Austausch.

ABLAUF
Drei vorgeschaltete Ein-Bild-Tests (open, closed, nutrition) prüfen GPU/Verarbeitung/Schema.
Die Smoke-Ergebnisordner enden auf _smoke und zählen nicht zu den sechs Versuchen.
Bei Testfehler stoppt der Auftrag mit Protokoll; keine ungeprüfte Batch-Fortsetzung.
Danach laufen die sechs Skripte nacheinander, jedes lädt das Modell neu.
Ein Fehler in einem vollständigen Lauf wird protokolliert; übrige Läufe werden versucht.
Alle Einzelantworten werden sofort gespeichert.
Zum Schluss werden Closed-set und Nutrition automatisch ausgewertet, sofern alle
20 Antworten gültig und nicht abgeschnitten sind. Ungültige Antworten werden NICHT
still ausgeschlossen. Ein Fall zur manuellen Prüfung führt zu FAILED im Slurm-Status,
auch wenn bereits nutzbare Teilergebnisse vorhanden sind. Logs kontrollieren.
Open-set benötigt neue manuelle semantische Bewertungen. Alte Qwen2.5-Matches wurden
bewusst nicht übernommen. Ein erfolgreicher Job ist kein fertiger Open-set-Score.

ERGEBNISSE
~/diabetes-food/results/qwen38_..._<JobID>/MEALxx.json
~/diabetes-food/results/qwen38_suite_<JobID>.json
~/diabetes-food/logs/qwen38-six-<JobID>.out
~/diabetes-food/logs/qwen38-six-<JobID>.err

Nutrition-Auswertung: unveränderte Bewertungslogik aus deinem Archiv, inklusive
MEAL13 Chicken Curry: 6.54 g Kohlenhydrate pro 100 g aus mitgeliefertem USDA-Eintrag.
Excel bleibt unverändert. MAPE-Nullreferenzen werden explizit dokumentiert.
Closed-set: bisherige exakte Kategorienbewertung.
Zusätzliche Modellverbesserung ist nicht garantiert. Warteschlange und Laufzeit
entscheiden, ob die Ergebnisse morgen früh vorliegen.
