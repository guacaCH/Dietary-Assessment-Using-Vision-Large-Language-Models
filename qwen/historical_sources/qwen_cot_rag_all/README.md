# CoT + RAG · alle vier Strategien · Qwen

Start auf Ubelix:
cd ~/diabetes-food
bash qwen_cot_rag_all/start.sh

Voraussetzungen: .venv-qwen38 mit bisher funktionierendem Transformers/PyTorch, models/Qwen3.8-27B inkl. download_complete.json, Bilder in data/Meal Images. Keine Installation/Downloads erforderlich.

8 Versuche, 280 Endantworten: 03_Nutrition_Image (20 pro Strategie) und 04_Nutrition_Text (50 pro Strategie). Jeweils cot_zero_shot_rag, cot_few_shot_rag, cot_structured_rag, cot_least_to_most_rag. Es werden keine alten Ergebnisse hineinkopiert. Je Variante: antworten/*.json, vergleich.csv, kennzahlen.json, QUELLE.txt, _details/.

Datengrundlage: neuer Gemma-Upload OneDrive_1_24.11.2026.zip. Exakte Nutzerturns der vier bestehenden Strategien; RAG-Kandidaten aus den historischen Bild-/Text-RAG-Prompts. Keine Gemma-Modellantworten im Qwen-Eingabetext. Einzige Promptänderung: Einfügen der vorhandenen Kandidaten und Skalierungsanweisung direkt hinter dem echten Aufgabentext. Die alte Aufforderung „nur JSON“ des RAG-Kontexts ist nicht übernommen; es gilt weiterhin die ursprüngliche Endmarkierung FINAL ANSWER:. Bei Least-to-most steht RAG bereits in Stufe 1; Qwens eigene Antwort wird als Gesprächsverlauf weitergegeben. Keine neue Suche; Kandidatenqualität ist eine dokumentierte Einschränkung.

Finales Budget 4096, erste Least-to-most-Stufe 1024, greedy, natives Thinking deaktiviert, BF16/SDPA, Bildgröße wie im bisherigen Qwen-Lauf. Endlimitfälle bleiben aus Fehlermitteln ausgeschlossen. Etwaige Limits in Stufe 1 werden separat berichtet. Die Referenzwerte kommen aus den bereitgestellten Gemma-Vergleichsdateien (MEAL13 bereits korrigiert); sie werden nie an das Modell übergeben. Das Nutzereingabe-Artefakt data/trials.json ist für Alejandro wiederverwendbar, inklusive exakter USDA-Kontexte und aller Nutzerturns. data/references.json ist ausschließlich für Bewertung.

Quelle in source_strategy_config ist HISTORISCHE Gemma-Metadaten, keine Behauptung eines neuen Gemma-RAG-Laufs. Die tatsächlichen Qwen-Einstellungen stehen oben in run_config.json.

Ergebnisordner und Download-Archiv werden ausgegeben. Status: squeue -j JOBID; Abschluss: sacct -j JOBID --format=JobID,State,ExitCode,Elapsed.
Logs: logs/qwen-rag4-JOBID.out und .err.

Falls TIMEOUT oder unterbrochene Inferenz: gleicher Befehl mit dem ausgegebenen Ergebnisordner:
bash qwen_cot_rag_all/start.sh "/storage/homefs/<user>/diabetes-food/results/Qwen3.8-27B/CoT_RAG_Alle_Strategien_ZEITSTEMPEL"
Fertig gespeicherte Antworten bleiben erhalten und werden übersprungen. Kein zweiter Job darf gleichzeitig denselben Ordner bearbeiten. Fertige Archive werden nicht erneut gestartet. Alle acht Bedingungen müssen für eine vollständige Auswertung 280 gespeicherte Antworten enthalten; gültige Antworten können weniger sein. COMPLETED bedeutet nicht automatisch 280 gültige Antworten.

Bereits vorhandene Resultate/handbewertete Recognition-Dateien werden nicht verändert. Dieses Paket enthält keine Recognition-Aufgabe. Laufzeit ist nicht garantiert; 8 Stunden wie beim letzten erfolgreichen Lauf, Fortsetzung möglich.
