# University Course Support Chatbot

A multi-agent chatbot that answers students' questions about three courses (CSE321 Operating Systems, CSE322 Database Systems, CSE323 Computer Networks).

A **custom PyTorch BiLSTM classifier** reads each message and predicts one of five intents. Plain Python then hands the message to the matching agent. **The LLM never chooses the route**; it only writes the answer inside the agent that was chosen.

```
Student message
  → app.py                      Streamlit chat page
  → router/router.py            route_and_run()
      → classifier/             classify(text) -> (intent, confidence)
      → routing rules           low confidence -> General agent; follow-ups stay with the previous agent
      → agents/agents.py        AGENTS[intent]: an LLM + a role prompt + its tools
          → tools/tools.py      exact records from mock_data/*.json
          → rag/retriever.py    passages from knowledge_base/*.md (FAISS)
          → agents/llm.py       Groq main model -> Groq backup model -> local Ollama model
  ← reply, predicted intent, confidence, selected agent, tools used, provider
```

| Intent | Agent | Handles |
|---|---|---|
| `grading` | Grading | marks, weights, rubrics, regrades |
| `deadlines` | Deadlines | due dates, exam dates, extensions, late penalties |
| `technical` | Technical/LMS | login, uploads, error codes |
| `course_materials` | Course Materials | slides, recordings, labs, readings, exam topics |
| `general` | General | instructors, office hours, prerequisites, registration; also the low-confidence fallback |

## Setup

Python 3.11 is required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then put your Groq API key in .env
python -m rag.build_rag     # builds the search index (downloads a small embedding model the first time)
```

A free Groq key is available at https://console.groq.com/keys. The local fallback is optional: install Ollama, run `ollama pull llama3.2`, and keep Ollama running.

## Run

```bash
streamlit run app.py        # opens http://localhost:8501
```

Type a question or click one of the example questions. The sidebar shows how the last message was handled: predicted intent, confidence, selected agent, tool used and LLM provider. The Student ID field (sample students are 2025001 to 2025020) is used when you ask about your own marks or courses.

The same chain can be run from the terminal:

```bash
python -m router.router "When is the CSE321 project due?" "What about Assignment 2?"
```

## Reproduce the classifier

The trained model (`models/classifier.pt`), the vocabulary and the dataset splits are included. To rebuild them:

```bash
python data/generate_dataset.py      # data/train.csv, val.csv, test.csv, label_map.json
python -m classifier.train           # models/classifier.pt, models/vocab.json, results/history.json
python -m classifier.evaluate        # results/metrics.json, confusion_matrix.png, training_curve.png
python -m router.tune_threshold      # results/threshold_tuning.json
```

Everything is seeded, so the same machine gives the same numbers.

## Integration check

```bash
python integration_check.py          # the plan's eleven integration rows with real models (about five minutes)
```

The results of the last run are saved in `results/integration_results.json`.

## Results

| Measure | Result |
|---|---|
| Classifier test accuracy | 92.7% (278 of 300), macro F1 0.926 |
| TF-IDF + logistic regression baseline, same test set | 93.7% |
| Hand-written messages held back from development | 59 of 60 correct |
| Retrieval: right document in the top 3, held-out questions | 29 of 30 |
| Integration scenarios | 14 of 14 passed |

## Project structure

| Path | Contents |
|---|---|
| `app.py` | Streamlit interface |
| `router/` | `router.py` (routing and `route_and_run`), `tune_threshold.py` (threshold checks on validation data) |
| `classifier/` | `preprocess.py`, `model.py`, `train.py`, `evaluate.py`, `inference.py` |
| `agents/` | `agents.py` (the five agents), `llm.py` (LLM providers and fallback order) |
| `tools/` | `tools.py`: `check_grade`, `check_deadline`, `get_course_materials`, `get_enrolled_courses`, `search_docs` |
| `rag/` | `build_rag.py`, `retriever.py`, `evaluate_rag.py`, and the built index in `faiss_index/` |
| `data/` | dataset generator, the three splits, label map, two files of hand-written probe messages |
| `mock_data/` | fictional university records as JSON: grades, deadlines, materials, courses |
| `knowledge_base/` | 23 fictional course documents used for retrieval |
| `models/` | trained classifier and vocabulary |
| `results/` | metrics, plots, tuning and evaluation results |
| `integration_check.py` | end-to-end scenarios from the project plan |
| `AI_USAGE.md` | log of how AI assistance was used |

## Notes

- All courses, people, records and policies are fictional.
- `.env` holds the API key and must never be shared or included in a submission.
- A free Groq account is limited to 8,000 tokens per minute and 200,000 tokens per day per model, which is roughly two to five questions a minute. When the main model is out of allowance the backup model answers, and the sidebar shows `groq-backup`.
- The local Ollama model is a last resort and is much weaker than the Groq models.
