# AI Usage

This project was built with the help of **Claude Code** (Anthropic), an AI coding assistant. I planned and directed the work; the assistant wrote the code and content under that direction.

## What I did

- **Planned the system architecture.** The design the project follows (a trained classifier that chooses among five specialist agents, with tools for exact records and retrieval for documents) comes from my project plan.
- **Planned how the system was built.** I set the order of the build, checkpoint by checkpoint, and decided when each step was finished.
- **Planned the data and retrieval design.** The plan defines the shape of the mock records, the kinds of knowledge base documents and the retrieval pipeline (documents, chunks, embeddings, FAISS).
- **Set the goals for the classifier.** I decided when it needed retraining, asked for one final retraining covering every agent, and set the target of at least 91% test accuracy.
- **Tested the system by hand.** I ran the app and tried my own questions as the system grew. This found three messages that were sent to the wrong agent ("what is the course material of CSE321", "my courses ?", "i want to enroll in networks course"), which the automated tests had missed, and I directed the fixes.
- **Directed the final integration testing.** I had the full integration check run and re-run, and its results quoted in the report.
- Set up the Groq account and API key, ran the provider check, and reported the "model not found" error that led to the change of LLM model.
- Reviewed the mock records and asked for more data, which grew the student list from 5 to 20.

## What the AI did

- **Generated the data:** the dataset generator and its sentence templates, the mock university records, and the 23 knowledge base documents. All of this content is fictional.
- **Wrote the code:** the classifier (preprocessing, BiLSTM model, training, evaluation, inference), the retrieval system, the tools, the agents, the router and the Streamlit app.
- **Ran the experiments that chose the classifier's settings** (epochs, word dropout, dataset size), using validation data only.
- **Wrote and ran the automated tests** during development (259 unit tests, which are not part of the submission, and the integration check, which is) and analysed the results.
- **Wrote the documentation:** the README and the first draft of the project report.

## Notes

The AI's output was not error-free. Problems found and fixed during the project include an overfitted first classifier, a local fallback model that invented facts, and the three misrouted messages above.
