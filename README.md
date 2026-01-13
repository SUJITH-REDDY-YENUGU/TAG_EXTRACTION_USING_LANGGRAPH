
```markdown
# Tag Extractor with LangGraph, spaCy, and Groq LLM

This project implements a **Named Entity Recognition (NER) pipeline** that combines:
- A **gazetteer lookup** (predefined dictionary of AI/ML terms),
- **spaCy** entity extraction,
- **Groq LLM** (via LangChain) for flexible entity extraction,
- An **aggregation step** that merges and normalizes results.

The pipeline is orchestrated using **LangGraph**.

---

## 📂 Project Structure

```
BASIC_LANGCHAIN/
│
├── tag_extractor/
│   ├── main.py          # Entry point with pipeline definition
│   ├── input/
│   │   └── sample1.txt  # Example input text
│   └── README.md        # Documentation
```

---

## ⚙️ Requirements

- Python 3.11+
- Dependencies:
  - `langgraph`
  - `langchain_groq`
  - `spacy`
  - `python-dotenv`

Install them with:

```bash
pip install langgraph langchain_groq spacy python-dotenv
python -m spacy download en_core_web_sm
```

---

## 🔑 Environment Setup

You need a **Groq API key** to use the LLM.

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_api_key_here
```

---

## 🚀 Running the Pipeline

Run the script:

```bash
python tag_extractor/main.py
```

It will:
1. Read text from `input/sample1.txt`.
2. Extract entities using:
   - Gazetteer lookup
   - spaCy NER
   - Groq LLM (`llama-3.1-8b-instant`)
3. Aggregate results into a final list.

Output example:

```
FINAL AGGREGATED ENTITIES:

['Artificial Intelligence', 'Machine Learning', 'PyTorch', 'LangChain']
```

---

## 🧩 Key Components

- **Gazetteer Node**  
  Matches text against a predefined set of AI/ML terms.

- **spaCy Node**  
  Uses `en_core_web_sm` for named entity recognition.

- **LLM Node**  
  Calls Groq’s `llama-3.1-8b-instant` model to extract entities.  
  Output is sanitized to ensure only a Python list is parsed.

- **Aggregation Node**  
  Merges results from all sources, removes duplicates, and normalizes names.

---

## 🛡️ Safety Notes

- The pipeline uses a `safe_parse_list` function to sanitize LLM output.  
  This prevents crashes when the model returns explanations or code fences.
- Avoid using `eval` on LLM output. Only `ast.literal_eval` is used on extracted list blocks.

---

## 📌 Next Steps

- Replace regex parsing with **LangChain structured output parsers** (Pydantic) for more robust handling.
- Expand the gazetteer with domain-specific terms.
- Add evaluation metrics (precision/recall) for entity extraction.

---

## ✨ Credits

- Built with [LangGraph](https://python.langchain.com/docs/langgraph/), [spaCy](https://spacy.io/), and [Groq](https://console.groq.com/).
```

---
