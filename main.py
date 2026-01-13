import os
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
import spacy
from dotenv import load_dotenv
import ast
import re

load_dotenv()

# defining the state
class State(TypedDict):
    text: str
    gazetteer_entities: List[str]
    spacy_entities: List[str]
    llm_entities: List[str]
    aggregated_entities: List[str]

# reading the input
def read_input() -> str:
    path = os.path.join(os.path.dirname(__file__), "input", "sample1.txt")
    with open(path, "r", encoding="utf-8") as file:
        return file.read()

# gazetteer node
GAZETTEER = {
    "Artificial Intelligence", "AI", "Machine Learning", "ML", "Deep Learning", "DL",
    "Neural Network", "Neural Networks", "Artificial Neural Network", "ANN",
    "Transformer", "Transformers", "CNN", "Convolutional Neural Network", "RNN",
    "Recurrent Neural Network", "LSTM", "GRU", "Autoencoder", "Variational Autoencoder",
    "VAE", "GAN", "Generative Adversarial Network", "Diffusion Model", "Stable Diffusion",
    "Large Language Model", "LLM", "GPT", "ChatGPT", "GPT-3", "GPT-4", "GPT-4o",
    "LLaMA", "LLaMA2", "LLaMA3", "Mistral", "Mixtral", "Claude", "PaLM", "Gemini",
    "Natural Language Processing", "NLP", "Named Entity Recognition", "NER",
    "Text Classification", "Text Summarization", "Tokenization", "Embedding",
    "Word Embeddings", "Sentence Embeddings", "Semantic Search",
    "Computer Vision", "CV", "Image Classification", "Object Detection",
    "Image Segmentation", "YOLO", "ResNet", "Vision Transformer", "ViT",
    "Reinforcement Learning", "RL", "Q-Learning", "Deep Q Network", "DQN",
    "Policy Gradient", "Actor Critic", "PPO",
    "Supervised Learning", "Unsupervised Learning", "Semi-supervised Learning",
    "Self-supervised Learning", "Fine-tuning", "Transfer Learning", "Pretraining",
    "Backpropagation", "Gradient Descent", "SGD", "Adam Optimizer", "Loss Function",
    "PyTorch", "TensorFlow", "Keras", "JAX", "ONNX", "Hugging Face", "LangChain",
    "LangGraph", "spaCy", "OpenAI", "Groq", "CUDA", "GPU", "TPU",
    "Training Data", "Validation Data", "Test Data", "Dataset", "Labelled Data",
    "Unlabelled Data", "Data Augmentation",
    "MLOps", "Model Deployment", "Inference", "Latency", "Throughput",
    "Model Serving", "Monitoring", "Drift Detection",
    "AI Ethics", "Bias", "Fairness", "Explainable AI", "XAI",
    "Model Interpretability", "Hallucination", "Alignment"
}

def gazetteer_node(state: State) -> State:
    text = state["text"]
    found = [word for word in GAZETTEER if word in text]
    return {"gazetteer_entities": found}

# spaCy node
nlp = spacy.load("en_core_web_sm")

def spacy_extraction(state: State) -> State:
    doc = nlp(state["text"])
    ents = [ent.text for ent in doc.ents]
    return {"spacy_entities": ents}

# LLM node
llm = ChatGroq(model="llama-3.1-8b-instant")

def safe_parse_list(raw: str) -> List[str]:
    """Sanitize and safely parse a Python list from LLM output."""
    # Remove code fences and extra prose
    cleaned = re.sub(r"```(?:python|json)?", "", raw)
    cleaned = cleaned.replace("```", "").strip()

    # Extract the first [...] block
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if match:
        try:
            return ast.literal_eval(match.group(0))
        except Exception:
            return []
    return []

def llm_extraction(state: State) -> State:
    prompt = f"""
    Extract named entities from the text.
    Return ONLY a valid Python list of strings.
    No explanations, no extra text.

    Text:
    {state["text"]}
    """
    response = llm.invoke(prompt)
    entities = safe_parse_list(response.content)
    return {"llm_entities": entities}

# aggregation node
def aggregation(state: State) -> State:
    prompt = f"""
You are an expert NER system.

Gazetteer entities:
{state.get("gazetteer_entities", [])}

spaCy entities:
{state.get("spacy_entities", [])}

LLM extracted entities:
{state.get("llm_entities", [])}

Rules:
- Merge duplicates
- Normalize entity names
- Remove obvious noise
- Return ONLY a valid Python list of strings
- Do NOT include explanations or code fences

Final entities:
"""
    response = llm.invoke(prompt)
    final_entities = safe_parse_list(response.content)
    return {"aggregated_entities": final_entities}

# building graph
graph = StateGraph(State)

graph.add_node("gazetteer_extraction", gazetteer_node)
graph.add_node("llm_extraction", llm_extraction)
graph.add_node("spacy_extraction", spacy_extraction)
graph.add_node("aggregation", aggregation)

# Entry point
graph.set_entry_point("gazetteer_extraction")

# ALSO start llm & spacy from start
graph.add_edge("__start__", "llm_extraction")
graph.add_edge("__start__", "spacy_extraction")

# All go to aggregation
graph.add_edge("gazetteer_extraction", "aggregation")
graph.add_edge("llm_extraction", "aggregation")
graph.add_edge("spacy_extraction", "aggregation")

graph.add_edge("aggregation", END)

app = graph.compile()

if __name__ == "__main__":
    text = read_input()
    result = app.invoke({
        "text": text,
        "gazetteer_entities": [],
        "spacy_entities": [],
        "llm_entities": [],
        "aggregated_entities": []
    })

    print("\nFINAL AGGREGATED ENTITIES:\n")
    print(result["aggregated_entities"])