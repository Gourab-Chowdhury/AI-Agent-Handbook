# 🦜🔗 LangChain — Complete Notes & Cheatsheet
> *Beginner-friendly explanations + expert-ready code. Covers the full CampusX LangChain curriculum.*

---

## Table of Contents
1. [Introduction to LangChain](#1-introduction-to-langchain)
2. [LangChain Components Overview](#2-langchain-components-overview)
3. [Models](#3-models)
4. [Prompts](#4-prompts)
5. [Structured Output](#5-structured-output)
6. [Output Parsers](#6-output-parsers)
7. [Chains](#7-chains)
8. [Runnables & LCEL](#8-runnables--lcel)
9. [Document Loaders](#9-document-loaders)
10. [Text Splitters](#10-text-splitters)
11. [Vector Stores](#11-vector-stores)
12. [Retrievers](#12-retrievers)
13. [RAG (Retrieval-Augmented Generation)](#13-rag-retrieval-augmented-generation)
14. [Tools](#14-tools)
15. [Tool Calling](#15-tool-calling)
16. [Agents](#16-agents)
17. [Memory](#17-memory)
18. [Quick Reference Cheatsheet](#18-quick-reference-cheatsheet)

---

## 1. Introduction to LangChain

### What is LangChain?
LangChain is an **open-source framework** for building applications powered by Large Language Models (LLMs). It provides modular, composable building blocks that abstract the complexity of working directly with AI APIs — letting you build production-grade AI applications quickly.

> Think of LangChain as the "Rails" for AI apps — it gives you the scaffolding so you don't have to reinvent everything from scratch.

### Why LangChain?
| Feature | Description |
|---|---|
| **Model Agnostic** | Works with OpenAI, Anthropic, Google, HuggingFace, Ollama, and more |
| **Concept of Chains** | Connect multiple AI steps into structured workflows |
| **Complete Ecosystem** | Integrations with 100+ tools, databases, APIs |
| **Memory & State** | Handle conversational context across turns |
| **Open Source** | Free, actively developed, large community |

### What Can You Build?
- 💬 Conversational Chatbots
- 🧠 AI Knowledge Assistants
- 🤖 Autonomous AI Agents
- 🔄 Workflow Automation
- 📄 Document Summarization & Research Helpers
- 🔍 Semantic Search Engines
- 📊 RAG (Retrieval-Augmented Generation) Systems

### Alternatives to LangChain
- **LlamaIndex** — more focused on document indexing & RAG
- **Haystack** — production NLP pipelines

### Installation
```bash
# Core
pip install langchain langchain-core langchain-community

# For OpenAI
pip install langchain-openai

# For Google
pip install langchain-google-genai

# For vector stores
pip install chromadb faiss-cpu
```

---

## 2. LangChain Components Overview

LangChain is built from six core component types that work together:

```
┌─────────────────────────────────────────────────────────────┐
│                    LangChain Application                    │
├──────────┬──────────┬──────────┬──────────┬────────────────┤
│  Models  │ Prompts  │  Chains  │ Indexes  │    Agents      │
│  (LLMs)  │(Templates│(Workflows│(VectorDB │(Autonomous AI) │
│          │         )│         )│   RAG)   │                │
├──────────┴──────────┴──────────┴──────────┴────────────────┤
│                        Memory                               │
│            (State across conversation turns)                │
└─────────────────────────────────────────────────────────────┘
```

| Component | What It Does |
|---|---|
| **Models** | Interface to LLMs and embedding models |
| **Prompts** | Dynamic, reusable prompt templates |
| **Chains** | Compose multiple steps into a pipeline |
| **Indexes** | Connect to external knowledge (PDFs, DBs, web) |
| **Memory** | Persist state across multiple LLM calls |
| **Agents** | LLMs that autonomously decide what tools to use |

---

## 3. Models

### What Are Models?
The Model component in LangChain provides a **uniform interface** to interact with different AI models — hiding provider-specific complexity behind a consistent API.

There are two sub-types:

#### Language Models (LLMs)
- Older-style models that take **plain text → return plain text**
- General-purpose text generators
- Less common in modern apps

#### Chat Models
- Take a **sequence of messages → return a message**
- Designed for conversational use
- The standard today (GPT-4, Claude 3, Gemini, etc.)

#### Embedding Models
- Convert text into **dense numerical vectors**
- Used for semantic search, similarity, RAG
- Not for text generation — for representation

---

### 3.1 Setup — OpenAI
```python
import os
os.environ["OPENAI_API_KEY"] = "your-api-key"

from langchain_openai import ChatOpenAI, OpenAI, OpenAIEmbeddings

# Chat Model (recommended)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# Invoke
response = llm.invoke("What is machine learning?")
print(response.content)

# Old-style LLM (plain text in/out)
old_llm = OpenAI(model="gpt-3.5-turbo-instruct")
print(old_llm.invoke("Explain gravity in one line."))
```

### 3.2 Anthropic (Claude)
```python
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(model="claude-3-5-sonnet-20241022")
response = llm.invoke("Hello!")
print(response.content)
```

### 3.3 Google Gemini
```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
response = llm.invoke("Explain transformers in 2 sentences.")
print(response.content)
```

### 3.4 HuggingFace (Open Source)
```python
from langchain_huggingface import HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.3",
    task="text-generation",
    huggingfacehub_api_token="your-hf-token"
)
response = llm.invoke("What is deep learning?")
print(response)
```

### 3.5 Ollama (Local Open Source Models)
```python
# First: `ollama pull llama3.2` in terminal
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")
response = llm.invoke("What is LangChain?")
print(response.content)
```

### 3.6 Embedding Models
```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Embed a single text
vector = embeddings.embed_query("LangChain is awesome")
print(len(vector))  # e.g. 1536 dimensions

# Embed multiple documents
vectors = embeddings.embed_documents([
    "LangChain is a framework",
    "OpenAI makes GPT models"
])
```

> **Key Insight:** Chat models return `AIMessage` objects. Access the text via `.content`. LLMs return raw strings.

### Open Source Models — Key Points
- Available on **HuggingFace Hub** (largest repository)
- Can run locally via **Ollama** — no API key needed
- Advantage: Full control, no cost, no data privacy concerns
- Disadvantage: Require compute resources; may lag behind SOTA

---

## 4. Prompts

### What Are Prompts?
Prompts are the **input instructions** or queries given to a model to guide its output. In LangChain, instead of hardcoding prompts, you use templates that accept variables — making them **reusable and dynamic**.

### Static vs Dynamic Prompts
- **Static prompt:** Fixed text, same every time. `"Explain Python."`
- **Dynamic prompt:** Template with placeholders filled at runtime. `"Explain {topic} in {style} style."`

---

### 4.1 PromptTemplate (for LLMs)
```python
from langchain_core.prompts import PromptTemplate

# Create a template
template = PromptTemplate(
    template="Summarize the research paper '{paper}' in {style} style.",
    input_variables=["paper", "style"]
)

# Fill it in
filled_prompt = template.invoke({"paper": "Attention Is All You Need", "style": "beginner-friendly"})
print(filled_prompt.text)

# Chain with LLM directly
chain = template | llm
response = chain.invoke({"paper": "BERT", "style": "technical"})
print(response.content)
```

**Why PromptTemplate over f-strings?**
1. **Validation** — warns if you forget a variable
2. **Reusable** — pass around as objects
3. **LangChain Ecosystem** — works seamlessly with chains, agents

---

### 4.2 Messages (for Chat Models)
Chat models use structured message objects, not plain strings:

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

messages = [
    SystemMessage(content="You are a helpful coding assistant."),
    HumanMessage(content="Explain list comprehensions in Python."),
    AIMessage(content="List comprehensions are a concise way to create lists..."),
    HumanMessage(content="Give me an example.")
]

response = llm.invoke(messages)
print(response.content)
```

| Message Type | Role | Purpose |
|---|---|---|
| `SystemMessage` | `system` | Sets assistant's persona/instructions |
| `HumanMessage` | `user` | User's message |
| `AIMessage` | `assistant` | Prior AI response (for conversation history) |

---

### 4.3 ChatPromptTemplate
```python
from langchain_core.prompts import ChatPromptTemplate

# Define a chat prompt with system + user messages
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Always respond in {language}."),
    ("human", "{question}")
])

# Fill in variables
chain = prompt | llm
response = chain.invoke({
    "role": "senior Python developer",
    "language": "English",
    "question": "What are decorators?"
})
print(response.content)
```

---

### 4.4 MessagesPlaceholder
`MessagesPlaceholder` is used to **inject a dynamic list of messages** (e.g., conversation history) into a `ChatPromptTemplate`.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="chat_history"),  # inject history here
    ("human", "{question}")
])

chat_history = [
    HumanMessage(content="My name is Alice."),
    AIMessage(content="Nice to meet you, Alice!")
]

chain = prompt | llm
response = chain.invoke({
    "chat_history": chat_history,
    "question": "Do you remember my name?"
})
print(response.content)  # "Yes, your name is Alice!"
```

> **Use case:** Multi-turn chatbots where you pass the full conversation history with each request.

---

### 4.5 Few-Shot Prompting
Few-shot prompting gives the model examples of what you expect before your actual question:

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {"question": "What is 2+2?", "answer": "4"},
    {"question": "What is the capital of France?", "answer": "Paris"},
]

example_prompt = PromptTemplate(
    input_variables=["question", "answer"],
    template="Q: {question}\nA: {answer}"
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="Q: {question}\nA:",
    input_variables=["question"]
)

chain = few_shot_prompt | llm
print(chain.invoke({"question": "What is the capital of Japan?"}))
```

---

## 5. Structured Output

### What is Structured Output?
Structured output is the practice of making an LLM return responses in a **well-defined format** (like JSON) rather than free-form text. This makes responses easy to parse and use programmatically.

**Why do we need it?**
- **Data Extraction** — Pull specific fields from text (name, price, sentiment)
- **API Building** — Return consistent JSON responses
- **Agents** — Tools need structured input/output

### Ways to Get Structured Output

#### Method 1: `with_structured_output` (Recommended)
The easiest and most reliable method:

```python
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class ProductReview(BaseModel):
    summary: str = Field(description="Brief overview of the review")
    sentiment: str = Field(description="positive, neutral, or negative")
    rating: int = Field(description="Rating from 1 to 5")

llm = ChatOpenAI(model="gpt-4o-mini")
structured_llm = llm.with_structured_output(ProductReview)

review = "This laptop is amazing! Super fast, great battery. Totally worth the price. 5 stars."
result = structured_llm.invoke(review)

print(result.summary)    # "Amazing laptop with great performance and battery"
print(result.sentiment)  # "positive"
print(result.rating)     # 5
```

---

### 5.1 TypedDict
`TypedDict` defines a dictionary with **specific keys and value types**. Good for lightweight schemas without runtime validation.

```python
from typing_extensions import TypedDict, Annotated
from typing import Literal

# Simple TypedDict
class MovieReview(TypedDict):
    title: str
    sentiment: str
    score: int

# Annotated TypedDict (adds descriptions for LLM)
class MovieReviewAnnotated(TypedDict):
    title: Annotated[str, "The movie title"]
    sentiment: Annotated[Literal["positive", "negative", "neutral"], "Overall tone"]
    score: Annotated[int, "Score from 1-10"]

structured_llm = llm.with_structured_output(MovieReviewAnnotated)
result = structured_llm.invoke("Inception is a mind-bending thriller, 9/10 easily.")
print(result)  # {'title': 'Inception', 'sentiment': 'positive', 'score': 9}
```

---

### 5.2 Pydantic
Pydantic provides **runtime validation** — it will raise errors if the data doesn't match the schema. Best for production use.

```python
from pydantic import BaseModel, Field
from typing import Optional

class Person(BaseModel):
    name: str = Field(description="Person's full name")
    age: int = Field(description="Age in years", ge=0, le=150)
    email: Optional[str] = Field(default=None, description="Email address")
    bio: str = Field(description="Short biography")

structured_llm = llm.with_structured_output(Person)
result = structured_llm.invoke("John Doe is a 32-year-old software engineer from NYC.")
print(result.name)   # "John Doe"
print(result.age)    # 32
print(result.model_dump())  # convert to dict
print(result.model_dump_json())  # convert to JSON string
```

**Pydantic Features:**
- Default values: `age: int = 18`
- Optional fields: `Optional[str] = None`
- Constraints via `Field`: `ge=0` (≥0), `le=100` (≤100), `regex="..."`
- Built-in validation at runtime

---

### 5.3 JSON Mode
```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    template="""Extract the following from the text as JSON:
    - name (string)
    - age (integer)
    - city (string)
    
    Text: {text}
    
    Return ONLY valid JSON, no markdown.
    """,
    input_variables=["text"]
)

from langchain_core.output_parsers import JsonOutputParser

chain = prompt | llm | JsonOutputParser()
result = chain.invoke({"text": "Maria is 28 years old and lives in Barcelona."})
print(result)  # {'name': 'Maria', 'age': 28, 'city': 'Barcelona'}
```

### When to Use What?
| Method | Validation | Best For |
|---|---|---|
| **TypedDict** | No runtime validation | Simple schemas, fast prototyping |
| **Pydantic** | Full runtime validation | Production apps, complex schemas |
| **JSON mode** | Manual parsing | Simple extraction, maximum flexibility |

---

## 6. Output Parsers

### What Are Output Parsers?
Output Parsers convert **raw LLM text responses** into structured Python objects (strings, JSON, Pydantic models, lists, etc.).

> While `with_structured_output` uses function calling under the hood, output parsers work by prompting the model with format instructions and then parsing the text response. Useful when function calling isn't available.

---

### 6.1 StrOutputParser
The simplest parser — extracts the plain string from an `AIMessage`:

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

chain = llm | parser
result = chain.invoke("What is 2 + 2?")
print(result)        # "4" (a plain string, not an AIMessage)
print(type(result))  # <class 'str'>
```

---

### 6.2 JsonOutputParser
Parses the LLM's response as JSON:

```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

parser = JsonOutputParser()

prompt = PromptTemplate(
    template="Return a JSON with 'name' and 'capital' for {country}.\n{format_instructions}",
    input_variables=["country"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = prompt | llm | parser
result = chain.invoke({"country": "Japan"})
print(result)  # {'name': 'Japan', 'capital': 'Tokyo'}
```

---

### 6.3 StructuredOutputParser
Uses `ResponseSchema` to define expected fields:

```python
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

schemas = [
    ResponseSchema(name="summary", description="Brief summary of the text"),
    ResponseSchema(name="sentiment", description="positive, negative, or neutral"),
    ResponseSchema(name="keywords", description="Top 3 keywords as comma-separated list"),
]

parser = StructuredOutputParser.from_response_schemas(schemas)

prompt = PromptTemplate(
    template="Analyze this text:\n{text}\n\n{format_instructions}",
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = prompt | llm | parser
result = chain.invoke({"text": "LangChain makes building AI apps incredibly easy and fun!"})
print(result["summary"])
print(result["sentiment"])
```

---

### 6.4 PydanticOutputParser
```python
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class Recipe(BaseModel):
    name: str = Field(description="Name of the dish")
    ingredients: list[str] = Field(description="List of ingredients")
    steps: list[str] = Field(description="Cooking steps")

parser = PydanticOutputParser(pydantic_object=Recipe)

prompt = PromptTemplate(
    template="Give me a recipe for {dish}.\n{format_instructions}",
    input_variables=["dish"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = prompt | llm | parser
recipe = chain.invoke({"dish": "pasta carbonara"})
print(recipe.name)
print(recipe.ingredients)
```

### Parser Quick Reference
| Parser | Output Type | Use When |
|---|---|---|
| `StrOutputParser` | `str` | You just want plain text |
| `JsonOutputParser` | `dict` | Need JSON, flexible schema |
| `StructuredOutputParser` | `dict` | Simple named fields |
| `PydanticOutputParser` | Pydantic object | Need validation + Python objects |

---

## 7. Chains

### What Are Chains?
Chains are **pipelines that connect multiple components** — prompts, LLMs, parsers, retrievers — into a single, composable workflow.

> **Analogy:** Think of a chain like an assembly line. Each component does its job and passes the result to the next.

---

### 7.1 Simple Chain (Prompt → LLM → Parser)
```python
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

prompt = PromptTemplate(
    template="Tell me a fun fact about {topic}.",
    input_variables=["topic"]
)
llm = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

# Chain using | (pipe operator)
chain = prompt | llm | parser
result = chain.invoke({"topic": "black holes"})
print(result)
```

---

### 7.2 Sequential Chain
Each step's output feeds into the next:

```python
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Step 1: Generate a topic summary
summary_prompt = PromptTemplate(
    template="Write a one-paragraph summary of: {topic}",
    input_variables=["topic"]
)

# Step 2: Create quiz questions from the summary
quiz_prompt = PromptTemplate(
    template="Create 3 True/False quiz questions based on this:\n{summary}",
    input_variables=["summary"]
)

chain1 = summary_prompt | llm | StrOutputParser()
chain2 = quiz_prompt | llm | StrOutputParser()

# Sequential: output of chain1 flows into chain2
sequential_chain = chain1 | (lambda summary: chain2.invoke({"summary": summary}))
result = sequential_chain.invoke({"topic": "Photosynthesis"})
print(result)
```

---

### 7.3 Parallel Chain
Run multiple chains on the same input simultaneously:

```python
from langchain_core.runnables import RunnableParallel

# Two parallel tasks on the same topic
summary_chain = summary_prompt | llm | StrOutputParser()
keywords_prompt = PromptTemplate(
    template="List 5 keywords for: {topic}",
    input_variables=["topic"]
)
keywords_chain = keywords_prompt | llm | StrOutputParser()

parallel_chain = RunnableParallel({
    "summary": summary_chain,
    "keywords": keywords_chain
})

result = parallel_chain.invoke({"topic": "Machine Learning"})
print(result["summary"])
print(result["keywords"])
```

---

### 7.4 Conditional Chain (Routing)
Route input to different chains based on conditions:

```python
from langchain_core.runnables import RunnableBranch

# Chains for different topics
coding_prompt = PromptTemplate(template="Answer this coding question: {question}", input_variables=["question"])
general_prompt = PromptTemplate(template="Answer this question: {question}", input_variables=["question"])

coding_chain = coding_prompt | llm | StrOutputParser()
general_chain = general_prompt | llm | StrOutputParser()

branch = RunnableBranch(
    (lambda x: "code" in x["question"].lower() or "python" in x["question"].lower(), coding_chain),
    general_chain  # default
)

result = branch.invoke({"question": "How do I write a Python list comprehension?"})
print(result)
```

---

## 8. Runnables & LCEL

### What is LCEL?
**LangChain Expression Language (LCEL)** is the modern way to compose LangChain components using the `|` (pipe) operator. Every component in LangChain implements the `Runnable` interface — meaning they all support `.invoke()`, `.stream()`, `.batch()`, and `.ainvoke()`.

```python
# The | operator creates a RunnableSequence
chain = prompt | llm | parser
#       ^       ^      ^
#   Runnable Runnable Runnable
```

### Runnable Interface — Methods
```python
# Synchronous
result = chain.invoke({"topic": "AI"})           # single input
results = chain.batch([{"topic": "AI"},           # multiple inputs
                       {"topic": "ML"}])

# Streaming (token by token)
for chunk in chain.stream({"topic": "Quantum Computing"}):
    print(chunk, end="", flush=True)

# Async
result = await chain.ainvoke({"topic": "NLP"})
```

---

### 8.1 RunnableSequence
Executes runnables **one after another**, passing output of one as input to the next:

```python
from langchain_core.runnables import RunnableSequence

# These are equivalent:
chain = RunnableSequence(first=prompt, middle=[llm], last=parser)
chain = prompt | llm | parser  # cleaner syntax using |
```

---

### 8.2 RunnableParallel
Executes multiple runnables with the **same input in parallel**, returns a dict of results:

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

parallel = RunnableParallel({
    "english": english_chain,
    "french": french_chain,
    "original": RunnablePassthrough()  # pass-through the input unchanged
})

result = parallel.invoke({"text": "Hello World"})
print(result["english"])
print(result["french"])
print(result["original"])  # {"text": "Hello World"}
```

---

### 8.3 RunnablePassthrough
Simply **passes the input through unchanged**. Useful in parallel chains to preserve original input:

```python
from langchain_core.runnables import RunnablePassthrough

passthrough = RunnablePassthrough()
result = passthrough.invoke({"key": "value"})
print(result)  # {"key": "value"} — unchanged

# Common use case: preserve question alongside retrieved context
parallel = RunnableParallel({
    "context": retriever,
    "question": RunnablePassthrough()
})
```

---

### 8.4 RunnableLambda
Wraps a **custom Python function** as a Runnable:

```python
from langchain_core.runnables import RunnableLambda

# Wrap any function
def clean_text(text: str) -> str:
    return text.strip().lower()

def word_count(text: str) -> dict:
    return {"text": text, "words": len(text.split())}

clean = RunnableLambda(clean_text)
count = RunnableLambda(word_count)

# Use in a chain
pipeline = clean | count
result = pipeline.invoke("  Hello World  ")
print(result)  # {'text': 'hello world', 'words': 2}
```

---

### 8.5 RunnableBranch
**Conditional routing** — like if/elif/else for chains:

```python
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    # (condition_function, runnable_if_true)
    (lambda x: x["language"] == "spanish", spanish_chain),
    (lambda x: x["language"] == "french",  french_chain),
    english_chain  # default fallback
)

result = branch.invoke({"language": "spanish", "question": "Hola?"})
```

---

### LCEL Full RAG Example
```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })
    | prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("What is photosynthesis?")
print(answer)
```

---

## 9. Document Loaders

### What Are Document Loaders?
Document Loaders **load data from various sources** (files, URLs, databases) into a standardized `Document` object format — ready for chunking, embedding, and retrieval.

Every loader returns a list of `Document` objects:
```python
from langchain_core.documents import Document

# A Document has:
doc = Document(
    page_content="This is the text content",
    metadata={"source": "file.pdf", "page": 1}
)
```

---

### 9.1 TextLoader
Loads plain `.txt` files:

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("my_notes.txt", encoding="utf-8")
docs = loader.load()

print(docs[0].page_content[:200])
print(docs[0].metadata)  # {'source': 'my_notes.txt'}
```

---

### 9.2 PyPDFLoader
Loads PDF files — one `Document` per page:

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("research_paper.pdf")
docs = loader.load()

print(f"Total pages: {len(docs)}")
print(docs[0].page_content)       # text from page 1
print(docs[0].metadata)           # {'source': '...', 'page': 0}
```

> **Limitation:** Uses PyPDF under the hood — not great with scanned PDFs or complex layouts.

---

### 9.3 DirectoryLoader
Load all files from a directory:

```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Load all .txt files from a folder
loader = DirectoryLoader(
    path="./docs/",
    glob="**/*.txt",
    loader_cls=TextLoader
)
docs = loader.load()
print(f"Loaded {len(docs)} documents")

# Load all PDFs
pdf_loader = DirectoryLoader(
    path="./pdfs/",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader
)
```

---

### 9.4 WebBaseLoader
Scrapes text from web URLs using BeautifulSoup:

```python
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://en.wikipedia.org/wiki/LangChain")
docs = loader.load()

print(docs[0].page_content[:500])
print(docs[0].metadata)  # {'source': 'https://...', 'title': '...'}

# Load multiple URLs at once
loader = WebBaseLoader([
    "https://langchain.com/docs",
    "https://python.langchain.com/"
])
docs = loader.load()
```

> **Limitation:** Doesn't handle JavaScript-heavy pages (use `SeleniumURLLoader` for that).

---

### 9.5 CSVLoader
Loads CSV — one Document per row:

```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    file_path="data.csv",
    source_column="title"  # which column to use as source metadata
)
docs = loader.load()

# Each row becomes a Document
print(docs[0].page_content)  # "column1: val1\ncolumn2: val2\n..."
```

---

### 9.6 Load vs Lazy Load
```python
# load() — loads everything into memory at once
docs = loader.load()  # returns List[Document]

# lazy_load() — generator, loads one at a time (memory efficient for large files)
for doc in loader.lazy_load():
    process(doc)
```

### Other Useful Loaders
| Loader | Source |
|---|---|
| `UnstructuredFileLoader` | Word, Excel, HTML, images |
| `ArxivLoader` | Research papers from arXiv |
| `YoutubeLoader` | YouTube transcripts |
| `NotionDBLoader` | Notion databases |
| `SeleniumURLLoader` | JavaScript-rendered pages |
| `JSONLoader` | JSON files with jq filter |

---

## 10. Text Splitters

### What is Text Splitting?
Text splitting breaks **large documents into smaller chunks** that fit within model token limits and improve retrieval quality.

**Why Split?**
1. **Token limits** — Models have maximum context windows (8K, 32K tokens)
2. **Better retrieval** — Small, focused chunks are retrieved more accurately
3. **Memory efficiency** — Process large documents without loading everything at once

**Key parameters:**
- `chunk_size` — Maximum size of each chunk (in characters or tokens)
- `chunk_overlap` — How much consecutive chunks share (for continuity)

---

### 10.1 Length-Based Splitting (CharacterTextSplitter)
Splits purely by character count:

```python
from langchain_text_splitters import CharacterTextSplitter

text = "Your very long document text here..."

splitter = CharacterTextSplitter(
    separator="\n\n",     # split on double newlines preferably
    chunk_size=1000,      # max 1000 characters per chunk
    chunk_overlap=200     # 200 chars overlap between chunks
)

chunks = splitter.create_documents([text])
# Or split a list of existing Documents:
# chunks = splitter.split_documents(docs)

print(f"Created {len(chunks)} chunks")
print(chunks[0].page_content)
```

---

### 10.2 Recursive Character Text Splitter (Most Common)
Tries to split on `\n\n`, then `\n`, then spaces, then characters — preserving semantic structure:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]  # tries these in order
)

# From raw text
chunks = splitter.create_documents([long_text])

# From loaded documents
chunked_docs = splitter.split_documents(loaded_docs)

print(f"Total chunks: {len(chunked_docs)}")
print(chunked_docs[0].page_content)
print(chunked_docs[0].metadata)  # inherits metadata from original doc
```

> **This is the most widely used splitter.** Use it as your default.

---

### 10.3 Document-Structured Based (Markdown / Code)
Respects the document's natural structure:

```python
from langchain_text_splitters import MarkdownTextSplitter, Language
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Markdown-aware
md_splitter = MarkdownTextSplitter(chunk_size=500, chunk_overlap=50)

# Code-aware (splits on function/class boundaries)
python_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=1000,
    chunk_overlap=100
)
```

---

### 10.4 Semantic Meaning-Based Splitting
Splits based on **semantic similarity** between sentences — keeps related sentences together regardless of length:

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

semantic_splitter = SemanticChunker(
    embeddings=OpenAIEmbeddings(),
    breakpoint_threshold_type="percentile",  # or "standard_deviation"
    breakpoint_threshold_amount=95
)

docs = semantic_splitter.create_documents([long_text])
```

> **Semantic chunking** is more expensive (requires embeddings) but produces higher-quality chunks for RAG.

### Splitter Quick Reference
| Splitter | Best For |
|---|---|
| `RecursiveCharacterTextSplitter` | General purpose (default choice) |
| `CharacterTextSplitter` | Simple length-based splits |
| `MarkdownTextSplitter` | Markdown documents |
| `RecursiveCharacterTextSplitter.from_language` | Source code |
| `SemanticChunker` | High-quality RAG (expensive) |

---

## 11. Vector Stores

### What Are Vector Stores?
A vector store is a system designed to **store and retrieve data represented as numerical vectors (embeddings)**. When you embed text, you get a vector — and similar texts produce similar vectors. This enables **semantic search**.

**Key Features:**
1. **Storage** — Persist vectors with associated text + metadata
2. **Similarity Search** — Find vectors most similar to a query vector
3. **Indexing** — Fast approximate nearest-neighbor lookups
4. **CRUD Operations** — Add, read, update, delete vectors

### Vector Store vs Vector Database
| | Vector Store | Vector Database |
|---|---|---|
| **Scale** | Small-to-medium, local | Production, large-scale |
| **Features** | Basic similarity search | Distributed, secure, ACID |
| **Examples** | FAISS, Chroma | Qdrant, Milvus, Weaviate, Pinecone |
| **Use case** | Prototyping, development | Enterprise production |

---

### 11.1 Chroma (In-Memory & Persistent)
Chroma is a lightweight, open-source vector store ideal for local development:

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

# Documents to store
docs = [
    Document(page_content="Virat Kohli is RCB's best batsman.", metadata={"team": "RCB"}),
    Document(page_content="MS Dhoni leads CSK with calm captaincy.", metadata={"team": "CSK"}),
    Document(page_content="Rohit Sharma captained MI to 5 IPL titles.", metadata={"team": "MI"}),
    Document(page_content="Jasprit Bumrah is MI's lethal fast bowler.", metadata={"team": "MI"}),
]

# Initialize with persistent storage
vector_store = Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory="./chroma_db",  # saves to disk
    collection_name="ipl_players"
)

# Add documents
ids = vector_store.add_documents(docs)

# Similarity search
results = vector_store.similarity_search(
    query="Who is the best bowler?",
    k=2  # top 2 results
)
for doc in results:
    print(doc.page_content)

# Search with score (lower distance = more similar)
results_with_score = vector_store.similarity_search_with_score(
    query="captain",
    k=2
)
for doc, score in results_with_score:
    print(f"Score: {score:.4f} | {doc.page_content}")

# Metadata filtering
csk_docs = vector_store.similarity_search_with_score(
    query="",
    filter={"team": "CSK"}
)

# Update a document
updated_doc = Document(page_content="Updated content here", metadata={"team": "RCB"})
vector_store.update_document(document_id=ids[0], document=updated_doc)

# Delete a document
vector_store.delete(ids=[ids[0]])
```

---

### 11.2 FAISS (Fast Similarity Search)
FAISS is an in-memory vector store by Facebook — very fast for large-scale similarity search:

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Create from documents
vector_store = FAISS.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings()
)

# Save to disk
vector_store.save_local("faiss_index")

# Load from disk
loaded_store = FAISS.load_local(
    "faiss_index",
    embeddings=OpenAIEmbeddings(),
    allow_dangerous_deserialization=True
)

# Search
results = loaded_store.similarity_search("best batsman", k=3)
```

---

### 11.3 Creating from Documents (Shortcut)
```python
# Both Chroma and FAISS support from_documents()
vector_store = Chroma.from_documents(
    documents=chunked_docs,
    embedding=OpenAIEmbeddings(),
    persist_directory="./db"
)

# Convert to retriever directly
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
```

---

## 12. Retrievers

### What Are Retrievers?
A Retriever is a component that **fetches relevant documents** from a data source given a user query. All retrievers in LangChain are **Runnables** — they implement `.invoke()`.

```python
# All retrievers work the same way:
docs = retriever.invoke("Your question here")
# Returns List[Document]
```

---

### 12.1 Wikipedia Retriever
Queries Wikipedia's API directly:

```python
from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(top_k_results=2, lang="en")
docs = retriever.invoke("History of India and Pakistan")

for doc in docs:
    print(doc.page_content[:300])
    print(doc.metadata)  # {'title': '...', 'summary': '...'}
```

---

### 12.2 Vector Store Retriever (Most Common)
Fetches documents based on **semantic similarity** using embeddings:

```python
# Method 1: from vector store
retriever = vector_store.as_retriever(
    search_type="similarity",    # or "mmr"
    search_kwargs={"k": 4}       # top 4 results
)

# Use it
docs = retriever.invoke("What is LangChain?")
for doc in docs:
    print(doc.page_content)
```

---

### 12.3 MMR (Maximal Marginal Relevance)
MMR retrieves results that are **relevant** to the query but **diverse** from each other — avoids returning 3 near-identical documents:

```python
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,               # how many to return
        "lambda_mult": 0.5    # 0 = max diversity, 1 = max relevance
    }
)

results = retriever.invoke("What is LangChain used for?")
```

> **When to use MMR:** When your corpus has many similar documents and you want diverse, non-redundant results.

---

### 12.4 Multi-Query Retriever
Uses an LLM to **generate multiple query variations** and aggregates results — reduces the impact of poorly-worded queries:

```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

# Original query: "How to improve energy levels?"
# LLM generates: ["What boosts energy?", "Ways to reduce fatigue?", "Natural energy tips?"]
# Retrieves docs for all 3 queries, deduplicates

multiquery_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
    llm=ChatOpenAI(model="gpt-3.5-turbo")
)

docs = multiquery_retriever.invoke("How to improve energy levels and maintain balance?")
print(f"Retrieved {len(docs)} docs")
```

---

### 12.5 Contextual Compression Retriever
First retrieves documents, then **uses an LLM to compress each document** — keeping only the parts relevant to the query:

```python
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI

# Step 1: Base retriever
base_retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# Step 2: Compressor — uses LLM to extract relevant parts
compressor = LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-3.5-turbo"))

# Step 3: Combine
compression_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor
)

# Returns compressed, highly relevant doc snippets
docs = compression_retriever.invoke("What is photosynthesis?")
for doc in docs:
    print(doc.page_content)  # only relevant sentences, not full docs
```

### Retriever Comparison
| Retriever | Speed | Quality | Use Case |
|---|---|---|---|
| `VectorStoreRetriever` | Fast | Good | Standard retrieval |
| `MMR` | Fast | Diverse | Avoid redundant results |
| `MultiQueryRetriever` | Slow (LLM calls) | Better recall | Complex/ambiguous queries |
| `ContextualCompression` | Slowest | Highest precision | When context window is limited |

---

## 13. RAG (Retrieval-Augmented Generation)

### What is RAG?
RAG is a technique that combines **information retrieval** with **language generation**. Instead of relying solely on the model's training data, RAG fetches relevant external documents and uses them as context to generate accurate, up-to-date answers.

**Benefits:**
- Use up-to-date information (beyond training cutoff)
- Better privacy (keep data in your own systems)
- No document size limits (query only relevant chunks)
- Grounded, verifiable answers

### RAG Pipeline — 4 Stages

```
INDEXING (one-time setup)                 QUERY (real-time)
┌──────────────────────────────────┐      ┌─────────────────────────────┐
│ 1. Document Ingestion            │      │ 1. User Query               │
│    (Load PDFs, URLs, DBs)        │      │                             │
│ 2. Text Chunking                 │      │ 2. Retrieval                │
│    (Split into small pieces)     │  →→→ │    (Find similar chunks)    │
│ 3. Embedding Generation          │      │                             │
│    (Convert chunks to vectors)   │      │ 3. Augmentation             │
│ 4. Store in Vector Store         │      │    (Combine query + context)│
└──────────────────────────────────┘      │                             │
                                          │ 4. Generation               │
                                          │    (LLM generates answer)   │
                                          └─────────────────────────────┘
```

---

### Complete RAG Implementation
```python
import os
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# ── STEP 1a: Document Ingestion ──────────────────────────────
video_id = "Gfr50f6ZBvo"
transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
transcript = " ".join(chunk["text"] for chunk in transcript_list)

# ── STEP 1b: Text Splitting ───────────────────────────────────
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
print(f"Total chunks: {len(chunks)}")

# ── STEP 1c & 1d: Embed + Store ──────────────────────────────
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeddings)

# ── STEP 2: Retrieval ──────────────────────────────────────────
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# ── STEP 3: Augmentation Prompt ───────────────────────────────
prompt = PromptTemplate(
    template="""You are a helpful assistant.
Answer ONLY from the provided context.
If the context is insufficient, say you don't know.

Context:
{context}

Question: {question}
""",
    input_variables=["context", "question"]
)

# ── STEP 4: Build RAG Chain ───────────────────────────────────
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

rag_chain = (
    RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })
    | prompt
    | llm
    | StrOutputParser()
)

# Run it!
answer = rag_chain.invoke("What is discussed about nuclear fusion in this video?")
print(answer)
```

---

### RAG Improvements & Advanced Techniques
```
RAG Improvements
├── UI Enhancements (Streamlit, Gradio)
├── Evaluation (RAGAS, LangSmith)
├── Indexing
│   ├── Better document loaders
│   ├── Semantic chunking
│   └── Metadata enrichment
├── Pre-Retrieval
│   ├── Query rewriting with LLM
│   ├── Multi-query generation
│   └── Domain-aware routing
├── During Retrieval
│   ├── MMR (diversity)
│   ├── Hybrid search (keyword + semantic)
│   └── Reranking
├── Post-Retrieval
│   └── Contextual compression
├── Augmentation
│   ├── Better prompt templates
│   └── Context window optimization
└── Generation
    ├── Answer with citations
    └── Guardrailing
```

---

## 14. Tools

### What Are Tools?
A **Tool** is a Python function (or API wrapper) packaged so that an LLM can **understand and call it** when needed. Tools extend what an LLM can do — letting it take real-world actions.

> **Tool = Function + Description + Schema**
> The description tells the LLM *when* to use the tool. The schema tells it *how* to call it.

---

### 14.1 Built-in Tools
LangChain provides pre-built tools you can use directly:

```python
# DuckDuckGo Search
from langchain_community.tools import DuckDuckGoSearchRun

search = DuckDuckGoSearchRun()
result = search.invoke("Top AI news today")
print(result)

# Tool metadata
print(search.name)         # "duckduckgo_search"
print(search.description)  # What the LLM reads to decide when to use it
print(search.args)         # Input schema

# Shell Tool (execute commands)
from langchain_community.tools import ShellTool
shell = ShellTool()
print(shell.invoke("ls -la"))
```

---

### 14.2 Custom Tools — Method 1: `@tool` Decorator (Simplest)
```python
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """
    Fetches the current weather for a given city name.
    Use this when the user asks about weather conditions.
    """
    import requests
    url = f"https://api.weatherstack.com/current?access_key=YOUR_KEY&query={city}"
    response = requests.get(url)
    data = response.json()
    return f"Temperature: {data['current']['temperature']}°C, {data['current']['weather_descriptions'][0]}"

# Inspect the tool
print(get_weather.name)          # "get_weather"
print(get_weather.description)   # your docstring
print(get_weather.args)          # {'city': {'type': 'string'}}

# Invoke manually
result = get_weather.invoke({"city": "Mumbai"})
```

---

### 14.3 Custom Tools — Method 2: `StructuredTool`
More explicit control over input schema:

```python
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class MultiplyInput(BaseModel):
    a: int = Field(description="The first number")
    b: int = Field(description="The second number")

def multiply_func(a: int, b: int) -> int:
    return a * b

multiply_tool = StructuredTool.from_function(
    func=multiply_func,
    name="multiply",
    description="Multiplies two integers together",
    args_schema=MultiplyInput
)

print(multiply_tool.invoke({"a": 6, "b": 7}))  # 42
```

---

### 14.4 Custom Tools — Method 3: `BaseTool` Class
Maximum control — full OOP approach:

```python
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type

class CalculatorInput(BaseModel):
    expression: str = Field(description="Mathematical expression to evaluate, e.g. '2 + 3 * 4'")

class CalculatorTool(BaseTool):
    name: str = "calculator"
    description: str = "Evaluates a mathematical expression and returns the result."
    args_schema: Type[BaseModel] = CalculatorInput

    def _run(self, expression: str) -> str:
        try:
            result = eval(expression)  # In production, use a safer evaluator
            return str(result)
        except Exception as e:
            return f"Error: {e}"

calc = CalculatorTool()
print(calc.invoke({"expression": "2 ** 10"}))  # "1024"
```

---

### 14.5 Toolkits
A **Toolkit** is a **bundle of related tools** packaged together:

```python
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Add two numbers together"""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers together"""
    return a * b

@tool
def divide(a: float, b: float) -> float:
    """Divide a by b"""
    if b == 0:
        return "Cannot divide by zero"
    return a / b

class MathToolkit:
    def get_tools(self):
        return [add, multiply, divide]

toolkit = MathToolkit()
tools = toolkit.get_tools()  # pass this list to an agent
```

---

## 15. Tool Calling

### What is Tool Calling?
Tool calling is the mechanism by which an LLM **decides which tool to call, with what arguments**, and then the result is fed back to the LLM to generate a final answer. It's how you give LLMs the ability to take actions.

**Flow:**
```
User Message → LLM (with tools bound) → LLM decides to call tool
     → Tool executes → Result returned to LLM → Final answer
```

---

### 15.1 Tool Binding
Attach tools to an LLM so it knows what's available:

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools([multiply])

# Now the LLM can "see" the tool
response = llm_with_tools.invoke("Can you multiply 12 by 15?")
print(response.tool_calls)
# [{'name': 'multiply', 'args': {'a': 12, 'b': 15}, 'id': '...', 'type': 'tool_call'}]
```

---

### 15.2 Full Tool Calling Flow
```python
from langchain_core.messages import HumanMessage, ToolMessage

# Step 1: User message
messages = [HumanMessage(content="What is 42 multiplied by 17?")]

# Step 2: LLM decides to call tool
ai_response = llm_with_tools.invoke(messages)
messages.append(ai_response)

# Step 3: Execute the tool
if ai_response.tool_calls:
    tool_call = ai_response.tool_calls[0]
    result = multiply.invoke(tool_call)  # ToolMessage returned
    messages.append(result)

# Step 4: LLM generates final answer with tool result
final = llm_with_tools.invoke(messages)
print(final.content)  # "42 multiplied by 17 is 714."
```

---

### 15.3 InjectedToolArg (Hidden Arguments)
Some arguments should be injected programmatically (not by the LLM):

```python
from langchain_core.tools import tool, InjectedToolArg
from typing import Annotated
import requests, json

@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """Fetches currency conversion rate between two currencies"""
    url = f"https://v6.exchangerate-api.com/v6/YOUR_KEY/pair/{base_currency}/{target_currency}"
    return requests.get(url).json()

@tool
def convert_currency(
    base_value: float,
    conversion_rate: Annotated[float, InjectedToolArg]  # LLM cannot see/set this
) -> float:
    """Convert a currency value using a given rate"""
    return base_value * conversion_rate

# The LLM sees only base_value; conversion_rate is injected by us
llm_with_tools = llm.bind_tools([get_conversion_factor, convert_currency])

messages = [HumanMessage("Convert 100 USD to INR")]
ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

conversion_rate = None
for tool_call in ai_msg.tool_calls:
    if tool_call["name"] == "get_conversion_factor":
        result = get_conversion_factor.invoke(tool_call)
        conversion_rate = json.loads(result.content)["conversion_rate"]
        messages.append(result)
    elif tool_call["name"] == "convert_currency":
        tool_call["args"]["conversion_rate"] = conversion_rate  # inject it
        result = convert_currency.invoke(tool_call)
        messages.append(result)

final = llm_with_tools.invoke(messages)
print(final.content)
```

---

## 16. Agents

### What Are AI Agents?
An **AI Agent** is an LLM-powered system that can **autonomously think, decide, and take actions** using tools to achieve a goal. Instead of a fixed chain, agents dynamically decide what steps to take based on the situation.

```
┌─────────────────────────────────────────────────────────────┐
│                      AI AGENT LOOP                          │
│                                                             │
│  User Query → [Thought] → [Action: Tool Call]               │
│               ↑               ↓                             │
│           [Observation] ← [Tool Result]                     │
│               ↓                                             │
│          [Final Answer] (when done)                         │
└─────────────────────────────────────────────────────────────┘
```

---

### 16.1 ReAct Pattern
**ReAct (Reasoning + Acting)** is the most common agent pattern. The LLM interleaves:
- **Thought** — internal reasoning ("I need to find the capital first...")
- **Action** — tool call ("search('capital of Madhya Pradesh')")
- **Observation** — tool result ("Bhopal")
- Repeat until the final answer is reached

```
Question: Find the capital of Madhya Pradesh and its weather.

Thought: I need to find the capital of Madhya Pradesh first.
Action: duckduckgo_search("capital of Madhya Pradesh")
Observation: The capital of Madhya Pradesh is Bhopal.

Thought: Now I need the current weather in Bhopal.
Action: get_weather_data("Bhopal")
Observation: Temperature: 32°C, Sunny.

Thought: I have all the information I need.
Final Answer: The capital of Madhya Pradesh is Bhopal. Current weather: 32°C, Sunny.
```

---

### 16.2 Building a ReAct Agent
```python
import os
os.environ["OPENAI_API_KEY"] = "your-api-key"

from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
import requests

# Step 1: Define tools
search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city: str) -> str:
    """Fetches the current weather data for a given city"""
    url = f"https://api.weatherstack.com/current?access_key=YOUR_KEY&query={city}"
    return requests.get(url).json()

# Step 2: Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# Step 3: Pull the ReAct prompt from LangChain Hub
prompt = hub.pull("hwchase17/react")

# Step 4: Create the ReAct agent
agent = create_react_agent(
    llm=llm,
    tools=[search_tool, get_weather_data],
    prompt=prompt
)

# Step 5: Wrap with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=True,       # shows the Thought/Action/Observation loop
    max_iterations=5    # prevent infinite loops
)

# Step 6: Run it!
response = agent_executor.invoke({
    "input": "Find the capital of Madhya Pradesh, then find its current weather."
})
print(response["output"])
```

---

### 16.3 Agent vs Chain
| | Chain | Agent |
|---|---|---|
| **Steps** | Fixed, predetermined | Dynamic, decided at runtime |
| **Control** | You define the flow | LLM decides the flow |
| **Tools** | Optional | Central to operation |
| **Use when** | Predictable workflows | Open-ended tasks |
| **Example** | PDF → Summarize | "Research and compare X and Y" |

---

## 17. Memory

### What is Memory?
LLM API calls are **stateless** — each call is independent with no memory of previous calls. LangChain's Memory components let you **persist conversation state** across turns.

### Types of Memory

#### ConversationBufferMemory
Stores the **full conversation transcript**:
```python
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain

llm = ChatOpenAI()
memory = ConversationBufferMemory()

conversation = ConversationChain(llm=llm, memory=memory, verbose=True)

conversation.predict(input="Hi, my name is Alice!")
conversation.predict(input="What's my name?")  # remembers "Alice"
```

#### ConversationBufferWindowMemory
Only keeps the **last N exchanges** — prevents context window overflow:
```python
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(k=5)  # only last 5 exchanges
```

#### ConversationSummaryMemory
**Summarizes older conversation** to save tokens while preserving key info:
```python
from langchain.memory import ConversationSummaryMemory

memory = ConversationSummaryMemory(llm=ChatOpenAI())
# Older messages get summarized instead of stored verbatim
```

#### Manual History Management (Modern Approach)
```python
from langchain_core.messages import HumanMessage, AIMessage

# Maintain history as a list
chat_history = []

def chat(user_message: str) -> str:
    chat_history.append(HumanMessage(content=user_message))
    response = llm.invoke(chat_history)
    chat_history.append(response)
    return response.content

print(chat("My name is Bob."))
print(chat("What's my name?"))  # "Your name is Bob."
```

---

## 18. Quick Reference Cheatsheet

### Installation Commands
```bash
pip install langchain langchain-core langchain-community langchain-openai
pip install langchain-anthropic langchain-google-genai langchain-huggingface
pip install chromadb faiss-cpu tiktoken
pip install langchain-text-splitters langchain-experimental
pip install pypdf beautifulsoup4 requests duckduckgo-search
```

---

### Core Imports Cheatsheet
```python
# Models
from langchain_openai import ChatOpenAI, OpenAI, OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

# Prompts
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.prompts import FewShotPromptTemplate

# Messages
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Output Parsers
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain.output_parsers import PydanticOutputParser, StructuredOutputParser, ResponseSchema

# Runnables (LCEL)
from langchain_core.runnables import RunnableSequence, RunnableParallel
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableBranch

# Document Loaders
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, DirectoryLoader,
    WebBaseLoader, CSVLoader
)

# Text Splitters
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_text_splitters import MarkdownTextSplitter

# Vector Stores
from langchain_community.vectorstores import Chroma, FAISS

# Retrievers
from langchain_community.retrievers import WikipediaRetriever
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

# Tools
from langchain_core.tools import tool
from langchain.tools import StructuredTool, BaseTool
from langchain_community.tools import DuckDuckGoSearchRun, ShellTool

# Agents
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
```

---

### One-Liner Patterns
```python
# Simple chat
llm.invoke("Hello!").content

# Prompt → LLM → String
(PromptTemplate.from_template("Tell me about {topic}") | llm | StrOutputParser()).invoke({"topic": "AI"})

# Structured output
llm.with_structured_output(MyPydanticModel).invoke("text to extract from")

# RAG in 5 lines
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(loader.load())
store = FAISS.from_documents(chunks, OpenAIEmbeddings())
retriever = store.as_retriever(search_kwargs={"k": 4})
chain = ({"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser())

# Agent
agent_executor.invoke({"input": "Your task here"})["output"]
```

---

### Key Concepts at a Glance
| Concept | One-liner |
|---|---|
| **LangChain** | Framework for building LLM applications |
| **LLM** | Text in → Text out (old style) |
| **Chat Model** | Messages in → Message out (modern) |
| **Embeddings** | Text → Dense vector for similarity search |
| **PromptTemplate** | Reusable prompt with placeholders |
| **Chain** | Compose components with `\|` pipe operator |
| **LCEL** | Modern way to compose runnables with `\|` |
| **Document** | `page_content` + `metadata` object |
| **Text Splitter** | Break large docs into small chunks |
| **Vector Store** | Store + search embeddings |
| **Retriever** | Fetch relevant docs for a query |
| **RAG** | Retrieve → Augment → Generate |
| **Tool** | Python function an LLM can call |
| **Tool Calling** | LLM selects & calls tools autonomously |
| **Agent** | LLM that decides its own steps using tools |
| **ReAct** | Thought → Action → Observation loop |
| **Memory** | Persist state across conversation turns |

---

### Common Gotchas & Tips
```
✅ Always use type hints with @tool — they define the args schema
✅ Docstrings are crucial for tools — the LLM reads them to decide when to call
✅ Use chunk_overlap > 0 to avoid splitting sentences at chunk boundaries
✅ verbose=True in AgentExecutor shows the full reasoning loop
✅ RunnablePassthrough preserves original input in parallel branches
✅ with_structured_output is more reliable than output parsers for JSON
✅ MMR retriever > similarity when you have many redundant documents

⚠️  LLM calls are stateless — implement memory explicitly
⚠️  FAISS is in-memory only — save/load_local for persistence
⚠️  Chroma persist_directory must be set for disk persistence
⚠️  max_iterations in AgentExecutor prevents infinite loops
⚠️  ChatOpenAI returns AIMessage — use .content for the text
⚠️  InjectedToolArg hides arguments from the LLM (inject them yourself)
```

---

### Resources & Links
| Resource | URL |
|---|---|
| LangChain Docs | https://python.langchain.com/docs |
| LangChain Hub (prompts) | https://smith.langchain.com/hub |
| LangSmith (debugging) | https://smith.langchain.com |
| CampusX GitHub | https://github.com/campusx-official |
| HuggingFace Models | https://huggingface.co/models |
| Ollama (local LLMs) | https://ollama.com |
| GeeksForGeeks Tutorial | https://geeksforgeeks.org/data-science/langchain-tutorial |

---

*Built from: CampusX LangChain curriculum, LangChain official docs, GeeksForGeeks tutorial*
*Covers: Models · Prompts · Output Parsers · Structured Output · Chains · LCEL · Document Loaders · Text Splitters · Vector Stores · Retrievers · RAG · Tools · Tool Calling · Agents · Memory*
