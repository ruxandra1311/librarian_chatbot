# Librarian Chatbot (RAG + FastAPI + Pinecone + OpenAI)

## Overview

This project implements a librarian chatbot that recommends books and provides summaries using a Retrieval-Augmented Generation (RAG) architecture.

The system integrates:
- A FastAPI backend for API and frontend serving
- A browser-based chat interface
- A chatbot engine powered by OpenAI and Pinecone

The chatbot is capable of:
- Interpreting natural language queries (e.g., "I want a book about friendship and magic")
- Performing semantic search over stored book data
- Generating coherent recommendations using a language model
- Retrieving full summaries from a structured dataset
- Maintaining short-term conversational context

---

## Project Structure
User Query
→ Embedding (OpenAI)
→ Vector Search (Pinecone)
→ Retrieve Relevant Summaries
→ Select Best Match
→ Fetch Full Summary (JSON)
→ Generate Response (LLM)


---

## Detailed Processing Flow

### Step 1: User Input
The user submits a natural language query via the web interface.

### Step 2: Embedding Generation
The query is converted into a vector representation using OpenAI embeddings.

### Step 3: Semantic Retrieval
The embedding is sent to Pinecone, which returns the most similar stored vectors corresponding to book summaries.

### Step 4: Result Selection
The system selects the top-ranked result and extracts the associated book title.

### Step 5: Summary Retrieval
The full summary is retrieved from a local JSON file using a lookup function:

    ```bash
    get_full_summary_by_title(title)
    ```

### Step 6: Response Generation
The language model generates a response using:
- The original user query
- Retrieved contextual information
- The selected book title

### Step 7: Output Formatting
The response is returned in a structured format:

 ```bash
Recommendation: <text>
Full Summary: <text>
```

---

## Function Calling (Optional)

The system optionally supports OpenAI function calling, where the model can request execution of predefined functions such as:

```bash
get_full_summary_by_title(title)
```


However, for reliability and determinism, most logic is executed explicitly in Python rather than relying on model-driven function calls.

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd librarian-chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```


Activate the environment:

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```


### 4. Configure Environment Variables

Windows:

```bash
set OPENAI_API_KEY=your_openai_key
set PINECONE_API_KEY=your_pinecone_key
set PINECONE_INDEX_NAME=librarian-book-summaries
```


### 5. Convert DOCX to JSON

Run the transformation script:

```bash
python app/transform_docx.py
```

This generates:

```bash
app/data/full_summaries.json
```

### 6. Populate Pinecone Index

If not already populated:
- Chunk the document content
- Generate embeddings
- Upload vectors to Pinecone

### 7. Run the Application

```bash
uvicorn app.main:app --reload
```

### 8. Access the Application

Open a browser and navigate to:

```bash
http://127.0.0.1:8000/
```

---

## CLI Usage (Optional)

The chatbot can also be executed in command-line mode:

```bash
python app/chatbot.py
```

---

## Example Interaction


User: I want a book about friendship and magic

Bot: I recommend Harry Potter and the Sorcerer's Stone because it combines strong friendship themes with a magical world.

Full Summary:
Harry Potter, an orphan raised by cruel relatives...


---

## Common Issues

### Summary Not Found
Cause: Title mismatch between retrieved result and JSON data  
Solution: Normalize titles (e.g., lowercase, remove prefixes)

### No Results from Pinecone
Verify:
- Index name
- Embedding dimensions
- Data insertion process

### Inconsistent Output Formatting
Use stricter prompts or structured outputs (e.g., JSON)

### Truncated Responses
- Increase token limits in model configuration
- Validate retrieved context integrity

---

## Future Improvements

- Add an inappropriate language filter: If the user sends messages containing offensive words, the chatbot should respond politely and should not send the prompt to the LLM.
- Text to Speech: Provide users with the ability to listen to book recommendations and summaries. Add an option in the interface (CLI or Streamlit) that the user can press.After the chatbot provides a recommendation + detailed summary, optionally convert the text into audio and either save the file or play it directly.
- Speech to Text: Allow users to interact with the chatbot using voice commands. Add a “voice mode” button/option in the interface. If it is active, the application should: listen to the user’s microphone, transcribe the speech into text, and send the transcribed question to the chatbot.
- Image Generation: Generate a representative image for the recommended book (e.g., a suggestive cover, a scene, or a theme from the book) and display the generated image.

---

## Key Concepts

- Pinecone enables efficient semantic retrieval
- OpenAI enables natural language understanding and generation
- JSON provides reliable data access
- FastAPI connects backend logic with a web interface
- Python orchestrates the end-to-end RAG pipeline

---

## Summary

This project demonstrates a complete implementation of a RAG-based chatbot system, integrating retrieval mechanisms, language models, and a web interface into a cohesive application suitable for real-world use cases.