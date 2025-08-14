# 📚 Multi-File RAG Q&A System

## 🚀 Overview
This is a **Retrieval-Augmented Generation (RAG)** question-answering system that allows users to upload **multiple files** (PDF, DOCX, TXT, CSV) and ask **any type of question** (*What, How, When, Where, Difference, Example*).  

It retrieves the most relevant document chunks using **semantic search** and then generates answers using the **Gemini API**, with features like accuracy score, highlighted matches, live typing effect, and clickable Q&A history.

---

## ✨ Features
- 📂 **Multi-file support** – Upload PDF, DOCX, TXT, CSV in one session.
- 🔍 **Semantic retrieval** – Uses sentence embeddings for context-aware search.
- 🖍 **Highlighting** – Shows exactly where the answer came from.
- 📊 **Accuracy score** – Confidence score for each answer.
- ⌨ **Live typing effect** – More engaging UI for presentations.
- 📜 **Q&A history** – Clickable past queries for instant re-run.
- 🎨 **File-type icons & colors** – Visually appealing interface.

---

## 🏗 Architecture
1. **File Upload** → User uploads documents.
2. **Text Extraction & Cleaning** → Reads and formats document text.
3. **Chunking & Embedding** → Converts chunks into embeddings.
4. **Query Processing** → Finds most relevant chunks.
5. **Answer Generation** → Passes chunks to Gemini API for answers.
6. **Interactive Display** → Shows answer with highlights, accuracy, and sources.

---

## 📂 Project Structure
