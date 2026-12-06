
# MiniRAG — Marmara University

Academic group project developed for the Object-Oriented Software Design
course (CSE3063) at Marmara University, Faculty of Engineering.

**Academic year:** 2025–2026  
**Group:** 13  
**Languages:** Java and Python

## Project Overview

MiniRAG is a lightweight university question-answering system inspired
by Retrieval-Augmented Generation (RAG) architectures.

The system retrieves relevant information from a local corpus of
university documents and provides answers accompanied by source citations.

It is designed to assist students with questions related to:

- University regulations and academic policies
- Course information and prerequisites
- Academic staff
- Registration procedures
- Frequently asked questions

The project focuses on modular software architecture, information
retrieval, configurable ranking strategies and system evaluation.

## Technologies

- Java
- Python
- NumPy
- Sentence Transformers
- Gson
- JSON and JSONL
- UML modelling
- Python unittest
- Git and GitHub

## System Architecture

The system is designed around a modular processing pipeline:

    User Question
         |
    Intent Detection
         |
    Query Writing
         |
    Information Retrieval
         |
    Reranking
         |
    Answer Construction
         |
    Answer and Source Citations

Additional components include execution tracing, persistent query
caching, batch processing and evaluation tools.

The architecture separates the responsibilities of the individual
components to support configurable behaviour and extensibility.

## Development Stages

### Iteration 1 — Java

- Deterministic keyword-based information retrieval
- Rule-based intent detection
- Heuristic query processing
- Template-based answer construction
- Source citations
- UML design documentation

### Java to Python Migration

- Migration of the original Java architecture to Python
- Implementation of equivalent pipeline components
- Adaptation of data models and interfaces
- Unit testing

### Iteration 2 — Python

Extensions implemented or represented in the source code include:

- Sentence embeddings and cosine similarity
- Configurable ranking strategies
- Batch question processing
- JSONL result reporting
- Persistent query caching
- Evaluation scripts
- Execution tracing

## Batch Processing and Evaluation

The batch execution interface is designed to process multiple questions
from a JSONL input file and export structured results containing:

- Question identifier
- Original question
- Answer
- Source citations
- Execution latency

The evaluation tools compare retrieved document references against
expected document identifiers and report:

- Coverage@k
- Top-1 document accuracy
- Average response latency
- 95th-percentile latency

A persistent JSON-based query cache is also included to support reuse
of previously generated answers for repeated questions.

## Repository Structure

    CSE3063F25Grp13/
    ├── Iteration 1/
    ├── Java to Python/
    └── Iteration 2/

Each directory contains the corresponding implementation and/or
supporting academic documentation.

## Current Status

This repository preserves an academic software project developed
through multiple iterations.

The final Python iteration contains unresolved integration issues,
including the pipeline entry point and the compatibility between
batch output and evaluation scripts.

The system uses retrieval-based answer construction rather than
an integrated generative large language model.

This project is not intended for production use.

## Contributors

Developed collaboratively by Group 13 as part of the Object-Oriented
Software Design course at Marmara University.

The repository's contributor history reflects the collaborative
development of the project.

## Academic Context

Marmara University  
Faculty of Engineering  
Department of Computer Engineering  
CSE3063 — Object-Oriented Software Design
