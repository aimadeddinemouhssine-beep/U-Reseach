# U-Research

Local-first AI assistant for searching scientific articles and displaying Web of Science bibliographic metadata at **EMINES – UM6P** (Mohammed VI Polytechnic University).

## Overview

**U-Research** is an open-source, local-first research assistant designed to help students and researchers discover scientific literature, manage bibliographic metadata (including Web of Science style records), and organize research workflows while keeping sensitive data and local models under user control.

## Key Features

- **Local-First Architecture**: Runs smoothly with local LLM backends (such as Ollama) and local configuration/history storage without exposing API keys or credentials in source code.
- **Scientific Literature Search**: Queries academic sources and aggregates relevant article metadata for faster literature reviews.
- **Bibliographic Metadata Display**: Formats and displays structured citation and bibliographic details suited for academic work at EMINES – UM6P.
- **Privacy & Security**: Reads external API keys from environment variables or local git-ignored files rather than hardcoding secrets.

## Tech Stack & Setup

1. Clone the repository:
   ```bash
   git clone [https://github.com/aimadeddinemouhssine-beep/U-Research.git](https://github.com/aimadeddinemouhssine-beep/U-Research.git)
   cd U-Research
