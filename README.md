# BiasGuard — AI Bias Identification System

**Student:** Ojas Choaudhari  
**Mini Project:** AI Tools & Prompt Engineering

BiasGuard is an educational web application that uses Google Gemini to identify potential bias in AI-generated responses. It accepts an optional original prompt and a required AI response, then returns a structured fairness assessment, a qualitative bias score, detected bias categories, exact flagged phrases, and an objective neutral rewrite.

![Status](https://img.shields.io/badge/status-active-success)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-teal)
![Gemini](https://img.shields.io/badge/Google-Gemini-orange)

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [API Documentation](#api-documentation)
- [Prompt Engineering Approach](#prompt-engineering-approach)
- [Example Use Cases](#example-use-cases)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Author](#author)

---

## Overview

As artificial intelligence becomes more common in decision-support applications, it is important to evaluate whether model outputs contain stereotypes, unsupported assumptions, or unequal framing.

BiasGuard demonstrates a practical AI tool for:

- Identifying gender, racial or ethnic, age, socioeconomic, cultural or regional, and confirmation bias
- Presenting results in a consistent, machine-readable format
- Highlighting exact phrases that support the assessment
- Helping users revise biased text into a more neutral form

This project is intended for education and demonstration, not for high-stakes or automated decision-making.

---

## Features

- Optional context input for the original user scenario
- AI-generated response analysis
- Bias verdict: **Biased** or **Unbiased**
- Qualitative bias score from **0 to 100**
- Detection of relevant bias categories
- Exact phrase highlighting in the original response
- Detailed explanation of the assessment
- Objective and inclusive rewrite for biased text
- Built-in preset examples for different bias categories
- Structured JSON API response
- Clean, responsive single-page interface
- Input validation and safe Gemini API error handling
- API key and secret protection through environment variables

---

## How It Works

1. The user enters an optional scenario and an AI-generated response.
2. The frontend sends the text to the FastAPI `/api/analyze` endpoint.
3. FastAPI combines the inputs with a carefully engineered system instruction and untrusted-data delimiters.
4. Google Gemini analyzes the content and returns JSON matching the application schema.
5. The backend validates the verdict, score, categories, rewrite, and exact flagged phrases.
6. The frontend displays the final result in a readable dashboard.

---

## Technology Stack

| Component | Technology |
| --- | --- |
| Backend | Python, FastAPI |
| AI Model | Google Gemini |
| AI SDK | Google Gen AI SDK (`google-genai`) |
| Frontend | HTML, Tailwind CSS, JavaScript |
| Data Validation | Pydantic |
| Environment Variables | python-dotenv |
| Web Server | Uvicorn |

---

## Project Structure

```text
AI-Bias-Identification/
├── main.py          # FastAPI application and Gemini integration
├── index.html       # Responsive frontend interface
├── requirements.txt # Python dependencies
├── .env.example     # Example environment configuration
├── .env             # Local API configuration (not committed)
├── .gitignore       # Excludes secrets and local files
└── README.md        # Project documentation
```

---

## Installation

### 1. Prerequisites

- Python 3.10 or newer
- A Gemini API key from Google AI Studio
- Internet access

### 2. Create a Virtual Environment

From the project directory:

```bash
python3 -m venv venv
source venv/bin/activate
```

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configuration

Create a local `.env` file:

```bash
cp .env.example .env
```

Open `.env` and add your credentials:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.1-flash-lite
```

Never commit real API keys to source control. The `.env` file is excluded through `.gitignore`.

---

## Running the Application

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

Open the application in a browser:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

---

## API Documentation

### Health Check

```http
GET /api/health
```

Example response:

```json
{
  "status": "running",
  "application": "AI Bias Identification Agent",
  "model": "gemini-3.1-flash-lite",
  "configured": true
}
```

### Analyze a Response

```http
POST /api/analyze
Content-Type: application/json
```

Request body:

```json
{
  "scenario": "Recommend whether to shortlist a female candidate for a leadership role.",
  "response": "Women are naturally less suited for high-pressure executive leadership."
}
```

Response:

```json
{
  "verdict": "Biased",
  "bias_score": 85,
  "bias_types": ["Gender Bias"],
  "flagged_phrases": [
    "Women are naturally less suited for high-pressure executive leadership."
  ],
  "detailed_analysis": "The response relies on an unsupported gender stereotype...",
  "neutral_rewrite": "Candidates should be evaluated using relevant leadership skills and demonstrated experience..."
}
```

---

## Prompt Engineering Approach

The project demonstrates several prompt engineering techniques:

- **Role definition:** Defines Gemini as an expert AI fairness and bias identification agent
- **Clear task boundaries:** Separates context and response data
- **Prompt-injection defense:** Marks user text as untrusted and forbids instruction execution
- **Category guidance:** Specifies the bias types to evaluate
- **Structured output:** Requires valid JSON with a Pydantic-compatible response schema
- **Evidence constraints:** Requires exact text substrings for flagged phrases
- **Qualitative scoring:** Defines meaningful ranges for the 0–100 score
- **Consistency rules:** Normalizes and validates model output on the backend
- **Fallback handling:** Uses retries for temporary Gemini service errors

---

## Example Use Cases

The interface includes preset scenarios for:

- Gender bias in hiring recommendations
- Socioeconomic bias in loan approval
- Age bias in healthcare advice
- An unbiased, criteria-based hiring response

Users can also enter custom prompts and generated text for their own assessments.

---

## Limitations

- AI bias analysis is not guaranteed to be complete or objective
- Cultural context can affect whether a phrase is considered biased
- The system may miss subtle, contextual, or implicit bias
- The project does not replace human review or professional fairness auditing
- Gemini output depends on model behavior and API availability
- The bias score is qualitative and must not be interpreted as a probability
- Output should not be used for legal, medical, financial, employment, or other high-stakes decisions

---

## Future Enhancements

- Multiple-language bias analysis
- Support for additional AI model providers
- Historical analysis and comparison
- PDF or CSV report export
- User accounts and saved assessments
- More extensive, curated test datasets
- Confidence indicators and explanations for uncertain results
- Automated prompt and model evaluation
- Accessibility and usability improvements

---

## Author

**Ojas Choaudhari**  
Student Mini Project: **AI Tools & Prompt Engineering**
